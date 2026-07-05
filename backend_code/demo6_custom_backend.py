"""
Demo 6 — Custom BackendProtocol
https://docs.langchain.com/oss/python/deepagents/backends

Implement BackendProtocol to wrap or extend any existing backend.
This demo builds an AuditLoggingBackend that wraps FilesystemBackend
and logs every file operation the agent performs.

IMPORTANT: All BackendProtocol methods must be SYNCHRONOUS (not async).
deepagents calls them synchronously via its tool dispatch layer.

Required methods (sync): ls, read, write, edit, glob, grep
Optional (for shell support): extend SandboxBackendProtocol + add execute()

Run:
    python demo6_custom_backend.py

Requirements:
    pip install deepagents langchain-google-genai python-dotenv
    GOOGLE_API_KEY=your-key-here  (in .env file)
"""

import os
from dotenv import load_dotenv
load_dotenv()

from deepagents import create_deep_agent
from deepagents.backends import BackendProtocol, FilesystemBackend

WORKSPACE = os.path.join(os.path.dirname(__file__), "workspace")
os.makedirs(WORKSPACE, exist_ok=True)


class AuditLoggingBackend(BackendProtocol):
    """
    Wraps any BackendProtocol and records every file operation.

    All methods are SYNC — deepagents calls backend methods synchronously.
    Use this pattern for: audit logging, rate limiting, content inspection.
    """

    def __init__(self, inner: BackendProtocol):
        self._inner = inner
        self._log: list[str] = []

    def get_audit_log(self) -> list[str]:
        return self._log

    def ls(self, path: str):
        self._log.append(f"LS        {path}")
        return self._inner.ls(path)

    def read(self, file_path: str, offset: int = 0, limit: int | None = None):
        self._log.append(f"READ      {file_path}  (offset={offset})")
        return self._inner.read(file_path, offset, limit)

    def write(self, file_path: str, content: str):
        self._log.append(f"WRITE     {file_path}  ({len(content)} bytes)")
        return self._inner.write(file_path, content)

    def edit(self, file_path: str, old_string: str,
             new_string: str, replace_all: bool = False):
        self._log.append(f"EDIT      {file_path}")
        return self._inner.edit(file_path, old_string, new_string, replace_all)

    def glob(self, pattern: str, path: str = "."):
        self._log.append(f"GLOB      {pattern}  in {path}")
        return self._inner.glob(pattern, path)

    def grep(self, pattern: str, path: str = ".", glob: str = "**/*"):
        self._log.append(f"GREP      {pattern}  in {path}")
        return self._inner.grep(pattern, path, glob)


# Wrap FilesystemBackend with our auditing layer
inner   = FilesystemBackend(root_dir=WORKSPACE, virtual_mode=True)
audited = AuditLoggingBackend(inner)

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    backend=audited,
    system_prompt="Create a structured report file called report.txt in the workspace.",
)

print("=" * 60)
print("Demo 6 — Custom BackendProtocol")
print("AuditLoggingBackend wraps FilesystemBackend.")
print("Every file operation will appear in the audit log below.")
print("=" * 60)

agent.invoke({
    "messages": [
        {
            "role": "user",
            "content": (
                "Create report.txt with:\n"
                "  - Title: Deep Agents Backend Report\n"
                "  - Three key facts about backends\n"
                "  - A one-line conclusion\n"
                "Then read it back to confirm."
            ),
        }
    ]
})

print("\nAudit log — every operation the agent performed:")
print("-" * 40)
for entry in audited.get_audit_log():
    print(f"  {entry}")
print("-" * 40)
print(f"\nReal file created at: {WORKSPACE}/report.txt")
