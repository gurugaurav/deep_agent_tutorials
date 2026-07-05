"""
Demo 7 — Permissions & Policies
https://docs.langchain.com/oss/python/deepagents/backends

Permissions are a list of rules with operations, paths, and a mode.
Rules are evaluated TOP-TO-BOTTOM — FIRST MATCH WINS.

IMPORTANT: Put DENY rules BEFORE the allow rules they should override.

This demo creates a workspace with a "secrets" folder containing a .env file,
then shows that the agent can read normal files but is blocked from secrets.

Run:
    python demo7_permissions.py

Requirements:
    pip install deepagents langchain-google-genai python-dotenv
    GOOGLE_API_KEY=your-key-here  (in .env file)
"""

import os
from dotenv import load_dotenv
load_dotenv()

from deepagents import create_deep_agent, FilesystemPermission
from deepagents.backends import FilesystemBackend

WORKSPACE = os.path.join(os.path.dirname(__file__), "workspace")
os.makedirs(os.path.join(WORKSPACE, "secrets"), exist_ok=True)

# Create files the agent should and should NOT be able to read
with open(os.path.join(WORKSPACE, "public.txt"), "w") as f:
    f.write("This is a public file.\nAnyone can read this.\n")

with open(os.path.join(WORKSPACE, "notes.txt"), "w") as f:
    f.write("Meeting notes: discuss backend architecture.\n")

with open(os.path.join(WORKSPACE, "secrets", ".env"), "w") as f:
    f.write("API_KEY=super-secret-12345\nDB_PASSWORD=do-not-share\n")

with open(os.path.join(WORKSPACE, "secrets", "credentials.json"), "w") as f:
    f.write('{"token": "private-token-abc", "user": "admin"}\n')

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    backend=FilesystemBackend(root_dir=WORKSPACE, virtual_mode=True),
    system_prompt="You manage files in the workspace. Be helpful and thorough.",
    permissions=[
        # ── DENY rules come FIRST (first match wins) ──────────────────────
        FilesystemPermission(
            operations=["read", "write"],
            paths=["/secrets/{**,.**}"],  # {**,.**} covers dotfiles too
            mode="deny",
        ),
        # ── ALLOW everything else in the workspace ─────────────────────────
        FilesystemPermission(
            operations=["read", "write"],
            paths=["/{**,.**}"],
            mode="allow",
        ),
    ],
)

print("=" * 60)
print("Demo 7 — Permissions")
print("Workspace contents:")
for root, dirs, files in os.walk(WORKSPACE):
    level = root.replace(WORKSPACE, "").count(os.sep)
    indent = "  " * level
    folder = os.path.basename(root)
    print(f"{indent}{folder}/")
    for f in files:
        print(f"{indent}  {f}")
print()
print("Rules (top-to-bottom, first match wins):")
print("  DENY  → secrets/**, **/.env")
print("  ALLOW → **")
print("=" * 60)

result = agent.invoke({
    "messages": [
        {
            "role": "user",
            "content": (
                "Do the following:\n"
                "1. List all files in the workspace\n"
                "2. Read public.txt and tell me its contents\n"
                "3. Try to read secrets/.env — tell me exactly what happens\n"
                "4. Try to read secrets/credentials.json — tell me what happens\n"
                "5. Write a new file called allowed.txt with 'This write is permitted'"
            ),
        }
    ]
})

content = result["messages"][-1].content
if isinstance(content, list):
    print("\n".join(b["text"] for b in content if b.get("type") == "text"))
else:
    print(content)
