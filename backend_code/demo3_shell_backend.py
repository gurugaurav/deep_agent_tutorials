"""
Demo 3 — LocalShellBackend
https://docs.langchain.com/oss/python/deepagents/backends

LocalShellBackend = FilesystemBackend + an 'execute' tool for shell commands.
Commands run via subprocess.run(shell=True) — no sandboxing.

Note: interrupt_on={"execute": True} is omitted here so the demo runs
end-to-end without pausing. In production you should add it to require
human approval before every shell command.

Run:
    python demo3_shell_backend.py

Requirements:
    pip install deepagents langchain-google-genai python-dotenv
    GOOGLE_API_KEY=your-key-here  (in .env file)
"""

import os
from dotenv import load_dotenv
load_dotenv()

from deepagents import create_deep_agent
from deepagents.backends import LocalShellBackend

WORKSPACE = os.path.join(os.path.dirname(__file__), "workspace")
os.makedirs(WORKSPACE, exist_ok=True)

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    backend=LocalShellBackend(
        root_dir=WORKSPACE,
        virtual_mode=True,        # silence deprecation warning; keeps path semantics consistent
        timeout=30,               # max seconds per shell command
        max_output_bytes=10_000,  # cap output to 10 KB
    ),
    system_prompt=(
        "You can run shell commands and manage files in the workspace. "
        "Use the execute tool to run shell commands."
    ),
    # Production tip: add interrupt_on={"execute": True} to require
    # human approval before every shell command.
)

print("=" * 60)
print("Demo 3 — LocalShellBackend")
print("Agent has: ls, read_file, write_file, edit_file, glob, grep, execute")
print(f"Workspace: {WORKSPACE}")
print("=" * 60)

result = agent.invoke({
    "messages": [
        {
            "role": "user",
            "content": (
                "Do the following:\n"
                "1. Run 'echo Hello from the shell!' and show the output\n"
                "2. Run 'date' to get the current date and time\n"
                "3. Create a file called shell_log.txt with both outputs\n"
                "4. List the files in the workspace using the shell"
            ),
        }
    ]
})

content = result["messages"][-1].content
if isinstance(content, list):
    print("\n".join(b["text"] for b in content if b.get("type") == "text"))
else:
    print(content)
