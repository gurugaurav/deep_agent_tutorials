"""
Demo 2 — FilesystemBackend
https://docs.langchain.com/oss/python/deepagents/backends

FilesystemBackend reads and writes REAL files on your disk under root_dir.
virtual_mode=True prevents the agent from escaping root_dir via ../

Run:
    python demo2_filesystem_backend.py

After running, check the ./workspace/ folder — you will see the files there.

Requirements:
    pip install deepagents langchain-google-genai python-dotenv
    GOOGLE_API_KEY=your-key-here  (in .env file)
"""

import os
from dotenv import load_dotenv
load_dotenv()

from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend

# Create a workspace folder next to this script
WORKSPACE = os.path.join(os.path.dirname(__file__), "workspace")
os.makedirs(WORKSPACE, exist_ok=True)

# Seed it with a sample file so the agent has something to read
with open(os.path.join(WORKSPACE, "readme.txt"), "w") as f:
    f.write("Project: Deep Agents Tutorial\nVersion: 1.0\nAuthor: You\n")

with open(os.path.join(WORKSPACE, "scores.csv"), "w") as f:
    f.write("name,score\nAlice,92\nBob,87\nCarol,95\nDave,78\n")

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    backend=FilesystemBackend(
        root_dir=WORKSPACE,   # restrict to this directory
        virtual_mode=True,    # sandbox: agent cannot navigate outside WORKSPACE
    ),
    system_prompt="You can read and write real files in the workspace directory.",
)

print("=" * 60)
print("Demo 2 — FilesystemBackend")
print(f"Workspace: {WORKSPACE}")
print("Files created here are REAL — check the folder after running.")
print("=" * 60)

result = agent.invoke({
    "messages": [
        {
            "role": "user",
            "content": (
                "Do the following:\n"
                "1. List all files in the workspace\n"
                "2. Read readme.txt and summarize it\n"
                "3. Find the highest scorer in scores.csv\n"
                "4. Create a new file called summary.txt with your findings\n"
                "5. Confirm summary.txt was created by reading it back"
            ),
        }
    ]
})

content = result["messages"][-1].content
if isinstance(content, list):
    print("\n".join(b["text"] for b in content if b.get("type") == "text"))
else:
    print(content)
print()
print(f"Check your filesystem: ls {WORKSPACE}")
print(os.listdir(WORKSPACE))
