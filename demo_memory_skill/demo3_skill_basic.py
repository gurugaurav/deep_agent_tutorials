

import os
from dotenv import load_dotenv
load_dotenv()

from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend

SKILLS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "skills")


def make_agent():
    return create_deep_agent(
        model="google_genai:gemini-3.5-flash",
        backend=FilesystemBackend(root_dir=SKILLS_DIR, virtual_mode=True),
        # virtual_mode=True treats paths as VIRTUAL, rooted at root_dir — so
        # the skills path is "/" (the virtual root), not the real OS path.
        skills=["/"],
        system_prompt="You are a developer assistant.",
    )


def ask(agent, content):
    result = agent.invoke({"messages": [{"role": "user", "content": content}]})
    text = result["messages"][-1].content
    return "\n".join(b["text"] for b in text if b.get("type") == "text") if isinstance(text, list) else text


print("=" * 60)
print("Demo 3 — Skills: Progressive Disclosure")
print(f"Skills directory: {SKILLS_DIR}")
print("=" * 60)

print("\n[Task 1 — should activate commit-message-style ONLY]")
print(ask(make_agent(), (
    "Write a commit message for this change: "
    "I added pagination to the /users API endpoint."
)))

print("\n[Task 2 — should activate text-utils ONLY]")
print(ask(make_agent(), (
    "I need exact word/line/character counts for a text file. "
    "Which script should I run, and what format should the results be reported in?"
)))

print("\nEach task only pulled in the ONE skill relevant to it — the other")
print("skill's full instructions were never read into context.")
