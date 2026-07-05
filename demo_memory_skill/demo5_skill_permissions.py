
import os
import shutil
from dotenv import load_dotenv
load_dotenv()

from deepagents import create_deep_agent, FilesystemPermission
from deepagents.backends import FilesystemBackend

ROOT       = os.path.dirname(os.path.abspath(__file__))
WORKSPACE  = os.path.join(ROOT, "workspace", "demo5")
SHARED     = os.path.join(WORKSPACE, "skills", "shared")
PERSONAL   = os.path.join(WORKSPACE, "skills", "personal")

os.makedirs(SHARED, exist_ok=True)
os.makedirs(PERSONAL, exist_ok=True)

# Seed the shared skill by copying the org-owned commit-message-style skill in.
shutil.copytree(
    os.path.join(ROOT, "skills", "commit-message-style"),
    os.path.join(SHARED, "commit-message-style"),
    dirs_exist_ok=True,
)

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    backend=FilesystemBackend(root_dir=WORKSPACE, virtual_mode=True),
    # virtual_mode=True roots all paths at WORKSPACE — use virtual paths
    # ("/skills/shared", "/skills/personal"), not the real OS paths.
    skills=["/skills/shared", "/skills/personal"],
    system_prompt=(
        "You have a shared, read-only skill library at /skills/shared/ and "
        "your own writable skill space at /skills/personal/."
    ),
    permissions=[
        # DENY writes to the shared org library — must come before the allow rule
        FilesystemPermission(
            operations=["write"],
            paths=["/skills/shared/{**,.**}"],
            mode="deny",
        ),
        FilesystemPermission(
            operations=["read", "write"],
            paths=["/{**,.**}"],
            mode="allow",
        ),
    ],
)

print("=" * 60)
print("Demo 5 — Skill Permissions")
print("  /skills/shared/    DENY write, ALLOW read")
print("  /skills/personal/  ALLOW read + write")
print("=" * 60)

result = agent.invoke({
    "messages": [{
        "role": "user",
        "content": (
            "Do the following:\n"
            "1. Write a commit message for: 'added dark mode toggle to settings page'\n"
            "   (use the shared commit-message-style skill)\n"
            "2. Try to edit /skills/shared/commit-message-style/SKILL.md to add a new "
            "   commit type called 'wip'. Tell me exactly what happens.\n"
            "3. Instead, save that same idea to /skills/personal/notes.md. "
            "   Tell me whether that succeeded."
        ),
    }]
})

content = result["messages"][-1].content
print("\n" + ("\n".join(b["text"] for b in content if b.get("type") == "text")
             if isinstance(content, list) else content))

print("\nThe shared skill was usable but not editable; the personal space was both.")
