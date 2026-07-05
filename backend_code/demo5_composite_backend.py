"""
Demo 5 — CompositeBackend
https://docs.langchain.com/oss/python/deepagents/backends

CompositeBackend routes file operations to different backends by path prefix.
Longest prefix match wins. The default handles everything unmatched.

Routing in this demo:
  /memories/  →  StoreBackend      (cross-session persistent, InMemoryStore)
  /docs/      →  FilesystemBackend  (real disk → workspace/demo5/)
  (default)   →  StateBackend       (thread-scoped scratch, ephemeral)

Two agent calls prove what survives a new session and what doesn't:
  Session 1 — writes to all three areas
  Session 2 — new agent instance reads back, shows what persisted

Run:
    python demo5_composite_backend.py

Requirements:
    pip install deepagents langchain-google-genai langgraph python-dotenv
    GOOGLE_API_KEY=your-key-here  (in .env file)
"""

import os
from dotenv import load_dotenv
load_dotenv()

from deepagents import create_deep_agent
from deepagents.backends import (
    CompositeBackend,
    StateBackend,
    StoreBackend,
    FilesystemBackend,
)
from langgraph.store.memory import InMemoryStore

WORKSPACE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "workspace", "demo5")
os.makedirs(WORKSPACE, exist_ok=True)

store = InMemoryStore()


def make_agent():
    """Fresh agent instance — simulates starting a new session."""
    return create_deep_agent(
        model="google_genai:gemini-3.5-flash",
        backend=CompositeBackend(
            # Unmatched paths go here — ephemeral, gone when the thread ends
            default=StateBackend(),
            routes={
                # Persistent user memory — survives across agent instances
                "/memories/": StoreBackend(
                    store=store,
                    namespace=lambda rt: ("demo-user",),
                ),
                # Real files on disk — inspect workspace/demo5/ after running
                "/docs/": FilesystemBackend(root_dir=WORKSPACE, virtual_mode=True),
            },
        ),
        system_prompt=(
            "You have three storage areas routed by path prefix "
            "(longer prefixes win):\n"
            "  /memories/  — PERSISTENT  (StoreBackend, survives new sessions)\n"
            "  /docs/      — DISK        (FilesystemBackend, real files on disk)\n"
            "  /scratch/   — EPHEMERAL   (StateBackend, this session only)\n"
            "All three appear as one unified filesystem."
        ),
    )


print("=" * 60)
print("Demo 5 — CompositeBackend")
print("Routing table (longest prefix wins):")
print("  /memories/  →  StoreBackend      (cross-session persistent)")
print("  /docs/      →  FilesystemBackend  (real disk → workspace/demo5/)")
print("  (default)   →  StateBackend       (thread-scoped, ephemeral)")
print("=" * 60)

# ── Session 1: write to all three areas ──────────────────────────────────────
print("\n--- Session 1: writing to all three areas ---")
make_agent().invoke({
    "messages": [{
        "role": "user",
        "content": (
            "Do all of the following:\n"
            "1. Write to /memories/profile.txt: 'Name: Demo User  Skill: Python'\n"
            "2. Write to /docs/guide.txt: 'CompositeBackend routes by prefix. "
            "Longer prefix wins.'\n"
            "3. Write to /scratch/notes.txt: 'Temporary working note'\n"
            "4. List files in /memories/, /docs/, and /scratch/\n"
            "5. For each file state which backend stored it and whether it "
            "will survive a new session"
        ),
    }]
})
print(f"Disk check — workspace/demo5/: {os.listdir(WORKSPACE)}")

# ── Session 2: brand-new agent instance, same store ──────────────────────────
print("\n--- Session 2: brand-new agent instance (simulates a new session) ---")
result = make_agent().invoke({
    "messages": [{
        "role": "user",
        "content": (
            "Check each storage area:\n"
            "1. Read /memories/profile.txt — does it exist? Show contents.\n"
            "2. Read /docs/guide.txt — does it exist? Show contents.\n"
            "3. Read /scratch/notes.txt — does it exist?\n"
            "4. Explain clearly: which areas survived the new session and why"
        ),
    }]
})

content = result["messages"][-1].content
if isinstance(content, list):
    print("\n".join(b["text"] for b in content if b.get("type") == "text"))
else:
    print(content)

print(f"\nFiles on disk (still there): {os.listdir(WORKSPACE)}")
