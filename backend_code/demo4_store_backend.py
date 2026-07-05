"""
Demo 4 — StoreBackend
https://docs.langchain.com/oss/python/deepagents/backends

StoreBackend persists files across threads using a LangGraph BaseStore.
Files survive between separate agent calls (simulating separate sessions).

This demo runs the agent TWICE:
  Call 1: agent saves a preference to /memories/prefs.txt
  Call 2: a NEW agent instance reads it back — proving persistence

Run:
    python demo4_store_backend.py

Requirements:
    pip install deepagents langchain-google-genai langgraph python-dotenv
    GOOGLE_API_KEY=your-key-here  (in .env file)
"""

from dotenv import load_dotenv
load_dotenv()

from deepagents import create_deep_agent
from deepagents.backends import StoreBackend
from langgraph.store.memory import InMemoryStore

# InMemoryStore simulates a durable store locally.
# In production use a persistent store (e.g. LangGraph Cloud, Redis, Postgres).
store = InMemoryStore()


def make_agent():
    """Create a fresh agent instance — simulates a new session/thread."""
    return create_deep_agent(
        model="google_genai:gemini-3.5-flash",
        backend=StoreBackend(
            store=store,
            # Namespace factory: all calls here share "demo-user" namespace.
            # In production: lambda rt: (rt.server_info.user.identity,)
            namespace=lambda rt: ("demo-user",),
        ),
        system_prompt=(
            "You have persistent file storage. "
            "Files written to /memories/ survive across sessions. "
            "Use /memories/ for anything important to remember."
        ),
    )


print("=" * 60)
print("Demo 4 — StoreBackend")
print("Files persist across separate agent instances (threads).")
print("=" * 60)

# ── Call 1: write data ────────────────────────────────────────────────────────
print("\n[Call 1] Saving preferences...")
make_agent().invoke({
    "messages": [
        {
            "role": "user",
            "content": (
                "Save these preferences to /memories/prefs.txt:\n"
                "- Favorite color: blue\n"
                "- Favorite language: Python\n"
                "- Skill level: intermediate\n"
                "Confirm the file was written."
            ),
        }
    ]
})
print("Done. Starting a new agent instance (new thread)...\n")

# ── Call 2: read data in a completely new agent instance ──────────────────────
print("[Call 2] Reading preferences from a brand new agent instance...")
result = make_agent().invoke({
    "messages": [
        {
            "role": "user",
            "content": (
                "Check /memories/prefs.txt — what preferences were saved? "
                "List them clearly."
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
print("The file survived because StoreBackend persists outside agent state.")
