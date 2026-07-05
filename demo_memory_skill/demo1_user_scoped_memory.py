
from dotenv import load_dotenv
load_dotenv()

from deepagents import create_deep_agent
from deepagents.backends import StoreBackend
from langgraph.store.memory import InMemoryStore

# InMemoryStore simulates a durable store locally.
# In production use a persistent store (LangGraph Cloud, Redis, Postgres, etc).
store = InMemoryStore()


def make_agent_for(user_id: str):
    """
    Fresh agent instance scoped to one user.
    namespace=(user_id,) is the ONLY thing that changes between users —
    everything else about the agent is identical.
    """
    return create_deep_agent(
        model="google_genai:gemini-3.5-flash",
        backend=StoreBackend(
            store=store,
            namespace=lambda rt, uid=user_id: (uid,),
        ),
        system_prompt=(
            "You have persistent memory at /memories/prefs.txt. "
            "Save anything the user tells you to remember there, "
            "and check it at the start of a conversation if relevant."
        ),
    )


def ask(agent, content):
    result = agent.invoke({"messages": [{"role": "user", "content": content}]})
    text = result["messages"][-1].content
    return "\n".join(b["text"] for b in text if b.get("type") == "text") if isinstance(text, list) else text


print("=" * 60)
print("Demo 1 — User-Scoped Memory (StoreBackend)")
print("namespace=(user_id,)  ->  isolated per user")
print("=" * 60)

# ── Alice saves her preferences ────────────────────────────────────────────
print("\n[alice] Saving preferences...")
ask(make_agent_for("alice"), (
    "Remember this in /memories/prefs.txt: "
    "I prefer dark mode, and I write all code in Python."
))

# ── Bob saves DIFFERENT preferences ────────────────────────────────────────
print("[bob] Saving preferences...")
ask(make_agent_for("bob"), (
    "Remember this in /memories/prefs.txt: "
    "I prefer light mode, and I write all code in TypeScript."
))

# ── Alice comes back in a brand-new session ────────────────────────────────
print("\n[alice] New session — what do you remember about me?")
print(ask(make_agent_for("alice"),
          "Check /memories/prefs.txt. What do you know about my preferences?"))

# ── Bob comes back in a brand-new session ──────────────────────────────────
print("\n[bob] New session — what do you remember about me?")
print(ask(make_agent_for("bob"),
          "Check /memories/prefs.txt. What do you know about my preferences?"))

print("\nSame path, same store, same agent code — but alice never sees bob's")
print("preferences and vice versa, because the namespace keys them apart.")
