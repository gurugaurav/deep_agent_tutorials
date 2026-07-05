
from dotenv import load_dotenv
load_dotenv()

from deepagents import create_deep_agent
from deepagents.backends import StoreBackend
from langgraph.store.memory import InMemoryStore

store = InMemoryStore()
ASSISTANT_ID = "support-bot-v1"


def make_agent():
    """
    Every call returns a fresh agent instance (simulating a new user session),
    but namespace=(ASSISTANT_ID,) means they all read/write the SAME memory.
    """
    return create_deep_agent(
        model="google_genai:gemini-3.5-flash",
        backend=StoreBackend(
            store=store,
            namespace=lambda rt: (ASSISTANT_ID,),
        ),
        system_prompt=(
            "You are a support agent with shared long-term memory at "
            "/memories/known_issues.txt. Whenever a user reports a new bug "
            "or workaround, append it there so future users benefit too. "
            "Check that file at the start of every conversation."
        ),
    )


def ask(agent, content):
    result = agent.invoke({"messages": [{"role": "user", "content": content}]})
    text = result["messages"][-1].content
    return "\n".join(b["text"] for b in text if b.get("type") == "text") if isinstance(text, list) else text


print("=" * 60)
print("Demo 2 — Agent-Scoped Memory (StoreBackend)")
print("namespace=(assistant_id,)  ->  shared identity across ALL users")
print("=" * 60)

# ── User 1 reports an issue + workaround ───────────────────────────────────
print("\n[user 1 session] Reporting a bug + workaround...")
ask(make_agent(), (
    "I found that the export button crashes on CSV files over 10MB. "
    "Workaround: split the file first. Please remember this for future users."
))

# ── A completely different user, brand-new agent instance ─────────────────
print("\n[user 2 session — different user, never talked to this agent before]")
print(ask(make_agent(),
          "My CSV export is crashing. Do you know anything about this?"))

print("\nUser 2 benefits from what User 1 taught the agent — because the")
print("memory belongs to the AGENT, not to either individual user.")
