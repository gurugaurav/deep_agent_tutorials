
import os
from dotenv import load_dotenv
load_dotenv()

from deepagents import create_deep_agent
from deepagents.backends import CompositeBackend, FilesystemBackend, StoreBackend
from langgraph.store.memory import InMemoryStore

ROOT       = os.path.dirname(os.path.abspath(__file__))
SKILLS_DIR = os.path.join(ROOT, "skills")
store      = InMemoryStore()
USER_ID    = "demo-user"


def make_agent():
    """Fresh instance each call — simulates starting a brand-new session."""
    return create_deep_agent(
        model="google_genai:gemini-3.5-flash",
        backend=CompositeBackend(
            default=FilesystemBackend(root_dir=SKILLS_DIR, virtual_mode=True),
            routes={
                "/memories/": StoreBackend(
                    store=store,
                    namespace=lambda rt: (USER_ID,),
                ),
            },
        ),
        # default backend's virtual root "/" IS SKILLS_DIR (virtual_mode=True),
        # so the skills path is "/", not the real OS path.
        skills=["/"],
        system_prompt=(
            "You are a developer assistant.\n"
            "- Use the commit-message-style skill for any commit message request.\n"
            "- Before writing a commit message, check /memories/prefs.txt for any "
            "personal formatting preferences the user has saved, and apply them "
            "on top of the skill's base rules.\n"
            "- If the user tells you to remember a preference, save it to "
            "/memories/prefs.txt."
        ),
    )


def ask(agent, content):
    result = agent.invoke({"messages": [{"role": "user", "content": content}]})
    text = result["messages"][-1].content
    return "\n".join(b["text"] for b in text if b.get("type") == "text") if isinstance(text, list) else text


print("=" * 60)
print("Demo 6 — Combined: Memory (per-user) + Skills (shared)")
print("=" * 60)

# ── Session 1: teach a personal preference ─────────────────────────────────
print("\n[Session 1] Teaching a personal preference...")
print(ask(make_agent(), (
    "Remember this preference in /memories/prefs.txt: "
    "I always want the scope 'billing' used for anything touching payments code, "
    "and I want commit bodies to always mention the related ticket number as "
    "'refs: <TICKET>' even if I don't give you one — use 'refs: TBD' as a placeholder."
)))

# ── Session 2: brand-new agent instance, different task ───────────────────
print("\n[Session 2 — new agent instance] Writing a commit message...")
print(ask(make_agent(), (
    "Write a commit message for this change: "
    "fixed a rounding error in the invoice total calculation."
)))

print("\nThe format (type(scope): summary) came from the SHARED skill.")
print("The scope 'billing' and the 'refs: TBD' line came from THIS USER's")
print("remembered preference — a brand-new agent instance still knew it.")
