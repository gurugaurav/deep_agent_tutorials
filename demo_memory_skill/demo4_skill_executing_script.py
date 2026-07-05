
import os
from dotenv import load_dotenv
load_dotenv()

from deepagents import create_deep_agent
from deepagents.backends import LocalShellBackend
from langgraph.checkpoint.memory import InMemorySaver

ROOT      = os.path.dirname(os.path.abspath(__file__))
SKILLS_DIR = os.path.join(ROOT, "skills")
WORKSPACE  = os.path.join(ROOT, "workspace", "demo4")
os.makedirs(WORKSPACE, exist_ok=True)

SAMPLE_PATH = os.path.join(WORKSPACE, "sample.txt")
with open(SAMPLE_PATH, "w") as f:
    f.write(
        "Deep Agents gives your agent a virtual filesystem, pluggable backends,\n"
        "long-term memory, and on-demand skills.\n"
        "This sample file exists purely to be counted.\n"
    )

agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    backend=LocalShellBackend(root_dir=ROOT, virtual_mode=True),
    # virtual_mode=True roots all paths at ROOT — "/skills" is the virtual
    # path to ROOT/skills, not the real OS path.
    skills=["/skills"],
    # In production, always gate shell execution behind human approval:
    interrupt_on={"execute": True},
    # interrupt_on needs a checkpointer to pause/resume across invoke() calls.
    checkpointer=InMemorySaver(),
    system_prompt=(
        "You are a developer assistant with shell access rooted at this project. "
        "Use skills when they match the task."
    ),
)

print("=" * 60)
print("Demo 4 — Executing a Skill's Bundled Script")
print(f"Sample file: {SAMPLE_PATH}")
print("=" * 60)

result = agent.invoke({
    "messages": [{
        "role": "user",
        "content": (
            f"Get exact word/line/character counts for "
            f"workspace/demo4/sample.txt and report them."
        ),
    }],
}, config={"configurable": {"thread_id": "demo4"}})

# interrupt_on pauses before execute — auto-approve it here for the demo.
# In a real app, a human reviews the interrupt payload (result["__interrupt__"])
# before deciding whether to approve, edit, reject, or respond.
while result.get("__interrupt__"):
    from langgraph.types import Command

    interrupt_payload = result["__interrupt__"][0].value
    action_requests = interrupt_payload["action_requests"]
    num_pending = len(action_requests)
    print(f"\n[interrupt] Agent wants to run {num_pending} shell command(s):")
    for req in action_requests:
        # ActionRequest = {"action": <tool name>, "args": {...}, "description": ...}
        cmd = req["args"].get("command", req["args"])
        print(f"    $ {cmd}")
    print("  auto-approving for demo...")
    result = agent.invoke(
        Command(resume={"decisions": [{"type": "approve"}] * num_pending}),
        config={"configurable": {"thread_id": "demo4"}},
    )

content = result["messages"][-1].content
print("\n" + ("\n".join(b["text"] for b in content if b.get("type") == "text")
             if isinstance(content, list) else content))

print("\nThe count came from scripts/word_count.py actually running via the")
print("shell — not from the model estimating. That's what 'execute code")
print("with skills' buys you: deterministic behavior instead of regenerated logic.")
