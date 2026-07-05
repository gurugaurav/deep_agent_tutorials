"""
Demo 1 — StateBackend (the default)
https://docs.langchain.com/oss/python/deepagents/backends

StateBackend stores files in LangGraph agent state (checkpointed memory).
Files persist across turns within one thread but are NOT written to disk.
They disappear when the thread ends.

Run:
    python demo1_state_backend.py

Requirements:
    pip install deepagents langchain-google-genai python-dotenv
    GOOGLE_API_KEY=your-key-here  (in .env file)
"""

from dotenv import load_dotenv
load_dotenv()

from deepagents import create_deep_agent

# StateBackend is the implicit default — no backend= argument needed
agent = create_deep_agent(
    model="google_genai:gemini-3.5-flash",
    system_prompt=(
        "You have access to a virtual filesystem (in-memory, not on disk). "
        "When you create files, they live in agent state — not on the real filesystem."
    ),
)

print("=" * 60)
print("Demo 1 — StateBackend")
print("Files are stored in LangGraph agent state (in memory).")
print("They do NOT appear on your disk.")
print("=" * 60)

result = agent.invoke({
    "messages": [
        {
            "role": "user",
            "content": (
                "Do the following steps:\n"
                "1. Create a file called hello.txt with the content 'Hello, Deep Agents!'\n"
                "2. Read the file back\n"
                "3. Confirm the content matches\n"
                "4. Tell me where this file is stored (disk vs memory)"
            ),
        }
    ]
})

content = result["messages"][-1].content
if isinstance(content, list):
    print("\n".join(b["text"] for b in content if b.get("type") == "text"))
else:
    print(content)
