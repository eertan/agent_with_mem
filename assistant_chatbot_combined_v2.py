# assistant_chatbot_combined_v2.py
import dspy
import requests
import json
import os

# --- Configuration ---
OLLAMA_MODEL = "gemma2:9b"
MEMORY_API_URL = "http://localhost:8000"
MAX_HISTORY = 10  # Keep the last 10 turns for context


# --- DSPy Signatures ---
class Summarize(dspy.Signature):
    """Summarize the given conversation history concisely. You MUST include specific information such as names of entities, events, dates, etc. in the summary which includes the name of the user, the name user gives you, anything that can be used to form a rapport."""

    conversation_history = dspy.InputField(desc="A snippet of the conversation.")
    summary = dspy.OutputField(
        desc="A concise summary of the key points in the conversation."
    )

class ClassifyMemory(dspy.Signature):
    """Classify the user's input as either 'episodic' or 'semantic'.
    Episodic memories are related to conversations, events, and personal experiences.
    Semantic memories are facts, preferences, or general knowledge.
    For example, 'My name is John' is semantic, while 'I went to the park yesterday' is episodic."""

    user_input = dspy.InputField(desc="The user's input.")
    memory_type = dspy.OutputField(desc="Either 'episodic' or 'semantic'.")


# --- DSPy Modules ---
class Summarizer(dspy.Module):
    def __init__(self):
        super().__init__()
        self.summarize_program = dspy.Predict(Summarize)

    def forward(self, conversation_history):
        history_str = "\n".join(
            f"{turn['role']}: {turn['content']}" for turn in conversation_history
        )
        result = self.summarize_program(conversation_history=history_str)
        return result.summary

class MemoryClassifier(dspy.Module):
    def __init__(self):
        super().__init__()
        self.classify_program = dspy.Predict(ClassifyMemory)

    def forward(self, user_input):
        result = self.classify_program(user_input=user_input)
        return result.memory_type


# --- Memory Tool Definition ---
class MemoryTools:
    """A class to handle searching and saving memories."""

    def __init__(self, user_id: str):
        self.user_id = user_id
        self.episodic_search_url = f"{MEMORY_API_URL}/search/hybrid"
        self.semantic_search_url = f"{MEMORY_API_URL}/semantic_memory/search"
        self.episodic_add_url = f"{MEMORY_API_URL}/episodic_memory/add"
        self.semantic_add_url = f"{MEMORY_API_URL}/semantic_memory/add"
        print(f"[INFO] Memory tools initialized for user '{self.user_id}'")

    def search_episodic(self, query: str) -> str:
        """Searches the user's episodic memory archive (conversations, events)."""
        return self._search(self.episodic_search_url, query)

    def search_semantic(self, query: str) -> str:
        """Searches the user's semantic memory archive (facts, preferences)."""
        return self._search(self.semantic_search_url, query)

    def _search(self, url: str, query: str) -> str:
        print(f"\n[DEBUG] Search tool called with query: '{query}' at {url}")
        try:
            payload = {"user_id": self.user_id, "query": query, "limit": 5}
            response = requests.post(url, json=payload)
            response.raise_for_status()
            return json.dumps(response.json())
        except requests.exceptions.RequestException as e:
            return f"Error accessing memory service: {e}"
        except json.JSONDecodeError:
            return "Error: Could not decode the response from the memory service."

    def save_episodic(self, summary_text: str):
        """Saves an episodic memory (conversation summary)."""
        self._save(self.episodic_add_url, summary_text)

    def save_semantic(self, fact: str):
        """Saves a semantic memory (fact, preference)."""
        self._save(self.semantic_add_url, fact)

    def _save(self, url: str, text_content: str):
        try:
            payload = {"user_id": self.user_id, "text_content": text_content}
            response = requests.post(url, json=payload)
            response.raise_for_status()
            print(f"\n[INFO] Successfully saved memory to {url} for user {self.user_id}.")
        except requests.exceptions.RequestException as e:
            print(f"\n[ERROR] Failed to save memory to {url}: {e}")

    def purge_memories(self):
        """Purges all memories for the user."""
        self._purge(f"{MEMORY_API_URL}/episodic_memory/purge/{self.user_id}")
        self._purge(f"{MEMORY_API_URL}/semantic_memory/purge/{self.user_id}")

    def _purge(self, url: str):
        try:
            print(f"\n[INFO] Attempting to purge memories from {url}...")
            response = requests.delete(url)
            response.raise_for_status()
            print(f"\n[INFO] {response.json().get('message', 'Memories purged successfully.')}")
        except requests.exceptions.RequestException as e:
            print(f"\n[ERROR] Failed to purge memories from {url}: {e}")


# --- ReAct Agent Signature ---
class ReActAgentSignature(dspy.Signature):
    """
    You are a helpful and conversational assistant. Your primary goal is to answer the user's question directly.
    You may be provided with some pre-loaded semantic memories about the user. Use them to personalize the conversation.
    You have access to two memory tools: one for episodic memories (conversations, events) and one for semantic memories (facts, preferences).
    Use the appropriate tool only when the user's question explicitly asks about past events, memories, or stored information.
    For simple greetings, chit-chat, or general knowledge questions, do NOT use the tools.
    After 5 conversational turns, you should summarize the conversation and commit this into long term episodic memory.
    If the user states a fact or preference, you should save it to the semantic memory.
    Reason step-by-step to decide whether to use a tool, and which one, or to answer directly.
    """

    conversation_history = dspy.InputField(desc="The recent conversation history.")
    question = dspy.InputField(desc="The user's latest question.")
    answer = dspy.OutputField(desc="The final answer to the user.")


# --- Main Application ---
def main():
    """Main chat loop for the ReAct agent."""
    print("--- ReAct Assistant Chatbot v2 ---")

    llm_choice_input = ""
    llm_choice = ""
    while llm_choice_input not in ["1", "2"]:
        llm_choice_input = input("Select LLM (1 for local, 2 for gemini): ").strip()

    if llm_choice_input == "1":
        llm_choice = "local"
    else:
        llm_choice = "gemini"

    # --- DSPy Setup ---
    if llm_choice == "local":
        llm = dspy.LM(
            f"ollama_chat/{OLLAMA_MODEL}", api_base="http://localhost:11434", api_key=""
        )
    else:
        gemini_api_key = os.getenv("GEMINI_API_KEY")
        if not gemini_api_key:
            print("Please set the GEMINI_API_KEY environment variable.")
            return
        llm = dspy.LM("gemini/gemini-2.5-flash", api_key=gemini_api_key)

    dspy.configure(lm=llm)

    user_id = input("Enter your user ID to begin: ").strip()
    if not user_id:
        print("User ID cannot be empty. Exiting.")
        return

    print(
        f"Welcome, {user_id}! I can now access your memories. Type 'exit' or 'quit' to end."
    )
    print("You can also type 'purge memories' to delete all your saved data.")

    memory_tools = MemoryTools(user_id=user_id)
    tools = [
        dspy.Tool(func=memory_tools.search_episodic, name="SearchEpisodicMemory"),
        dspy.Tool(func=memory_tools.search_semantic, name="SearchSemanticMemory"),
    ]

    react_agent = dspy.ReAct(ReActAgentSignature, tools=tools)
    summarizer = Summarizer()
    classifier = MemoryClassifier()
    conversation_history = []
    message_count = 0

    # Prime the memory
    print("\n[INFO] Loading semantic memories...")
    try:
        semantic_memories_raw = memory_tools.search_semantic("user name, user preferences, user facts, user details")
        semantic_memories = json.loads(semantic_memories_raw)
        if semantic_memories:
            memory_str = "Pre-loaded semantic memories about the user:\n"
            for mem in semantic_memories:
                memory_str += f"- {mem['text_content']}\n"
            conversation_history.append({"role": "system", "content": memory_str})
            print("[INFO] Semantic memories loaded.")
    except (json.JSONDecodeError, TypeError):
        print("[WARN] Could not decode semantic memories or no memories found.")


    while True:
        try:
            user_input = input(f"\n{user_id}> ").strip()
            if not user_input:
                continue
            if user_input.lower() in ["exit", "quit"]:
                print("\n[INFO] Summarizing conversation...")
                summary = summarizer(conversation_history=conversation_history)
                memory_tools.save_episodic(summary)
                break
            if user_input.lower() == "purge memories":
                memory_tools.purge_memories()
                continue

            memory_type = classifier(user_input=user_input)
            if "semantic" in memory_type.lower():
                memory_tools.save_semantic(user_input)
                print(f"Assistant> Got it. I've saved that to your semantic memory.")
                continue

            history_str = "\n".join(
                f"{turn['role']}: {turn['content']}"
                for turn in conversation_history[-MAX_HISTORY:]
            )

            result = react_agent(question=user_input, conversation_history=history_str)

            print(f"Assistant> {result.answer}")

            conversation_history.append({"role": "user", "content": user_input})
            conversation_history.append({"role": "assistant", "content": result.answer})
            message_count += 1

            if message_count % 5 == 0:
                print("\n[INFO] Summarizing conversation...")
                summary = summarizer(conversation_history=conversation_history)
                print(f"[INFO] Summary: {summary}")
                memory_tools.save_episodic(summary)

        except (KeyboardInterrupt, EOFError):
            print("\nExiting...")
            break
        except Exception as e:
            print(f"\n[ERROR] An unexpected error occurred: {e}")
            break


if __name__ == "__main__":
    main()
