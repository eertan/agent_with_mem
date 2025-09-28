# assistant_chatbot_combined.py
import dspy
import requests
import json

# --- Configuration ---
OLLAMA_MODEL = "gemma3:4b"
MEMORY_API_URL = "http://localhost:8000"
MAX_HISTORY = 10  # Keep the last 10 turns for context

# --- DSPy Setup ---
# Configure the language model
llm = dspy.LM(
    f"ollama_chat/{OLLAMA_MODEL}", api_base="http://localhost:11434", api_key=""
)
dspy.configure(lm=llm)


# --- DSPy Signatures ---
class Summarize(dspy.Signature):
    """Summarize the given conversation history concisely.You need to include specific information such as names of entities, events, dates, etc. in the summary"""

    conversation_history = dspy.InputField(desc="A snippet of the conversation.")
    summary = dspy.OutputField(
        desc="A concise summary of the key points in the conversation."
    )


# --- DSPy Modules ---
class Summarizer(dspy.Module):
    def __init__(self):
        super().__init__()
        self.summarize_program = dspy.Predict(Summarize)

    def forward(self, conversation_history) -> str:
        history_str = "\n".join(
            f"{turn['role']}: {turn['content']}" for turn in conversation_history
        )
        result = self.summarize_program(conversation_history=history_str)
        return result.summary


# --- Memory Tool Definition ---
class MemorySearch:
    """A class to handle searching the memory service. Not a DSPy tool itself."""

    def __init__(self, user_id: str):
        self.user_id = user_id
        self.search_url = f"{MEMORY_API_URL}/search/hybrid"
        self.add_url = f"{MEMORY_API_URL}/memory/add"
        print(f"[INFO] Memory tool initialized for user '{self.user_id}'")

    def search(self, query: str) -> str:
        """
        Searches the user's personal memory archive.
        Only use this tool if the user is asking a question about something they might have said or done in the past, or about specific information they have previously stored.
        Do not use this for general knowledge questions or simple greetings.
        The input should be a concise search query related to the user's question.
        Args:
            query (str): The search query.
        Returns:
            str: A JSON string of the search results, or an error message.
        """
        print(f"\n[DEBUG] Search tool called with query: '{query}'")
        try:
            payload = {"user_id": self.user_id, "query": query, "limit": 5}
            print(f"[DEBUG] Sending payload to memory service: {json.dumps(payload)}")
            response = requests.post(self.search_url, json=payload)
            response.raise_for_status()
            results = response.json()
            print(
                f"[DEBUG] Received response from memory service: {json.dumps(results)}"
            )
            return json.dumps(results)
        except requests.exceptions.RequestException as e:
            error_message = f"Error accessing memory service: {e}"
            print(f"[DEBUG] {error_message}")
            return error_message
        except json.JSONDecodeError:
            error_message = (
                "Error: Could not decode the response from the memory service."
            )
            print(f"[DEBUG] {error_message}")
            return error_message

    def save_summary(self, summary_text: str) -> None:
        """Sends the conversation summary to the memory service."""
        try:
            payload = {"user_id": self.user_id, "text_content": str(summary_text)}
            print(
                f"\n[DEBUG] Sending payload to memory service: {json.dumps(payload, indent=2)}"
            )
            response = requests.post(self.add_url, json=payload)
            response.raise_for_status()
            print(
                f"\n[INFO] Successfully saved summary to memory for user {self.user_id}."
            )
        except requests.exceptions.RequestException as e:
            print(f"\n[ERROR] Failed to save summary to memory: {e}")

    def purge_memories(self) -> None:
        """Purges all memories for the user."""
        purge_url = f"{MEMORY_API_URL}/memory/purge/{self.user_id}"
        try:
            print(
                f"\n[INFO] Attempting to purge all memories for user {self.user_id}..."
            )
            response = requests.delete(purge_url)
            response.raise_for_status()
            response_data = response.json()
            print(
                f"\n[INFO] {response_data.get('message', 'Memories purged successfully.')}"
            )
        except requests.exceptions.RequestException as e:
            print(f"\n[ERROR] Failed to purge memories: {e}")


# --- ReAct Agent Signature ---
class ReActAgentSignature(dspy.Signature):
    """
    You are a helpful and conversational assistant. Your primary goal is to answer the user's question directly.
    You have access to a memory tool, but only use it when the user's question explicitly asks about past events, memories, or information they might have stored previously.
    For simple greetings, chit-chat, or general knowledge questions, do NOT use the tool.
    After 5 conversational turns, you should summarize the conversation and commit this into long term memory.
    Reason step-by-step to decide whether to use the tool or to answer directly.
    """

    conversation_history = dspy.InputField(desc="The recent conversation history.")
    question = dspy.InputField(desc="The user's latest question.")
    answer = dspy.OutputField(desc="The final answer to the user.")


# --- Main Application ---
def main() -> None:
    """Main chat loop for the ReAct agent."""
    print("--- ReAct Assistant Chatbot ---")
    user_id = input("Enter your user ID to begin: ").strip()
    if not user_id:
        print("User ID cannot be empty. Exiting.")
        return

    print(
        f"Welcome, {user_id}! I can now access your memories. Type 'exit' or 'quit' to end."
    )
    print("You can also type 'purge memories' to delete all your saved data.")

    # Initialize the tool logic class
    memory_handler = MemorySearch(user_id=user_id)
    # Wrap the method with dspy.Tool
    memory_search_tool = dspy.Tool(func=memory_handler.search, name="SearchMemory")
    # Initialize the ReAct agent
    react_agent = dspy.ReAct(ReActAgentSignature, tools=[memory_search_tool])

    summarizer = Summarizer()
    conversation_history = []
    message_count = 0

    while True:
        try:
            user_input = input(f"\n{user_id}> ").strip()
            if not user_input:
                continue
            if user_input.lower() in ["exit", "quit"]:
                break
            if user_input.lower() == "purge memories":
                memory_handler.purge_memories()
                continue

            # Create a string representation of the history
            history_str = "\n".join(
                f"{turn['role']}: {turn['content']}"
                for turn in conversation_history[-MAX_HISTORY:]
            )

            # Run the ReAct agent
            result = react_agent(question=user_input, conversation_history=history_str)
            print(f"Assistant> {result.answer}")

            # For debugging: show the agent's reasoning
            # You can uncomment the following lines to see the agent's thought process
            # print("\n--- Agent's Reasoning ---")
            # llm.inspect_history(n=1)
            # print("-------------------------")

            # Update history
            conversation_history.append({"role": "user", "content": user_input})
            conversation_history.append({"role": "assistant", "content": result.answer})
            message_count += 1

            # Summarize and save every 5 user messages
            if message_count % 5 == 0:
                print("\n[INFO] Summarizing conversation...")
                summary = summarizer(conversation_history=conversation_history)
                print(f"[INFO] Summary: {summary}")
                memory_handler.save_summary(summary)

        except (KeyboardInterrupt, EOFError):
            print("\nExiting...")
            break
        except Exception as e:
            print(f"\n[ERROR] An unexpected error occurred: {e}")
            break


if __name__ == "__main__":
    main()
