This project implements a conversational agent with long-term memory.

The long-term memory operations are handled by the `memory.py` module, which provides a FastAPI service for creating, searching, and managing conversational memories for specific users. The service supports keyword, similarity, and hybrid search modes.

The primary goal of this project was to combine two separate chatbot implementations (`assistant_chatbot.py` and `assistant_chatbot_react.py`) into a single, refined agent. This has been accomplished, and the resulting agent is implemented in `assistant_chatbot_combined.py`.

The final agent has the following capabilities:

-   **Unified Functionality:** Combines the memory storage (summarization) and memory retrieval (ReAct agent) capabilities of the original two scripts.
-   **Conversational Memory:** Engages in conversation and maintains a short-term history.
-   **Automated Summarization:** After every 5 conversational turns, the agent automatically summarizes the interaction and commits it to the long-term memory service.
-   **Intelligent Memory Retrieval:** When a user's query refers to a previous conversation that is not in the short-term memory, the agent uses a ReAct framework to search the long-term memory store.
-   **Memory Purge:** The user can issue a command (`purge memories`) to delete their entire conversational history from the memory service.
-   **User-Specific Context:** The agent emulates a multi-user environment by asking for a User ID at the start of a session.