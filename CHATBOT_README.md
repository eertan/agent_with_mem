# Conversational AI Chatbot with Long-Term Memory

This project implements a conversational AI chatbot that leverages a long-term memory service to provide a personalized and context-aware experience. The agent can remember key details from past conversations and recall them when relevant.

## Features

- **Conversational AI:** Engage in natural, helpful conversations.
- **Long-Term Memory:** Automatically summarizes conversations after every 5 turns and saves the summary to a persistent memory store.
- **Memory Retrieval:** The agent can intelligently search its memory to recall information from past conversations when you ask about them.
- **Memory Purge:** You can request the agent to delete all of its stored memories for you, ensuring privacy and control over your data.
- **User Emulation:** The chatbot asks for a User ID on startup to keep conversation histories separate for different users.

## Prerequisites

- Python 3.8+
- Docker and Docker Compose
- An Ollama-compatible model running (e.g., `gemma3:4b`).

## Installation

1.  **Clone the repository:**
    ```bash
    git clone <repository-url>
    cd <repository-directory>
    ```

2.  **Install Python dependencies:**
    It's recommended to use a virtual environment.
    ```bash
    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    pip install -r chatbot-requirements.txt
    ```

## How to Run

The application consists of two main components: the memory service and the chatbot itself. You need to run them in separate terminals.

1.  **Start the Memory Service:**
    The memory service runs in Docker. Start it using Docker Compose:
    ```bash
    docker-compose up -d
    ```
    This will start the FastAPI server for the memory service, along with the PostgreSQL database.

2.  **Run the Chatbot:**
    Once the memory service is running, you can start the chatbot application:
    ```bash
    python assistant_chatbot_combined.py
    ```

## Usage

-   When you start the chatbot, it will prompt you for a **User ID**. This is used to associate conversations with a specific user.
-   Interact with the chatbot by typing your messages and pressing Enter.
-   To exit the chat, type `exit` or `quit`.
-   To delete all your stored memories, type `purge memories`.

---
