# chatbot_cli.py
import requests
import json
import sys
from datetime import datetime

BASE_URL = "http://localhost:8000"
USER_ID = "cli_user"

def print_help():
    """Prints the available commands."""
    print("\n--- Memory Module Chatbot ---")
    print("Commands:")
    print("  add <text>                      - Add a memory.")
    print("  search <query>                  - Hybrid search for memories.")
    print("  search keyword <query>          - Keyword search.")
    print("  search sim <query>              - Similarity search.")
    print("  search time [start] [end]       - Time-based search. Dates as 'YYYY-MM-DD HH:MM:SS'.")
    print("  search sparql [start] [end]     - SPARQL search. Dates as 'YYYY-MM-DD HH:MM:SS'.")
    print("  update <id> <new_text>          - Update a memory.")
    print("  remove <id>                     - Remove a memory.")
    print("  user <new_user_id>              - Switch user ID.")
    print("  help                            - Show this help message.")
    print("  exit                            - Exit the chatbot.")
    print()

def handle_response(response):
    """Handles HTTP response, printing JSON or error."""
    if 200 <= response.status_code < 300:
        try:
            print(json.dumps(response.json(), indent=2))
        except json.JSONDecodeError:
            print(response.text or "Success (no content).")
    else:
        print(f"Error: {response.status_code}")
        try:
            print(json.dumps(response.json(), indent=2))
        except json.JSONDecodeError:
            print(response.text)

def add_memory(text):
    if not text:
        print("Usage: add <text>")
        return
    response = requests.post(f"{BASE_URL}/memory/add", json={"user_id": USER_ID, "text_content": text})
    handle_response(response)

def search_memory(args, search_type="hybrid"):
    if not args:
        print("Usage: search [keyword|sim|hybrid] <query>")
        return
    
    url_map = {
        "hybrid": "/search/hybrid",
        "keyword": "/search/keyword",
        "similarity": "/search/similarity"
    }
    url = BASE_URL + url_map.get(search_type, "/search/hybrid")
    response = requests.post(url, json={"user_id": USER_ID, "query": args})
    handle_response(response)

def parse_datetime(dt_str):
    if not dt_str:
        return None
    try:
        # Allow for space separator
        dt_str_iso = dt_str.replace(" ", "T")
        return datetime.fromisoformat(dt_str_iso).isoformat()
    except ValueError:
        print(f"Invalid datetime format: '{dt_str}'. Use 'YYYY-MM-DD HH:MM:SS' or ISO 8601 format.")
        return "INVALID" # Sentinel to stop processing

def time_search(args):
    parts = args.split(" ", 1)
    start_str, end_str = None, None
    if len(parts) == 2:
        start_str, end_str = parts
    elif len(parts) == 1 and parts[0]:
        start_str = parts[0]

    start_time = parse_datetime(start_str)
    if start_time == "INVALID": return
    end_time = parse_datetime(end_str)
    if end_time == "INVALID": return
    
    payload = {"user_id": USER_ID}
    if start_time:
        payload["start_time"] = start_time
    if end_time:
        payload["end_time"] = end_time

    response = requests.post(f"{BASE_URL}/search/time", json=payload)
    handle_response(response)

def sparql_search(args):
    parts = args.split(" ", 1)
    start_str, end_str = None, None
    if len(parts) == 2:
        start_str, end_str = parts
    elif len(parts) == 1 and parts[0]:
        start_str = parts[0]

    start_time = parse_datetime(start_str)
    if start_time == "INVALID": return
    end_time = parse_datetime(end_str)
    if end_time == "INVALID": return

    payload = {"user_id": USER_ID}
    if start_time:
        payload["start_time"] = start_time
    if end_time:
        payload["end_time"] = end_time
        
    response = requests.post(f"{BASE_URL}/search/sparql", json=payload)
    handle_response(response)

def update_memory(args):
    parts = args.split(" ", 1)
    if len(parts) != 2:
        print("Usage: update <id> <new_text>")
        return
    memory_id, new_text = parts
    response = requests.put(f"{BASE_URL}/memory/update", json={"user_id": USER_ID, "memory_id": memory_id, "new_text_content": new_text})
    handle_response(response)

def remove_memory(memory_id):
    if not memory_id:
        print("Usage: remove <id>")
        return
    response = requests.delete(f"{BASE_URL}/memory/remove/{USER_ID}/{memory_id}")
    handle_response(response)

def main():
    global USER_ID
    print("--- Memory Module Chatbot ---")
    user_id_input = input(f"Enter user ID (default: {USER_ID}): ")
    if user_id_input.strip():
        USER_ID = user_id_input.strip()
    
    print(f"Using user ID: {USER_ID}")
    print_help()

    while True:
        try:
            cmd_input = input(f"({USER_ID}) > ").strip()
            if not cmd_input:
                continue

            parts = cmd_input.split(" ", 1)
            command = parts[0].lower()
            args = parts[1] if len(parts) > 1 else ""

            if command in ["exit", "quit"]:
                break
            elif command == "help":
                print_help()
            elif command == "add":
                add_memory(args)
            elif command == "search":
                search_parts = args.split(" ", 1)
                search_type = search_parts[0].lower()
                if search_type in ["keyword", "sim", "hybrid", "time", "sparql"]:
                    query = search_parts[1] if len(search_parts) > 1 else ""
                    if search_type == "keyword":
                        search_memory(query, "keyword")
                    elif search_type == "sim":
                        search_memory(query, "similarity")
                    elif search_type == "hybrid":
                        search_memory(query, "hybrid")
                    elif search_type == "time":
                        time_search(query)
                    elif search_type == "sparql":
                        sparql_search(query)
                else:
                    search_memory(args) # default to hybrid
            elif command == "update":
                update_memory(args)
            elif command == "remove":
                remove_memory(args)
            elif command == "user":
                if not args:
                    print("Usage: user <new_user_id>")
                else:
                    USER_ID = args
                    print(f"User ID set to: {USER_ID}")
            else:
                print("Unknown command. Type 'help' for a list of commands.")

        except (KeyboardInterrupt, EOFError):
            print("\nExiting...")
            break
        except requests.exceptions.ConnectionError:
            print("\nConnection to memory service failed. Is it running?")
            break
        except Exception as e:
            print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
