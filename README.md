# Zorvex AI Assistant

A command-line LLM agent written in Python **without any agent framework**. It runs against a local
[Ollama](https://ollama.com) model through Ollama's OpenAI-compatible API and demonstrates the building blocks
of a modern agent:

- token **streaming** with tool-call reassembly
- **function / tool calling** with a dispatcher
- a **multi-step agent loop** (chained tool calls with a safety cap)
- **RAG** (retrieval-augmented generation) over local documents, with source citations
- **persistent chat memory** (save / list / resume)

The demo persona is an internal helper for a fictional company, *Zorvex Technologies*. It answers general
questions from the model's own knowledge and answers company-policy questions only from a local knowledge base.

---

## Table of contents

1. [Architecture](#1-architecture)
2. [Project structure](#2-project-structure)
3. [How it works, step by step](#3-how-it-works-step-by-step)
4. [Module reference](#4-module-reference)
5. [Endpoints and interfaces](#5-endpoints-and-interfaces)
6. [Data formats](#6-data-formats)
7. [Configuration](#7-configuration)
8. [Setup and run](#8-setup-and-run)
9. [Usage and example session](#9-usage-and-example-session)
10. [Error handling and safety](#10-error-handling-and-safety)
11. [Design decisions](#11-design-decisions)
12. [Known limitations](#12-known-limitations)
13. [Roadmap](#13-roadmap)

---

## 1. Architecture

### 1.1 Component view

```mermaid
flowchart LR
    U([User / Terminal]) <--> A[simple_ai_assistant.py<br/>chat loop, streaming,<br/>agent loop, slash commands]

    A -->|tool calls| T[tools.py<br/>schemas + dispatcher<br/>run_tool]
    A <-->|save / load / list| M[memory.py<br/>JSON chat store]
    A -->|log| L[Utilities/utilities.py<br/>debug logger]

    T --> F1[get_current_time]
    T --> F2[get_city_weather]
    T --> F3[get_user_city]
    T --> F4[search_knowledge_base]

    F2 -->|HTTP GET| W[(wttr.in)]
    F4 --> R[rag.py<br/>chunk, embed, search]
    R --> KB[(knowledge_base/*.txt)]
    R <--> VS[(vector_store.json)]

    A -->|/v1/chat/completions<br/>stream=true| O{{Ollama server<br/>OpenAI-compatible API}}
    R -->|/v1/embeddings| O
    M <--> CH[(chats/*.json)]
```

### 1.2 Layers

| Layer | File | Responsibility |
|---|---|---|
| Interface / orchestration | `simple_ai_assistant.py` | Input loop, slash commands, streaming, agent loop, history management |
| Capabilities | `tools.py` | Tool functions, JSON schemas given to the model, name-to-function dispatch, error wrapping |
| Knowledge | `rag.py` | Load documents, chunk, embed, cache vectors, cosine-similarity search |
| Persistence | `memory.py` | Atomic save, load and list of chat sessions |
| Cross-cutting | `Utilities/utilities.py` | Gray debug logger, enabled by `DEBUG=True` |

### 1.3 Agent loop (the core idea)

```mermaid
flowchart TD
    S([User message]) --> AP[Append to history]
    AP --> C{step < MAX_STEPS ?}
    C -- no --> FB[Fallback: 'could not finish within step limit'] --> SV
    C -- yes --> LLM[stream_chat: send history + tool schemas to model]
    LLM --> Q{Tool calls returned?}
    Q -- no --> FIN[Final answer streamed to terminal] --> SV
    Q -- yes --> AM[Append assistant message with tool_calls]
    AM --> EX[run_tool for each call]
    EX --> TM[Append 'tool' messages with results]
    TM --> C
    SV[Save chat to JSON] --> E([Wait for next input])
```

---

## 2. Project structure

```
Agent/
├── simple_ai_assistant.py    # Entry point: chat loop, streaming, agent loop, slash commands
├── tools.py                  # Tool implementations, JSON schemas, dispatcher
├── rag.py                    # Chunking, embeddings, vector cache, cosine search
├── memory.py                 # Chat persistence (save / load / list)
├── Utilities/
│   └── utilities.py          # Debug logger
├── requirements.txt          # openai, python-dotenv, requests, numpy
├── .gitignore                # .env, venvs, vector store, caches
├── README.md
│
│   (created by you / at runtime, not committed)
├── .env                      # Local configuration and secrets
├── knowledge_base/           # *.txt policy documents (+ generated vector_store.json)
└── chats/                    # Saved conversations (*.json)
```

---

## 3. How it works, step by step

### 3.1 Startup

1. `load_dotenv()` reads `.env`.
2. `OpenAI(base_url=BASE_URL, api_key=API_KEY)` creates a client pointing at Ollama. The OpenAI SDK is used
   only as an HTTP client; the model is local.
3. Importing `tools` imports `rag`, which runs `load_chunks()` at import time:
   - If `VECTOR_STORE_FILE` exists, the cached chunks and vectors are loaded.
   - Otherwise every `.txt` in `KB_FOLDER` is read, split into chunks, embedded one by one, and saved.
4. `list_chats()` scans `CHAT_FOLDER`. If saved chats exist, the user is asked whether to continue the most
   recent one.

### 3.2 One conversational turn

1. User text is appended as `{"role": "user", ...}`.
2. `stream_chat(history)` calls `chat.completions.create(model, messages, tools, stream=True)`.
3. For each streamed chunk:
   - `delta.content` is printed immediately and accumulated in `full_response`.
   - `delta.tool_calls` arrive in **fragments** (id, name and JSON arguments split across chunks). They are
     merged by `tc.index` into one object per call.
4. If the model asked for tools, the assistant message (with `tool_calls`) is appended, each tool is executed by
   `run_tool`, and each result is appended as a `{"role": "tool", "tool_call_id": ...}` message. The loop
   then calls the model again so it can use the results.
5. When a round returns no tool calls, that text is the final answer. It is appended and the chat is saved.
6. If `MAX_STEPS` (5) rounds pass without a final answer, a fallback message is shown and saved.

### 3.3 RAG flow in detail

```mermaid
sequenceDiagram
    participant U as User
    participant A as Agent loop
    participant O as Ollama
    participant T as search_knowledge_base
    participant R as rag.search

    U->>A: "How many casual leaves do I get?"
    A->>O: chat (history + tools)
    O-->>A: tool_call search_knowledge_base(query="casual leave entitlement")
    A->>T: run_tool
    T->>R: search(query, top_k=2)
    R->>O: embeddings(query)
    O-->>R: query vector
    R->>R: cosine similarity vs. every cached chunk, sort, take top 2
    R-->>T: [{score, source, chunk_id, text}, ...]
    T-->>A: "[leave_policy.txt #3]\n<text>\n\n[leave_policy.txt #1]\n<text>"
    A->>O: chat (history + tool result)
    O-->>A: streamed answer + "(leave_policy.txt #3)"
    A-->>U: printed token by token
```

**Chunking:** each document is split on blank lines (`\n\n`). One paragraph or section equals one chunk, with a
`chunk_id` that counts up within the file.

**Retrieval:** cosine similarity between the query embedding and every chunk embedding, sorted descending,
top-k returned (the tool uses `top_k=2`).

**Grounding:** the system prompt forces the model to call `search_knowledge_base` for company topics, answer
only from the returned text, cite `(file #chunk)`, and reply exactly
`I could not find this in the knowledge base.` when the answer is absent.

### 3.4 Chained tool calling

The prompt *"What's the weather where I live?"* needs two dependent calls:

| Round | Model decision | Tool result |
|---|---|---|
| 1 | calls `get_user_city()` | `Bangalore` |
| 2 | calls `get_city_weather(city="Bangalore")` | `Bangalore: ⛅ +27°C` (wttr.in format 3) |
| 3 | no tool calls, writes the final answer | streamed to the terminal |

### 3.5 Memory

- Each chat is one JSON file named by creation time (`YYYY-MM-DD_HH-MM-SS.json`).
- The system message is **not** stored. It is prepended again on load, so changing the prompt affects old chats.
- Saves are **atomic**: written to `<file>.tmp` and then swapped in with `os.replace`, so a crash mid-write
  cannot corrupt the previous save.
- The chat title is the first 40 characters of the first message.

---

## 4. Module reference

### `simple_ai_assistant.py`
| Name | Purpose |
|---|---|
| `SYSTEM_MESSAGE` | Persona, tool-usage rules, grounding and citation rules, 100-word answer limit |
| `MAX_STEPS = 5` | Maximum model rounds per user question |
| `stream_chat(history)` | Streams one model round. Returns `(full_response, tool_calls_list)`. `Ctrl+C` stops it and discards pending tool calls |
| `build_tool_calls_payload(tool_calls)` | Converts collected calls to the dict format the API expects in an assistant message |
| `show_chats(chats)` | Prints the numbered chat list |

### `tools.py`
| Name | Purpose |
|---|---|
| `get_current_time()` | Local time as `YYYY-MM-DD HH:MM:SS` |
| `get_city_weather(city)` | GET `https://wttr.in/{city}?format=3`, 10 s timeout, raises on HTTP errors |
| `get_user_city()` | Returns a hard-coded `"Bangalore"` (stand-in for a real profile lookup) |
| `search_knowledge_base(query)` | Calls `rag.search(top_k=2)` and formats `[source #chunk]` blocks |
| `TOOLS` | The JSON schemas sent to the model |
| `run_tool(tool_call)` | Parses arguments, dispatches via `FUNCTION_NAME_TO_FUNCTION_MAP`, converts any exception into a result string |

### `rag.py`
| Name | Purpose |
|---|---|
| `get_embedding(text)` | One embeddings API call |
| `cosine_similarity(A, B)` | `dot(A, B) / (‖A‖·‖B‖)` using NumPy |
| `load_documents()` | Reads all `.txt` files in `KB_FOLDER`, sorted by name |
| `chunk_document(doc)` | Splits on blank lines and assigns chunk ids |
| `add_embeddings(chunks)` | Embeds each chunk |
| `load_chunks()` | Cache-or-build logic for the vector store |
| `search(query, top_k)` | Embeds the query, scores all chunks, returns the top-k |

### `memory.py`
| Name | Purpose |
|---|---|
| `save_chat(path, messages)` | Creates or overwrites a chat file atomically. Returns the path |
| `load_chat(path)` | Reads one chat JSON |
| `list_chats()` | Lists chats as `{path, title, updated, count}`, newest first |

### `Utilities/utilities.py`
| Name | Purpose |
|---|---|
| `log(text)` | Prints gray text only when `DEBUG=True` |

---

## 5. Endpoints and interfaces

This project is a CLI and **does not expose its own HTTP endpoints** (a FastAPI wrapper is on the roadmap).
It **consumes** the following endpoints and exposes the following interfaces.

### 5.1 Endpoints consumed

| Endpoint | Used by | Purpose |
|---|---|---|
| `POST {BASE_URL}/chat/completions` (Ollama, default `http://localhost:11434/v1`) | `stream_chat` | Streaming chat with tool schemas |
| `POST {BASE_URL}/embeddings` (Ollama) | `rag.get_embedding` | Embeddings for chunks (at index time) and queries (every search) |
| `GET https://wttr.in/{city}?format=3` | `get_city_weather` | One-line weather report, no API key needed |

### 5.2 Tool interface (the model-facing "API")

| Tool | Arguments | Returns | When the model should use it |
|---|---|---|---|
| `get_current_time` | none | `"2026-12-06 14:05:31"` | Questions about the current date or time |
| `get_city_weather` | `city: string` (required) | wttr.in one-liner | Weather questions |
| `get_user_city` | none | `"Bangalore"` | "my city", "where I live" with no city named |
| `search_knowledge_base` | `query: string` (required) | Up to 2 `[file #chunk]` text blocks | Any Zorvex policy, HR, leave, medical, hiring, tech, incident or travel-expense question |

Schema excerpt (as sent to the model):

```json
{
  "type": "function",
  "function": {
    "name": "search_knowledge_base",
    "description": "Searches the Zorvex Technologies company knowledge base ...",
    "parameters": {
      "type": "object",
      "properties": {
        "query": { "type": "string", "description": "The user's question, rewritten as a short, self-contained search query." }
      },
      "required": ["query"]
    }
  }
}
```

### 5.3 User commands

| Input | Effect |
|---|---|
| `/new` | Start a new chat. The previous one stays on disk |
| `/chats` | List saved chats with title, message count and last-updated time |
| `/resume` | List chats, then enter a number to load one (Enter cancels) |
| `exit`, `quit`, `bye`, `goodbye` | Quit |
| `Ctrl+C` during a response | Stop streaming and discard any pending tool calls |

Commands are case-insensitive. At startup, `y` at the "Continue your last chat?" prompt resumes the latest
chat (this one is case-sensitive).

---

## 6. Data formats

### 6.1 Saved chat (`chats/<timestamp>.json`)

```json
{
  "title": "How many casual leaves do I get?",
  "updated": "2026-12-06 14:05:31",
  "messages": [
    { "role": "user", "content": "How many casual leaves do I get?" },
    {
      "role": "assistant",
      "content": "",
      "tool_calls": [
        { "id": "call_1", "type": "function",
          "function": { "name": "search_knowledge_base",
                        "arguments": "{\"query\": \"casual leave entitlement\"}" } }
      ]
    },
    { "role": "tool", "tool_call_id": "call_1", "content": "[leave_policy.txt #3]\n..." },
    { "role": "assistant", "content": "You get ... (leave_policy.txt #3)" }
  ]
}
```

### 6.2 Vector store (`VECTOR_STORE_FILE`)

A JSON list of chunks:

```json
[
  { "source": "leave_policy.txt", "chunk_id": 0, "text": "Casual leave ...", "vector": [0.0123, -0.0456, "..."] }
]
```

### 6.3 Knowledge-base document format

Plain `.txt`. Separate sections with a **blank line**, since each section becomes one chunk:

```text
Casual Leave
Employees get 12 days of casual leave per year...

Sick Leave
Employees get 8 days of paid sick leave...
```

---

## 7. Configuration

All settings come from `.env` (never committed).

| Variable | Example | Used by | Meaning |
|---|---|---|---|
| `BASE_URL` | `http://localhost:11434/v1` | assistant, rag | Ollama's OpenAI-compatible base URL |
| `API_KEY` | `ollama` | assistant, rag | Any non-empty string; Ollama ignores it |
| `MODEL` | `llama3.1` | assistant | Chat model. Must support tool calling |
| `EMBED_MODEL` | `nomic-embed-text` | rag | Embedding model |
| `KB_FOLDER` | `knowledge_base` | rag | Folder with `.txt` documents |
| `VECTOR_STORE_FILE` | `knowledge_base/vector_store.json` | rag | Embedding cache path |
| `CHAT_FOLDER` | `chats` | memory | Folder for saved chats |
| `DEBUG` | `True` / `False` | utilities | `True` prints tool calls, arguments, results and retrieval scores |

In-code constants: `MAX_STEPS = 5` (agent loop), `top_k=2` (tool-level retrieval), `timeout=10` (weather request).

---

## 8. Setup and run

**Prerequisites:** Python 3.10+, [Ollama](https://ollama.com/download) installed and running.

```powershell
ollama pull llama3.1
```
```powershell
ollama pull nomic-embed-text
```
```powershell
python -m venv .venv
```
```powershell
.venv\Scripts\Activate.ps1
```
```powershell
pip install -r requirements.txt
```

Create `.env` (see [Configuration](#7-configuration)), then add `.txt` files to `knowledge_base/`.

```powershell
python simple_ai_assistant.py
```

To **re-index** after editing documents, delete the vector store file and restart:

```powershell
Remove-Item knowledge_base\vector_store.json
```

---

## 9. Usage and example session

The transcript below is **illustrative**. Exact wording depends on your model and knowledge base.

```text
Continue your last chat "How many casual leaves do I..."? (y/n): n

👦 RAUNAK: What time is it?
🤖 Assistant: It's 14:05 on 6 December 2026.

👦 RAUNAK: What's the weather where I live?
🤖 Assistant: It's partly cloudy and about 27°C in Bangalore.

👦 RAUNAK: How many casual leaves do I get?
🤖 Assistant: You get 12 days of casual leave per year. (leave_policy.txt #3)

👦 RAUNAK: What is the CEO's salary?
🤖 Assistant: I could not find this in the knowledge base.

👦 RAUNAK: /chats
1. What time is it? - 12 messages (Last updated: 2026-12-06 14:07:02)

👦 RAUNAK: exit
```

With `DEBUG=True`, the grey trace for the leave question looks like:

```text
  Step 1: model requested 1 tool calls
  🔧 search_knowledge_base({'query': 'casual leave entitlement'})
  📚 Knowledge base search: casual leave entitlement
     0.82 - leave_policy.txt #3
     0.71 - leave_policy.txt #1
```

---

## 10. Error handling and safety

| Situation | Behaviour |
|---|---|
| Tool raises (network error, bad args, unknown tool name) | `run_tool` catches it and returns `Error while running <tool> : <error>` to the model, which can explain or retry |
| Malformed tool-call JSON | Caught by the same handler. Empty arguments default to `{}` |
| Model keeps calling tools | After `MAX_STEPS` rounds a fallback message is shown and saved |
| `Ctrl+C` while streaming | Stream stops, pending tool calls are discarded, the loop continues |
| Crash while saving a chat | Atomic write (`.tmp` + `os.replace`) preserves the previous file |
| Hallucinated company facts | Mitigated by the system prompt (mandatory retrieval, answer only from returned text, fixed refusal phrase) |
| Secrets | `.env` is git-ignored. No real key is needed for Ollama |

---

## 11. Design decisions

| Decision | Why |
|---|---|
| No agent framework | Makes the mechanics visible: streaming deltas, tool-call reassembly, loop control |
| OpenAI SDK pointed at Ollama | One interface works for local and hosted models. Switching is a `.env` change |
| In-memory cosine search over a JSON cache | Simple and dependency-light. Adequate for a few hundred chunks |
| Paragraph chunking | Keeps each policy section whole, which suits short structured documents |
| JSON files for memory | Human-readable, easy to debug, no database to run |
| Step cap on the agent loop | Prevents infinite tool-calling loops and runaway cost or latency |
| Atomic writes | Cheap protection against corrupt chat files |

---

## 12. Known limitations

- The chat loop and RAG indexing run **at import time**, so the modules cannot be imported in tests without a
  running Ollama server. Wrapping them in `main()` and lazy loading is the next refactor.
- `load_chat` does not return `None` on a corrupt or missing file as its comment says. It raises, which would
  crash `list_chats` and the startup prompt.
- Missing `.env` values have no defaults or validation. For example, an unset `CHAT_FOLDER` fails on save.
- The vector store is not refreshed when documents change. Delete it manually.
- Brute-force search and one embedding request per chunk do not scale to large corpora.
- No chunk overlap or size limits, and no similarity threshold, so the weakest top-2 chunk is always returned.
- `get_user_city` is hard-coded and the prompt label "RAUNAK" is hard-coded.
- No automated tests or CI yet.
- The model's tool-calling quality depends on the Ollama model you choose. Small models may skip the tools.

---

## 13. Roadmap

1. `pytest` suite (chunking, similarity, memory, `run_tool`, mocked-LLM agent loop)
2. `main()` refactor, lazy RAG loading, type hints, `logging`
3. Robust config (`pydantic-settings`, `.env.example`) and corrupt-file handling
4. Git history, `ruff` and pre-commit, GitHub Actions CI
5. Overlapping chunks, Chroma or FAISS, similarity threshold, retrieval evaluation (hit-rate@k)
6. More tools (calculator, safe file reader) with a decorator-based registry
7. FastAPI service with `/chat` (SSE streaming) and `/history`, plus Docker Compose with Ollama
8. Benchmark several Ollama models on latency and tool-call accuracy

---

## Tech stack

Python · OpenAI Python SDK (→ Ollama) · NumPy · Requests · python-dotenv
