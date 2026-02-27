# AI Capstone Project

RAG pipeline with intent routing, semantic cache, and LinkedIn post generation. Uses a Writer-Critic loop with configurable LLM (OpenAI or Ollama). Supports sandbox and real LinkedIn publishing.

**Key capabilities**: Q&A over ingested docs, LinkedIn post creation from knowledge base, model selection (ChatGPT-4, chatgpt-4o-mini, Ollama llama3.1:8b).

## Features / Concepts

- **Data ingestion**: PDF + MP4 (Whisper transcription), chunking, embedding, ChromaDB
- **ChromaDB dual collections**: Separate collections in the same persist directory: `rag_documents` (RAG chunks) and `semantic_cache` (query→answer pairs); collections are isolated and independent
- **Semantic cache**: Used for RAG and LOCAL_LLM flows only (LINKEDIN skips it). Query vectorized; if distance < threshold, return cached answer from `semantic_cache` collection
- **Intent routing**: RAG | LOCAL_LLM | LINKEDIN
- **RAG**: Retrieve from vector DB, answer with selected ChatModel (OpenAI or Ollama)
- **Local LLM**: Ollama for general questions (no retrieval)
- **LinkedIn workflow**: RAG context → Writer → Critic (Accuracy, Readability, Engagement) → loop until approved or max iterations; when max reached without approval, **select best post by average score** (not last)
- **ChatModel selection**: UI dropdown for RAG, Writer, Critic, and Publisher (ChatGPT-4, chatgpt-4o-mini, ollama3.1:8b)
- **Ollama fallback for Critic**: When using Ollama, Critic uses JSON prompt + parsing (no `with_structured_output`)
- **State memory**: Session state persisted to `state_memory/`

## Tech Stack

- Python 3.11+
- LangChain, LangGraph, langchain-chroma, langchain-openai, langchain-community
- ChromaDB
- Streamlit
- OpenAI (embeddings + ChatModels: gpt-4, gpt-4o-mini)
- Ollama (ChatOllama for RAG, Writer, Critic when llama3.1:8b selected; LOCAL_LLM path)
- openai-whisper (MP4 transcription)
- pypdf, python-dotenv, tiktoken, requests

## Setup

Using **uv** (recommended):

```bash
uv sync
# MP4 transcription uses openai-whisper (included)
```

Or with pip:

```bash
python -m venv .venv
source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -e .
```

## Environment

Create a `.env` file with the following variables:


| Variable                    | Purpose                                                                            | Default                  |
| --------------------------- | ---------------------------------------------------------------------------------- | ------------------------ |
| `OPENAI_API_KEY`            | Embeddings, RAG, Writer, Critic, Router (when using OpenAI models)                 | (required)               |
| `OPENAI_EMBEDDING_MODEL`    | Embedding model                                                                    | `text-embedding-3-small` |
| `OPENAI_CHAT_MODEL`         | Default chat model (fallback when none selected in UI)                             | `gpt-4o-mini`            |
| `LOCAL_LLM_BASE_URL`        | Ollama base URL                                                                    | `http://localhost:11434` |
| `LOCAL_LLM_MODEL`           | Ollama model for LOCAL_LLM path                                                    | `llama3.1:8b`            |
| `DATA_DIR`                  | Directory for PDF/MP4 ingestion                                                    | `data`                   |
| `CHROMA_PERSIST_DIR`        | ChromaDB persistence (holds both `rag_documents` and `semantic_cache` collections) | `chroma_db`              |
| `STATE_MEMORY_DIR`          | Session state persistence                                                          | `state_memory`           |
| `CACHE_DISTANCE_THRESHOLD`  | Semantic cache hit threshold                                                       | `0.1`                    |
| `CRITIC_APPROVAL_THRESHOLD` | Min score (0–1) for Accuracy, Readability, Engagement                              | `0.75`                   |
| `CRITIC_MAX_ITERATIONS`     | Max Writer→Critic iterations                                                       | `3`                      |
| `CRITIC_MODEL`              | Override for Critic (defaults to OPENAI_CHAT_MODEL)                                | chatgpt-4o-mini          |
| `LINKEDIN_USE_SANDBOX`      | `true` = mock, `false` = real API                                                  | `true`                   |
| `LINKEDIN_ACCESS_TOKEN`     | For real LinkedIn API                                                              | (empty)                  |
| `LINKEDIN_PROFILE_ID`       | LinkedIn person/org ID for real API                                                | (empty)                  |


## Data

- Put **PDF** and **MP4** files in the `data/` directory (or set path in the UI sidebar).
- In the UI sidebar, click **Ingest & build RAG** to load and index them.

## Run

```bash
uv run python main.py
# or
uv run streamlit run app/ui.py
```

## Docker

### Build

```bash
docker build -t capstone-project .
```

### Run

```bash
docker run -p 8501:8501 \
  -e OPENAI_API_KEY=your-openai-api-key \
  -e LINKEDIN_ACCESS_TOKEN=your-linkedin-token \
  -e LINKEDIN_USE_SANDBOX=true \
  -e LINKEDIN_PROFILE_ID=your-profile-id \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/chroma_db:/app/chroma_db \
  -v $(pwd)/state_memory:/app/state_memory \
  capstone-project
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

**With `.env` file:**

```bash
docker run -p 8501:8501 \
  --env-file .env \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/chroma_db:/app/chroma_db \
  -v $(pwd)/state_memory:/app/state_memory \
  capstone-project
```

**Using Ollama** (when ChatModel is ollama3.1:8b): Run Ollama on the host and set `LOCAL_LLM_BASE_URL=http://host.docker.internal:11434` (Mac/Windows) or use `--network host` (Linux).

## UI

### Sidebar

- **ChatModel** (dropdown): Select model for RAG, Writer, Critic, Publisher. Options: ChatGPT-4, chatgpt-4o-mini, ollama3.1:8b
- **Data ingestion**: Data directory input, "Ingest & build RAG" button
- **Semantic cache**: "Clear cached answers" button – clears the ChromaDB `semantic_cache` collection
- **Session**: Session ID, Load state, Save state
- **Token usage**: Prompt/completion/total tokens (OpenAI API)

### Q&A tab

- Query text area, Run button
- Displays: Intent, Answer, Execution trace (expandable steps: router, check_cache, rag, local_llm, linkedin_setup, linkedin_writer, linkedin_critic)
- For LinkedIn intent: Generated post, Scores, Publish / Discard buttons
- History (last 10 items)

### LinkedIn post tab

- Topic input (optional), "Generate LinkedIn post" button
- Execution trace (same structure)
- Generated post (full text), Scores
- Publish / Discard buttons

### Execution trace steps

- **router**: Intent (RAG, LOCAL_LLM, LINKEDIN)
- **check_cache**: Chosen path, cache hit status (only for RAG and LOCAL_LLM; LINKEDIN skips cache)
- **rag**: Doc count, context preview
- **local_llm**: Answer preview
- **linkedin_setup**: Search query, doc count, context preview
- **linkedin_writer**: Iteration, generated post preview
- **linkedin_critic**: Iteration, Accuracy/Readability/Engagement metrics, reason, approved/next, **Post evaluated** (full post text)

## Architecture

```mermaid
flowchart TB
    Start([User Query]) --> Router[Intent Router]
    Router -->|LINKEDIN| LinkedInSetup[linkedin_setup]
    Router -->|RAG or LOCAL_LLM| CheckCache[check_cache]
    CheckCache -->|cache hit| End1([Return cached answer])
    CheckCache -->|miss RAG| RAG[RAG: retrieve + LLM]
    CheckCache -->|miss LOCAL_LLM| LocalLLM[Ollama]
    RAG --> End2([Answer])
    LocalLLM --> End2
    LinkedInSetup --> Writer[linkedin_writer]
    Writer --> Critic[linkedin_critic]
    Critic -->|approved| End3([Post + Answer])
    Critic -->|max iter| BestPost[Pick best by avg score]
    BestPost --> End3
    Critic -->|not approved| Writer
```



**Flow**

1. **Intent router**: Classify → RAG | LOCAL_LLM | LINKEDIN.
2. **LINKEDIN**: Skips semantic cache; goes directly to linkedin_setup → Writer → Critic loop.
3. **RAG and LOCAL_LLM**: Semantic cache checked; query embedded; ChromaDB `semantic_cache` collection checked; if distance < threshold, return cached answer.
4. **RAG** (cache miss): Retrieve from ChromaDB `rag_documents` collection, answer with selected ChatModel (OpenAI or Ollama).
5. **Local LLM** (cache miss): Answer with Ollama (no retrieval).
6. **LinkedIn**: Setup retrieves context → Writer generates post → Critic scores (Accuracy, Readability, Engagement). If all ≥ threshold → done. If max iterations reached without approval → pick best post by average score. Otherwise → loop to Writer.

