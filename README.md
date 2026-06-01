# BookMate

AI-powered reading companion with chat, highlights, notes, and memory.

## Features

- **Book Reading** — Clean, comfortable reading experience with adjustable font size and line height
- **AI Chat** — Ask questions about the book you're reading. The AI can search the book, look up chapters, and search the web for context
- **Highlights & Notes** — Select text to highlight or add notes. Notes appear as bookmark markers in the text
- **Session History** — All past conversations are archived and can be browsed/resumed
- **Reading Progress** — Tracks your reading position and time per chapter
- **Hy-Memory** — Automatic memory formation about your reading preferences and questions

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Configure your API keys
# Edit config.yaml and fill in your OpenAI-compatible API endpoint and key

# Add books
mkdir -p books/你的书名
cp your-book.txt books/你的书名/

# Run
python server.py
```

Open `http://localhost:8787` in your browser.

## Configuration

Edit `config.yaml`:

| Field | Description |
|-------|-------------|
| `ai.base_url` | OpenAI-compatible API endpoint |
| `ai.api_key` | API key |
| `ai.model` | Model name (must support tool calling) |
| `ai.context_window` | Context window size in tokens |
| `memory.mode` | Memory mode (`pro` for full, `lite` for basic) |
| `book.chunk_size` | Characters per chunk for search |

The AI chat uses tool calling — your model must support the `tools` parameter.

## Architecture

```
server.py          # FastAPI backend
ai_chat.py         # Chat engine with tool calling + context compression
book_parser.py     # TXT book parser with chapter detection and chunking
config.py          # YAML config loader
models.py          # Pydantic models
memory_service.py  # Hy-Memory integration for reading preferences
search_service.py  # Web search integration
static/index.html  # Single-page frontend
```

## License

MIT
