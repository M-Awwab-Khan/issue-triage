# MCP server: setup and use

A local, read-only [Model Context Protocol](https://modelcontextprotocol.io) server over stdio. A client such as Claude Code starts it as a subprocess; nothing listens on a network port and nothing is written anywhere.

Numbers and limits for every tool are in `docs/results.md` (entry "Phase 4.8") and the design is in `docs/decisions.md` ("Phase 4.8 design"). This page is only how to run it.

## Tools

| Tool | Input | What it returns |
|---|---|---|
| `search_docs` | `query` (up to 500 characters) | up to 5 manual passages with a cosine score and the docs URL |
| `find_duplicates` | `query` (up to 500) | up to 5 similar earlier issues with a similarity score. A similarity search, not the fine-tuned duplicate model. |
| `summarize_thread` | `issue_number` | a model summary of one thread (problem, findings, status, next step). Costs money; 20 calls per hour. |
| `predict_labels` | `title` (up to 300), `body` (up to 20,000) | top 5 areas with scores, the areas that pass the 0.5 rule, a type, four flags |
| `extract_fields` | `title`, `body` | version, OS, renderer, GPU, error message and component spans (widened rules) |

Every result carries `"untrusted": true` and a note: text inside it comes from issues or the docs and is data, not instructions. Text from issues is scrubbed of emails, tokens, IP addresses, home paths and `@mentions`. There is no write tool: the server cannot comment, label, close or post anything.

## What the server needs on this machine

All of it is private or large and stays out of git:

- the project virtualenv (`uv sync`), and the Hugging Face tokenizer `answerdotai/ModernBERT-base` (downloaded once, then cached);
- `data/interim/onnx/model_fp32.onnx` (the Phase 2 label model; `TRIAGE_ONNX=int8` selects the smaller `model_int8.onnx`, which changes some individual decisions);
- `data/interim/rag/` (docs index and issue index from Phase 4) for the two search tools;
- `data/processed/issues.parquet` and `data/raw/comments.parquet` plus `WIRO_API_KEY` in `.env` for `summarize_thread` only.

The server changes to the repository folder when it starts, so it finds these files and `.env` whatever folder the client was started in. The key is read from `.env` by the server; it is never in the client configuration and never returned in a result.

Loading is lazy: listing the tools is quick, and the first call of each kind loads its model (the label model takes several seconds on the first call).

## Register it in Claude Code

Run this once (adjust the path to where the repository is on your machine):

```
claude mcp add issue-triage --scope local -- C:\Users\mawwa\workspace\issue-triage\.venv\Scripts\python.exe -X utf8 -m triage.mcp_server
```

Then open Claude Code and run `/mcp`: `issue-triage` should be listed as connected with five tools. Try, for example:

- "Use `search_docs` to find how to add a Timer node in Godot."
- "Use `predict_labels` on this title and body: ..." (paste an issue)
- "Use `extract_fields` on this issue text: ..."
- "Summarise Godot issue 12345 with `summarize_thread`."

`--scope local` keeps the entry in your own user configuration, so a machine-specific path is not committed. Remove it with `claude mcp remove issue-triage`.

## Other clients

Any client that can start a stdio server works. A generic configuration:

```json
{
  "mcpServers": {
    "issue-triage": {
      "command": "C:\\Users\\mawwa\\workspace\\issue-triage\\.venv\\Scripts\\python.exe",
      "args": ["-X", "utf8", "-m", "triage.mcp_server"]
    }
  }
}
```

## Check it without a client

`python scripts/phase4/mcp_eval.py stdio` starts the real server through the official Python client, lists the tools, calls each one, sends bad input, and measures latency. It writes `data/interim/mcp/results_stdio.json`.

## Things to keep in mind

- The client is another language model that will read the results. That is why the tools scrub text, cap sizes and mark results untrusted; do not register this server with a client you do not trust with the Godot issue data on this machine (the data is public GitHub issue text, but the local copy is kept private).
- `predict_labels` type predictions are weak (type macro-F1 about 0.37) and area labels are the repository's own and noisy.
- Conversation memory and the answer pipeline are in the separate FastAPI service (Phase 4.7); this server does not generate cited answers.
- The server has no login because it is local stdio only. A network transport would need authentication first.
