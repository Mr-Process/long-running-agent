# Quickstart

Run a real mission end-to-end on your machine. Everything below works at **$0** with the local
stub or Ollama — no API key required.

## 1. Install

```bash
uv sync
uv run lra version
uv run lra config        # resolved settings (secrets redacted)
```

## 2. Run a mission locally (no Temporal needed)

The Planner decomposes your task into a checklist, then the agent loop works each item (using
tools, gating on the deterministic verifier) and checkpoints to git:

```bash
uv run lra mission --task "Create a hello.py that prints hello and a test for it" \
                   --workdir .lra/workspaces/demo
```

You'll see a summary: items done / total, cycles, and **real cost** (── $0 on stub/Ollama).
Inspect the work — it's all real git history:

```bash
git -C .lra/workspaces/demo log --oneline
cat .lra/workspaces/demo/.lra/progress.md
cat .lra/workspaces/demo/.lra/checklist.json
```

## 3. Use a real model

```bash
# Local, $0, offline (needs Ollama running):
LRA_MODEL_BACKEND=ollama LRA_MODEL_NAME=qwen2.5-coder:7b \
  uv run lra mission --task "..."

# Free-tier cloud (OpenAI-compatible, e.g. Groq):
LRA_MODEL_BACKEND=openai_compat LRA_OPENAI_BASE_URL=https://api.groq.com/openai/v1 \
  LRA_OPENAI_API_KEY=... LRA_MODEL_NAME=llama-3.3-70b-versatile uv run lra mission --task "..."

# Claude:
LRA_MODEL_BACKEND=claude LRA_ANTHROPIC_API_KEY=... LRA_MODEL_NAME=claude-sonnet-4-6 \
  uv run lra mission --task "..."
```

## 4. Run on the durable spine (survives crashes)

```bash
docker compose up -d           # Temporal + Postgres(pgvector) + Langfuse
uv run lra worker              # serve missions
# (submit a mission to the MissionWorkflow from another process / a forthcoming `lra mission start`)
```

Kill the worker mid-run and restart it: Temporal replays the journal and resumes exactly — no work
lost, no double commits. That's the durability guarantee, provable via `uv run pytest -q
tests/durability`.
