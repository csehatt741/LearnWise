# LearnWise

## Setup (Python 3.12, [uv](https://docs.astral.sh/uv/))

```bash
uv sync
```

This creates `.venv` and installs the locked dependencies from `uv.lock`.

## Run

```bash
uv run fastapi dev src/learnwise/app_host/main.py
```

Then open http://127.0.0.1:8000/docs

### With a local LLM (Ollama)

```bash
ollama pull qwen3:1.7b
LEARNWISE_LLM_PROVIDER=ollama uv run fastapi dev src/learnwise/app_host/main.py
```

Without `LEARNWISE_LLM_PROVIDER`, the service starts but every LLM call fails fast.

## Configuration

Environment variables (see `src/learnwise/app_host/settings.py`):

| Variable | Default | Meaning |
|---|---|---|
| `LEARNWISE_DATABASE_PATH` | `learnwise.db` | SQLite file (its folder must exist) |
| `LEARNWISE_LLM_PROVIDER` | `none` | `ollama`, or `none` |
| `LEARNWISE_OLLAMA_URL` | `http://localhost:11434` | Ollama server (native API, `ollama` SDK) |
| `LEARNWISE_CLASSIFIER_MODEL` | `qwen3:1.7b` | classifies messages and evaluates candidate prompts |
| `LEARNWISE_JUDGE_MODEL` | `qwen3:1.7b` | judges samples and proposes prompts (ideally a bigger model) |
| `LEARNWISE_CLASSIFIER_THINK` | `false` | "thinking": `true`, `false` (much faster), `low`, `medium`, `high` |
| `LEARNWISE_JUDGE_THINK` | model default | "thinking" for the judge |
| `LEARNWISE_LLM_TIMEOUT` | `120` | seconds per LLM request (a cold model load can take ~40 s) |
| `LEARNWISE_PROCESS_TIMEOUT` | `60` | seconds for `/process`'s LLM work, retries included |

The live Ollama test is opt-in: `LEARNWISE_TEST_OLLAMA=1 uv run pytest tests/integration/test_ollama_live.py`.

## Architecture

Onion / clean architecture under `src/learnwise/`. Dependencies point inward only:

```
app_host  ->  infrastructure  ->  application  ->  domain
```

| Layer | Contents | May import |
|---|---|---|
| `domain` | entities, value objects, domain services | nothing in the project |
| `application` | use cases, DTOs, ports (interfaces) | `domain` |
| `infrastructure` | adapters implementing ports (DB, external APIs) | `application`, `domain` |
| `app_host` | FastAPI app, routers, DI wiring, config | everything |

`domain` and `application` must not import `fastapi`, `starlette` or `uvicorn`.

Rules are defined in `pyproject.toml` (`[tool.importlinter]`) and enforced by:

```bash
uv run lint-imports   # check contracts directly
uv run pytest         # tests/test_architecture.py fails on any violation
```

## Dependencies

```bash
uv add <package>          # runtime dependency
uv add --dev <package>    # dev-only dependency
```
