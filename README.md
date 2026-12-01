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

### Without a real LLM (fake provider)

Everything can be run, demonstrated and tested without a real LLM:

```bash
uv run python -m learnwise.app_host.demo                                   # scripted end-to-end demo
LEARNWISE_LLM_PROVIDER=fake uv run fastapi dev src/learnwise/app_host/main.py  # the service, with a fake LLM
uv run pytest                                                              # the test suite needs no LLM
```

The fake provider is deterministic. It classifies by keywords and has one deliberate
blind spot: questions about injuries are classified as `other` until the prompt mentions
injuries. A review's judge spots these mistakes, and the proposer adds the missing
guidance. Once that candidate is promoted, injury questions are classified correctly,
so the whole improvement loop can be seen working.

To demonstrate failure handling, inject faults:

| Variable | Effect |
|---|---|
| `LEARNWISE_FAKE_FAILURE_RATE` | share of calls failing like an outage, e.g. `0.3` (retries, then 503 + `Retry-After`) |
| `LEARNWISE_FAKE_INVALID_RATE` | share of calls returning invalid JSON (retries, then 502) |
| `LEARNWISE_FAKE_LATENCY` | seconds added to every call (time budgets, slow reviews) |
| `LEARNWISE_FAKE_SEED` | makes the injected faults reproducible |

Without `LEARNWISE_LLM_PROVIDER`, the service starts but every LLM call fails fast.

## Configuration

Environment variables (see `src/learnwise/app_host/settings.py`):

| Variable | Default | Meaning |
|---|---|---|
| `LEARNWISE_DATABASE_PATH` | `learnwise.db` | SQLite file (its folder must exist) |
| `LEARNWISE_LLM_PROVIDER` | `none` | `ollama`, `fake` (no LLM needed), or `none` |
| `LEARNWISE_OLLAMA_URL` | `http://localhost:11434` | Ollama server (native API, `ollama` SDK) |
| `LEARNWISE_CLASSIFIER_MODEL` | `qwen3:1.7b` | classifies messages and evaluates candidate prompts |
| `LEARNWISE_JUDGE_MODEL` | `qwen3:1.7b` | judges samples and proposes prompts (ideally a bigger model) |
| `LEARNWISE_CLASSIFIER_THINK` | `false` | "thinking": `true`, `false` (much faster), `low`, `medium`, `high` |
| `LEARNWISE_JUDGE_THINK` | model default | "thinking" for the judge |
| `LEARNWISE_LLM_TIMEOUT` | `120` | seconds per LLM request (a cold model load can take ~40 s) |
| `LEARNWISE_PROCESS_TIMEOUT` | `60` | seconds for `/process`'s LLM work, retries included |
| `LEARNWISE_LOG_FORMAT` | `json` | `json` (one object per line) or `text` |
| `LEARNWISE_LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` |
| `LEARNWISE_LOG_FILE` | stderr | write logs to a file instead |

The live Ollama test is opt-in: `LEARNWISE_TEST_OLLAMA=1 uv run pytest tests/integration/test_ollama_live.py`.

## Observability

Every request has an `X-Request-ID`, and every log line is structured JSON carrying the
request or review id it belongs to. Every LLM call is stored, with its latency, outcome and
tokens. Endpoints:

- `GET /reviews/{id}/trace`: everything a review did (samples, prompt diff, decision, LLM calls)
- `GET /metrics`: Prometheus metrics for HTTP traffic, LLM calls and review outcomes
- `GET /stats`: LLM usage over a time window, from the database

See [docs/observability](docs/observability/README.md) for how to trace a request or a review.
That folder also has an example session log and review trace.

## Testing

No test calls a real LLM. They use the deterministic fake provider, or scripted fakes.

```bash
uv run pytest                 # everything (about 15 s)
uv run pytest tests/e2e       # end-to-end failure scenarios only
```

| Folder | What it proves |
|---|---|
| `tests/unit` | domain rules, retry, LLM client and providers, logging, middleware |
| `tests/application` | services with in-memory fakes (idempotency, retries, review stages, crash recovery) |
| `tests/integration` | SQLite repositories, host wiring, HTTP API, observability, the demo |
| `tests/e2e` | the failure scenarios, end to end: the real app over HTTP with a real SQLite file and background jobs, with only the LLM replaced |

The end-to-end suite (`tests/e2e/test_failure_scenarios.py`) covers:

- **Retries from callers:**
  - an idempotent retry returns the original sample;
  - a reused key for another message gives 409;
  - concurrent duplicates store a single sample.
- **LLM failures:**
  - a transient error or invalid output is retried transparently;
  - an outage gives 503 + `Retry-After` and stores nothing;
  - persistently invalid output gives 502;
  - a rejected request fails fast without retrying;
  - a hanging LLM is cut off by the time budget;
  - the real Ollama adapter with Ollama down gives 503;
  - no active prompt gives 503.
- **Reviews:**
  - a review request returns at once and is never duplicated;
  - a crash mid-review is resumed after a restart, without re-judging;
  - a review that keeps crashing fails after the maximum attempts;
  - an LLM failure fails the review and rejects its candidate;
  - transient errors during a review are retried.

**CI:** [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs the import rules, all tests
(the end-to-end suite as its own step) and the demo, all with the fake LLM. It uploads the
JUnit reports.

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
