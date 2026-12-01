# LearnWise

## System description

This system classifies football match related user messages. After collecting multiple samples the performance of the classification can be reviewed and gradually improved by another more capable LLM, which tries to find and figure out better performing system prompts.

## End-to-end working

### Process messages

User messages are sent to the `POST /process` endpoint, which passes them to the `ProcessMessageService`. The service is responsible for invoking the LLM and handling error scenarios. Results are stored in a local SQLite database.

### Review samples

After collecting samples, the review workflow is initiated by invoking the `POST /reviews` endpoint, which starts the long-running review workflow. The `JobScheduler` is responsible for advancing the workflow stages. The current state is persisted with the domain model, so the workflow can be executed reliably.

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

## API

Interactive documentation (OpenAPI): http://127.0.0.1:8000/docs

Recorded requests and responses, including failure cases and a full review trace, are in
[`examples/`](examples/README.md).

| Method & path | Purpose | Success |
|---|---|---|
| [`POST /process`](#post-process) | classify a message, store it as a sample | `200` |
| [`POST /reviews`](#post-reviews) | start a review in the background | `202` + `Location` |
| [`GET /reviews/{review_id}`](#get-reviewsreview_id) | the state and result of a review | `200` |
| [`GET /reviews/{review_id}/trace`](#get-reviewsreview_idtrace) | everything a review did (samples, prompt diff, decision, LLM calls) | `200` |
| [`GET /stats`](#get-stats) | LLM usage over a time window, from the database | `200` |
| [`GET /metrics`](#get-metrics) | Prometheus metrics | `200` |
| `GET /health` | liveness: `{"status": "ok"}` | `200` |

**Shared behaviour:**

- **Request ids.** Every response has an `X-Request-ID` header. Send your own (1–64 characters
  from `A-Z a-z 0-9 _ . -`) to correlate with your logs, or the service generates one. All log
  lines and LLM calls of the request carry it.
- **Errors** have a stable `code` to branch on, and a readable `detail`:
  ```json
  {"code": "llm_unavailable", "detail": "classification failed: simulated provider outage (fake LLM)"}
  ```
  Invalid requests (`422`) use FastAPI's standard validation body: `{"detail": [{"type", "loc", "msg", ...}]}`.
- **Whether to retry:**
  - `503`: yes, after the `Retry-After` seconds.
  - `502`: this message cannot be processed right now. Retry later, or alert.
  - `409` and `422`: no, fix the request.

### `POST /process`

Classifies a football question into `match_result`, `player_information`, `team_information`
or `other`, using the active prompt version. The LLM output is validated against a JSON schema,
and the result is stored as a sample.

```bash
curl -X POST http://127.0.0.1:8000/process \
  -H "Content-Type: application/json" \
  -H "Idempotency-Key: order-42" \
  -d '{"message": "Who won the Champions League final in 2024?"}'
```

```json
{
  "sample_id": "eb2de202-cc66-4a8c-998e-9bfb9d7b85ad",
  "category": "match_result",
  "prompt_version": 1,
  "created_at": "2026-12-01T15:44:57.594402Z"
}
```

| Input | Rules |
|---|---|
| body `message` | required string, 1–2000 characters. No other fields are allowed. |
| header `Idempotency-Key` | optional, 1–200 characters. A retry with the same key returns the original sample without calling the LLM again. |

| Status | `code` | When |
|---|---|---|
| `200` | | classified, or replayed for a repeated `Idempotency-Key` |
| `409` | `idempotency_conflict` | the key was already used for a different message |
| `422` | (validation) | empty, too long or extra fields, or an invalid key |
| `502` | `llm_invalid_output` | the LLM kept returning output that does not match the schema, after retries |
| `502` | `llm_rejected` | the provider rejected the request, or no LLM provider is configured (not retried) |
| `503` | `llm_unavailable` | the LLM is down, rate limited or too slow (retries and time budget exhausted). Has `Retry-After`. |
| `503` | `no_active_prompt` | no prompt version is active. Has `Retry-After`. |

Transient failures and invalid output are retried automatically, with backoff, within
`LEARNWISE_PROCESS_TIMEOUT`. The caller only sees an error once that budget is used up.

### `POST /reviews`

Starts the improvement loop in the background and returns at once. If a review is already queued
or running, that review is returned, so repeating the call never starts a second one.

```bash
curl -i -X POST http://127.0.0.1:8000/reviews
```

```http
HTTP/1.1 202 Accepted
Location: http://127.0.0.1:8000/reviews/428576b7-bac0-49d7-9d58-ab79da1b9498

{"review_id": "428576b7-bac0-49d7-9d58-ab79da1b9498", "status": "queued", "stage": "start"}
```

A review moves through `start → judge → propose → evaluate → decide → done`. Each stage is saved
before the next one runs, so a review interrupted by a restart continues where it stopped.
Poll the `Location` until `status` is `completed` or `failed`.

### `GET /reviews/{review_id}`

```json
{
  "review_id": "1829a82e-495b-48ca-b4b9-4c9c63549af8",
  "status": "completed",
  "stage": "done",
  "attempts": 1,
  "created_at": "2026-12-01T15:44:57.721191Z",
  "finished_at": "2026-12-01T15:44:57.810581Z",
  "baseline_version": 1,
  "candidate_version": 2,
  "baseline_score": 0.857,
  "candidate_score": 1.0,
  "promoted": true,
  "reason": "promoted: candidate 100% vs baseline 86% on 7 earlier samples",
  "error": null,
  "items": [
    {
      "sample_id": "c452c329-f27b-40c2-8f2e-79dbdb813737",
      "input": "When will Saka recover from his injury?",
      "output": "other",
      "prompt_version": 1,
      "verdict": "incorrect",
      "expected": "player_information",
      "rationale": "this question is player_information"
    }
  ],
  "evaluation_sample_ids": ["eb2de202-…", "6272225e-…"]
}
```

| Field | Meaning |
|---|---|
| `status` | `queued`, `running`, `completed` or `failed` |
| `stage` | the next stage to run (`done` when finished) |
| `attempts` | how many times the review was started or resumed. After 3 interrupted attempts it is failed. |
| `items` | the reviewed samples, with the judge's `verdict`, `expected` category and `rationale` (`null` until judged) |
| `promoted`, `reason` | the decision. Reasons include `no samples to review`, `no errors found`, `not enough earlier judged samples …`, `promoted: …` and `not promoted: performed worse …`. |
| `error` | why a `failed` review failed |

`404` with `code: review_not_found` for an unknown id, and `422` for an id that is not a UUID.

### `GET /reviews/{review_id}/trace`

A full audit of one review: the samples reviewed, the proposed prompt change, the evaluation,
the promote or reject decision, and every LLM call the review made.
[examples/review-trace.json](examples/review-trace.json) is a complete example.
Shortened:

```json
{
  "review_id": "1829a82e-495b-48ca-b4b9-4c9c63549af8",
  "status": "completed",
  "samples_reviewed": [{"input": "When will Saka recover from his injury?", "output": "other", "verdict": "incorrect", "expected": "player_information", "...": "..."}],
  "prompt_change": {
    "baseline_version": 1,
    "candidate_version": 2,
    "candidate_status": "active",
    "reason": "Added guidance for misclassified questions: Questions about injuries are player_information.",
    "baseline_instructions": "…",
    "candidate_instructions": "…",
    "diff": "--- prompt v1\n+++ prompt v2\n@@ -4,3 +4,4 @@\n ...\n+Questions about injuries are player_information."
  },
  "evaluation": {"sample_ids": ["eb2de202-…"], "baseline_score": 0.857, "candidate_score": 1.0},
  "decision": {"outcome": "promoted", "promoted": true, "reason": "promoted: candidate 100% vs baseline 86% on 7 earlier samples", "error": null},
  "llm_calls": [{"at": "2026-12-01T15:44:57.741072Z", "purpose": "judge", "model": "fake", "outcome": "ok", "latency_ms": 0.5, "input_tokens": 196, "output_tokens": 22, "stage": "judge", "request_id": null, "error": null}]
}
```

`decision.outcome` is one of `promoted`, `not_promoted`, `no_errors`, `no_samples`,
`not_enough_labels` or `failed`. `prompt_change.candidate_status` is `active` once promoted, or
`rejected` when the candidate was worse, the active prompt changed meanwhile, or the review
failed.

### `GET /stats`

LLM usage over the last `window_minutes` (1–10080, default 60), computed from the stored
LLM call log, so it survives restarts.

```bash
curl "http://127.0.0.1:8000/stats?window_minutes=60"
```

```json
{
  "window_start": "2026-12-01T14:44:57.837101Z",
  "window_end": "2026-12-01T15:44:57.837101Z",
  "active_prompt_version": 2,
  "llm": [
    {
      "purpose": "classify",
      "model": "fake",
      "calls": 11,
      "outcomes": {"ok": 11},
      "error_rate": 0.0,
      "latency_p50_ms": 0.4,
      "latency_p95_ms": 1.8,
      "input_tokens": 1340,
      "output_tokens": 84
    }
  ]
}
```

There is one entry per `purpose` (`classify`, `judge`, `propose`, `evaluate`) and model. Every
retry attempt counts as a call. `outcomes` uses `ok`, `transient_error`, `invalid_output` and
`permanent_error`.

### `GET /metrics`

Prometheus text format, counted since the process started:

```text
learnwise_llm_calls_total{model="fake",outcome="ok",purpose="classify"} 11.0
learnwise_llm_calls_total{model="fake",outcome="ok",purpose="judge"} 11.0
learnwise_reviews_finished_total{outcome="promoted"} 1.0
```

| Metric | Labels |
|---|---|
| `learnwise_http_requests_total`, `learnwise_http_request_duration_seconds` | method, route, status |
| `learnwise_llm_calls_total`, `learnwise_llm_call_duration_seconds`, `learnwise_llm_tokens_total` | purpose, model, outcome / direction |
| `learnwise_reviews_finished_total` | outcome |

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
tokens. The trace, stats and metrics endpoints are described under [API](#api).

See [docs/observability](docs/observability/README.md) for how to trace a request or a review.
[`examples/`](examples/README.md) has the logs of one session and a full review trace.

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
