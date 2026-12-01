# Observability

How to find out what happened to a **specific request**, a **specific review**,
and how the **service and its LLM usage** are doing overall. Everything runs
inside the service: no external collectors are needed. `/metrics` can be scraped
by Prometheus if you have one.

| Question | Where to look |
|---|---|
| What happened to request X? | logs filtered by `request_id` (also in the `X-Request-ID` response header) |
| What happened to review Y? | `GET /reviews/{id}/trace`, and logs filtered by `review_id` |
| How is the service doing? | `GET /metrics` (Prometheus) and `GET /stats` (LLM usage from the database) |

Recorded examples, from one real session of the service (fake LLM, with 10%
simulated provider outages, so it includes retries), are in [`examples/`](../../examples/README.md):

- [`examples/session.log`](../../examples/session.log): the session's logs, one JSON
  object per line, from `app.started` to `app.stopped`.
- [`examples/review-trace.json`](../../examples/review-trace.json): the full trace of
  the review in that session that promoted a new prompt. It shows the samples
  reviewed, the proposed prompt change (with a diff), the evaluation, the decision,
  and every LLM call.

Regenerate both with `uv run python examples/record_session.py`.

## Building blocks

- **Correlation ids.** Every HTTP request gets a `request_id`. It is the caller's
  `X-Request-ID` if that value is safe (1–64 characters from `[A-Za-z0-9_.-]`),
  otherwise a newly generated id, and it is returned in the response header.
  Review jobs run with `review_id` and `stage`. These ids are attached to every
  log line and every recorded LLM call. The `review.requested` line carries both
  the request's id and the review's id, which links a request to the review it
  started.
- **Structured logs.** One JSON object per line (`LEARNWISE_LOG_FORMAT=json`), or
  readable text for development (`text`). Each line has a stable `event` name.
  **No user message text or prompt content is ever logged.** Logs carry ids,
  categories, sizes (`message_chars`) and timings only. The text itself stays
  in the database.
- **LLM call log.** Each LLM call attempt (every retry is its own row) is
  stored in the `llm_calls` table: purpose, model, outcome, latency, tokens, and
  the request, review and stage it belonged to. The trace and `/stats` read it,
  and it survives restarts.
- **Metrics.** Prometheus counters and histograms for HTTP traffic, LLM calls and
  review outcomes, at `GET /metrics`.

## What happened to a specific request?

The caller has the id from the `X-Request-ID` response header, or sent its own.
Filter the logs by it:

```bash
grep '"request_id": "session-16"' examples/session.log
```

From the session, this classification hit a simulated outage, was retried,
and succeeded:

```json
{"event": "llm.call", "request_id": "session-16", "purpose": "classify", "model": "fake", "outcome": "transient_error", "latency_ms": 0.4, "error": "LlmTransientError: simulated provider outage (fake LLM)"}
{"event": "retry", "request_id": "session-16", "attempt": 1, "max_attempts": 3, "delay_s": 0.018, "error": "LlmTransientError"}
{"event": "llm.call", "request_id": "session-16", "purpose": "classify", "model": "fake", "outcome": "ok", "latency_ms": 0.5, "input_tokens": 120, "output_tokens": 6}
{"event": "process.classified", "request_id": "session-16", "sample_id": "bfc7202e-…", "category": "other", "prompt_version": 1, "message_chars": 30, "duration_ms": 10.4}
{"event": "http.request", "request_id": "session-16", "method": "POST", "route": "/process", "status": 200, "duration_ms": 11.3}
```

A failed request ends in `process.failed` with a `code`. The HTTP error body
carries the same stable `code` (for example `llm_unavailable` or
`idempotency_conflict`). The stored LLM calls for a request can also be queried
directly: `SELECT * FROM llm_calls WHERE request_id = '…' ORDER BY at`.

## What happened to a specific review?

```bash
curl http://127.0.0.1:8000/reviews/<review_id>/trace
```

[`examples/review-trace.json`](../../examples/review-trace.json) shows such a trace. It contains:

- **`samples_reviewed`**: each sample with the classifier's answer, the prompt
  version that produced it, and the judge's verdict, expected answer and
  rationale. In the example, *"When will Saka recover from his injury?"* was
  classified `other`, and the judge expected `player_information`.
- **`prompt_change`**: the baseline and candidate versions, both sets of
  instructions, the proposer's reason, and a unified diff:
  ```diff
  --- prompt v1
  +++ prompt v2
  @@ -4,3 +4,4 @@
   - other: anything else, including questions that are not about football
  +Questions about injuries are player_information.
  ```
- **`evaluation`**: the earlier samples both prompts were scored on, with the
  scores (baseline 0.833, candidate 1.0).
- **`decision`**: `{"outcome": "promoted", "promoted": true, "reason": "promoted:
  candidate 100% vs baseline 83% on 6 earlier samples"}`. A rejected candidate
  shows `not_promoted` and the reason. A failed review shows `failed` and the
  `error`.
- **`llm_calls`**: every judge, propose and evaluate call, with its stage,
  latency, tokens and outcome.

The logs give the timeline. `grep '"review_id": "<id>"'` shows each stage with its
duration (`review.stage.started` / `review.stage.finished`), each judgment
(`review.judged`), `review.candidate_proposed`, `review.evaluated` and
`review.decided`. Crash recovery adds `review.recovered` (with `attempts`), and a
failure adds `review.failed`. A stage job that crashes logs `job.failed` with a
stack trace.

## How is the service doing overall?

**`GET /metrics`** (Prometheus text format, since process start):

| Metric | Labels | Use |
|---|---|---|
| `learnwise_http_requests_total` | method, route, status | traffic and error rate per endpoint |
| `learnwise_http_request_duration_seconds` | method, route | latency (histogram) |
| `learnwise_llm_calls_total` | purpose, model, outcome | LLM error rate by kind (transient, invalid, permanent) |
| `learnwise_llm_call_duration_seconds` | purpose, model | LLM latency (histogram) |
| `learnwise_llm_tokens_total` | purpose, model, direction | token usage and cost |
| `learnwise_reviews_finished_total` | outcome | promoted, not_promoted, no_errors, no_samples, not_enough_labels, failed |

Routes are templates (`/reviews/{review_id}`), so label cardinality stays
bounded.

**`GET /stats?window_minutes=60`** is computed from the persisted call log, so
it survives restarts. For each purpose and model it reports calls, outcome
counts, error rate, p50/p95 latency and tokens in and out. It also reports the
active prompt version.

Suggested alerts:

- **LLM unavailable:** `rate(learnwise_llm_calls_total{outcome="transient_error"}[5m]) / rate(learnwise_llm_calls_total[5m]) > 0.2`.
- **Bad outputs:** a rising share of `outcome="invalid_output"` for `purpose="classify"`. It often follows a model or prompt change.
- **Slow classification:** p95 of `learnwise_http_request_duration_seconds{route="/process"}` above the `LEARNWISE_PROCESS_TIMEOUT` budget.
- **Reviews failing:** any increase of `learnwise_reviews_finished_total{outcome="failed"}`.

## Event catalogue

| Event | Fields |
|---|---|
| `app.started` | llm_provider, classifier_model, judge_model, database, schema_version, active_prompt_version, resumed_reviews |
| `app.stopped` | uptime_s |
| `http.request` | method, route, status, duration_ms |
| `process.classified` | sample_id, category, prompt_version, message_chars, idempotent, duration_ms |
| `process.replayed` | sample_id (same idempotency key, no LLM call) |
| `process.failed` | code (e.g. `LlmTransientError`, `idempotency_conflict`), prompt_version, duration_ms |
| `llm.call` | purpose, model, outcome, latency_ms, input_tokens, output_tokens, error |
| `retry` | attempt, max_attempts, delay_s, error |
| `review.requested` | review_id, created (false = an unfinished review was returned) |
| `review.started` | baseline_version, samples, sample_ids |
| `review.stage.started` / `.finished` / `.skipped` | attempts / next_stage, status, duration_ms / reason |
| `review.judged` | sample_id, classified_as, verdict, expected |
| `review.candidate_proposed` | candidate_version, parent_version, errors, instructions_chars, reason |
| `review.evaluated` | samples, baseline_score, candidate_score |
| `review.decided` | outcome, promoted, candidate_version, reason |
| `review.failed` | error, attempts, rejected_candidate |
| `review.recovered` | attempts (resumed after a restart) |
| `job.failed` | stack trace of an unexpected error in a stage job |

Every line also carries whichever of `request_id`, `review_id` and `stage` are set.

## Configuration

| Variable | Default | |
|---|---|---|
| `LEARNWISE_LOG_FORMAT` | `json` | `json` or `text` |
| `LEARNWISE_LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` |
| `LEARNWISE_LOG_FILE` | stderr | write logs to a file instead |

## Limits

- **Metrics restart from zero with the process.** `/stats` and the trace read
  the database instead.
- **`llm_calls` grows without bound.** A periodic `DELETE FROM llm_calls WHERE at < …`
  (for example, keeping 30 days) is enough at this scale.
- **Several instances.** Each instance has its own `/metrics`. Aggregate them in
  Prometheus. Ids in logs and the database are global, so traces keep working.
