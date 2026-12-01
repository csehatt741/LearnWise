# Examples

Everything here was recorded from the running service, using the fake LLM provider
(and its fault injection for the failure cases). No real LLM was involved.

| File | What it is | Regenerate |
|---|---|---|
| [`process/`](process/) | 10 `POST /process` requests and responses, including failures | `uv run python examples/generate.py` |
| [`session.log`](session.log) | the logs of **one session** of the service, from `app.started` to `app.stopped` | `uv run python examples/record_session.py` |
| [`review-trace.json`](review-trace.json) | the full trace of the review in that session that promoted a new prompt | (written together with `session.log`) |

Ids and timestamps change on every run; the behaviour does not. `tests/integration/test_examples.py`
and `tests/integration/test_session_recording.py` check it.

## `POST /process` requests and responses

Each file in [`process/`](process/) holds the `request` (headers and body), the `response`
(status, relevant headers and body), a `description`, and a `curl` command that reproduces it.

| # | File | Status | Shows |
|---|---|---|---|
| 1 | [01-classified-match-result](process/01-classified-match-result.json) | `200` | a question classified as `match_result` with prompt v1 |
| 2 | [02-classified-with-idempotency-key](process/02-classified-with-idempotency-key.json) | `200` | a request sent with an `Idempotency-Key` |
| 3 | [03-idempotent-retry](process/03-idempotent-retry.json) | `200` | the same request retried: the original sample comes back, with no new LLM call |
| 4 | [04-idempotency-conflict](process/04-idempotency-conflict.json) | `409` | `idempotency_conflict`: the key was reused for a different message |
| 5 | [05-validation-error](process/05-validation-error.json) | `422` | an empty message, rejected before any LLM call |
| 6 | [06-blind-spot-before-review](process/06-blind-spot-before-review.json) | `200` | an injury question classified as `other` with v1 (the classifier's blind spot) |
| 7 | [07-classified-after-promotion](process/07-classified-after-promotion.json) | `200` | the same question after a review: `player_information` with the promoted v2 |
| 8 | [08-llm-unavailable](process/08-llm-unavailable.json) | `503` | `llm_unavailable` with `Retry-After: 5`: the provider is down, retries are used up, nothing is stored |
| 9 | [09-llm-invalid-output](process/09-llm-invalid-output.json) | `502` | `llm_invalid_output`: the LLM keeps returning output that doesn't match the schema |
| 10 | [10-llm-not-configured](process/10-llm-not-configured.json) | `502` | `llm_rejected`: a permanent provider error, which is not retried |

## Logs from one session

[`session.log`](session.log) is the complete log of one run of the service: one real
uvicorn server, configured from environment variables, serving real HTTP. It used the
fake LLM with 10% of calls failing like an outage (seeded), and handled 33 requests. The
file has one JSON object per line and 133 lines, from `app.started` to `app.stopped`.

```json
{"event": "app.started", "llm_provider": "fake", "classifier_model": "fake", "judge_model": "fake", "database": "learnwise.db", "schema_version": 3, "active_prompt_version": 1, "resumed_reviews": 0}
```

What happened in the session (each request was sent with `X-Request-ID: session-NN`):

| Requests | What happened |
|---|---|
| `session-01`, `-02` | classified |
| `session-03` | same `Idempotency-Key` as `-02`: `process.replayed`, no LLM call |
| `session-04` | key reused for another message: `process.failed code=idempotency_conflict`, `409` |
| `session-05` | empty message: `422` |
| `session-10` | `#outage`: 3 failed attempts with 2 `retry` lines in between, then `503` |
| `session-11` | `#invalid`: 3 attempts returning invalid output, then `502` |
| `session-12` | review 1 starts (`review.requested`). Its judge stage hits a random outage, retries, and finishes as "not enough earlier judged samples" (it only labels samples) |
| `session-16` | a random outage on the first attempt, retried, `200`: **the caller never noticed** |
| `session-17`, `-18` | review 2 requested twice. The second request gets the same review (`created: false`) |
| review 2 | judges 4 samples, finds the injury mistake, proposes v2, evaluates it (one retry), and promotes it |
| `session-19` | the injury question again: now `player_information` with prompt v2 |
| `session-20`–`22` | trace, stats and metrics requests |

**Following one request.** `grep '"request_id": "session-16"' session.log` gives:

```json
{"event": "llm.call", "request_id": "session-16", "purpose": "classify", "outcome": "transient_error", "error": "LlmTransientError: simulated provider outage (fake LLM)"}
{"event": "retry", "request_id": "session-16", "attempt": 1, "max_attempts": 3, "delay_s": 0.018, "error": "LlmTransientError"}
{"event": "llm.call", "request_id": "session-16", "purpose": "classify", "outcome": "ok", "latency_ms": 0.5, "input_tokens": 120, "output_tokens": 6}
{"event": "process.classified", "request_id": "session-16", "sample_id": "bfc7202e-…", "category": "other", "prompt_version": 1, "duration_ms": 10.4}
{"event": "http.request", "request_id": "session-16", "method": "POST", "route": "/process", "status": 200, "duration_ms": 11.3}
```

**Following one review.** `grep '"review_id": "efe37d41-4a73-4243-91db-b7cbcfe9c3bb"' session.log` gives
39 lines: each stage start and finish with its duration (judge 11 ms, evaluate 150 ms), the 4
judgments, the proposal, a retry during evaluation, the scores and the decision:

```json
{"event": "review.judged", "review_id": "efe37d41-…", "stage": "judge", "sample_id": "507888d0-…", "classified_as": "other", "verdict": "incorrect", "expected": "player_information"}
{"event": "review.candidate_proposed", "review_id": "efe37d41-…", "stage": "propose", "candidate_version": 2, "parent_version": 1, "errors": 1, "reason": "Added guidance for misclassified questions: Questions about injuries are player_information."}
{"event": "review.evaluated", "review_id": "efe37d41-…", "stage": "evaluate", "samples": 6, "baseline_score": 0.833, "candidate_score": 1.0}
{"event": "review.decided", "review_id": "efe37d41-…", "stage": "decide", "outcome": "promoted", "promoted": true, "candidate_version": 2, "reason": "promoted: candidate 100% vs baseline 83% on 6 earlier samples"}
```

The log contains no message text or prompt content, only ids, categories, sizes and timings.
Lines are at `INFO`, `WARNING` (failed attempts, retries, client errors) or `ERROR` (`5xx`
responses). The session ends with `{"event": "app.stopped", "uptime_s": …}`.

## A full review trace

[`review-trace.json`](review-trace.json) is the complete `GET /reviews/{review_id}/trace`
response for review 2 of that session (`efe37d41-…`):

- **`samples_reviewed`**: the 4 samples the review judged. Three were classified
  correctly. *"When will Saka recover from his injury?"* was classified `other`, and the
  judge expected `player_information`, with its rationale.
- **`prompt_change`**: the proposed change from v1 to v2. It contains both sets of
  instructions in full, the proposer's reason and the diff:
  ```diff
  --- prompt v1
  +++ prompt v2
  @@ -4,3 +4,4 @@
   - other: anything else, including questions that are not about football
  +Questions about injuries are player_information.
  ```
- **`evaluation`**: both prompts re-run on the 6 samples labelled by review 1. The
  baseline scored 0.83 and the candidate 1.0.
- **`decision`**: **promoted** (`"reason": "promoted: candidate 100% vs baseline 83% on 6
  earlier samples"`), so v2 became the active prompt (`candidate_status: "active"`). A
  rejected candidate would show `not_promoted` with the reason (it scored worse, or the
  active prompt changed during the review).
- **`llm_calls`**: the review's 18 LLM calls (judge, propose and evaluate), each with its
  stage, latency, token counts and outcome, including the failed evaluate attempt that was
  retried.
