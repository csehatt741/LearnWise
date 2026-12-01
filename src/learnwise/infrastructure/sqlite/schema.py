"""SQLite schema. Tables store references as ids; repositories rebuild the
domain objects on load. Invariants the domain relies on are enforced here too,
so they hold even with several processes or bugs in a caller."""

from learnwise.domain import Category, PromptStatus, ReviewStage, ReviewStatus, Verdict

SCHEMA_VERSION = 3


def _values(enum: type) -> str:
    return ", ".join(f"'{member.value}'" for member in enum)


SCHEMA = f"""
CREATE TABLE IF NOT EXISTS reviews (
    id                TEXT PRIMARY KEY,
    created_at        TEXT NOT NULL,
    status            TEXT NOT NULL CHECK (status IN ({_values(ReviewStatus)})),
    stage             TEXT NOT NULL DEFAULT 'start' CHECK (stage IN ({_values(ReviewStage)})),
    attempts          INTEGER NOT NULL DEFAULT 0,
    baseline_version  INTEGER,
    candidate_version INTEGER,
    baseline_score    REAL,
    candidate_score   REAL,
    promoted          INTEGER,
    reason            TEXT,
    error             TEXT,
    finished_at       TEXT
);
CREATE INDEX IF NOT EXISTS reviews_unfinished
    ON reviews (created_at) WHERE status IN ('queued', 'running');

CREATE TABLE IF NOT EXISTS prompt_versions (
    id            TEXT PRIMARY KEY,
    version       INTEGER NOT NULL UNIQUE,
    instructions  TEXT NOT NULL,
    parent_id     TEXT REFERENCES prompt_versions (id),
    reason        TEXT NOT NULL,
    review_id     TEXT REFERENCES reviews (id),
    status        TEXT NOT NULL CHECK (status IN ({_values(PromptStatus)})),
    created_at    TEXT NOT NULL
);
-- Exactly one prompt can be active, and a review proposes at most one candidate.
CREATE UNIQUE INDEX IF NOT EXISTS prompt_versions_one_active
    ON prompt_versions (status) WHERE status = 'active';
CREATE UNIQUE INDEX IF NOT EXISTS prompt_versions_one_per_review
    ON prompt_versions (review_id) WHERE review_id IS NOT NULL;

CREATE TABLE IF NOT EXISTS samples (
    id                 TEXT PRIMARY KEY,
    input              TEXT NOT NULL,
    category           TEXT NOT NULL CHECK (category IN ({_values(Category)})),
    prompt_version_id  TEXT NOT NULL REFERENCES prompt_versions (id),
    idempotency_key    TEXT UNIQUE,
    created_at         TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS samples_created_at ON samples (created_at);

-- One row per sample in a review's batch. Judgment columns stay NULL until judged.
-- A sample belongs to at most one review.
CREATE TABLE IF NOT EXISTS review_items (
    review_id          TEXT NOT NULL REFERENCES reviews (id),
    sample_id          TEXT NOT NULL UNIQUE REFERENCES samples (id),
    position           INTEGER NOT NULL,
    verdict            TEXT CHECK (verdict IN ({_values(Verdict)})),
    expected_category  TEXT CHECK (expected_category IN ({_values(Category)})),
    rationale          TEXT,
    PRIMARY KEY (review_id, sample_id),
    CHECK ((verdict IS NULL) = (expected_category IS NULL)
       AND (verdict IS NULL) = (rationale IS NULL))
);

-- Earlier reviews' judged items a review's prompts were scored against.
CREATE TABLE IF NOT EXISTS review_evaluation_items (
    review_id  TEXT NOT NULL REFERENCES reviews (id),
    sample_id  TEXT NOT NULL REFERENCES review_items (sample_id),
    position   INTEGER NOT NULL,
    PRIMARY KEY (review_id, sample_id)
);
"""

# One row per LLM call attempt (retries are separate rows), for tracing and usage stats.
LLM_CALLS_SCHEMA = """
CREATE TABLE IF NOT EXISTS llm_calls (
    id             TEXT PRIMARY KEY,
    at             TEXT NOT NULL,
    purpose        TEXT NOT NULL,
    model          TEXT NOT NULL,
    outcome        TEXT NOT NULL,
    latency_ms     REAL NOT NULL,
    input_tokens   INTEGER,
    output_tokens  INTEGER,
    error          TEXT,
    request_id     TEXT,
    review_id      TEXT,
    stage          TEXT
);
CREATE INDEX IF NOT EXISTS llm_calls_at ON llm_calls (at);
CREATE INDEX IF NOT EXISTS llm_calls_request ON llm_calls (request_id) WHERE request_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS llm_calls_review ON llm_calls (review_id) WHERE review_id IS NOT NULL;
"""

SCHEMA += LLM_CALLS_SCHEMA


def statements(script: str) -> list[str]:
    return [statement for statement in script.split(";") if statement.strip()]


# Upgrades for databases created by an older version, keyed by the version they
# produce. A fresh database gets SCHEMA directly and skips these.
MIGRATIONS: dict[int, list[str]] = {
    2: [
        # The review workflow runs in stages; derive the stage of existing reviews.
        f"""ALTER TABLE reviews ADD COLUMN stage TEXT NOT NULL DEFAULT 'start'
            CHECK (stage IN ({_values(ReviewStage)}))""",
        """UPDATE reviews SET stage = CASE
               WHEN status IN ('completed', 'failed') THEN 'done'
               WHEN status = 'running' THEN 'judge'
               ELSE 'start' END""",
    ],
    3: statements(LLM_CALLS_SCHEMA),
}
