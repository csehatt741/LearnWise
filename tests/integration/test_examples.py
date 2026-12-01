"""The examples in examples/ are generated from the real service; this checks
the behaviour they document, so they cannot silently go stale."""

import importlib.util
from pathlib import Path
from typing import Any

import pytest

GENERATOR = Path(__file__).resolve().parents[2] / "examples" / "generate.py"


@pytest.fixture(scope="module")
def generated(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    spec = importlib.util.spec_from_file_location("examples_generate", GENERATOR)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = tmp_path_factory.mktemp("examples")
    result = module.generate(out)
    result["out"] = out
    return result


def response(generated: dict[str, Any], name: str) -> dict[str, Any]:
    return generated["process"][name]["response"]


@pytest.mark.parametrize(
    ("name", "status", "expected"),
    [
        ("01-classified-match-result", 200, {"category": "match_result", "prompt_version": 1}),
        ("02-classified-with-idempotency-key", 200, {"category": "player_information"}),
        ("04-idempotency-conflict", 409, {"code": "idempotency_conflict"}),
        ("06-blind-spot-before-review", 200, {"category": "other", "prompt_version": 1}),
        ("07-classified-after-promotion", 200, {"category": "player_information", "prompt_version": 2}),
        ("08-llm-unavailable", 503, {"code": "llm_unavailable"}),
        ("09-llm-invalid-output", 502, {"code": "llm_invalid_output"}),
        ("10-llm-not-configured", 502, {"code": "llm_rejected"}),
    ],
)
def test_process_examples(generated, name: str, status: int, expected: dict[str, Any]) -> None:
    resp = response(generated, name)
    assert resp["status"] == status
    assert expected.items() <= resp["body"].items()
    assert resp["headers"]["x-request-id"] == generated["process"][name]["request"]["headers"]["X-Request-ID"]


def test_idempotent_retry_returns_the_same_sample(generated) -> None:
    first = response(generated, "02-classified-with-idempotency-key")["body"]
    retry = response(generated, "03-idempotent-retry")["body"]
    assert retry == first


def test_validation_and_outage_details(generated) -> None:
    assert response(generated, "05-validation-error")["status"] == 422
    assert response(generated, "08-llm-unavailable")["headers"]["retry-after"] == "5"


def test_review_trace_shows_samples_change_and_decision(generated) -> None:
    trace = generated["review_trace"]
    assert trace["status"] == "completed"
    wrong = [s for s in trace["samples_reviewed"] if s["verdict"] == "incorrect"]
    assert [(s["output"], s["expected"]) for s in wrong] == [("other", "player_information")]
    change = trace["prompt_change"]
    assert (change["baseline_version"], change["candidate_version"], change["candidate_status"]) == (1, 2, "active")
    assert "+Questions about injuries are player_information." in change["diff"]
    assert trace["decision"]["outcome"] == "promoted"
    assert {c["purpose"] for c in trace["llm_calls"]} == {"judge", "propose", "evaluate"}


def test_files_are_written(generated) -> None:
    out = generated["out"]
    assert len(list((out / "process").glob("*.json"))) == 10
