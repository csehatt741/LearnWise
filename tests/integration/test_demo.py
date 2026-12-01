"""The end-to-end demo runs without any real LLM and tells the intended story."""

from learnwise.app_host.demo import run_demo


def test_demo_runs_the_whole_story_without_a_real_llm() -> None:
    lines: list[str] = []
    result = run_demo(say=lines.append)

    # The blind spot, found by a review and fixed by the promoted prompt.
    assert (result.injury_before["category"], result.injury_before["prompt_version"]) == ("other", 1)
    assert "not enough earlier" in result.first_review["reason"]
    assert result.second_review["promoted"] is True
    assert result.second_review["candidate_version"] == 2
    assert (result.injury_after["category"], result.injury_after["prompt_version"]) == (
        "player_information",
        2,
    )

    # Failure handling.
    status, body, retry_after = result.outage
    assert (status, body["code"], retry_after) == (503, "llm_unavailable", "5")
    assert (result.invalid_output[0], result.invalid_output[1]["code"]) == (502, "llm_invalid_output")
    assert any("promoted" in line for line in lines)
