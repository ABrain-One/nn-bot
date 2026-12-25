import pytest

from ab.bot.replay_effects import compare_paired_rounds


INFERENCE = {"variant": "fast", "threads": 1}
DEADLINE = {"variant": "steady", "threads": 2}


def _run(choice, round_number, *, condition="idle", frames=100, misses=0, p99=10, subscriber_p99=15):
    return {
        **choice,
        "condition": condition,
        "round": round_number,
        "frames": frames,
        "deadline_misses": misses,
        "host_p99_ms": p99,
        "consumer_p99_ms": subscriber_p99,
    }


def test_paired_effects_report_observed_differences_for_three_rounds():
    runs = [
        _run(INFERENCE, 4, misses=10, p99=8, subscriber_p99=16),
        _run(INFERENCE, 5, misses=20, p99=6, subscriber_p99=19),
        _run(INFERENCE, 6, frames=200, misses=60, p99=7, subscriber_p99=17),
        _run(DEADLINE, 4),
        _run(DEADLINE, 5),
        _run(DEADLINE, 6),
        *[_run(choice, rnd, condition="load") for choice in (INFERENCE, DEADLINE) for rnd in (4, 5, 6)],
        _run(INFERENCE, 1, misses=90),
    ]
    report = compare_paired_rounds(reversed(runs), [6, 4, 5], INFERENCE, DEADLINE)

    assert report["inference_choice"] == INFERENCE
    assert report["deadline_choice"] == DEADLINE
    assert not report["same_configuration"]
    idle = report["by_condition"]["idle"]
    assert idle["pooled_deadline_miss_difference_pp"] == 22.5
    assert report["by_condition"]["load"]["pooled_deadline_miss_difference_pp"] == 0
    assert [row["round"] for row in idle["paired_rounds"]] == [4, 5, 6]
    assert idle["paired_rounds"][0]["difference"] == {
        "deadline_miss_rate_pp": 10,
        "inference_p99_ms": -2,
        "subscriber_p99_ms": 1,
    }
    assert idle["effects"]["deadline_miss_rate_pp"] == {
        "median_difference": 20,
        "observed_range": [10, 30],
        "confidence_interval": {
            "status": "insufficient_paired_rounds",
            "target_coverage": 0.95,
            "maximum_finite_coverage": 0.75,
        },
    }


@pytest.mark.parametrize("count,lower,upper,coverage", [(6, 1, 6, 0.96875), (9, 2, 8, 0.9609375)])
def test_median_interval_uses_central_order_statistics(count, lower, upper, coverage):
    rounds = range(4, 4 + count)
    runs = [
        run
        for delta, round_number in enumerate(rounds, start=1)
        for run in (_run(INFERENCE, round_number, misses=delta), _run(DEADLINE, round_number))
    ]

    report = compare_paired_rounds(runs, rounds, INFERENCE, DEADLINE)

    assert report["by_condition"]["idle"]["effects"]["deadline_miss_rate_pp"]["confidence_interval"] == {
        "status": "available", "target_coverage": 0.95,
        "lower": lower, "upper": upper, "coverage": coverage,
    }


def test_identical_choice_reports_structural_equality():
    report = compare_paired_rounds([_run(INFERENCE, 4, misses=10)], [4], INFERENCE, INFERENCE)

    assert report["same_configuration"]
    assert report["by_condition"]["idle"]["pooled_deadline_miss_difference_pp"] == 0
    for effect in report["by_condition"]["idle"]["effects"].values():
        assert effect["median_difference"] == 0
        assert effect["observed_range"] == [0, 0]
        assert effect["confidence_interval"]["status"] == "same_configuration"


def test_paired_effects_require_one_run_per_choice_round_and_condition():
    inference = _run(INFERENCE, 4)
    deadline = _run(DEADLINE, 4)

    with pytest.raises(ValueError, match="Duplicate held-out replay"):
        compare_paired_rounds([inference, deadline, inference], [4], INFERENCE, DEADLINE)
    with pytest.raises(ValueError, match="Missing held-out replay for load"):
        compare_paired_rounds(
            [inference, deadline, _run(INFERENCE, 1, condition="load")], [4], INFERENCE, DEADLINE,
        )
