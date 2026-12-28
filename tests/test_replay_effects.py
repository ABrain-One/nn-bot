from math import log, sqrt

import pytest

from ab.bot.replay_effects import compare_paired_rounds, pooled_miss_effect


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
    assert idle["observed_comparison"] == "lower_miss_rate_for_deadline_choice"
    assert idle["pooled_deadline_miss_difference_ci_pp"]["status"] == "independence_not_declared"
    assert report["by_condition"]["load"]["pooled_deadline_miss_difference_pp"] == 0
    assert report["by_condition"]["load"]["observed_comparison"] == "equal_observed_miss_rates"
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

    report = compare_paired_rounds(
        runs, rounds, INFERENCE, DEADLINE, independent_holdout_blocks=[[r] for r in rounds],
    )

    assert report["by_condition"]["idle"]["effects"]["deadline_miss_rate_pp"]["confidence_interval"] == {
        "status": "available", "target_coverage": 0.95,
        "lower": lower, "upper": upper, "coverage": coverage,
    }


def test_six_consecutive_rounds_do_not_automatically_yield_a_median_interval():
    rounds = range(4, 10)
    runs = [_run(choice, number) for number in rounds for choice in (INFERENCE, DEADLINE)]
    report = compare_paired_rounds(runs, rounds, INFERENCE, DEADLINE)
    for metric in report["by_condition"]["idle"]["effects"].values():
        assert metric["confidence_interval"] == {
            "status": "independence_not_declared", "target_coverage": 0.95,
        }


def test_identical_choice_reports_structural_equality():
    report = compare_paired_rounds([_run(INFERENCE, 4, misses=10)], [4], INFERENCE, INFERENCE)

    assert report["same_configuration"]
    idle = report["by_condition"]["idle"]
    assert idle["pooled_deadline_miss_difference_pp"] == 0
    assert idle["observed_comparison"] == "same_configuration"
    assert idle["pooled_deadline_miss_difference_ci_pp"]["status"] == "same_configuration"
    for effect in idle["effects"].values():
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


def test_pooled_interval_weights_each_choice_by_its_own_frame_total():
    # One double-length inference trial and one triple-length deadline trial.
    blocks = [(20, 200, 0, 100), (0, 100, 10, 300)] + [(0, 100, 0, 100)] * 8
    pooled = pooled_miss_effect(iter(blocks))
    expected = 100 * (20 / 1100 - 10 / 1200)
    assert pooled["pooled_deadline_miss_difference_pp"] == pytest.approx(expected)
    interval = pooled["pooled_deadline_miss_difference_ci_pp"]
    widths = [2 / 11 + 1 / 12, 1 / 11 + 3 / 12] + [1 / 11 + 1 / 12] * 8
    squared_ranges = sum((100 * width) ** 2 for width in widths)
    radius = sqrt(squared_ranges * log(40) / 2)
    assert interval["status"] == "available"
    assert interval["independent_blocks"] == 10
    assert interval["lower"] == pytest.approx(expected - radius)
    assert interval["upper"] == pytest.approx(expected + radius)


def test_paired_blocks_group_dependent_rounds_and_allow_negative_effects():
    runs = [
        run
        for rnd in range(4, 24)
        for run in (_run(INFERENCE, rnd), _run(DEADLINE, rnd, misses=5))
    ]
    blocks = [[rnd, rnd + 1] for rnd in range(4, 24, 2)]
    report = compare_paired_rounds(
        runs, range(4, 24), INFERENCE, DEADLINE, independent_holdout_blocks=blocks,
    )
    assert report["independent_holdout_blocks"] == blocks
    idle = report["by_condition"]["idle"]
    assert idle["observed_comparison"] == "lower_miss_rate_for_inference_choice"
    interval = idle["pooled_deadline_miss_difference_ci_pp"]
    assert interval["independent_blocks"] == 10
    assert interval["lower"] == pytest.approx(-5 - 100 * sqrt(2 * log(40) / 10))
    assert interval["upper"] == pytest.approx(-5 + 100 * sqrt(2 * log(40) / 10))
    median_interval = idle["effects"]["deadline_miss_rate_pp"]["confidence_interval"]
    assert median_interval["status"] == "rounds_grouped_within_blocks"


def test_few_identical_blocks_give_uninformative_bounds_even_with_many_frames():
    pooled = pooled_miss_effect([(0, 1_000_000, 0, 1_000_000)] * 3)
    assert pooled["pooled_deadline_miss_difference_ci_pp"] == {
        "status": "uninformative", "target_coverage": 0.95, "independent_blocks": 3,
        "method": "paired_block_hoeffding", "lower": -100, "upper": 100,
    }


@pytest.mark.parametrize("blocks", [[], [(0, 0, 0, 10)], [(1, 10, 11, 10)], [(-1, 10, 0, 10)]])
def test_pooled_effect_rejects_empty_or_invalid_blocks(blocks):
    with pytest.raises(ValueError, match="independent block"):
        pooled_miss_effect(blocks)


@pytest.mark.parametrize("blocks", [
    [], [[4]], [[4], [4], [5]], [[4], [6]], [[4, 5], []], [4, 5], [[4], ["5"]], [[4], [5.0]],
])
def test_independent_blocks_must_partition_the_holdout(blocks):
    with pytest.raises(ValueError, match="Independent holdout blocks"):
        compare_paired_rounds([], [4, 5], INFERENCE, DEADLINE, independent_holdout_blocks=blocks)
