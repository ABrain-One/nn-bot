"""Measure paired differences between configuration choices on held-out replay rounds."""

from collections import defaultdict
from math import comb, log, sqrt
from statistics import median


CONFIDENCE_LEVEL = 0.95
METRICS = ("deadline_miss_rate_pp", "inference_p99_ms", "subscriber_p99_ms")


def _median_confidence_interval(values, *, independent):
    """Find the narrowest central order-statistic interval with enough coverage.

    Independent rounds within a condition must share a population median.
    Binomial sign probabilities give marginal coverage for continuous values
    and a conservative bound when differences tie.
    """
    count = len(values)
    outcomes = 2 ** count
    tail_outcomes = 0
    interval = {
        "status": "insufficient_paired_rounds",
        "target_coverage": CONFIDENCE_LEVEL,
        "maximum_finite_coverage": 1 - 2 / outcomes,
    }
    for index in range(count // 2):
        tail_outcomes += comb(count, index)
        coverage = 1 - 2 * tail_outcomes / outcomes
        if coverage < CONFIDENCE_LEVEL:
            break
        if not independent:
            return {"status": "independence_not_declared", "target_coverage": CONFIDENCE_LEVEL}
        interval = {
            "status": "available",
            "target_coverage": CONFIDENCE_LEVEL,
            "coverage": coverage,
            "lower": values[index],
            "upper": values[-index - 1],
        }
    return interval


def _run_metrics(run):
    return {
        "frames": run["frames"],
        "deadline_misses": run["deadline_misses"],
        "inference_p99_ms": run["host_p99_ms"],
        "subscriber_p99_ms": run["consumer_p99_ms"],
    }


def _miss_difference_pp(inference_misses, inference_frames, deadline_misses, deadline_frames):
    return 100 * (
        inference_misses * deadline_frames - deadline_misses * inference_frames
    ) / (inference_frames * deadline_frames)


def _valid_counts(misses, frames):
    return type(misses) is int and type(frames) is int and frames > 0 and 0 <= misses <= frames


def pooled_miss_effect(independent_blocks):
    """Bound the expected difference of two pooled rates in percentage points.

    Each independent block supplies (inference misses, inference frames,
    deadline misses, deadline frames). Frame totals are fixed by design.
    Outcomes within a block can depend on one another, across both choices.
    """
    blocks = list(independent_blocks)
    if not blocks:
        raise ValueError("Provide at least one independent block")
    for misses_a, frames_a, misses_b, frames_b in blocks:
        if not _valid_counts(misses_a, frames_a) or not _valid_counts(misses_b, frames_b):
            raise ValueError("Invalid frame counts for independent block")

    totals = tuple(sum(column) for column in zip(*blocks, strict=True))
    difference = _miss_difference_pp(*totals)
    _, total_inference_frames, _, total_deadline_frames = totals
    # Each paired block contributes between -100 times its share of the
    # deadline frames and +100 times its share of the inference frames.
    # Invert the two-sided Hoeffding inequality for this sum of bounded terms.
    squared_ranges = sum(
        (100 * (frames_a / total_inference_frames + frames_b / total_deadline_frames)) ** 2
        for _, frames_a, _, frames_b in blocks
    )
    radius = sqrt(0.5 * squared_ranges * log(2 / (1 - CONFIDENCE_LEVEL)))
    lower = max(-100, difference - radius)
    upper = min(100, difference + radius)
    return {
        "pooled_deadline_miss_difference_pp": difference,
        "pooled_deadline_miss_difference_ci_pp": {
            "method": "paired_block_hoeffding",
            "independent_blocks": len(blocks),
            "target_coverage": CONFIDENCE_LEVEL,
            "status": "uninformative" if lower == -100 and upper == 100 else "available",
            "lower": lower,
            "upper": upper,
        },
    }


def _block_totals(rows):
    return (
        sum(row["inference_choice"]["deadline_misses"] for row in rows),
        sum(row["inference_choice"]["frames"] for row in rows),
        sum(row["deadline_choice"]["deadline_misses"] for row in rows),
        sum(row["deadline_choice"]["frames"] for row in rows),
    )


def _fixed_choice_effect(paired_rounds, blocks, same_configuration):
    if same_configuration or blocks is None:
        return {
            "pooled_deadline_miss_difference_pp": _miss_difference_pp(*_block_totals(paired_rounds)),
            "pooled_deadline_miss_difference_ci_pp": {
                "status": "same_configuration" if same_configuration else "independence_not_declared",
                "target_coverage": CONFIDENCE_LEVEL,
            },
        }
    by_round = {row["round"]: row for row in paired_rounds}
    return pooled_miss_effect(
        _block_totals([by_round[number] for number in block]) for block in blocks
    )


def _observed_comparison(difference, same_configuration):
    if same_configuration:
        return "same_configuration"
    if difference > 0:
        return "lower_miss_rate_for_deadline_choice"
    if difference < 0:
        return "lower_miss_rate_for_inference_choice"
    return "equal_observed_miss_rates"


def compare_paired_rounds(
    runs, holdout_rounds, inference_choice, deadline_choice, *, independent_holdout_blocks=None,
):
    """Compare fixed choices by condition and round, subtracting deadline from inference.

    ``paired_rounds`` records both measurements and their difference in each
    held-out round. ``effects`` summarizes the observed round differences and,
    with enough explicitly independent rounds, gives intervals for their population medians.
    ``pooled_deadline_miss_difference_pp`` compares the two frame-weighted
    rates across all held-out rounds in a condition, conditional on the
    calibration choices. The pooled interval requires explicit independent
    blocks partitioning those rounds, e.g. [[4, 5], [6], [7, 8]].
    """
    holdout_rounds = tuple(holdout_rounds)
    holdout = set(holdout_rounds)
    if not holdout or len(holdout) != len(holdout_rounds):
        raise ValueError("Holdout rounds must be nonempty and unique")
    blocks = independent_holdout_blocks
    if blocks is not None:
        if not isinstance(blocks, (list, tuple)) or any(
            not isinstance(block, (list, tuple)) or not block for block in blocks
        ):
            raise ValueError("Independent holdout blocks must be lists of one or more round numbers")
        rounds = [number for block in blocks for number in block]
        if any(type(number) is not int for number in rounds) or sorted(rounds) != sorted(holdout):
            raise ValueError("Independent holdout blocks must cover each holdout round exactly once")

    inference_config = (inference_choice["variant"], inference_choice["threads"])
    deadline_config = (deadline_choice["variant"], deadline_choice["threads"])
    configs = {inference_config, deadline_config}
    same_configuration = inference_config == deadline_config
    median_status = None
    if same_configuration:
        median_status = "same_configuration"
    elif blocks is not None and len(blocks) < len(holdout):
        median_status = "rounds_grouped_within_blocks"
    conditions = set()
    runs_by_pair = defaultdict(dict)
    for run in runs:
        condition = run["condition"]
        conditions.add(condition)
        round_number = run["round"]
        config = (run["variant"], run["threads"])
        if round_number not in holdout or config not in configs:
            continue
        pair = runs_by_pair[condition, round_number]
        if config in pair:
            raise ValueError(f"Duplicate held-out replay for {condition}, round {round_number}, {config}")
        if not _valid_counts(run["deadline_misses"], run["frames"]):
            raise ValueError(f"Invalid frame counts for {condition}, round {round_number}, {config}")
        pair[config] = _run_metrics(run)
    if not conditions:
        raise ValueError("Paired comparison requires replay conditions")

    by_condition = {}
    for condition in sorted(conditions):
        paired_rounds = []
        for round_number in sorted(holdout):
            pair = runs_by_pair[condition, round_number]
            if pair.keys() != configs:
                missing = sorted(configs - pair.keys())
                raise ValueError(f"Missing held-out replay for {condition}, round {round_number}, {missing}")
            inference = pair[inference_config]
            deadline = pair[deadline_config]
            paired_rounds.append({
                "round": round_number,
                "inference_choice": inference,
                "deadline_choice": deadline,
                "difference": {
                    "deadline_miss_rate_pp": _miss_difference_pp(
                        inference["deadline_misses"], inference["frames"],
                        deadline["deadline_misses"], deadline["frames"],
                    ),
                    "inference_p99_ms": inference["inference_p99_ms"] - deadline["inference_p99_ms"],
                    "subscriber_p99_ms": inference["subscriber_p99_ms"] - deadline["subscriber_p99_ms"],
                },
            })

        effects = {}
        for metric in METRICS:
            values = sorted(row["difference"][metric] for row in paired_rounds)
            effects[metric] = {
                "median_difference": median(values),
                "observed_range": [values[0], values[-1]],
                "confidence_interval": (
                    {"status": median_status, "target_coverage": CONFIDENCE_LEVEL}
                    if median_status else _median_confidence_interval(values, independent=blocks is not None)
                ),
            }
        pooled = _fixed_choice_effect(paired_rounds, blocks, same_configuration)
        by_condition[condition] = {
            "paired_rounds": paired_rounds,
            **pooled,
            "observed_comparison": _observed_comparison(
                pooled["pooled_deadline_miss_difference_pp"], same_configuration,
            ),
            "effects": effects,
        }
    return {
        "inference_choice": {"variant": inference_config[0], "threads": inference_config[1]},
        "deadline_choice": {"variant": deadline_config[0], "threads": deadline_config[1]},
        "same_configuration": same_configuration,
        "difference_direction": "inference_choice_minus_deadline_choice",
        "estimand": "pooled_miss_rate_difference_conditional_on_calibration_choices",
        "independent_holdout_blocks": blocks,
        "median_interval_assumptions": "independent_rounds_with_a_common_population_median",
        "confidence_interval_method": "central_order_statistics_for_median_paired_difference",
        "by_condition": by_condition,
    }
