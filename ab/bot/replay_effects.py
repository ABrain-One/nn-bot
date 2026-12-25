"""Measure paired differences between configuration choices on held-out replay rounds."""

from collections import defaultdict
from math import comb
from statistics import median


CONFIDENCE_LEVEL = 0.95
METRICS = ("deadline_miss_rate_pp", "inference_p99_ms", "subscriber_p99_ms")


def _median_confidence_interval(values):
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


def compare_paired_rounds(runs, holdout_rounds, inference_choice, deadline_choice):
    """Compare fixed choices by condition and round, subtracting deadline from inference.

    ``paired_rounds`` records both measurements and their difference in each
    held-out round. ``effects`` summarizes the observed round differences and,
    with enough rounds, gives intervals for their population medians.
    ``pooled_deadline_miss_difference_pp`` compares the two frame-weighted
    rates across all held-out rounds in a condition.
    """
    holdout_rounds = tuple(holdout_rounds)
    holdout = set(holdout_rounds)
    if not holdout or len(holdout) != len(holdout_rounds):
        raise ValueError("Holdout rounds must be nonempty and unique")

    inference_config = (inference_choice["variant"], inference_choice["threads"])
    deadline_config = (deadline_choice["variant"], deadline_choice["threads"])
    configs = {inference_config, deadline_config}
    same_configuration = inference_config == deadline_config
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
        if run["frames"] <= 0 or not 0 <= run["deadline_misses"] <= run["frames"]:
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
                    {"status": "same_configuration", "target_coverage": CONFIDENCE_LEVEL}
                    if same_configuration else _median_confidence_interval(values)
                ),
            }
        by_condition[condition] = {
            "paired_rounds": paired_rounds,
            "pooled_deadline_miss_difference_pp": _miss_difference_pp(
                sum(row["inference_choice"]["deadline_misses"] for row in paired_rounds),
                sum(row["inference_choice"]["frames"] for row in paired_rounds),
                sum(row["deadline_choice"]["deadline_misses"] for row in paired_rounds),
                sum(row["deadline_choice"]["frames"] for row in paired_rounds),
            ),
            "effects": effects,
        }
    return {
        "inference_choice": {"variant": inference_config[0], "threads": inference_config[1]},
        "deadline_choice": {"variant": deadline_config[0], "threads": deadline_config[1]},
        "same_configuration": same_configuration,
        "difference_direction": "inference_choice_minus_deadline_choice",
        "confidence_interval_method": "central_order_statistics_for_median_paired_difference",
        "by_condition": by_condition,
    }
