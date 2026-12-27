"""Report held-out paired effects and delivery curves for a replay campaign."""

import argparse
from bisect import bisect_right
from collections import defaultdict
from contextlib import contextmanager
import csv
from io import StringIO
import json
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from .frame_trace import frame_delivery_latencies_ns, read_observations
from .replay_effects import compare_paired_rounds, pooled_miss_effect
from .replay_selection import compare_selectors
from .runtime import ONNX_PROVIDER_BY_MODE


CURVE_FIELDS = (
    "condition", "variant", "threads", "threshold_ns", "delivered_frames", "source_frames",
)


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _read_trials(campaign, protocol):
    table = campaign / "trials.csv"
    if not table.is_file():
        return [_read_json(path) for path in sorted(campaign.glob("round-*/result.json"))]
    with table.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["threads"] = row.get("threads") or protocol["onnx_threads"]
        for field in ("round", "threads", "frames", "received", "missing", "late", "deadline_misses"):
            row[field] = int(row[field])
        for field in ("host_p99_ms", "consumer_p99_ms"):
            row[field] = float(row[field])
    return rows


def _session_design(protocol):
    """Compare workloads and precision settings without requiring identical local paths."""
    design = {key: protocol[key] for key in (
        "rate_hz", "deadline_ms", "scored_source_frames", "total_source_frames",
        "warmup_inferences", "onnx_threads", "affinity", "calibration_rounds", "holdout_rounds",
    )}
    for key in ("model", "preprocessing_manifest", "video"):
        design[key] = protocol[key]["sha256"]
    for key in ("platform", "cpu", "gpu_driver", "configurations", "nvidia_tf32_override",
                "opencv_version", "onnxruntime_version", "rmw_implementation", "ros_distribution"):
        design[key] = protocol.get(key)
    design["code"] = {name: info["sha256"] for name, info in protocol.get("code", {}).items()}
    design["provider_versions"] = {
        provider: info["onnxruntime_version"]
        for provider, info in protocol.get("inference_environments", {}).items()
    }
    design["schedule"] = protocol["schedule"]
    if any(trial[2] in ("tensorrt", "cuda") for trial in design["schedule"]):
        if not design["configurations"] or "nvidia_tf32_override" not in protocol:
            raise ValueError("Repeated GPU sessions require recorded precision settings")
    rounds = design["calibration_rounds"] + design["holdout_rounds"]
    if sorted(rounds) != sorted({trial[0] for trial in design["schedule"]}):
        raise ValueError("Calibration and holdout must partition the scheduled rounds")
    return design


def _validate_session(campaign, runs, design):
    """Check that the measurements cover the fixed schedule and frame totals."""
    schedule = sorted([r["round"], r["condition"], r["variant"]] for r in runs)
    if schedule != sorted(design["schedule"]) or (campaign / "failures.json").exists():
        raise ValueError(f"{campaign}: expected a complete replay session")
    first, last = design["scored_source_frames"]
    if not 1 <= first <= last <= design["total_source_frames"]:
        raise ValueError(f"{campaign}: invalid source scoring window")
    for run in runs:
        if design["configurations"]:
            configuration = design["configurations"][run["variant"]]
            expected = ONNX_PROVIDER_BY_MODE[configuration["provider"]]
            if run.get("onnxruntime_provider") != expected:
                raise ValueError(f"{campaign}: unexpected provider for {run['variant']}")
            tf32 = configuration["cuda_tf32"]
            if tf32 is not None and run.get("onnxruntime_cuda_tf32") not in (tf32, str(tf32)):
                raise ValueError(f"{campaign}: trial CUDA TF32 differs from protocol")
        if (
            run["threads"] != design["onnx_threads"]
            or run["frames"] != last - first + 1
            or not 0 <= run["late"] <= run["received"] <= run["frames"]
            or run["missing"] + run["received"] != run["frames"]
            or run["missing"] + run["late"] != run["deadline_misses"]
        ):
            raise ValueError(f"{campaign}: trial counts or thread settings differ from protocol")
        for field in ("host_p99_ms", "consumer_p99_ms"):
            if run[field] is None or not isfinite(run[field]) or run[field] < 0:
                raise ValueError(f"{campaign}: invalid {field} for selection analysis")


def compare_independent_sessions(campaigns):
    """Repeat selection inside each independent session, keeping agreement sessions."""
    design = None
    seen = set()
    sessions = []
    blocks = defaultdict(list)
    for campaign in campaigns:
        protocol = _read_json(campaign / "protocol.json")
        current = _session_design(protocol)
        if design is None:
            design = current
        different = [key for key in design if current[key] != design[key]]
        if different:
            raise ValueError(f"{campaign}: incompatible session settings: {', '.join(different)}")
        runs = _read_trials(campaign, protocol)
        _validate_session(campaign, runs, design)
        # A session can be supplied as raw trials or as a CSV. Check each phase
        # separately so repeating just the calibration or the holdout is visible.
        for phase in ("calibration", "holdout"):
            rounds = design[f"{phase}_rounds"]
            observations = frozenset(
                (r["round"], r["condition"], r["variant"], r["host_p99_ms"],
                 r["consumer_p99_ms"], r["missing"], r["late"])
                for r in runs if r["round"] in rounds
            )
            if observations in seen:
                raise ValueError(f"{campaign}: duplicate {phase} observations")
            seen.add(observations)
        selected = compare_selectors(runs, design["calibration_rounds"], design["holdout_rounds"])
        inference = selected["lowest_host_p99"]
        deadline = selected["fewest_deadline_misses"]
        outcomes = {}
        for condition, left in inference["holdout_by_condition"].items():
            right = deadline["holdout_by_condition"][condition]
            blocks[condition].append((left["misses"], left["frames"], right["misses"], right["frames"]))
            outcomes[condition] = {
                "frames_per_choice": left["frames"], "inference_choice_misses": left["misses"],
                "deadline_choice_misses": right["misses"],
            }
        sessions.append({
            "campaign": str(campaign),
            "inference_choice": inference["variant"], "deadline_choice": deadline["variant"],
            "same_configuration": inference["variant"] == deadline["variant"],
            "by_condition": outcomes,
        })
    if len(sessions) < 2:
        raise ValueError("Provide at least two independent sessions")
    return {
        "estimand": "pooled_miss_rate_difference_with_recalibration_per_session",
        "difference_direction": "inference_choice_minus_deadline_choice",
        "design": design,
        "sessions": sessions,
        "by_condition": {condition: pooled_miss_effect(rows) for condition, rows in sorted(blocks.items())},
    }


def _delivery_curves(runs, traces, protocol, deadline_ns):
    first, last = protocol["scored_source_frames"]
    total = protocol["total_source_frames"]
    if not 1 <= first <= last <= total:
        raise ValueError("Invalid source scoring window in protocol.json")
    trace_protocol = traces / "protocol.json"
    if trace_protocol.is_file():
        recorded = _read_json(trace_protocol)
        for field in ("scored_source_frames", "total_source_frames", "deadline_ms", "model", "video",
                      "preprocessing_manifest", "configurations", "nvidia_tf32_override", "onnx_threads"):
            if field in protocol and recorded.get(field) != protocol[field]:
                raise ValueError(f"{trace_protocol}: {field} differs from the analysis protocol")

    latencies_by_config = defaultdict(list)
    source_counts = defaultdict(int)
    for run in runs:
        directory = run.get("directory") or f"round-{run['round']}-{run['condition']}-{run['variant']}"
        trial = traces / directory
        source = list(read_observations(trial / "source.jsonl"))
        if [row["frame_number"] for row in source] != list(range(1, total + 1)):
            raise ValueError(f"{trial}: source trace must contain all {total} source frames in order")
        window = source[first - 1:last]
        latencies = frame_delivery_latencies_ns(window, read_observations(trial / "subscriber.jsonl"))
        delivered = [value for value in latencies if value is not None]
        missing = len(window) - len(delivered)
        late = sum(value > deadline_ns for value in delivered)
        observed = (len(window), len(delivered), missing, late, missing + late)
        expected = tuple(run[field] for field in ("frames", "received", "missing", "late", "deadline_misses"))
        if observed != expected:
            raise ValueError(f"{trial}: source and subscriber trace counts differ from the trial summary")
        config = (run["condition"], run["variant"], run["threads"])
        latencies_by_config[config].extend(delivered)
        source_counts[config] += len(window)

    horizon_ns = max(
        deadline_ns + max(1, deadline_ns // 10),
        max((max(values, default=0) for values in latencies_by_config.values()), default=0),
    )
    curves = {}
    for config, latencies in sorted(latencies_by_config.items()):
        latencies.sort()
        thresholds = sorted({0, deadline_ns, horizon_ns, *latencies})
        curves[config] = [
            (threshold, bisect_right(latencies, threshold), source_counts[config])
            for threshold in thresholds
        ]
    return curves


def _write_curve_plot(path, curves, deadline_ns):
    try:
        import matplotlib
        from matplotlib.backends.backend_svg import FigureCanvasSVG
        from matplotlib.figure import Figure
        from matplotlib.ticker import PercentFormatter
    except ImportError as error:
        raise ValueError("--plot requires Matplotlib in the active Python environment") from error

    conditions = sorted({condition for condition, _, _ in curves})
    configs = sorted({(variant, threads) for _, variant, threads in curves})
    backend_styles = {
        "cpu": ("#006BA4", "-"),
        "cuda": ("#BD4A00", "--"),
        "openvino": ("#008060", "-."),
        "tensorrt": ("#7138A1", ":"),
    }
    known_styles = tuple(backend_styles.values())
    horizon_ms = max(points[-1][0] for points in curves.values()) / 1e6
    with matplotlib.rc_context({"svg.hashsalt": "nn-bot-delivery", "svg.fonttype": "none"}):
        fig = Figure(figsize=(4.5 * len(conditions), 3.8))
        FigureCanvasSVG(fig)
        axes = fig.subplots(1, len(conditions), sharex=True, sharey=True, squeeze=False)[0]
        for ax, condition in zip(axes, conditions, strict=True):
            for index, (variant, threads) in enumerate(configs):
                points = curves[condition, variant, threads]
                color, linestyle = backend_styles.get(variant, known_styles[index % len(known_styles)])
                ax.step(
                    [threshold / 1e6 for threshold, _, _ in points],
                    [received / source for _, received, source in points],
                    where="post", label=f"{variant} ({threads} threads)",
                    color=color, linestyle=linestyle, linewidth=1.8,
                )
            ax.axvline(deadline_ns / 1e6, color="#555555", linestyle="--", linewidth=1,
                       label=f"{deadline_ns / 1e6:g} ms deadline")
            ax.set(title=condition.capitalize(), xlabel="Delivery threshold (ms)",
                   xlim=(0, horizon_ms), ylim=(0, 1.02))
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(axis="y", alpha=0.25)
        axes[0].set_ylabel("Scored source frames delivered")
        fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
                   ncol=min(5, len(configs) + 1), frameon=False, fontsize=9)
        fig.tight_layout(rect=(0, 0.13, 1, 1))
        svg = StringIO()
        fig.savefig(svg, format="svg", metadata={"Date": None})
        path.write_text("\n".join(line.rstrip() for line in svg.getvalue().split("\n")), encoding="utf-8")


@contextmanager
def _stage_analysis(output):
    if output.exists():
        raise ValueError(f"{output}: analysis output already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "analysis"
        staged.mkdir()
        yield staged
        staged.rename(output)


def analyze_campaign(campaign, output, *, traces=None, plot=False):
    protocol = _read_json(campaign / "protocol.json")
    if traces is None and not (campaign / "trials.csv").is_file():
        traces = campaign
    if plot and traces is None:
        raise ValueError("--plot requires raw source and subscriber traces")
    runs = _read_trials(campaign, protocol)
    if protocol.get("configurations"):
        _validate_session(campaign, runs, protocol)
    calibration, holdout = protocol["calibration_rounds"], protocol["holdout_rounds"]
    selected = compare_selectors(runs, calibration, holdout)
    effects = compare_paired_rounds(
        runs, holdout, selected["lowest_host_p99"], selected["fewest_deadline_misses"],
        independent_holdout_blocks=protocol.get("independent_holdout_blocks"),
    )
    deadline_ns = round(protocol["deadline_ms"] * 1_000_000)
    if deadline_ns <= 0:
        raise ValueError("The protocol deadline must be positive")
    report = {
        "calibration_rounds": selected["calibration_rounds"],
        "holdout_rounds": selected["holdout_rounds"],
        "deadline_ns": deadline_ns,
        **effects,
    }

    curves = None
    if traces is not None:
        curves = _delivery_curves(
            [run for run in runs if run["round"] in holdout], traces, protocol, deadline_ns,
        )
    with _stage_analysis(output) as staged:
        (staged / "paired-effects.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        if curves is not None:
            with (staged / "delivery-curve.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(CURVE_FIELDS)
                for config, points in curves.items():
                    writer.writerows((*config, *point) for point in points)
        if plot:
            _write_curve_plot(staged / "delivery-curve.svg", curves, deadline_ns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path, help="Archived or raw replay campaign directory")
    parser.add_argument(
        "--independent-session", type=Path, action="append", default=[],
        help="Additional independent campaign with fresh calibration and matching settings (repeatable)",
    )
    parser.add_argument("--traces", type=Path, help="Raw replay directory for an archived campaign")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the analysis")
    parser.add_argument("--plot", action="store_true", help="Render the delivery curve with Matplotlib")
    args = parser.parse_args()
    if args.independent_session and (args.traces or args.plot):
        parser.error("--traces and --plot apply to single campaigns")
    try:
        if args.independent_session:
            report = compare_independent_sessions([args.campaign, *args.independent_session])
            data = json.dumps(report, indent=2, allow_nan=False) + "\n"
            with _stage_analysis(args.output) as staged:
                (staged / "session-effects.json").write_text(data, encoding="utf-8")
        else:
            analyze_campaign(args.campaign, args.output, traces=args.traces, plot=args.plot)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
