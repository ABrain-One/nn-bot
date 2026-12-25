"""Report held-out paired effects and delivery curves for a replay campaign."""

import argparse
from bisect import bisect_right
from collections import defaultdict
import csv
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .frame_trace import frame_delivery_latencies_ns, read_observations
from .replay_effects import compare_paired_rounds
from .replay_selection import compare_selectors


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


def _delivery_curves(runs, traces, protocol, deadline_ns):
    first, last = protocol["scored_source_frames"]
    total = protocol["total_source_frames"]
    if not 1 <= first <= last <= total:
        raise ValueError("Invalid source scoring window in protocol.json")
    trace_protocol = traces / "protocol.json"
    if trace_protocol.is_file():
        recorded = _read_json(trace_protocol)
        for field in ("scored_source_frames", "total_source_frames", "deadline_ms", "model", "video"):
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


def analyze_campaign(campaign, output, *, traces=None, plot=False):
    if output.exists():
        raise ValueError(f"{output}: analysis output already exists")
    protocol = _read_json(campaign / "protocol.json")
    if traces is None and not (campaign / "trials.csv").is_file():
        traces = campaign
    if plot and traces is None:
        raise ValueError("--plot requires raw source and subscriber traces")
    runs = _read_trials(campaign, protocol)
    calibration, holdout = protocol["calibration_rounds"], protocol["holdout_rounds"]
    selected = compare_selectors(runs, calibration, holdout)
    effects = compare_paired_rounds(
        runs, holdout, selected["lowest_host_p99"], selected["fewest_deadline_misses"],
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
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "analysis"
        staged.mkdir()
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
        staged.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path, help="Archived or raw replay campaign directory")
    parser.add_argument("--traces", type=Path, help="Raw replay directory for an archived campaign")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the analysis")
    parser.add_argument("--plot", action="store_true", help="Render the delivery curve with Matplotlib")
    args = parser.parse_args()
    try:
        analyze_campaign(args.campaign, args.output, traces=args.traces, plot=args.plot)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
