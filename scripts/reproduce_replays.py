"""Rebuild the held-out studies from archived traces, without ROS, models or a GPU."""

import argparse
import csv
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

from scripts.archive_replay import archive_replay
from scripts.replay_traces import restore_traces


STATS = Path(__file__).resolve().parents[1] / "stats"
STUDIES = (
    STATS / "AirNet/four-backend-delivery",
    STATS / "BagNet/three-backend-delivery",
    STATS / "BagNet/tf32-off-delivery",
)


def _read_json(path):
    return json.loads(path.read_bytes())


def _holdout(output, protocol):
    with (output / "trials.csv").open(newline="", encoding="utf-8") as stream:
        return [r for r in csv.DictReader(stream) if int(r["round"]) in protocol["holdout_rounds"]]


def _held_out_summary(output):
    protocol = _read_json(output / "protocol.json")
    choices = _read_json(output / "comparison.json")
    tracking = _read_json(output / "analysis/paired-effects.json")["by_condition"]["tracking"]
    deadline = protocol["deadline_ms"]
    rows = _holdout(output, protocol)
    fast = [r for r in rows if max(float(r["host_p99_ms"]), float(r["consumer_p99_ms"])) <= deadline]
    # Strictly below 99% on-time delivery, using the full source denominator.
    flagged = [r for r in fast if 100 * int(r["deadline_misses"]) > int(r["frames"])]
    return {
        "campaign": output.name,
        "held_out_trials": len(rows),
        "frames": sum(int(r["frames"]) for r in rows),
        "deadline_ms": deadline,
        "both_p99_within_deadline": len(fast),
        "of_these_below_99_percent_on_time": len(flagged),
        "max_scheduling_lateness_ms": max(float(r["scored_max_scheduling_lateness_ms"]) for r in rows),
        "min_tracking_fraction": min(float(r["tracking_fraction"]) for r in rows if r["condition"] == "tracking"),
        "inference_choice": choices["lowest_host_p99"]["variant"],
        "deadline_choice": choices["fewest_deadline_misses"]["variant"],
        "tracking_difference_pp": tracking["pooled_deadline_miss_difference_pp"],
    }


def _study_figure(root):
    """Plot all held-out trials from the three fixed studies on common axes."""
    import matplotlib
    from matplotlib.figure import Figure
    from matplotlib.ticker import FixedLocator, ScalarFormatter

    labels = ("AirNet  /  vtest", "BagNet  /  street", "BagNet  /  street, TF32 off")
    fig = Figure(figsize=(10.5, 4.3))
    axes = fig.subplots(1, 3, sharey=True)
    for ax, study, label in zip(axes, STUDIES, labels, strict=True):
        output = root / study.name
        protocol = _read_json(output / "protocol.json")
        rows = _holdout(output, protocol)
        if protocol["deadline_ms"] != 33 or any(int(r["frames"]) != 240 for r in rows):
            raise ValueError("The study figure requires 240 frames and a 33 ms deadline")
        misses = [int(r["deadline_misses"]) for r in rows]
        ax.set_yscale("symlog", linthresh=3)
        ax.set(xlim=(-1, 35), ylim=(-0.4, 260), xticks=[0, 10, 20, 33])
        ax.yaxis.set_major_locator(FixedLocator([0, 1, 2, 3, 5, 10, 20, 50, 100, 200]))
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.grid(axis="y", color="#e5e9ec", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.axhline(2.4, color="#ab4710", linestyle="--", linewidth=1)
        ax.axvline(33, color="#435567", linestyle="--", linewidth=1)
        for high, color, marker in ((False, "#096c88", "o"), (True, "#b6430c", "D")):
            xs = [float(r["consumer_p99_ms"]) for r, m in zip(rows, misses) if (m > 2.4) == high]
            ys = [m for m in misses if (m > 2.4) == high]
            ax.scatter(xs, ys, color=color, marker=marker, s=35, alpha=0.75, edgecolors="white", linewidths=0.5)
        ax.set_title(label, fontsize=11, weight="bold", loc="left", pad=28)
        ax.text(0, 1.04, f"{sum(m > 2.4 for m in misses)} of {len(rows)} trials below 99% on time",
                transform=ax.transAxes, fontsize=9, color="#744016")
        ax.tick_params(labelsize=9, length=0, pad=5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Deadline misses per 240 source frames", labelpad=9)
    fig.supxlabel("Subscriber p99 among received results (ms)", fontsize=10, y=0.04)
    fig.subplots_adjust(left=0.08, bottom=0.17, top=0.83, right=0.98, wspace=0.13)
    svg = StringIO()
    with matplotlib.rc_context({"svg.hashsalt": "nn-bot-trials", "svg.fonttype": "none"}):
        fig.savefig(svg, format="svg", metadata={"Date": None})
    (root / "held-out-trials.svg").write_text(
        "\n".join(line.rstrip() for line in svg.getvalue().split("\n")), encoding="utf-8",
    )


def reproduce(archive, output, *, plot=False):
    """Recompute every trial, including calibration, before checking the saved tables."""
    with TemporaryDirectory() as temp:
        replay = Path(temp) / "replay"
        restore_traces(archive, replay)
        if not _read_json(replay / "protocol.json")["holdout_rounds"]:
            raise ValueError(f"{archive}: no held-out rounds")
        if not (replay.parent / "gpu-state.jsonl").is_file():
            raise ValueError(f"{archive}: missing GPU monitor log for controlled study")
        trials, samples = archive_replay(replay, output, plot=plot)
    for name in ("trials.csv", "analysis/paired-effects.json", "analysis/delivery-curve.csv"):
        if (archive / name).read_bytes() != (output / name).read_bytes():
            raise ValueError(f"{archive}: regenerated {name} differs from archive")
    print(f"{archive.name} verified {trials} trials and {samples} GPU samples")
    return _held_out_summary(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, nargs="*", default=STUDIES,
                        help="Monitored campaign archives with traces (default: the three bundled studies)")
    parser.add_argument("--output", type=Path, required=True, help="New directory for regenerated results")
    parser.add_argument("--plot", action="store_true", help="Render delivery curves with Matplotlib")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Choose a new output directory")
    try:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=args.output.parent) as temp:
            staged = Path(temp) / "studies"
            rows = [reproduce(archive, staged / archive.resolve().name, plot=args.plot)
                    for archive in args.archives]
            with (staged / "summary.csv").open("x", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            if args.plot and tuple(args.archives) == STUDIES:
                _study_figure(staged)
            staged.rename(args.output)
    except (OSError, KeyError, ValueError, TypeError, BadZipFile) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
