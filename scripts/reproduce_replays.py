"""Rebuild the held-out studies from archived traces, without ROS, models or a GPU."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

from ab.bot.replay_analysis import read_trials
from ab.bot.replay_io import read_json, save_svg, staged_directory, write_csv
from scripts.archive_replay import archive_replay
from scripts.replay_traces import restore_traces


STATS = Path(__file__).resolve().parents[1] / "stats"
STUDIES = (
    STATS / "AirNet/four-backend-delivery",
    STATS / "BagNet/three-backend-delivery",
    STATS / "BagNet/tf32-off-delivery",
)


def _holdout(output):
    protocol = read_json(output / "protocol.json")
    rows = read_trials(output, protocol)
    return protocol["deadline_ms"], [r for r in rows if r["round"] in protocol["holdout_rounds"]]


def _held_out_summary(output):
    deadline, rows = _holdout(output)
    effects = read_json(output / "analysis/paired-effects.json")
    fast = [r for r in rows if max(r["host_p99_ms"], r["consumer_p99_ms"]) <= deadline]
    # Strictly below 99% on-time delivery, using the full source denominator.
    flagged = sum(100 * r["deadline_misses"] > r["frames"] for r in fast)
    return {
        "campaign": output.name,
        "held_out_trials": len(rows),
        "frames": sum(r["frames"] for r in rows),
        "deadline_ms": deadline,
        "both_p99_within_deadline": len(fast),
        "of_these_below_99_percent_on_time": flagged,
        "max_scheduling_lateness_ms": max(float(r["scored_max_scheduling_lateness_ms"]) for r in rows),
        "min_tracking_fraction": min(float(r["tracking_fraction"]) for r in rows if r["condition"] == "tracking"),
        "inference_choice": effects["inference_choice"]["variant"],
        "deadline_choice": effects["deadline_choice"]["variant"],
        "tracking_difference_pp": effects["by_condition"]["tracking"]["pooled_deadline_miss_difference_pp"],
    }


def _study_figure(root):
    """Plot all held-out trials from the three fixed studies on common axes."""
    import numpy as np
    from matplotlib.figure import Figure
    from matplotlib.ticker import FixedLocator, ScalarFormatter

    labels = ("AirNet  /  vtest", "BagNet  /  street", "BagNet  /  street, TF32 off")
    fig = Figure(figsize=(10.5, 4.3))
    axes = fig.subplots(1, 3, sharey=True)
    for ax, study, label in zip(axes, STUDIES, labels, strict=True):
        deadline, rows = _holdout(root / study.name)
        if deadline != 33 or any(r["frames"] != 240 for r in rows):
            raise ValueError("The study figure requires 240 frames and a 33 ms deadline")
        latency = np.array([r["consumer_p99_ms"] for r in rows])
        misses = np.array([r["deadline_misses"] for r in rows])
        below_target = misses > 2.4
        ax.set_yscale("symlog", linthresh=3)
        ax.set(xlim=(-1, 35), ylim=(-0.4, 260), xticks=[0, 10, 20, 33])
        ax.yaxis.set_major_locator(FixedLocator([0, 1, 2, 3, 5, 10, 20, 50, 100, 200]))
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.grid(axis="y", color="#e5e9ec", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.axhline(2.4, color="#ab4710", linestyle="--", linewidth=1)
        ax.axvline(33, color="#435567", linestyle="--", linewidth=1)
        for mask, color, marker in ((~below_target, "#096c88", "o"), (below_target, "#b6430c", "D")):
            ax.scatter(latency[mask], misses[mask], color=color, marker=marker, s=35,
                       alpha=0.75, edgecolors="white", linewidths=0.5)
        ax.set_title(label, fontsize=11, weight="bold", loc="left", pad=28)
        ax.text(0, 1.04, f"{below_target.sum()} of {len(rows)} trials below 99% on time",
                transform=ax.transAxes, fontsize=9, color="#744016")
        ax.tick_params(labelsize=9, length=0, pad=5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Deadline misses per 240 source frames", labelpad=9)
    fig.supxlabel("Subscriber p99 among received results (ms)", fontsize=10, y=0.04)
    fig.subplots_adjust(left=0.08, bottom=0.17, top=0.83, right=0.98, wspace=0.13)
    save_svg(fig, root / "held-out-trials.svg", "nn-bot-trials")


def reproduce(archive, output, *, plot=False):
    """Recompute every trial, including calibration, before checking the saved tables."""
    with TemporaryDirectory() as temp:
        replay = Path(temp) / "replay"
        restore_traces(archive, replay)
        if not read_json(replay / "protocol.json")["holdout_rounds"]:
            raise ValueError(f"{archive}: no held-out rounds")
        if not (replay.parent / "gpu-state.jsonl").is_file():
            raise ValueError(f"{archive}: missing GPU monitor log for controlled study")
        trials, samples = archive_replay(replay, output, plot=plot)
    for name in ("trials.csv", "analysis/paired-effects.json", "analysis/delivery-curve.csv"):
        if (archive / name).read_bytes() != (output / name).read_bytes():
            raise ValueError(f"{archive}: regenerated {name} differs from archive")
    summary = _held_out_summary(output)
    print(f"{trials:6}  {summary['held_out_trials']:8}  {samples:11}  {archive.name}")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, nargs="*", default=STUDIES,
                        help="Monitored campaign archives with traces (default: the three bundled studies)")
    parser.add_argument("--output", type=Path, required=True, help="New directory for regenerated results")
    parser.add_argument("--plot", action="store_true", help="Render delivery curves with Matplotlib")
    args = parser.parse_args(argv)
    try:
        with staged_directory(args.output) as staged:
            print("Trials  Held out  GPU samples  Verified campaign")
            rows = [reproduce(path, staged / path.resolve().name, plot=args.plot) for path in args.archives]
            write_csv(staged / "summary.csv", rows)
            if args.plot and tuple(args.archives) == STUDIES:
                _study_figure(staged)
        print(f"\nSummary saved to {args.output / 'summary.csv'}")
    except (OSError, KeyError, ValueError, TypeError, BadZipFile) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
