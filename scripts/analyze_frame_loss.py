"""Recompute loss stages and outcomes for the three source frames after each probe."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from ab.bot.frame_trace import read_observations, summarize_frames
from ab.bot.replay_benchmark import score_run
from ab.bot.replay_io import read_json, staged_directory, write_csv, write_json
from scripts.frame_loss import CELLS

DEADLINE = 33_000_000


def probe_indices(source, probes, pause):
    """Match control and stall windows by source order, even when frames are missing."""
    positions = {row["frame_key"][1]: i for i, row in enumerate(source)}
    if len(positions) != len(source) or list(positions) != sorted(positions):
        raise ValueError("Expected strictly increasing source stamps")
    offsets = set()
    previous_end = 0
    for stamp, start, end in probes:
        if stamp not in positions or not previous_end <= stamp <= start <= end or end - start < pause * 1_000_000:
            raise ValueError("Invalid probe timing")
        previous_end = end
        index = positions[stamp]
        offsets.update(range(index + 1, index + 4))
    if len(probes) != 16 or len(offsets) != 48 or not offsets.issubset(range(len(source))):
        raise ValueError("Expected 16 disjoint three-frame windows within scored frames")
    return offsets


def analyze(run, number, depth, pause, bundle):
    record = score_run(run, number, "idle", "cpu", 4, variant=f"q{depth}-p{pause}",
                       first_scored_frame=121, verify_only=True)
    report, = run.glob("*/robot_*.json")
    if record != read_json(run / "result.json") or read_json(report)["image_subscription_queue_depth"] != depth:
        raise ValueError(f"{run}: inconsistent trial result or queue depth")
    probes = [list(map(int, line.split()[1:])) for line in (run / "inference.log").read_text().splitlines()
              if line.startswith("PROBE ")]
    source = list(read_observations(run / "source.jsonl"))[120:360]
    indices = probe_indices(source, probes, pause)
    window = [source[i] for i in sorted(indices)]
    subset = summarize_frames(window, read_observations(run / "subscriber.jsonl"), DEADLINE,
                              inference_rows=read_observations(run / "inference.jsonl"))
    for name in ("source.jsonl", "inference.jsonl", "subscriber.jsonl", "result.json"):
        bundle.writestr(ZipInfo(f"{run.name}/{name}"), (run / name).read_bytes(), compress_type=ZIP_DEFLATED)
    bundle.writestr(ZipInfo(f"{run.name}/probes.json"), json.dumps(probes), compress_type=ZIP_DEFLATED)
    return {
        "round": number, "depth": depth, "pause_ms": pause, "frames": len(source),
        **{k: v for k, v in record["stages"].items() if k.startswith("missing_")},
        "late": record["late"], "misses": record["deadline_misses"],
        "post_frames": len(window), "post_missing": subset["missing_frames"],
        "post_late": subset["late_received_frames"], "post_misses": subset["deadline_missed_frames"],
        "max_pause_ms": max(end - start for _, start, end in probes) / 1e6,
        "max_source_lateness_ms": max(r["scheduled_lateness_ns"] for r in source) / 1e6,
    }


def archive(raw, output):
    protocol = read_json(raw / "protocol.json")
    expected = [[i, d, p] for i, cells in enumerate((CELLS, CELLS[::-1]), 1) for d, p in cells]
    if protocol["schedule"] != expected:
        raise ValueError("Unexpected trial sequence")
    with staged_directory(output, source=raw) as folder:
        with ZipFile(folder / "traces.zip", "x") as bundle:
            rows = [analyze(raw / f"round-{n}-idle-q{d}-p{p}", n, d, p, bundle) for n, d, p in expected]
        write_csv(folder / "trials.csv", rows)
        write_json(folder / "protocol.json", protocol)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    archive(args.raw, args.output)
