from collections import Counter
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

pytest.importorskip("cv2")
pytest.importorskip("onnxruntime")

from ab.bot.frame_trace import frame_delivery_latencies_ns, summarize_frames
from scripts.analyze_frame_loss import DEADLINE, probe_indices

STUDY = Path(__file__).resolve().parents[1] / "stats/BagNet/frame-loss"


def test_probe_indices_require_measured_pause_and_nonoverlapping_windows():
    source = [{"frame_key": ["video", i * 50_000_000]} for i in range(64)]
    probes = [(i, i, i + 110_000_000) for i in range(0, 3_200_000_000, 200_000_000)]
    assert probe_indices(source, probes, 110) == {i for i in range(64) if i % 4}
    with pytest.raises(ValueError, match="timing"):
        probe_indices(source, probes, 111)
    with pytest.raises(ValueError, match="disjoint"):
        probe_indices(source, probes[:-1], 110)


def test_archived_loss_counts_from_original_frame_keys():
    with (STUDY / "trials.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    schedule = json.loads((STUDY / "protocol.json").read_bytes())["schedule"]
    assert len(rows) == len(schedule) == 8
    patterns = Counter()
    with ZipFile(STUDY / "traces.zip") as bundle:
        for row, (number, depth, pause) in zip(rows, schedule, strict=True):
            assert [int(row[k]) for k in ("round", "depth", "pause_ms")] == [number, depth, pause]
            trial = f"round-{number}-idle-q{depth}-p{pause}"

            def trace(name):
                return list(map(json.loads, bundle.read(f"{trial}/{name}.jsonl").splitlines()))

            source = trace("source")
            assert [r["frame_number"] for r in source] == list(range(1, 481))
            scored = source[120:360]
            probes = json.loads(bundle.read(f"{trial}/probes.json"))
            indices = probe_indices(scored, probes, pause)
            during = {i for i, frame in enumerate(scored)
                      if any(start <= frame["frame_key"][1] <= end for _, start, end in probes)}
            assert during == (indices if pause else set())
            subscriber, inference = trace("subscriber"), trace("inference")
            full = summarize_frames(scored, subscriber, DEADLINE, inference_rows=inference)
            window = [scored[i] for i in sorted(indices)]
            post = summarize_frames(window, subscriber, DEADLINE)
            if pause:
                times = frame_delivery_latencies_ns(window, subscriber)
                outcomes = ["M" if t is None else "L" if t > DEADLINE else "O" for t in times]
                for i in range(0, len(outcomes), 3):
                    patterns[depth, "".join(outcomes[i:i + 3])] += 1
            for key, count in full["inference_stages"].items():
                if key.startswith("missing_"):
                    assert int(row[key]) == count
            for prefix, summary in (("", full), ("post_", post)):
                assert int(row[prefix + "frames"]) == summary["source_frames"]
                assert int(row[prefix + "late"]) == summary["late_received_frames"]
                assert int(row[prefix + "misses"]) == summary["deadline_missed_frames"]
            assert int(row["post_missing"]) == post["missing_frames"]
    assert patterns[1, "MMO"] == 30
    assert patterns[5, "LLO"] == 26
