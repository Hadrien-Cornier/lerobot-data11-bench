"""Audit a streaming iterator after a disk checkpoint in a fresh Python process.

Run with Python from the test environment and the target source on PYTHONPATH:
    python direct_reader.py fixture reader-results
Use a new output directory. Each replay reads only checkpoints from this run.
"""

import argparse
import hashlib
import json
import multiprocessing
import os
import pickle
import sys
import traceback
from collections import Counter
from pathlib import Path

SEED = 1000
POOL_SIZE = 2
EARLY = 3
CAMERAS = ("observation.images.front", "observation.images.left_wrist", "observation.images.right_wrist")


def digest(value):
    """Include dtype and shape so that even a reshape changes the digest."""
    import numpy as np

    array = np.asarray(value)
    header = json.dumps([array.dtype.str, array.shape]).encode()
    return hashlib.sha256(header + array.tobytes(order="C")).hexdigest()


def describe(sample, mode):
    fields = (*CAMERAS, "observation.state", "action")
    if mode == "act100":
        fields += ("action_is_pad",)
    return {
        "index": int(sample["index"]),
        "episode": int(sample["episode_index"]),
        "frame": int(sample["frame_index"]),
        **{key: digest(sample[key]) for key in fields},
    }


def collect(root, out, mode, checkpoint):
    """Write observed samples before classifying a possible end-of-pass exception."""
    import datasets
    import lerobot.datasets.streaming_dataset as streaming
    import torch

    torch.set_num_threads(1)
    info = json.loads((root / "meta/info.json").read_text())
    deltas = None
    if mode == "act100":
        deltas = {"action": [offset / info["fps"] for offset in range(100)]}
    reader = streaming.StreamingLeRobotDataset(
        str(root),
        root=root,
        seed=SEED,
        shuffle=True,
        episode_pool_size=POOL_SIZE,
        delta_timestamps=deltas,
        return_uint8=True,
        tolerance_s=0.001,
    )
    label = f"{mode}-{checkpoint or 'reference'}"
    status = {
        "pid": os.getpid(),
        "python": sys.version,
        "torch": torch.__version__,
        "datasets": datasets.__version__,
        "datasets_path": datasets.__file__,
        "reader_path": streaming.__file__,
        "checkpoints": [],
        "consumed": 0,
        "error": None,
    }
    episodes = set()
    with (out / f"{label}.jsonl").open("w") as trace:
        try:
            if checkpoint:
                # The parent creates a private directory and writes the reference pass first.
                with (out / f"{mode}-{checkpoint}.pkl").open("rb") as stream:
                    reader.load_state_dict(pickle.load(stream))
            for position, sample in enumerate(reader, 1):
                row = describe(sample, mode)
                print(json.dumps(row), file=trace)
                status["consumed"] = position
                if checkpoint:
                    continue
                episodes.add(row["episode"])
                # Three distinct episodes imply that the first two-episode pool has turned over.
                after_pool = (
                    len(episodes) > POOL_SIZE and position > EARLY and len(status["checkpoints"]) == 1
                )
                if position == EARLY or after_pool:
                    with (out / f"{mode}-{position}.pkl").open("wb") as stream:
                        pickle.dump(reader.state_dict(), stream)
                    status["checkpoints"].append(position)
        except (ValueError, KeyError, TypeError, RuntimeError, OSError, IndexError) as exc:
            status["error"] = f"{type(exc).__name__}: {exc}"
            status["traceback"] = traceback.format_exc()
    (out / f"{label}.json").write_text(json.dumps(status, indent=2) + "\n")


def run(root, out, mode, checkpoint=None):
    process = multiprocessing.get_context("spawn").Process(target=collect, args=(root, out, mode, checkpoint))
    process.start()
    process.join(240)
    if process.is_alive():
        process.kill()
        process.join()
        raise TimeoutError(f"{mode} checkpoint={checkpoint}")
    if process.exitcode:
        raise RuntimeError(f"{mode} checkpoint={checkpoint} exit code {process.exitcode}")
    label = f"{mode}-{checkpoint or 'reference'}"
    status = json.loads((out / f"{label}.json").read_text())
    rows = [json.loads(line) for line in (out / f"{label}.jsonl").read_text().splitlines()]
    return status, rows


def compare(reference, replay, error):
    expected_ids = Counter(row["index"] for row in reference)
    actual_ids = Counter(row["index"] for row in replay)
    differences = Counter()
    first = None
    for position, (expected, actual) in enumerate(zip(reference, replay), 1):
        changed = [key for key, value in expected.items() if actual[key] != value]
        differences.update(changed)
        if changed and first is None:
            first = {
                "offset_from_checkpoint": position,
                "expected": expected["index"],
                "actual": actual["index"],
                "fields": changed,
            }
    return {
        "expected": len(reference),
        "observed": len(replay),
        "missing": (expected_ids - actual_ids).total(),
        "extra": (actual_ids - expected_ids).total(),
        "mismatches_by_field": dict(differences),
        "first_difference": first,
        "exact_suffix": replay == reference,
        "error": error,
        "passed": replay == reference and error is None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.fixture.resolve()
    out = args.output.resolve()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_DATASETS_DISABLE_PROGRESS_BARS="1")
    total = json.loads((root / "meta/info.json").read_text())["total_frames"]
    summary = {"seed": SEED, "pool": POOL_SIZE, "frames": total, "modes": {}}
    success = True
    for mode in ("grouped", "act100"):
        status, rows = run(root, out, mode)
        complete = sorted(row["index"] for row in rows) == list(range(total))
        valid = not status["error"] and complete and len(status["checkpoints"]) == 2
        report = {"reference_ok": valid, "reference_error": status["error"], "replays": {}}
        summary["modes"][mode] = report
        success &= valid
        print(mode, "reference", len(rows), status["checkpoints"], status["error"], flush=True)
        if valid:
            for checkpoint in status["checkpoints"]:
                result, replay = run(root, out, mode, checkpoint)
                comparison = compare(rows[checkpoint:], replay, result["error"])
                report["replays"][checkpoint] = comparison
                success &= comparison["passed"]
                print(mode, checkpoint, comparison, flush=True)
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
