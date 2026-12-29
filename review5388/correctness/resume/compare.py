"""Compare complete per-update traces. The report records both possible alignments."""

import argparse
import json
from pathlib import Path


def ids(batch):
    return [row["index"] for row in batch]


def load_trace(case, stage, rank, length):
    path = case / f"{stage}.rank{rank}.jsonl"
    batches = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(batches) == length and all(batches), path
    return batches


def compare(case):
    result = json.loads((case / "settings.json").read_text())
    steps, stop = result["steps"], result["checkpoint"]
    remaining = steps - stop
    result["by_rank"] = []
    reference_ids = set()
    observed_ids = set()
    overlap = set()
    for rank in range(result["ranks"]):
        reference = load_trace(case, "reference", rank, steps)
        prefix = load_trace(case, "prefix", rank, stop)
        resumed = load_trace(case, "resumed", rank, remaining)
        assert reference[:stop] == prefix, f"Independent prefix differs on rank {rank}"
        expected = reference[stop:]
        detail = {
            "rank": rank,
            "prefix_matches": True,
            "expected_ids": list(map(ids, expected)),
            "observed_ids": list(map(ids, resumed)),
            "matches_next_batches": [x == y for x, y in zip(expected, resumed, strict=True)],
            "matches_opening_batches": resumed == reference[:remaining],
        }
        if (case / f"replay.rank{rank}.jsonl").is_file():
            replay = load_trace(case, "replay", rank, remaining)
            detail["replay_matches_next_batches"] = replay == expected
        result["by_rank"].append(detail)
        reference_ids.update(row["index"] for batch in reference for row in batch)
        local = {row["index"] for batch in prefix + resumed for row in batch}
        overlap.update(observed_ids & local)
        observed_ids.update(local)
    result["reference_distinct"] = len(reference_ids)
    result["interrupted_distinct"] = len(observed_ids)
    result["absent_by_end"] = sorted(reference_ids - observed_ids)
    result["cross_rank_overlap"] = sorted(overlap)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps({case.name: compare(case) for case in args.cases}, indent=2))
