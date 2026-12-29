"""Audit one finite ACT stream per rank using review5388/correctness/fixture.py data."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from lerobot.configs.default import DatasetConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.factory import make_dataset
from lerobot.policies.act.configuration_act import ACTConfig

BATCH_SIZE = 4
RANKS = 2
WORKERS = 2
HORIZON = 100
SEED = 1000


def collate_with_worker(samples):
    return torch.utils.data.get_worker_info().id, torch.utils.data.default_collate(samples)


def read_rank(root, rank):
    cfg = TrainPipelineConfig(
        dataset=DatasetConfig(repo_id="fixture/stream5388", root=str(root), streaming=True),
        policy=ACTConfig(
            device="cpu",
            pretrained_backbone_weights=None,
            push_to_hub=False,
            chunk_size=HORIZON,
            n_action_steps=HORIZON,
        ),
        num_workers=WORKERS,
        batch_size=BATCH_SIZE,
        prefetch_factor=3,
        seed=SEED,
    )
    dataset = make_dataset(cfg)
    dataset.set_data_parallel_shard(rank, RANKS)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        prefetch_factor=cfg.prefetch_factor,
        persistent_workers=cfg.persistent_workers,
        multiprocessing_context=cfg.dataloader_multiprocessing_context,
        generator=torch.Generator().manual_seed(cfg.seed),
        drop_last=False,
        collate_fn=collate_with_worker,
    )


class Reference:
    """Verify target windows against Parquet and RGB against complete FFmpeg decodes."""

    def __init__(self, root):
        episodes = json.loads((root / "oracle/episodes.json").read_text())
        info = json.loads((root / "meta/info.json").read_text())
        self.cameras = [key for key, feature in info["features"].items() if feature["dtype"] == "video"]
        self.rows = [row for row in episodes for _ in range(row["length"])]
        data = pq.read_table(sorted(str(path) for path in root.glob("data/*/*.parquet"))).sort_by("index")
        self.actions = np.stack(data["action"].to_numpy())
        self.states = np.stack(data["observation.state"].to_numpy())
        self.rgb = {path.stem: np.load(path, mmap_mode="r") for path in (root / "oracle").glob("*.npy")}
        self.fps = info["fps"]
        self.max_error = 0

    def check(self, batch, pos, index):
        row = self.rows[index]
        frame = index - row["dataset_from_index"]
        assert int(batch["episode_index"][pos]) == row["episode_index"], index
        assert int(batch["frame_index"][pos]) == frame, index
        requested = index + np.arange(HORIZON)
        clipped = np.minimum(requested, row["dataset_to_index"] - 1)
        np.testing.assert_array_equal(batch["action"][pos].numpy(), self.actions[clipped])
        np.testing.assert_array_equal(batch["action_is_pad"][pos].numpy(), requested != clipped)
        np.testing.assert_array_equal(batch["observation.state"][pos].numpy(), self.states[index])
        for number, camera in enumerate(self.cameras):
            file_index = row[f"videos/{camera}/file_index"]
            start = round(row[f"videos/{camera}/from_timestamp"] * self.fps)
            expected = self.rgb[f"{file_index:03}-{number}"][start + frame]
            actual = batch[camera][pos].numpy().transpose(1, 2, 0)
            assert actual.shape == expected.shape and actual.dtype == expected.dtype, (index, camera)
            error = int(np.abs(actual.astype(np.int16) - expected).max())
            self.max_error = max(self.max_error, error)
            assert error <= 4, (index, camera, error)


def audit(root, destination):
    reference = Reference(root)
    ranks = []
    rank_ids = []
    for rank in range(RANKS):
        batches = []
        ids = []
        worker_counts = Counter()
        for step, (worker, batch) in enumerate(read_rank(root, rank), start=1):
            indices = batch["index"].tolist()
            for pos, index in enumerate(indices):
                reference.check(batch, pos, index)
            worker_counts[worker] += len(indices)
            ids.extend(indices)
            batches.append({"step": step, "worker": worker, "ids": indices})
        partial = [batch for batch in batches if len(batch["ids"]) < BATCH_SIZE]
        summary = {
            "rank": rank,
            "count": len(ids),
            "unique": len(set(ids)),
            "worker_counts": dict(worker_counts),
            "batch_count": len(batches),
            "partial_batches": partial,
        }
        print(json.dumps(summary), flush=True)
        ranks.append({**summary, "batches": batches})
        rank_ids.append(set(ids))
    expected = set(range(len(reference.rows)))
    union = rank_ids[0] | rank_ids[1]
    result = {
        "fixture": root.name,
        "horizon": HORIZON,
        "batch_size": BATCH_SIZE,
        "seed": SEED,
        "workers_per_rank": WORKERS,
        "expected": len(expected),
        "observed_unique": len(union),
        "cross_rank_intersection": sorted(rank_ids[0] & rank_ids[1]),
        "missing": sorted(expected - union),
        "unexpected": sorted(union - expected),
        "duplicate_count": sum(rank["count"] for rank in ranks) - len(union),
        "camera_frames_checked": sum(rank["count"] for rank in ranks) * len(reference.cameras),
        "max_pixel_error": reference.max_error,
    }
    print(json.dumps(result), flush=True)
    (destination / f"{root.name}.json").write_text(json.dumps({**result, "ranks": ranks}, indent=2))
    if (
        union != expected
        or result["duplicate_count"]
        or any(len(r["worker_counts"]) != WORKERS for r in ranks)
    ):
        raise SystemExit("Incorrect coverage or worker count")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=Path("finite-results"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for fixture_root in args.roots:
        audit(fixture_root.resolve(), args.output)
