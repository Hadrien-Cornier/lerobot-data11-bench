"""Observe the unmodified LeRobot training loop in each torchrun process."""

import hashlib
import json
import os
from pathlib import Path


def fingerprint(tensor):
    value = tensor.detach().cpu().contiguous().numpy()
    digest = hashlib.sha256()
    digest.update(str((value.shape, value.dtype.str)).encode())
    digest.update(value.tobytes())
    return digest.hexdigest()


def capture(batch):
    cameras = sorted(
        key for key in batch if key.startswith("observation.images.") and not key.endswith("_is_pad")
    )
    masks = sorted(key for key in batch if key.endswith("_is_pad") or key.startswith("pad."))
    assert len(cameras) == 3 and masks and batch["action"].shape[1] == 100, list(batch)
    rows = []
    for i in range(len(batch["index"])):
        row = {key: int(batch[key][i]) for key in ("index", "episode_index", "frame_index")}
        for key in (*cameras, "observation.state", "action", *masks):
            row[key] = fingerprint(batch[key][i])
        rows.append(row)
    return rows


if __name__ == "__main__":
    from lerobot.scripts import lerobot_train as trainer

    rank = int(os.environ.get("RANK", "0"))
    trace = Path(os.environ["RESUME_TRACE"] + f".rank{rank}.jsonl")
    stop = int(os.environ.get("STOP_AFTER_CHECKPOINT", "0"))
    preprocess = trainer._preprocess_dataset_batch
    update = trainer.update_policy
    save = trainer.save_checkpoint
    pending = []

    def preprocess_with_trace(batch, *args, **kwargs):
        pending[:] = capture(batch)
        return preprocess(batch, *args, **kwargs)

    def update_with_trace(*args, **kwargs):
        result = update(*args, **kwargs)
        with trace.open("a") as stream:
            print(json.dumps(pending, separators=(",", ":")), file=stream)
        return result

    def save_and_stop(**kwargs):
        save(**kwargs)
        if kwargs["step"] == stop:
            kwargs["accelerator"].wait_for_everyone()
            print(f"Rank {rank} stopped after checkpoint {stop}", flush=True)
            raise SystemExit(0)

    trainer._preprocess_dataset_batch = preprocess_with_trace
    trainer.update_policy = update_with_trace
    if stop:
        trainer.save_checkpoint = save_and_stop
    trainer.main()
