"""Diagnostic only. Consume completed batches again before the first resumed update."""

import json
import os
import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    from lerobot.scripts import lerobot_train as trainer

    case = Path(sys.argv[1]).resolve()
    settings = json.loads((case / "settings.json").read_text())
    checkpoint = case / "prefix/checkpoints" / f"{settings['checkpoint']:06d}"
    metadata = json.loads((checkpoint / "training_state/training_step.json").read_text())
    assert metadata["dp_world_size"] == int(os.environ.get("WORLD_SIZE", "1"))
    original = trainer._iter_training_batches

    def replay(loader):
        batches = original(loader)
        for _ in range(metadata["step"]):
            next(batches)
        yield from batches

    trainer._iter_training_batches = replay
    os.environ["RESUME_TRACE"] = str(case / "replay")
    sys.argv = [
        "lerobot-train",
        "--resume=true",
        f"--config_path={checkpoint / 'pretrained_model/train_config.json'}",
        f"--output_dir={case / 'replay'}",
    ]
    runpy.run_path(str(Path(__file__).with_name("trace.py")), run_name="__main__")
