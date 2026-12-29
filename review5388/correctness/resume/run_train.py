"""Run an uninterrupted reference, independent prefix, and fresh CLI resume."""

import argparse
import json
import os
import socket
import subprocess
import sys
from pathlib import Path


def run_case(root, out, ranks, workers, checkpoint, steps):
    out.mkdir(parents=True)
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        PYTHONUNBUFFERED="1",
    )
    if sys.platform == "darwin":
        env["GLOO_SOCKET_IFNAME"] = "lo0"
    flags = [
        f"--dataset.repo_id={root}",
        f"--dataset.root={root}",
        "--dataset.streaming=true",
        "--policy.type=act",
        "--policy.device=cpu",
        "--policy.pretrained_backbone_weights=null",
        "--policy.push_to_hub=false",
        "--policy.dim_model=32",
        "--policy.n_heads=4",
        "--policy.dim_feedforward=64",
        "--policy.n_encoder_layers=1",
        "--policy.n_decoder_layers=1",
        "--policy.n_vae_encoder_layers=1",
        "--policy.latent_dim=4",
        "--policy.chunk_size=100",
        "--policy.n_action_steps=100",
        "--batch_size=4",
        "--prefetch_factor=3",
        "--trackio.enable=false",
        f"--steps={steps}",
        "--log_freq=1",
        f"--save_freq={checkpoint}",
        "--seed=1000",
        "--env_eval_freq=0",
        f"--num_workers={workers}",
    ]
    config = out / "prefix" / "checkpoints" / f"{checkpoint:06d}" / "pretrained_model" / "train_config.json"
    settings = {
        "ranks": ranks,
        "workers": workers,
        "checkpoint": checkpoint,
        "steps": steps,
        "fixture": root.name,
    }
    (out / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    for stage in ("reference", "prefix", "resumed"):
        command = [sys.executable]
        if ranks > 1:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            command += [
                "-m",
                "torch.distributed.run",
                "--nnodes=1",
                f"--nproc-per-node={ranks}",
                "--rdzv-backend=static",
                "--master-addr=127.0.0.1",
                f"--master-port={port}",
            ]
        command.append(str(Path(__file__).with_name("trace.py")))
        if stage == "resumed":
            assert config.is_file(), config
            command += ["--resume=true", f"--config_path={config}"]
        else:
            command += flags
        command.append(f"--output_dir={out / stage}")
        env["RESUME_TRACE"] = str(out / stage)
        env["STOP_AFTER_CHECKPOINT"] = str(checkpoint if stage == "prefix" else 0)
        print(out.name, stage, flush=True)
        with (out / f"{stage}.log").open("w") as log:
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=360)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--ranks", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--checkpoint", type=int, default=3)
    parser.add_argument("--steps", type=int, default=8)
    args = parser.parse_args()
    run_case(args.root.resolve(), args.out.resolve(), args.ranks, args.workers, args.checkpoint, args.steps)
