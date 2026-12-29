# Does streaming training resume at the next batch?

On [LeRobot #5388 at fde93984](https://github.com/huggingface/lerobot/pull/5388), the reader restored all four tested sequences in fresh processes. The ACT trainer restored step 3 and restarted each rank's data pass. After eight updates the interrupted job saw **40 distinct samples out of 64**. Its uninterrupted control saw 64. On [main at d7645932](https://github.com/huggingface/lerobot/commit/d7645932e3f6d4f21787c1a3ae95d8bf98ac362e), both jobs saw 64 and each rank reproduced its next five batches exactly.

The draft [warns about the restart](https://github.com/lhoestq/lerobot/blob/fde93984c6a93079633bc5d23d8e54670417fe3c/src/lerobot/scripts/lerobot_train.py#L424-L461). Its [iterator API](https://github.com/lhoestq/lerobot/blob/fde93984c6a93079633bc5d23d8e54670417fe3c/src/lerobot/datasets/streaming_dataset.py#L882-L907) can save state, but the trainer does not restore that state. [Main derives a local offset](https://github.com/huggingface/lerobot/blob/d7645932e3f6d4f21787c1a3ae95d8bf98ac362e/src/lerobot/scripts/lerobot_train.py#L412-L439) from the completed step count. The two readers sample in different orders. Each comparison uses its own uninterrupted run.

## What reached the trainer

Each process (rank) used two data workers, three prefetched batches per worker and a batch size of four. At step 4, both ranks returned their first batch again.

| Rank | Expected frame IDs | Observed frame IDs |
| --- | --- | --- |
| 0 | 61, 52, 47, 26 | 282, 247, 385, 430 |
| 1 | 513, 537, 554, 522 | 753, 740, 710, 708 |

The first three resumed updates repeated the 24 samples consumed before the checkpoint. The next two updates delivered the original steps 4 and 5. All five batches on both ranks matched the opening sequence, including the camera images, states, actions and padding masks. Cross-rank overlap was zero. [Draft traces](evidence/ranks) · [Main traces](evidence/main) · [All comparisons](evidence/comparison.json)

| Revision and case | Ranks × workers per rank | Checkpoint / final step | Exact next batches across ranks | Distinct IDs, uninterrupted / interrupted |
| --- | --- | --- | --- | --- |
| Draft, no workers | 1 × 0 | 3 / 8 | 0 of 5 | 32 / 20 |
| Draft, two workers | 1 × 2 | 3 / 8 | 0 of 5 | 32 / 20 |
| Draft, distributed | 2 × 2 | 3 / 8 | 0 of 10 | 64 / 40 |
| Main, distributed | 2 × 2 | 3 / 8 | 10 of 10 | 64 / 64 |
| Draft, before short batches | 2 × 2 | 10 / 15 | 0 of 10 | 86 / 80 |
| Draft, between rank boundaries | 2 × 2 | 11 / 16 | 5 of 10 | 86 / 85 |

## A regression case that catches a one-rank failure

On the 86-frame fixture each rank owns 43 samples. Rank 0 finishes in 11 batches. Rank 1 needs 12 because the two workers produce separate short batches. Save after update 11 and examine update 12.

- Rank 0 correctly starts another pass with `[74, 60, 54, 59]`. All five resumed batches match.
- Rank 1 still owes `[44]`. It returns `[9, 85, 84, 6]` and misses frame 44 through update 16.

A useful acceptance test checks **both ranks** and each batch length. With the draft's short batches, multiplying the step by four would give 44 samples on both ranks. They consumed 43 and 42. [Worker assignments](evidence/tail.json) · [Checkpoint 11 traces](evidence/rollover)

As a diagnostic, [replay_control.py](replay_control.py) reads and discards the completed number of batches on each rank before the first resumed update. That reproduced all 10 next batches at checkpoint 3 and all 10 at checkpoint 11. Replay costs one read per completed batch. A scalable implementation needs to restore the position seen by the trainer, including worker order and partial batches. Prefetched samples can be ahead of that position.

## Reader and coverage controls

- The [existing PR test](https://github.com/lhoestq/lerobot/blob/fde93984c6a93079633bc5d23d8e54670417fe3c/tests/datasets/test_streaming_rgb_groups.py#L219-L230) passed. It checks one sample on the same object. [Test output](evidence/pytest.txt)
- With a two-episode pool, the direct reader saved state at sample 3 and after the first pool turnover at sample 57. Fresh Python processes reproduced all 783 and 729 remaining rows, respectively. Both grouped RGB reads and 100-step action windows passed. These checks used one iterator, a 1 ms timestamp tolerance and no DataLoader workers. [Reader audit](evidence/reader.json)
- Separate finite passes assigned each rank independently with two actual workers per rank. The ranks covered 396 + 390 and 43 + 43 frames exactly once. All 2,616 camera frames matched full FFmpeg decodes exactly. State, 100-step actions and padding masks matched the Parquet-based reference. [Full fixture](evidence/fixture.json) · [Short fixture](evidence/tail.json)

## Method and limits

The [runner](run_train.py) starts an uninterrupted job, an independent job that exits after all ranks save the scheduled checkpoint, and a fresh job with `--resume=true`. Each uses the same planned total steps. [Tracing](trace.py) wraps the normal `lerobot_train.main()` entry point, captures input before preprocessing, and writes a batch only after a successful update. Each row includes sample, episode and frame IDs plus SHA-256 digests of the tensor shape, type and bytes. All prefixes matched. Logs in each evidence directory contain selected checkpoint and resume lines.

The tests use CPU ACT with random weights, seed 1000, no image augmentation, three synthetic cameras and local files. They measure delivered data order. Remote storage, random transforms, final weight equality and policy quality remain untested. The zero-worker draft first tried to resolve a placeholder repository ID on the Hub despite an explicit local root. The reported training runs use the absolute fixture path for both arguments. The main and draft controls use the same Datasets source. The draft was tested directly with its merge conflicts unresolved.

## Reproduce

Run from this directory on Apple silicon with FFmpeg 9.0.2 on PATH. The Python environment uses [the Datasets #8983 merge](https://github.com/huggingface/datasets/commit/147c3fd020390ef96ed8c189d333831dcd38d84b) on PYTHONPATH. This takes precedence over the installed Datasets 5.2.0 distribution. The test only needs synthetic files.

```bash
work=$(mktemp -d)
export GIT_LFS_SKIP_SMUDGE=1
git clone --filter=blob:none --no-checkout https://github.com/huggingface/lerobot.git "$work/main"
git -C "$work/main" fetch origin refs/pull/5388/head
git -C "$work/main" worktree add --detach "$work/proposal" fde93984c6a93079633bc5d23d8e54670417fe3c
git -C "$work/main" checkout --detach d7645932e3f6d4f21787c1a3ae95d8bf98ac362e
git clone --filter=blob:none --no-checkout https://github.com/huggingface/datasets.git "$work/datasets"
git -C "$work/datasets" checkout --detach 147c3fd020390ef96ed8c189d333831dcd38d84b
uv venv --python 3.12.12 "$work/venv"
source "$work/venv/bin/activate"
uv pip install -r requirements.txt -e "$work/proposal[training,test]"
export PYTHONPATH="$work/proposal/src:$work/datasets/src"
export HF_HOME="$work/hf" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 GLOO_SOCKET_IFNAME=lo0
python ../fixture.py "$work/fixture"
python ../fixture.py "$work/tail" --short
python -m pytest -q "$work/proposal/tests/datasets/test_streaming_rgb_groups.py::test_grouped_stream_resumes_after_an_early_break"
python direct_reader.py "$work/fixture" "$work/reader"
python finite.py "$work/fixture" "$work/tail" --output "$work/finite"
python run_train.py "$work/fixture" "$work/single" --ranks 1 --workers 0
python run_train.py "$work/fixture" "$work/workers" --ranks 1 --workers 2
python run_train.py "$work/fixture" "$work/ranks"
python run_train.py "$work/tail" "$work/boundary" --checkpoint 10 --steps 15
python run_train.py "$work/tail" "$work/rollover" --checkpoint 11 --steps 16
torchrun --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=31752 replay_control.py "$work/ranks"
torchrun --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=31753 replay_control.py "$work/rollover"
export PYTHONPATH="$work/main/src:$work/datasets/src"
python run_train.py "$work/fixture" "$work/control"
python compare.py "$work"/{single,workers,ranks,boundary,rollover,control}
```

To audit the saved traces without training, run `python compare.py evidence/{single,workers,ranks,boundary,rollover,main}`.

Codex assisted with the experiments, trace analysis and report.
