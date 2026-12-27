# GR00T LIBERO Spatial on a laptop: original BF16 vs SACQ W1.5A16

Success-rate evaluation of the original GR00T N1.7 Spatial checkpoint (BF16) against SACQ 1.5-bit weights with
16-bit activations (W1.5A16, the published `inference-spatial-v1` bundle, no A8 kernels) on LIBERO Spatial:
10 tasks × 50 official episodes = 500 episodes per model, run as paired episodes (same initial states, reset
journal, policy noise and seeds for both models).

The full write-up (method, per-task table, run checks, timing, VRAM, deviations, caveats) is
[REPORT.md](REPORT.md). The scripts and small records here are the ones used for that run; videos, episode dumps,
model bundles and environments are not included.

## Results

| Model | Successes | Success rate | 95% Wilson CI |
|---|---:|---:|---|
| Original BF16 | 476 / 500 | **95.2%** | 93.0 – 96.8% |
| SACQ W1.5A16 | 459 / 500 | **91.8%** | 89.1 – 93.9% |

Paired: 453 both succeed, 18 both fail, 23 original only, 6 SACQ only; exact McNemar p = **0.0023**.
All numbers are in [`eval/analysis.json`](eval/analysis.json); per-batch checks in
[`eval/verify_batches.json`](eval/verify_batches.json).

## Hardware

RTX 5080 Laptop GPU (16 GB, Blackwell SM120), WSL2 Ubuntu 24.04, CPU rendering with Mesa llvmpipe (no NVIDIA EGL
under WSL). Software versions are listed in [REPORT.md](REPORT.md#software-stack).

## What it expects (not in this repository)

All scripts work in one lab directory named by the environment variable `SACQ_LAB`:

| Path under `$SACQ_LAB` | Contents |
|---|---|
| `ws/` | The prepared GR00T/LIBERO workspace ([setup below](#set-up-the-lab)): `gr00t_final_seed17_20260922/`, `libero_pro_eval/` (with the Isaac-GR00T-N1.7 runtime and its bundled LIBERO), `libero_transfer_quantstats_20260922/`, `simplerenv_n17_feasibility_2026_08_27/` |
| `bundles/sacq/` | The Spatial W1.5 bundle (`model/`, `processor/`, `DOWNLOAD_SPEC.json`). The authors first published it as `inference-spatial-v1`; the same archive (same SHA-256) is now in the [weights-w1p5-v1 release](https://github.com/haesunglee116/SACQ/releases/tag/weights-w1p5-v1), and a bundle downloaded earlier still works |
| `policy/` | Policy virtualenv (pinned `policy-linux-py310-20261006`: torch 2.7.1+cu128, flash-attn 2.7.4.post1, fast-hadamard-transform built for sm_120) |
| `sim/` | Simulator virtualenv (pinned `simulator-linux-py310-20261006`: mujoco 3.8.0, robosuite 1.4.0) |
| `toolchain/` | CUDA 12.8 toolchain used for source builds (only needed by `env.sh`) |
| `eval/` | A copy of this folder's [`eval/`](eval/) directory; runs write `full/`, `noise/`, `reset/`, `sock/` here |
| `libero_config/config.yaml` | LIBERO path config, from [`libero_config/config.yaml.template`](libero_config/config.yaml.template) |

The seed-17 reset journal (`eval/reset/`) and saved policy noise (`eval/noise/`) are regenerated with the
repository's public `reset_inputs.py` / `noise_inputs.py` (inputs recorded in
[`eval/reset_contract.json`](eval/reset_contract.json) and [`eval/noise_spec.json`](eval/noise_spec.json));
`$SACQ_LAB` in those records stands for the lab directory. The rollout runtime stops if either is missing.

## Set up the lab

The [quickstart setup](../../QUICKSTART.md#setup) covers the policy environment and the GR00T sources only. This
evaluation also needs LIBERO inside the workspace and a separate simulator environment. From the repository root,
with full clones (`prepare` exports pinned commits, not the clones' current files). The last step downloads gated
files: first request access to [Cosmos-Reason2-2B](https://huggingface.co/nvidia/Cosmos-Reason2-2B) with the Hugging
Face account you will log in with.

```bash
export SACQ_LAB=/path/to/lab; mkdir -p "$SACQ_LAB"
git clone https://github.com/NVIDIA/Isaac-GR00T.git "$SACQ_LAB/Isaac-GR00T"
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git "$SACQ_LAB/LIBERO"
python3 gr00t_libero/pipeline.py prepare --workspace "$SACQ_LAB/ws" \
  --gr00t-checkout "$SACQ_LAB/Isaac-GR00T" --libero-checkout "$SACQ_LAB/LIBERO"

source experiments/gr00t_spatial_laptop_eval/env.sh   # needs toolchain/; builds fast-hadamard-transform for sm_120
uv build --wheel --out-dir "$SACQ_LAB/wheel"
python3 gr00t_libero/environments/install_policy.py --env "$SACQ_LAB/policy" \
  --artifacts "$SACQ_LAB/build-artifacts" --sacq-wheel "$SACQ_LAB"/wheel/*.whl

uv venv "$SACQ_LAB/sim" --python 3.10.19
uv pip install --python "$SACQ_LAB/sim/bin/python" --link-mode=copy \
  -r gr00t_libero/environments/simulator-linux-py310-20261006.txt

"$SACQ_LAB/policy/bin/python" -c 'from huggingface_hub import login; login()'
"$SACQ_LAB/policy/bin/python" -m gr00t_libero.download_inference --suite spatial --output "$SACQ_LAB/bundles/sacq"
```

- The workspace contains absolute paths: prepare it at its final location, do not move or copy it, and use a new
  directory after updating this repository. The recorded run used a workspace prepared from the October release.
- Keep the two environments separate. The simulator needs torch 2.5.1 and gymnasium 0.29.1, which conflict with the
  policy's versions.
- robosuite 1.4.0 logs to `/tmp/robosuite.log` and fails to import if another user owns that file.
  `gr00t_libero/environments/configure_simulator.py` moves the log to a per-user path.

## How to run

Run from this folder:

```bash
export SACQ_LAB=/path/to/lab
export SACQ_REPO=$(git rev-parse --show-toplevel)
export LIBERO_CONFIG_PATH="$SACQ_LAB/libero_config"   # otherwise LIBERO asks for paths and writes ~/.libero
export GALLIUM_DRIVER=llvmpipe   # reset pixels are compared exactly, so the journal needs the rollout's renderer
mkdir -p "$SACQ_LAB/eval" "$SACQ_LAB/libero_config"
cp -r eval/. "$SACQ_LAB/eval/"
sed "s#@SACQ_LAB@#$SACQ_LAB#g" libero_config/config.yaml.template > "$SACQ_LAB/libero_config/config.yaml"
cd "$SACQ_LAB/eval"
../sim/bin/python scripts/make_tasks.py          # task registry + reset contract (tasks.json, reset_contract.json)
for t in $(seq 0 9); do                          # seed-17 reset journal -> reset/
  ../sim/bin/python "$SACQ_REPO/gr00t_libero/reset_inputs.py" --contract "$PWD/reset_contract.json" --task-index $t
done
sed -i "s#\$SACQ_LAB#$SACQ_LAB#" noise_spec.json  # the generator accepts only an absolute output path
../policy/bin/python "$SACQ_REPO/gr00t_libero/noise_inputs.py" --spec noise_spec.json   # policy noise -> noise/ (GPU)
mkdir -p full/logs full/bf16 full/sacq
scripts/run_all.sh > full/run_all.log 2>&1      # 20 batches (10 tasks × bf16/sacq), resumable
# optional second worker on the same GPU, gated on worker 1's load window:
# scripts/run_w2b.sh > full/run_w2.log 2>&1
../sim/bin/python scripts/pose_replay.py        # CPU replay of the reset sequence -> pose_replay.json
../sim/bin/python scripts/verify_batches.py     # per-episode coverage / reset-hash / pairing checks
../policy/bin/python scripts/analyze.py         # success rates, Wilson CIs, McNemar, timing, VRAM
```

The full run took 4 h 20 min with two workers for most batches.

- Pilots: give `run_eval.py --episodes N` or `--only-episode E` its own `--root`. The episodes a pilot leaves out are
  marked `PILOT_SKIPPED` there, and a later run in the same root skips them.
- INT8: `--condition int8` imports `gr00t_libero/laptop_a8`, so run the checkout's `run_eval.py`, not the copy in the
  lab ([command](../../gr00t_libero/laptop_a8/README.md)).

| Script | Role |
|---|---|
| `eval/scripts/run_eval.py` | Driver around the repository's seed-17 rollout path (one condition × one task; `--condition bf16\|sacq`, or `int8` for the [laptop W1.5A8 path](../../gr00t_libero/laptop_a8/README.md)) |
| `eval/scripts/sim_wrapper.py` | Simulator-side wrapper: records mp4s / live viewer; physics untouched |
| `eval/scripts/run_all.sh`, `run_w2.sh`, `run_w2b.sh` | Batch runners (worker 1, worker 2, gated worker 2) |
| `eval/scripts/watch.sh [task] [episode] [bf16\|sacq\|both]` | Replay one evaluated episode live in a MuJoCo window (WSLg) |
| `eval/scripts/analyze.py`, `verify_batches.py`, `pose_replay.py` | Analysis and run checks |
| `eval/scripts/compose_videos.py` | Selected and side-by-side clips (output in `$SACQ_VIDEO_OUT`, default `$SACQ_LAB/eval/videos_selected`) |
| `eval/scripts/make_tasks.py`, `verify_record.py`, `bench_render.py` | Setup helpers: task registry, wheel RECORD check, renderer benchmark |
| `eval/scripts/d3d12_load_test.py` | GPU-renderer diagnostic for the discarded first run; written, never run |
| `env.sh` | Source to put `$SACQ_LAB/toolchain` on the build path |
