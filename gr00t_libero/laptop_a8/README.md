# Laptop W1.5A8 path (RTX 5080 Laptop GPU, SM120)

An opt-in INT8-activation path for the released GR00T N1.7 LIBERO Spatial SACQ model on a 16 GB
Blackwell laptop GPU (WSL2). It is separate from the authors' two RTX 4090 paths (`--activations a8`
in the [quickstart](../../QUICKSTART.md#run-a-libero-policy), and `../acceleration/`), does not change
the BF16/A16 loaders or any default, and needs no retraining or recalibration.

**Quantization scheme** (the authors' A8 scheme, no recalibration): INT8 symmetric dynamic
per-token activations (`s_x = amax/127`), per-output-row INT8 weights rounded from the exact BF16
SACQ reconstruction (`s_w = max|W_row|/127`), INT32 accumulation, `y = acc * s_x * s_w + bias`.

**Layer coverage** (wider than the authors'): this path applies that scheme to all 466 projection
layers: 337 SACQ codebook layers (LLM 112, DiT 225), 105 frozen GPTQ background layers (vision
104, DiT `proj_out_2`) and 24 HQQ VL-self-attention layers. The authors' A8 recipe
(`../acceleration/presets/final_w1p5a8.json`) puts INT8 on 441 projections (DiT 225, LLM 112,
vision 104) and keeps the other 25 at A16: the 24 HQQ VL-self-attention layers and DiT
`proj_out_2`. Every latency, action-difference and task-5 number below was measured with the
466-layer coverage. Attention, norms, embeddings and the two BF16 timestep-embedder linears are
unchanged; there is no FP8.

## Pieces

| File | What it does |
|---|---|
| `pack.py` | One-time conversion of an installed W1.5A16 model to GPU-resident packed payloads. `codebook`: the released index bitstream, d4 codebook and BF16 scales kept bit for bit (re-containered as aligned 32-bit words). `affine4`: GPTQ layers re-encoded losslessly as `bf16((q+offset)*scale)`. `hqq4`: HQQ codes, zero and scale as HQQ stores them. Every format is checked bit for bit against the A16 weight, plus the per-row INT8 scales. 772 MB in total; no expanded BF16 or INT8 copy is kept. |
| `kernels.py` | Triton kernels. Per-token activation quantization (writes the permuted K order the GEMM wants). Two GEMM strategies chosen per shape: **fused** (decode a weight tile in registers, convert it to INT8, then INT8×INT8→INT32 MMA with a fused scale/bias epilogue, optional split-K) and **decode+GEMM** (decode the layer's INT8 weight into one shared 16.8 MB scratch buffer that stays in L2, then a Triton INT8 GEMM). A16 fused decode (weight-only BF16 MMA) is the comparison point. FP contraction is off, so A8 outputs are bit-identical to `reference_linear_a8`. |
| `configs_sm120.json` | Per-shape tuned choice of strategy and tiles at the real batch-1 shapes (`bench.py tune`). |
| `linear.py` | `PackedLinear` drop-in module, with activation reuse for sibling q/k/v and gate/up layers. |
| `install.py` | Swaps the layers in after the repository's SACQ installer (`model_install.install`). |
| `graph.py` | `GraphedGetAction`: one CUDA Graph for the whole `get_action` (vision, LLM, VL self-attention, four DiT denoising steps). The host-sync sites of the Qwen3-VL forward are recorded once and replayed as constants. Graph output is required to equal eager output byte for byte. One graph per instruction/shape key. |
| `standalone.py` | The complete packed file: saves every tensor of the installed model once, then starts W1.5A8 or W1.5A16 from that file without loading the original model (see [below](#start-from-one-complete-packed-file)). |
| `rollout.py` | `ACCEL` hook for the seed17 rollout runtime (`run_eval.py --condition int8`). The first 3 replays are re-run eagerly and must match. |
| `harness.py`, `bench.py` | Loader/conditions and measurements: `kernels`, `tune`, `latency`, `memory`, `profile`, `layers`, `compare`. |

## Results (laptop measurement)

These are single-machine measurements on one RTX 5080 Laptop GPU (16 GB, WSL2, torch 2.7.1+cu128,
Triton 3.3.1, 2 CPU threads, as in the laptop eval). They are not 4090 numbers, and absolute
times on this laptop move by about 20% with its power/thermal state.

Model call = synchronized wall of `model.get_action` on the captured Spatial request. Settings:
batch 1, 4 denoising steps, fixed observation and noise, 5 warmups + 20 measured, median.
Processor/collation excluded; the 1.5 MB host-to-device copy included. Policy call = the full
`Gr00tSimPolicyWrapper.get_action`, including input preparation and action decoding.

| Row | Model call | Policy call | Steady alloc | Peak alloc (inference) |
|---|---:|---:|---:|---:|
| Original BF16 (eager) | 121.4 ms | 132.8 ms | 6.32 GB | 6.39 GB |
| BF16 + whole-model graph | 66.0 ms | 72.3 ms | 6.34 GB | 6.34 GB |
| Current W1.5A16 (expanded-BF16 cache + DiT graph) | 101.3 ms | 106.9 ms | 9.15 GB¹ | — |
| W1.5 INT8, no graph | 243.2 ms | 254.3 ms | 1.03 GB | 1.06 GB |
| **W1.5 INT8 + whole-model graph** | **44.0 ms** | **48.1 ms** | **1.05 GB** | **1.05 GB** |

¹ The allocator counter reads 5.37 GB after the DiT graph capture, but a memory snapshot shows all
337 cached expanded-BF16 weights (3.78 GB) still allocated.

A later repeat, after a 35-minute rollout, ran about 20% slower in every row: INT8 + graph 55.4 ms,
BF16 + graph 81.6 ms, current A16 113.4 ms. The ratios held at 1.47× over BF16 + graph and 2.05×
over the current A16 path. Per-call GPU kernel time (eager profile) is 58.9 ms for BF16 and
36.0 ms for INT8: GEMM-type kernels fall from 48.9 ms to 27.1 ms, and the remaining ~9 ms of
attention, norms, element-wise ops and copies is unchanged.

All SACQ-derived rows peak at 10.26 GB while loading, because the existing installer loads the
BF16 checkpoint first (starting from the [complete packed file](#start-from-one-complete-packed-file)
avoids this); steady device use with INT8 + graph is 4.7 GB as reported by
`torch.cuda.mem_get_info()`. Under WSL2 that reading was observed not to count other processes or
the desktop, so it is not a whole-GPU total.
Without a graph the INT8 path is launch-bound: about 1,140 layer calls per policy call, each
making 2–3 Triton launches from Python. Use it with the graph.

Accuracy: every layer is bit-exact against the A8 torch reference. Per-layer error vs the
installed A16 layers on real activations has a relative-L2 median of 1.1–2.8% by group (max 7.7%,
cosine ≥ 0.997). Graph replay equals eager byte for byte for BF16, INT8 and A16-fused.

Action differences on 5 captured Spatial observations × 4 noise draws (relative L2):

| Pair | Normalized `action_pred` | Environment actions |
|---|---:|---:|
| W1.5 INT8 vs current W1.5A16 | 0.97% | 3.14% |
| W1.5 INT8 vs BF16 | 4.62% | 12.68% |
| W1.5A16 vs BF16 (for scale) | 4.59% | 12.30% |
| Graph vs eager (BF16, INT8) | 0 (byte-identical) | 0 |

Short success check, LIBERO Spatial task 5 only (n = 50; same episodes, seeds, reset journals,
saved noise and llvmpipe rendering as the recorded laptop runs):

| | Successes |
|---|---:|
| BF16 (recorded) | 35/50 |
| W1.5A16 (recorded) | 28/50 |
| W1.5 INT8 + graph | 31/50 |

Paired discordant episodes: vs W1.5A16, 7 INT8-only and 4 A16-only (exact McNemar p = 0.55); vs
BF16, 7 INT8-only and 11 BF16-only (p = 0.48). With one task and n = 50 this only shows that
nothing collapsed; it does not establish success-rate parity with W1.5A16 or BF16. **The full
500-episode LIBERO Spatial check of the INT8 path has not been run.** Policy time in that rollout
was 48.8 ms per call over 2,198 graph replays, after 3 byte-checked verification calls.

## Start from one complete packed file

`pack.py`'s file holds only the 466 packed layers, so the BF16 model still has to load first. The
complete packed file holds everything the model needs at run time. After one conversion, both
W1.5A8 and W1.5A16 (fused-decode kernels) start from the same file. The original weights are not
read and never reach the GPU.

Measured on the same laptop, each row in a fresh process, whole-model graph included (GB = 1e9 bytes):

| | W1.5A8, original load | W1.5A8, from the file | W1.5A16, original load | W1.5A16, from the file |
|---|---:|---:|---:|---:|
| Weight files read | 13.0 GB | **0.985 GB** | 13.0 GB | **0.985 GB** |
| **Peak reserved, start to inference** | 10.30 GB | **1.15 GB** | 10.30 GB | **1.15 GB** |
| Peak allocated, start to inference | 10.26 GB | 1.07 GB | 10.26 GB | 1.06 GB |
| Steady reserved / allocated | 3.29 / 1.05 GB | 1.12 / 1.04 GB | 3.29 / 1.05 GB | 1.10 / 1.02 GB |
| Load time (files already in the page cache) | 22.0 s | 6.4 s | 20.6 s | 6.4 s |
| Model call, median | 48.6 ms | 48.2 ms | 80.9 ms | 80.0 ms |
| PyTorch allocator capped at 2 GB | out of memory | runs | out of memory | runs |
| PyTorch allocator capped at 4 GB | out of memory | not needed | out of memory | not needed |

Actions are byte-identical to the original load path for both versions (5 captured Spatial
observations × 4 noise draws). Reserved memory is PyTorch's allocator only: the CUDA context and
the desktop come on top. The cap (`bench.py memory --allocator-cap-gb`) also limits PyTorch only, and
says nothing about speed on a smaller GPU. The peak is reached while the graph is recorded; one graph's private pool is 50 MB.
Compare latency only within this table: the laptop's power state moves it between sessions.

What is in the file (985,216,122 bytes; 3,236 tensors):

| Part | MB |
|---|---:|
| 337 SACQ codebook layers | 421.9 |
| 105 GPTQ layers | 236.2 |
| 24 HQQ layers | 114.0 |
| Token embedding table (4-bit, as the installer leaves it) | 175.0 |
| Everything else, 16-bit (one embodiment's encoders/decoder, position tables, timestep embedder, norms) | 37.4 |
| File header | 0.8 |

```bash
# once; this step still loads the original model and needs about 10.3 GB of free GPU memory
$PY -m gr00t_libero.laptop_a8.standalone --bundle $BUNDLE --workspace $WS --output spatial.safetensors
# start from the file: byte check, latency and memory (condition a8_graph or a16_fused_graph)
$PY -m gr00t_libero.laptop_a8.bench latency --condition a8_graph --standalone spatial.safetensors --output results/
$PY -m gr00t_libero.laptop_a8.bench memory --condition a8_graph --standalone spatial.safetensors --output results/
$PY -m gr00t_libero.laptop_a8.bench compare --output results/   # a8_graph_file vs a8_graph, if both were run
```

In code: `standalone.load_policy(file, bundle, workspace, mode='a8')` (or `'a16'`) returns the
policy; wrap it with `graph.GraphedGetAction` as `harness.build` does.

A start needs the `.safetensors` file, the `.json` manifest next to it, the prepared workspace
sources, and these small bundle files, whose checksums are checked: `model/{config,processor_config,statistics,embodiment_id}.json`
and `processor/{config,preprocessor_config,video_preprocessor_config,chat_template,tokenizer,tokenizer_config,vocab}.json`
plus `processor/merges.txt`. It does not need the model weights in `model/` or `processor/`, or
`quantized/`. The load refuses a changed file and any missing, extra or misshapen tensor.

The rollout driver (`run_eval.py --condition int8`) still uses the original load path.

## Run

```bash
# SACQ_LAB laid out as in experiments/gr00t_spatial_laptop_eval/README.md (bundles/sacq, ws, policy env);
# PY is that policy env's python, and CC must point at a gcc for Triton.
$PY -m unittest tests.test_laptop_a8_pack tests.test_laptop_a8_kernels tests.test_laptop_a8_standalone
$PY -m gr00t_libero.laptop_a8.bench latency --condition a8_graph --output results/   # one GPU job at a time
$PY -m gr00t_libero.laptop_a8.bench layers --output results/
$PY -m gr00t_libero.laptop_a8.bench compare --output results/
# LIBERO Spatial rollout with the INT8 path (same seeds, reset journals and saved noise as bf16/sacq):
$PY experiments/gr00t_spatial_laptop_eval/eval/scripts/run_eval.py --condition int8 --task-index 5 --root $SACQ_LAB/eval/int8
```

Conditions: `bf16`, `bf16_graph`, `a16_eager`, `a16_current`, `a8`, `a8_graph`, `a16_fused`,
`a16_fused_graph` (see `harness.CONDITIONS`).

## Limits

* Batch 1 and the transformers 4.57.3 Qwen3-VL code path; RTC `options` and `vlm_content` inputs
  are not graphed. A new instruction triggers a new capture (about 2 s).
* The tuned configs are for SM120 at these shapes. Other GPUs fall back to a heuristic and need
  `bench.py tune`.
* DiT layers at M=41 and the M=1 AdaLN projections are latency-bound, so INT8 gains little there.
  Most of the end-to-end win comes from removing CPU launch gaps (whole-model graph) and from
  the M=154/512 GEMMs.
