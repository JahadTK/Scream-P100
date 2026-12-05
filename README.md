# Qwen4-35B-A3B on 3x Tesla P100

Qwen4-35B-A3B (35B, 3B active, plus a 20B n-gram embedding) on three Tesla P100s. This branch is upstream
[Scream-P100](https://github.com/Megla123/Scream-P100)'s Qwen4 port (its 8-heads-per-KV P100 attention, native Q6_K
experts, sub-chunk prompt kernels) with a **three-card split** of our own: 32 value heads dealt 11 / 11 / 10, all 16
query heads scored on every card over its own K/V positions (no zero-padded heads), the FF in 64-value units
(192 / 192 / 128), and the down experts in 32-value blocks on three cards (Q5_K as Q5_1, exact; Q6_K as Q8_0).
Every expert stays in VRAM. Drafting uses a Qwen4 draft vocabulary
(`engine/data/draft_vocab_sl_qwen4.bin`: the sl vocabulary plus the 685 tokens that cover 99.5% of Qwen4's own
output; 3.35% of its tokens could never be drafted before). This version adds our own decode kernels (below).

![Qwen4-35B-A3B on 3x Tesla P100](docs/images/qwen4-3x.png)

## Results

3x Tesla P100-PCIE-16GB (PCIe 3.0 x16 / x16 / x8), Core i9-7900X, 92 GB DDR4, UD-Q4_K_XL, tokens/s.

| | fresh | code edits | doc edits | 39K read | first token | write after read |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| this fork, 3 cards | **153.0** | **318.5** | **337.9** | **2189** | 17.7 s | **142.7** |
| this fork, 2 cards | 139.8 | 289.5 | 315.6 | 1867 | 20.8 s | 131.5 |
| upstream's build, 2 cards | 124.6 | 227.5 | 244.8 | 1780 | 21.8 s | 120.4 |

## What changed in this version

| tokens/s | previous version | this version | change |
| --- | ---: | ---: | ---: |
| fresh text | 133.0 | **153.0** | +15% |
| code edits | 249.9 | **318.5** | +27% |
| doc edits | 265.2 | **337.9** | +27% |
| write after the 39K read | 131.2 | **142.7** | +9% |
| 4 streams, story (total) | 158.9 | **211.8** | +33% |
| 4 streams, code (total) | 187.4 | **240.3** | +28% |

Reads are unchanged (2189 tokens/s for the 39K prompt); every gain is in writing.

The decode kernels added in this version (all exact: same arithmetic in the same order, answers bit-identical to
the previous version; each is off unless its switch is set):

| switch | what it does |
| --- | --- |
| `FNX_HC_UP8=1` | the hc read's up part on 8 lanes a column instead of 16, so every block runs both of its column shares at once |
| `FNX_ROWS_XS=1` | the expert row kernels stage the job's activation rows in shared memory once a block instead of every lane reading them through L1 |
| `FNX_ROWS_SWIGLU=1` | SwiGLU folded into the down rows (a launch less a layer) |
| `FNX_ROUTE_SPLIT=4` | expert jobs of at most 4 rows, so the row kernels fill every SM |
| `FNX_RR_RQ1=1` | the router on one row a warp pair |
| `FNX_FOLD=15` | with every expert in VRAM, the row kernels' f16 rows come from the router's blocks (a launch less a layer) |
| `FNX_RING_GRID=16` | three cards: the ring sums on 16 blocks |

![Qwen4-35B-A3B on 3x Tesla P100, several conversations](docs/images/qwen4-3x-streams.png)

Several conversations at once (`--batch 4`, 262K context, our own client, distinct prompts per stream; totals in
tokens/s):

| | story 1 / 2 / 4 streams | code 1 / 2 / 4 streams | 2K / 8K read |
| --- | ---: | ---: | ---: |
| this fork, 3 cards | 127.6 / 175.6 / 211.8 | 165.1 / 196.8 / 240.3 | 1595 / 2224 |
| this fork, 2 cards | 117.5 / 149.5 / 191.0 | 156.6 / 187.9 / 227.2 | 1542 / 1883 |
| upstream's build, 2 cards | 106.2 / 136.1 / 148.6 | 140.3 / 163.1 / 184.3 | 1484 / 1810 |

## Run details

| | |
| --- | --- |
| Drafting | the GGUF's NextN layer (`--mtp nextn`), up to 4 drafts, n-gram lookup 15; drafts accepted: 65% on fresh text, 95% on edits, 61% writing after the long read |
| Context, K/V cache | 768K, int8 |
| Experts in VRAM | all of them |
| VRAM used a card after the set | 15889 / 15889 / 12979 MiB |
| System RAM (engine) | 34.9 GiB loaded, 36.0 GiB after the set |
| Load time | 146 s |
| Sampling | greedy (temperature 0); answers identical across every pass |

An earlier build gave different greedy answers in 2 of about 14 three-card runs. This build gave identical answers in
every pass here and in about 110 answer sets of a soak test, so that is no longer seen.

## Settings

Upstream's Qwen4 profile (`profile/qwen4-35b-q4_k_xl-768k.template.json`, which `setup.sh` writes) with the Qwen4
draft vocabulary and this version's switches, on three cards:

```sh
FNX_ARENA=1 \
FNX_CKPTS=12 \
FNX_CKPT_EVERY=16384 \
FNX_CLOCK_K=3 \
FNX_COPY_BLOCKS=16 \
FNX_COPY_THREADS=256 \
FNX_DMA_SPLIT=2 \
FNX_DRAFT_CALL_MS=1.5 \
FNX_DRAFT_MIN_P=0.7 \
FNX_DRAFT_ROW_MS=10 \
FNX_EXPERT_PROFILE=engine/data/expert-routes-q35.bin \
FNX_EXPERT_RAM_GIB=0 \
FNX_FOLD=15 \
FNX_HC1=3 \
FNX_MTP_NORM_STREAMS=1 \
FNX_NUMA_RING=0 \
FNX_P100_ATTN_DEC=1 \
FNX_P100_DMA=1 \
FNX_PF_ATTN_DEC=0 \
FNX_PF_CONV=3 \
FNX_PF_F16ACC=1 \
FNX_PF_GDN_CHUNK=0 \
FNX_PF_JOBV=6 \
FNX_PF_LEND=0 \
FNX_PF_MOE_Q8=0 \
FNX_PF_PASS=4 \
FNX_PF_PREP=1 \
FNX_PF_SP=1 \
FNX_PF_STAGE_ALL=0 \
FNX_PF_STAGE_MIB=1024 \
FNX_PF_STAGE_ROWS=256 \
FNX_PF_STAGE_USED=768 \
FNX_PF_TAIL_MIB=4096 \
FNX_PREFETCH=0 \
FNX_PREFETCH_MIN_T=2 \
FNX_PREFETCH_WANT=2 \
FNX_PROF=0 \
FNX_QSA_SEL=1 \
FNX_QSA_STAGE=1 \
FNX_QSA_TILE=1 \
FNX_READ_WINDOWS=144 \
FNX_ROUND_MS=27 \
FNX_ROUTE_PRIOR=0 \
FNX_ROWS_BT=128 \
FNX_ROWS_G1=4 \
FNX_SH_IN=0 \
FNX_HC_UP8=1 \
FNX_ROWS_XS=1 \
FNX_ROWS_SWIGLU=1 \
FNX_ROUTE_SPLIT=4 \
FNX_RR_RQ1=1 \
FNX_RING_GRID=16 \
CUDA_VISIBLE_DEVICES=0,1,2 \
build/split/strata-split-3 \
  --serve \
  --native <models>/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --mtp nextn \
  --draft-vocab engine/data/draft_vocab_sl_qwen4.bin \
  --max-context 786432 \
  --spec 4 \
  --lookup 15 \
  --conversation-cache-mib 4000 \
  --batch 1
```

## Building

As upstream's guide describes (CUDA 12 for `sm_60`, a llama.cpp checkout for ggml), or with upstream's
`setup.sh --model qwen4_35b`, then:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSCREAM_ENGINE_DIR="$PWD/engine" \
  -DCMAKE_CUDA_ARCHITECTURES=60 -DSTRATA_SPLIT_ARCH=60 -DSCREAM_MODEL=q35 -DSTRATA_SPLIT_CARDS="2;3" \
  -DSTRATA_SPLIT_PF_JOB=96 -DSTRATA_GGML_DIR=<llama.cpp checkout>
cmake --build build --target strata-split-3
```

## How it was measured

Upstream's `bench.py` (fresh text, code and doc edits of a repeated file, a 38.8K-token read and the answer after it),
one slot, greedy, on one server for every column, so upstream's build and this fork see the same hardware. Clocks are
the P100's stock boost (1328 MHz), the power limit 175 W, nothing else running, the model loaded from disk. This
fork's figures are the mean of two clean passes (the two agreed within 1%), 4 Dec 2026; upstream's are one pass the
same day. Several-stream totals come from our own client (`--batch 4`, distinct prompts per stream); upstream's
several-stream row was measured earlier with the clocks capped at 1227 MHz.

## The branches

| branch | model | cards |
| --- | --- | --- |
| [`qwen38fn-3x`](../../tree/qwen38fn-3x) | Qwen3.8 Flash-Next UD-Q4_K_XL | 3 |
| [`qwen38fn-2x`](../../tree/qwen38fn-2x) | Qwen3.8 Flash-Next UD-Q4_K_XL | 2 |
| [`qwen4-3x`](../../tree/qwen4-3x) | Qwen4-35B-A3B UD-Q4_K_XL | 3 |
| [`qwen4-2x`](../../tree/qwen4-2x) | Qwen4-35B-A3B UD-Q4_K_XL | 2 |

Upstream's own README, with the full guide to the engine, is [docs/UPSTREAM_README.md](docs/UPSTREAM_README.md).
This fork follows upstream (Megla123/Scream-P100) and keeps its licence.
