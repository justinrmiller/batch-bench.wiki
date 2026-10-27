SegFormer and UperNet return per-pixel class logits (semantic segmentation); Mask2Former returns mask and class predictions per query (instance segmentation).

Each model below has one section per test machine ([Hardware](Hardware)). The summary shows the recommended batch size and the end-to-end throughput it gets in inference; — means not run yet.

| Model | Apple M4 Pro (MPS) | AMD Radeon AI PRO R9700 (ROCm) |
| --- | ---: | ---: |
| [segformer-b0](#segformer-b0) | **4** · 94 img/s | **8** · 223 img/s |
| [segformer-b5](#segformer-b5) | — | **4** · 23 img/s |
| [upernet-convnext-small](#upernet-convnext-small) | — | **4** · 47 img/s |
| [mask2former-swin-tiny](#mask2former-swin-tiny) | — | **8** · 89 img/s |

## segformer-b0

[`nvidia/segformer-b0-finetuned-ade-512-512`](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512) · SegFormer-B0 semantic segmentation, ADE20k, 512x512 · 3.8M parameters · default preset for `-t image-segmentation`

| Machine | Recommended batch | img/s | Step p50 ms | Peak mem | Fastest batch (img/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Apple M4 Pro (MPS) | **4** | 94.4 | 42.2 | 1.2 GiB (3%) | 8 (94.5) |
| AMD Radeon AI PRO R9700 (ROCm) | **8** | 223.5 | 35.3 | 1.8 GiB (8%) | 16 (233.9) |

### Apple M4 Pro (MPS)

**Recommended: batch 4, 1 worker.** 94.4 img/s, step p50 42.2 ms, peak memory 1.2 GiB (3% of the 37.4 GiB budget). Fastest: batch 8 at 94.5 img/s. Largest batch that fit: 128 (no out-of-memory).

<sub>Inference · fp16 autocast · 1 DataLoader worker · synthetic 640×480 JPEGs · 3 warmup + 16 measured batches per trial · batch-bench 0.1.0, torch 2.14.1, transformers 5.20.1, Python 3.12.11, macOS 27.0.1 · run 2026-10-18 21:24 UTC</sub>

| Batch | Workers | Status | img/s | Dev img/s | p50 ms | p95 ms | Wait | Peak mem | Host mem |  |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | ok | 78.8 | 79.5 | 12.6 | 12.8 | 1% | 1.1 GiB (3%) | - |  |
| 2 | 1 | ok | 86.9 | 87.4 | 22.9 | 23.3 | 1% | 1.1 GiB (3%) | - |  |
| 4 | 1 | ok | 94.4 | 94.8 | 42.2 | 42.5 | 1% | 1.2 GiB (3%) | - | **recommended** |
| 8 | 1 | ok | 94.5 | 94.8 | 84.4 | 84.7 | 0% | 2.2 GiB (6%) | - | fastest |
| 16 | 1 | ok | 80.7 | 80.5 | 198.7 | 200.2 | 0% | 2.8 GiB (8%) | - |  |
| 32 | 1 | ok | 76.5 | 76.6 | 417.7 | 419.0 | 0% | 5.1 GiB (14%) | - |  |
| 64 | 1 | ok | 72.3 | 72.3 | 884.6 | 888.2 | 0% | 10.6 GiB (28%) | - |  |
| 128 | 1 | ok | 33.1 | 33.1 | 3862.5 | 3877.9 | 0% | 17.7 GiB (47%) | - |  |

**Observations**

- **Small batches win.** Throughput peaks at batch 8 (94.5 img/s), and batch 4 gets 94.4, so it's the pick. Batch 1 already reaches 78.8 img/s: batching adds only 20% before the GPU is saturated.
- **Past 8 it gets slower, not just flatter:** −15% at 16, −19% at 32, −24% at 64 and −65% at 128. Device time per image climbs from 10.5 ms at batch 4 and 8 to 13.8 ms at 64 and 30.2 ms at 128.
- **There's no throughput to find above 128.** batch-bench notes that nothing ran out of memory, but with throughput falling, a larger `--max-batch-size` would only locate the memory ceiling.
- **Activations, not weights, take the memory.** Peak memory is 1.2 GiB at the pick, 10.6 GiB at 64 and 17.7 GiB (47% of the budget) at 128: 13× what CLIP ViT-B/32 used at batch 128 on this machine, from a model with a 23rd of its parameters (3.8M vs. 87.8M).
- **The slowdown at 128 isn't the Mac swapping.** System swap use was the same before and after the run (1.2 GB).
- **The GPU is the bottleneck with one DataLoader worker.** Data wait is ≤1.3% at every size, and img/s is within 1% of Dev img/s.
- **Steps are steady.** p95 is within 2.1% of p50 at every size.
- **Measured after the prefetch-drain timing fix** (4c7bfd7), unlike the CLIP runs on this machine.

**Notes from batch-bench**

- No out-of-memory up to batch 128; raise `--max-batch-size` (or list larger `--batch-sizes`) to find the memory ceiling.

**Reproduce**

```bash
uv run batch-bench run -m segformer-b0 --precision fp16 --num-workers 1 --max-batch-size 128
```

<details>
<summary>All runs (1)</summary>

| Run | Batch sizes | Recommended | Fastest | Data |
| --- | ---: | ---: | ---: | --- |
| 2026-10-18 21:24 UTC | 1–128 | 4 (94.4 img/s) | 8 (94.5 img/s) | [JSON](https://github.com/justinrmiller/batch-bench/blob/main/benchmarks/apple-m4-pro/20261018-212419-mps0.json) · [CSV](https://github.com/justinrmiller/batch-bench/blob/main/benchmarks/apple-m4-pro/20261018-212419-mps0.csv) |

</details>

### AMD Radeon AI PRO R9700 (ROCm)

**Recommended: batch 8, 2 workers.** 223.5 img/s, step p50 35.3 ms, peak memory 1.8 GiB (8% of the 23.9 GiB budget). Fastest: batch 16 at 233.9 img/s. Largest batch that fit: 112 (first out-of-memory at 120).

<sub>Inference · bf16 autocast · 1, 2, 4 DataLoader workers · synthetic 640×480 JPEGs · 3 warmup + 16 measured batches per trial · batch-bench 0.1.0, torch 2.14.1+rocm7.2, transformers 5.20.1, Python 3.12.15, HIP 7.2.53211 · run 2026-10-26 10:15 UTC</sub>

| Batch | Workers | Status | img/s | Dev img/s | p50 ms | p95 ms | Wait | Peak mem | Host mem |  |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | ok | 116.5 | 120.4 | 8.3 | 8.6 | 1% | 274 MiB (1%) | 438 MiB |  |
| 2 | 1 | ok | 158.2 | 164.7 | 12.1 | 12.8 | 1% | 514 MiB (2%) | 203 MiB |  |
| 4 | 1 | ok | 214.4 | 220.7 | 18.1 | 18.6 | 1% | 930 MiB (4%) | 250 MiB |  |
| 8 | 1 | ok | 133.2 | 164.8 | 48.5 | 50.1 | 19% | 1.7 GiB (7%) | 346 MiB |  |
| 16 | 1 | ok | 135.6 | 162.1 | 98.7 | 101.1 | 16% | 3.5 GiB (15%) | 488 MiB |  |
| 32 | 1 | ok | 126.3 | 150.0 | 213.3 | 214.4 | 16% | 6.6 GiB (28%) | 800 MiB |  |
| 64 | 1 | ok | 131.8 | 220.7 | 290.0 | 291.3 | 40% | 13.2 GiB (55%) | 1.4 GiB |  |
| 96 | 1 | ok | 139.0 | 223.7 | 429.1 | 432.7 | 38% | 20.3 GiB (85%) | 2.4 GiB |  |
| 112 | 1 | ok | 136.9 | 224.8 | 498.2 | 500.8 | 39% | 23.6 GiB (99%) | 2.5 GiB |  |
| 120 | 1 | oom | - | - | - | - | - | - | - | skipped: needs about 25.3 GiB of device memory (scaled from batch 112), more than the 23.9 GiB budget |
| 128 | 1 | oom | - | - | - | - | - | - | - | skipped: needs about 26.3 GiB of device memory (scaled from batch 64), more than the 23.9 GiB budget |
| 1 | 2 | ok | 119.3 | 121.8 | 8.2 | 8.4 | 1% | 278 MiB (1%) | 220 MiB |  |
| 2 | 2 | ok | 159.6 | 164.3 | 12.2 | 13.0 | 2% | 538 MiB (2%) | 254 MiB |  |
| 4 | 2 | ok | 205.1 | 213.1 | 18.8 | 19.9 | 1% | 1002 MiB (4%) | 336 MiB |  |
| 8 | 2 | ok | 223.5 | 226.8 | 35.3 | 35.6 | 1% | 1.8 GiB (8%) | 486 MiB | **recommended** |
| 16 | 2 | ok | 233.8 | 235.7 | 67.9 | 68.5 | 0% | 3.6 GiB (15%) | 677 MiB |  |
| 32 | 2 | ok | 228.4 | 232.3 | 137.8 | 147.1 | 0% | 7.1 GiB (30%) | 1.0 GiB |  |
| 64 | 2 | ok | 229.7 | 230.4 | 277.8 | 279.9 | 0% | 14.1 GiB (59%) | 1.8 GiB |  |
| 96 | 2 | ok | 226.1 | 228.4 | 420.3 | 436.9 | 0% | 21.1 GiB (88%) | 3.0 GiB |  |
| 112 | 2 | ok | 227.7 | 227.8 | 491.7 | 494.9 | 0% | 22.9 GiB (96%) | 3.1 GiB |  |
| 120 | 2 | oom | - | - | - | - | - | - | - | skipped: needs about 25.3 GiB of device memory (scaled from batch 112), more than the 23.9 GiB budget |
| 128 | 2 | oom | - | - | - | - | - | - | - | skipped: needs about 27.0 GiB of device memory (scaled from batch 112), more than the 23.9 GiB budget |
| 1 | 4 | ok | 122.4 | 128.5 | 7.8 | 9.2 | 1% | 278 MiB (1%) | 292 MiB |  |
| 2 | 4 | ok | 166.3 | 171.0 | 11.7 | 13.0 | 2% | 538 MiB (2%) | 363 MiB |  |
| 4 | 4 | ok | 207.4 | 211.0 | 19.0 | 19.8 | 1% | 1002 MiB (4%) | 507 MiB |  |
| 8 | 4 | ok | 224.5 | 227.3 | 35.2 | 35.9 | 0% | 1.8 GiB (8%) | 649 MiB |  |
| 16 | 4 | ok | 233.9 | 235.4 | 68.0 | 68.5 | 0% | 3.6 GiB (15%) | 990 MiB | fastest |
| 32 | 4 | ok | 232.4 | 233.3 | 137.1 | 138.4 | 0% | 7.1 GiB (30%) | 1.7 GiB |  |
| 64 | 4 | ok | 230.0 | 230.3 | 277.9 | 280.1 | 0% | 14.1 GiB (59%) | 2.9 GiB |  |
| 96 | 4 | ok | 228.1 | 228.7 | 419.8 | 424.4 | 0% | 21.1 GiB (88%) | 5.0 GiB |  |
| 112 | 4 | ok | 228.0 | 227.9 | 491.4 | 494.7 | 0% | 22.9 GiB (96%) | 5.2 GiB |  |
| 120 | 4 | oom | - | - | - | - | - | - | - | skipped: needs about 25.3 GiB of device memory (scaled from batch 112), more than the 23.9 GiB budget |
| 128 | 4 | oom | - | - | - | - | - | - | - | skipped: needs about 27.0 GiB of device memory (scaled from batch 112), more than the 23.9 GiB budget |

**Observations**

- **Flat from batch 8 up with 2 or more workers:** 223.5–233.9 img/s, peaking at batch 16. The pick is batch 8 with 2 workers, 223.5 img/s at a 35.3 ms step p50, within 5% of the peak at half its memory (1.8 vs. 3.6 GiB).
- **GPU-bound with 2 or more workers:** data wait is ≤1.8% at every size.
- **One worker can't keep up past batch 4.** It peaks at 214.4 img/s at batch 4, then falls to 126–139 img/s with the device waiting 16–40% of the time. Its device steps run slower too (150–165 Dev img/s at batch 8–32, against about 230 with 2 workers), consistent with the GPU clocking down between steps.
- **Memory sets the ceiling.** Each image adds about 225 MiB (14.1 GiB at batch 64), and batch 112, the largest that fit, used 22.9–23.6 GiB (96–99% of the 23.9 GiB budget). Batch 120 was projected to need 25.3 GiB and skipped.
- **Against the M4 Pro:** 2.4× its pick (223.5 vs. 94.4 img/s), and throughput holds as batches grow, where the M4 Pro's fell 65% by batch 128. Precision differs: bf16 here, fp16 on the M4 Pro.

**Reproduce**

```bash
uv run batch-bench run -m segformer-b0 --precision bf16 --num-workers 1,2,4
```

<details>
<summary>All runs (1)</summary>

| Run | Batch sizes | Recommended | Fastest | Data |
| --- | ---: | ---: | ---: | --- |
| 2026-10-26 10:15 UTC | 1–128 | 8 (223.5 img/s) | 16 (233.9 img/s) | [JSON](https://github.com/justinrmiller/batch-bench/blob/main/benchmarks/amd-r9700/20261026-101552-rocm0.json) · [CSV](https://github.com/justinrmiller/batch-bench/blob/main/benchmarks/amd-r9700/20261026-101552-rocm0.csv) |

</details>

## segformer-b5

[`nvidia/segformer-b5-finetuned-ade-640-640`](https://huggingface.co/nvidia/segformer-b5-finetuned-ade-640-640) · SegFormer-B5 semantic segmentation, ADE20k, 640x640 · 84.7M parameters

### Apple M4 Pro (MPS)

_No results yet._ Run `uv run batch-bench run -m segformer-b5` on this machine.

### AMD Radeon AI PRO R9700 (ROCm)

**Recommended: batch 4, 1 worker.** 23.5 img/s, step p50 169.8 ms, peak memory 4.2 GiB (17% of the 23.9 GiB budget). Fastest: batch 16 at 24.4 img/s. Largest batch that fit: 24 (first out-of-memory at 32).

<sub>Inference · bf16 autocast · 1, 2, 4 DataLoader workers · synthetic 640×480 JPEGs · 3 warmup + 16 measured batches per trial · batch-bench 0.1.0, torch 2.14.1+rocm7.2, transformers 5.20.1, Python 3.12.15, HIP 7.2.53211 · run 2026-10-26 10:21 UTC</sub>

| Batch | Workers | Status | img/s | Dev img/s | p50 ms | p95 ms | Wait | Peak mem | Host mem |  |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | ok | 21.0 | 21.0 | 47.7 | 48.0 | 0% | 1.2 GiB (5%) | 477 MiB |  |
| 2 | 1 | ok | 21.7 | 21.9 | 91.3 | 93.3 | 0% | 2.3 GiB (10%) | 242 MiB |  |
| 4 | 1 | ok | 23.5 | 23.6 | 169.8 | 170.3 | 0% | 4.2 GiB (17%) | 325 MiB | **recommended** |
| 8 | 1 | ok | 24.1 | 24.1 | 332.2 | 333.2 | 0% | 7.9 GiB (33%) | 449 MiB |  |
| 16 | 1 | ok | 24.4 | 24.4 | 655.3 | 657.4 | 0% | 15.5 GiB (65%) | 747 MiB | fastest |
| 24 | 1 | ok | 24.2 | 24.2 | 991.3 | 993.9 | 0% | 23.7 GiB (99%) | 855 MiB |  |
| 32 | 1 | oom | - | - | - | - | - | - | - | skipped: needs about 30.6 GiB of device memory (scaled from batch 16), more than the 23.9 GiB budget |
| 1 | 2 | ok | 21.4 | 21.5 | 46.6 | 47.4 | 0% | 1.3 GiB (5%) | 262 MiB |  |
| 2 | 2 | ok | 21.6 | 21.6 | 92.5 | 93.0 | 0% | 2.4 GiB (10%) | 322 MiB |  |
| 4 | 2 | ok | 23.4 | 23.4 | 171.0 | 171.5 | 0% | 4.4 GiB (18%) | 414 MiB |  |
| 8 | 2 | ok | 24.0 | 24.0 | 333.7 | 334.6 | 0% | 8.3 GiB (35%) | 613 MiB |  |
| 16 | 2 | ok | 24.3 | 24.3 | 658.5 | 661.0 | 0% | 16.1 GiB (67%) | 1.0 GiB |  |
| 24 | 2 | ok | 24.2 | 24.2 | 992.5 | 999.5 | 0% | 22.9 GiB (96%) | 1.1 GiB |  |
| 32 | 2 | oom | - | - | - | - | - | - | - | skipped: needs about 31.4 GiB of device memory (scaled from batch 24), more than the 23.9 GiB budget |
| 1 | 4 | ok | 21.7 | 21.9 | 45.7 | 47.0 | 0% | 1.3 GiB (5%) | 367 MiB |  |
| 2 | 4 | ok | 21.6 | 21.6 | 92.4 | 92.9 | 0% | 2.4 GiB (10%) | 485 MiB |  |
| 4 | 4 | ok | 23.3 | 23.4 | 171.1 | 171.4 | 0% | 4.4 GiB (18%) | 592 MiB |  |
| 8 | 4 | ok | 23.9 | 24.0 | 333.8 | 337.0 | 0% | 8.3 GiB (35%) | 936 MiB |  |
| 16 | 4 | ok | 24.3 | 24.3 | 658.7 | 663.5 | 0% | 16.1 GiB (67%) | 1.6 GiB |  |
| 24 | 4 | ok | 24.2 | 24.1 | 994.8 | 997.6 | 0% | 22.9 GiB (96%) | 1.9 GiB |  |
| 32 | 4 | oom | - | - | - | - | - | - | - | skipped: needs about 31.4 GiB of device memory (scaled from batch 24), more than the 23.9 GiB budget |

**Observations**

- **GPU-bound and flat:** 21.0–24.4 img/s at every batch size and worker count, with data wait ≤0.3%. Device time per image is 41–48 ms, about 10× SegFormer-B0's, from 22× the parameters (84.7M vs. 3.8M) at 640 px instead of 512.
- **The pick is batch 4 with 1 worker:** 23.5 img/s at a 169.8 ms step p50 and 4.2 GiB. Batch 16 is the fastest at 24.4 img/s, 3.8% more for nearly 4× the latency and memory.
- **Workers don't matter:** one keeps the GPU fed, and 2 or 4 are within 3% of it.
- **Memory sets the ceiling at batch 24:** about 1 GiB per image, 22.9–23.7 GiB at 24 (96–99% of the budget). Batch 32 was projected to need 30.6–31.4 GiB and skipped.

**Reproduce**

```bash
uv run batch-bench run -m segformer-b5 --precision bf16 --num-workers 1,2,4
```

<details>
<summary>All runs (1)</summary>

| Run | Batch sizes | Recommended | Fastest | Data |
| --- | ---: | ---: | ---: | --- |
| 2026-10-26 10:21 UTC | 1–32 | 4 (23.5 img/s) | 16 (24.4 img/s) | [JSON](https://github.com/justinrmiller/batch-bench/blob/main/benchmarks/amd-r9700/20261026-102148-rocm0.json) · [CSV](https://github.com/justinrmiller/batch-bench/blob/main/benchmarks/amd-r9700/20261026-102148-rocm0.csv) |

</details>

## upernet-convnext-small

[`openmmlab/upernet-convnext-small`](https://huggingface.co/openmmlab/upernet-convnext-small) · UperNet + ConvNeXt-S semantic segmentation, ADE20k · 81.9M parameters

### Apple M4 Pro (MPS)

_No results yet._ Run `uv run batch-bench run -m upernet-convnext-small` on this machine.

### AMD Radeon AI PRO R9700 (ROCm)

**Recommended: batch 4, 1 worker.** 47.2 img/s, step p50 84.3 ms, peak memory 3.3 GiB (14% of the 23.9 GiB budget). Fastest: batch 16 at 48.6 img/s. Largest batch that fit: 40 (first out-of-memory at 48).

<sub>Inference · bf16 autocast · 1, 2, 4 DataLoader workers · synthetic 640×480 JPEGs · 3 warmup + 16 measured batches per trial · batch-bench 0.1.0, torch 2.14.1+rocm7.2, transformers 5.20.1, Python 3.12.15, HIP 7.2.53211 · run 2026-10-26 10:30 UTC</sub>

| Batch | Workers | Status | img/s | Dev img/s | p50 ms | p95 ms | Wait | Peak mem | Host mem |  |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | ok | 40.4 | 41.0 | 24.4 | 24.6 | 1% | 1.4 GiB (6%) | 458 MiB |  |
| 2 | 1 | ok | 45.2 | 45.7 | 43.7 | 44.2 | 0% | 1.8 GiB (8%) | 207 MiB |  |
| 4 | 1 | ok | 47.2 | 47.4 | 84.3 | 84.6 | 0% | 3.3 GiB (14%) | 256 MiB | **recommended** |
| 8 | 1 | ok | 48.3 | 48.4 | 165.4 | 165.8 | 0% | 5.1 GiB (21%) | 350 MiB |  |
| 16 | 1 | ok | 48.2 | 48.2 | 332.0 | 333.7 | 0% | 9.7 GiB (40%) | 502 MiB |  |
| 32 | 1 | ok | 47.5 | 47.5 | 673.4 | 676.1 | 0% | 19.1 GiB (80%) | 821 MiB |  |
| 40 | 1 | ok | 47.8 | 47.8 | 836.3 | 838.2 | 0% | 23.8 GiB (100%) | 834 MiB |  |
| 48 | 1 | oom | - | - | - | - | - | - | - | skipped: needs about 28.5 GiB of device memory (scaled from batch 32), more than the 23.9 GiB budget |
| 64 | 1 | oom | - | - | - | - | - | - | - | skipped: needs about 37.9 GiB of device memory (scaled from batch 32), more than the 23.9 GiB budget |
| 1 | 2 | ok | 40.3 | 40.9 | 24.5 | 24.6 | 0% | 1.4 GiB (6%) | 222 MiB |  |
| 2 | 2 | ok | 45.0 | 45.3 | 44.1 | 44.3 | 0% | 2.0 GiB (8%) | 260 MiB |  |
| 4 | 2 | ok | 47.3 | 47.5 | 84.2 | 84.4 | 0% | 3.8 GiB (16%) | 342 MiB |  |
| 8 | 2 | ok | 48.4 | 48.5 | 164.9 | 165.4 | 0% | 6.5 GiB (27%) | 437 MiB |  |
| 16 | 2 | ok | 48.5 | 48.6 | 329.3 | 329.6 | 0% | 12.1 GiB (51%) | 658 MiB |  |
| 32 | 2 | ok | 47.9 | 47.9 | 667.5 | 669.0 | 0% | 22.7 GiB (95%) | 1.1 GiB |  |
| 40 | 2 | ok | 47.8 | 47.8 | 836.8 | 839.0 | 0% | 23.7 GiB (99%) | 1.1 GiB |  |
| 48 | 2 | oom | - | - | - | - | - | - | - | skipped: needs about 28.5 GiB of device memory (scaled from batch 40), more than the 23.9 GiB budget |
| 64 | 2 | oom | - | - | - | - | - | - | - | skipped: needs about 37.9 GiB of device memory (scaled from batch 40), more than the 23.9 GiB budget |
| 1 | 4 | ok | 40.4 | 40.9 | 24.4 | 24.5 | 0% | 1.4 GiB (6%) | 293 MiB |  |
| 2 | 4 | ok | 45.0 | 45.3 | 44.1 | 44.4 | 0% | 2.0 GiB (8%) | 369 MiB |  |
| 4 | 4 | ok | 47.3 | 47.5 | 84.2 | 84.5 | 0% | 3.8 GiB (16%) | 519 MiB |  |
| 8 | 4 | ok | 48.5 | 48.6 | 164.7 | 165.1 | 0% | 6.5 GiB (27%) | 610 MiB |  |
| 16 | 4 | ok | 48.6 | 48.6 | 328.9 | 329.7 | 0% | 12.1 GiB (51%) | 990 MiB | fastest |
| 32 | 4 | ok | 47.8 | 47.9 | 667.7 | 672.8 | 0% | 22.7 GiB (95%) | 1.8 GiB |  |
| 40 | 4 | ok | 47.7 | 47.7 | 837.9 | 841.4 | 0% | 23.7 GiB (99%) | 1.8 GiB |  |
| 48 | 4 | oom | - | - | - | - | - | - | - | skipped: needs about 28.5 GiB of device memory (scaled from batch 40), more than the 23.9 GiB budget |
| 64 | 4 | oom | - | - | - | - | - | - | - | skipped: needs about 37.9 GiB of device memory (scaled from batch 40), more than the 23.9 GiB budget |

**Observations**

- **GPU-bound and flat:** 40.3–48.6 img/s at every batch size and worker count, with data wait ≤0.5%. From batch 4 up, device time per image holds at 20.6–21.1 ms.
- **The pick is batch 4 with 1 worker:** 47.2 img/s at an 84.3 ms step p50 and 3.3 GiB, 2.9% below the fastest result (batch 16 with 4 workers, 48.6 img/s at 328.9 ms).
- **Workers don't matter:** 1, 2 and 4 are within 1% of each other at every batch size.
- **Memory sets the ceiling at batch 40:** 23.7–23.8 GiB, 99–100% of the budget. Batch 48 was projected to need 28.5 GiB and skipped.
- **Half SegFormer-B5's device time per image** (21 vs. 41 ms) at a similar size (81.9M vs. 84.7M parameters), on 512 px inputs instead of 640.

**Reproduce**

```bash
uv run batch-bench run -m upernet-convnext-small --precision bf16 --num-workers 1,2,4
```

<details>
<summary>All runs (1)</summary>

| Run | Batch sizes | Recommended | Fastest | Data |
| --- | ---: | ---: | ---: | --- |
| 2026-10-26 10:30 UTC | 1–64 | 4 (47.2 img/s) | 16 (48.6 img/s) | [JSON](https://github.com/justinrmiller/batch-bench/blob/main/benchmarks/amd-r9700/20261026-103016-rocm0.json) · [CSV](https://github.com/justinrmiller/batch-bench/blob/main/benchmarks/amd-r9700/20261026-103016-rocm0.csv) |

</details>

## mask2former-swin-tiny

[`facebook/mask2former-swin-tiny-coco-instance`](https://huggingface.co/facebook/mask2former-swin-tiny-coco-instance) · Mask2Former + Swin-T instance segmentation, COCO · 47.4M parameters

### Apple M4 Pro (MPS)

_No results yet._ Run `uv run batch-bench run -m mask2former-swin-tiny` on this machine.

### AMD Radeon AI PRO R9700 (ROCm)

**Recommended: batch 8, 1 worker.** 89.0 img/s, step p50 89.5 ms, peak memory 1.7 GiB (7% of the 23.9 GiB budget). Fastest: batch 16 at 91.5 img/s. Largest batch that fit: 120 (first out-of-memory at 128).

<sub>Inference · bf16 autocast · 1, 2, 4 DataLoader workers · synthetic 640×480 JPEGs · 3 warmup + 16 measured batches per trial · batch-bench 0.1.0, torch 2.14.1+rocm7.2, transformers 5.20.1, Python 3.12.15, HIP 7.2.53211 · run 2026-10-26 11:00 UTC</sub>

| Batch | Workers | Status | img/s | Dev img/s | p50 ms | p95 ms | Wait | Peak mem | Host mem |  |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | ok | 28.1 | 28.6 | 35.0 | 37.0 | 0% | 460 MiB (2%) | 716 MiB |  |
| 2 | 1 | ok | 50.0 | 50.1 | 39.9 | 40.3 | 0% | 638 MiB (3%) | 282 MiB |  |
| 4 | 1 | ok | 78.6 | 79.1 | 50.6 | 50.7 | 0% | 1014 MiB (4%) | 322 MiB |  |
| 8 | 1 | ok | 89.0 | 89.4 | 89.5 | 89.6 | 0% | 1.7 GiB (7%) | 425 MiB | **recommended** |
| 16 | 1 | ok | 91.3 | 91.8 | 174.4 | 176.5 | 0% | 3.3 GiB (14%) | 609 MiB |  |
| 32 | 1 | ok | 90.4 | 90.8 | 352.3 | 358.4 | 0% | 6.5 GiB (27%) | 873 MiB |  |
| 64 | 1 | ok | 90.5 | 90.6 | 706.1 | 708.0 | 0% | 11.6 GiB (49%) | 1.3 GiB |  |
| 96 | 1 | ok | 90.4 | 90.4 | 1061.6 | 1064.0 | 0% | 17.3 GiB (73%) | 1.9 GiB |  |
| 112 | 1 | ok | 90.7 | 90.8 | 1233.9 | 1235.9 | 0% | 21.8 GiB (91%) | 1.9 GiB |  |
| 120 | 1 | ok | 90.8 | 90.8 | 1321.3 | 1323.2 | 0% | 23.3 GiB (97%) | 2.4 GiB |  |
| 128 | 1 | oom | - | - | - | - | - | 23.1 GiB (97%) | 2.3 GiB | OutOfMemoryError: CUDA out of memory. Tried to allocate 4.43 GiB. GPU 0 has a total capacity of 31.86 GiB of which 11.12 |
| 1 | 2 | ok | 29.5 | 29.6 | 33.8 | 34.5 | 0% | 592 MiB (2%) | 300 MiB |  |
| 2 | 2 | ok | 50.0 | 49.9 | 40.1 | 41.6 | 0% | 660 MiB (3%) | 341 MiB |  |
| 4 | 2 | ok | 77.8 | 77.8 | 51.4 | 51.7 | 0% | 1.0 GiB (4%) | 416 MiB |  |
| 8 | 2 | ok | 88.2 | 88.6 | 90.3 | 90.9 | 0% | 1.8 GiB (8%) | 512 MiB |  |
| 16 | 2 | ok | 91.4 | 91.6 | 174.7 | 175.3 | 0% | 3.4 GiB (14%) | 760 MiB |  |
| 32 | 2 | ok | 90.6 | 90.7 | 352.9 | 353.3 | 0% | 6.5 GiB (27%) | 1.1 GiB |  |
| 64 | 2 | ok | 90.6 | 90.6 | 706.3 | 706.8 | 0% | 12.7 GiB (53%) | 1.8 GiB |  |
| 96 | 2 | ok | 90.3 | 90.4 | 1062.4 | 1063.9 | 0% | 18.9 GiB (79%) | 2.6 GiB |  |
| 112 | 2 | ok | 90.7 | 90.8 | 1234.2 | 1235.6 | 0% | 22.0 GiB (92%) | 2.7 GiB |  |
| 120 | 2 | ok | 90.7 | 90.8 | 1322.0 | 1325.2 | 0% | 23.6 GiB (99%) | 3.4 GiB |  |
| 128 | 2 | oom | - | - | - | - | - | - | - | skipped: needs about 24.8 GiB of device memory (scaled from batch 120), more than the 23.9 GiB budget |
| 1 | 4 | ok | 29.7 | 29.9 | 33.4 | 34.5 | 0% | 1.7 GiB (7%) | 372 MiB |  |
| 2 | 4 | ok | 50.8 | 51.3 | 39.0 | 40.6 | 0% | 660 MiB (3%) | 446 MiB |  |
| 4 | 4 | ok | 78.4 | 78.9 | 50.7 | 51.4 | 0% | 1.0 GiB (4%) | 588 MiB |  |
| 8 | 4 | ok | 88.7 | 89.0 | 89.9 | 90.2 | 0% | 1.8 GiB (8%) | 688 MiB |  |
| 16 | 4 | ok | 91.5 | 91.7 | 174.4 | 175.1 | 0% | 3.4 GiB (14%) | 1.1 GiB | fastest |
| 32 | 4 | ok | 90.7 | 90.8 | 352.6 | 353.3 | 0% | 6.5 GiB (27%) | 1.7 GiB |  |
| 64 | 4 | ok | 90.6 | 90.6 | 706.3 | 707.3 | 0% | 12.7 GiB (53%) | 2.9 GiB |  |
| 96 | 4 | ok | 90.3 | 90.4 | 1062.3 | 1063.6 | 0% | 18.9 GiB (79%) | 4.2 GiB |  |
| 112 | 4 | ok | 90.7 | 90.8 | 1233.9 | 1235.7 | 0% | 22.0 GiB (92%) | 4.3 GiB |  |
| 120 | 4 | ok | 90.7 | 90.7 | 1322.6 | 1324.2 | 0% | 23.6 GiB (99%) | 5.5 GiB |  |
| 128 | 4 | oom | - | - | - | - | - | - | - | skipped: needs about 25.2 GiB of device memory (scaled from batch 120), more than the 23.9 GiB budget |

**Observations**

- **GPU-bound and flat from batch 8 up:** 88.2–91.5 img/s at every worker count, with data wait ≤0.2%. Device time per image falls from 35 ms at batch 1 to about 11 ms at 8 and stays there.
- **The pick is batch 8 with 1 worker:** 89.0 img/s at an 89.5 ms step p50 and 1.7 GiB, 2.7% below the fastest result (batch 16 with 4 workers, 91.5 img/s). Batch 1 gets 28.1 img/s, so batching to 8 gains 3.2×.
- **Workers don't matter:** 1, 2 and 4 are within 2% of each other from batch 2 up.
- **Memory sets the ceiling at batch 120:** 23.3–23.6 GiB (97–99% of the budget). Batch 128 ran out of memory with 1 worker, where the projection from batch 64 put it just under the budget, and was skipped with 2 and 4 (projected 24.8–25.2 GiB).

**Reproduce**

```bash
uv run batch-bench run -m mask2former-swin-tiny --precision bf16 --num-workers 1,2,4
```

<details>
<summary>All runs (1)</summary>

| Run | Batch sizes | Recommended | Fastest | Data |
| --- | ---: | ---: | ---: | --- |
| 2026-10-26 11:00 UTC | 1–128 | 8 (89.0 img/s) | 16 (91.5 img/s) | [JSON](https://github.com/justinrmiller/batch-bench/blob/main/benchmarks/amd-r9700/20261026-110001-rocm0.json) · [CSV](https://github.com/justinrmiller/batch-bench/blob/main/benchmarks/amd-r9700/20261026-110001-rocm0.csv) |

</details>
