SegFormer and UperNet return per-pixel class logits (semantic segmentation); Mask2Former returns mask and class predictions per query (instance segmentation).

Each model below has one section per test machine ([Hardware](Hardware)). The summary shows the recommended batch size and the end-to-end throughput it gets in inference; — means not run yet.

| Model | Apple M4 Pro (MPS) | AMD Radeon AI PRO R9700 (ROCm) |
| --- | ---: | ---: |
| [segformer-b0](#segformer-b0) | **4** · 94 img/s | **8** · 232 img/s |
| [segformer-b5](#segformer-b5) | — | — |
| [upernet-convnext-small](#upernet-convnext-small) | — | — |
| [mask2former-swin-tiny](#mask2former-swin-tiny) | — | — |

## segformer-b0

[`nvidia/segformer-b0-finetuned-ade-512-512`](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512) · SegFormer-B0 semantic segmentation, ADE20k, 512x512 · 3.8M parameters · default preset for `-t image-segmentation`

| Machine | Recommended batch | img/s | Step p50 ms | Peak mem | Fastest batch (img/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Apple M4 Pro (MPS) | **4** | 94.4 | 42.2 | 1.2 GiB (3%) | 8 (94.5) |
| AMD Radeon AI PRO R9700 (ROCm) | **8** | 232.2 | 34.3 | 1.8 GiB (6%) | 16 (237.0) |

### Apple M4 Pro (MPS)

**Recommended: batch 4, 1 worker.** 94.4 img/s, step p50 42.2 ms, peak memory 1.2 GiB (3% of the 37.4 GiB budget). Fastest: batch 8 at 94.5 img/s. Largest batch that fit: 128 (no out-of-memory).

<sub>Inference · fp16 autocast · 1 DataLoader worker · synthetic 640×480 JPEGs · 3 warmup + 16 measured batches per trial · batch-bench 0.1.0, torch 2.14.1, transformers 5.20.1, Python 3.12.11, macOS 27.0.1 · run 2026-10-18 21:24 UTC</sub>

| Batch | Workers | Status | img/s | Dev img/s | p50 ms | p95 ms | Wait | Peak mem |  |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | ok | 78.8 | 79.5 | 12.6 | 12.8 | 1% | 1.1 GiB (3%) |  |
| 2 | 1 | ok | 86.9 | 87.4 | 22.9 | 23.3 | 1% | 1.1 GiB (3%) |  |
| 4 | 1 | ok | 94.4 | 94.8 | 42.2 | 42.5 | 1% | 1.2 GiB (3%) | **recommended** |
| 8 | 1 | ok | 94.5 | 94.8 | 84.4 | 84.7 | 0% | 2.2 GiB (6%) | fastest |
| 16 | 1 | ok | 80.7 | 80.5 | 198.7 | 200.2 | 0% | 2.8 GiB (8%) |  |
| 32 | 1 | ok | 76.5 | 76.6 | 417.7 | 419.0 | 0% | 5.1 GiB (14%) |  |
| 64 | 1 | ok | 72.3 | 72.3 | 884.6 | 888.2 | 0% | 10.6 GiB (28%) |  |
| 128 | 1 | ok | 33.1 | 33.1 | 3862.5 | 3877.9 | 0% | 17.7 GiB (47%) |  |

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

**Recommended: batch 8, 2 workers.** 232.2 img/s, step p50 34.3 ms, peak memory 1.8 GiB (6% of the 31.7 GiB budget). Fastest: batch 16 at 237.0 img/s. Largest batch that fit: 144 (first out-of-memory at 160).

<sub>Inference · bf16 autocast · 1, 2, 4 DataLoader workers · synthetic 640×480 JPEGs · 3 warmup + 16 measured batches per trial · batch-bench 0.1.0, torch 2.14.1+rocm7.2, transformers 5.20.1, Python 3.12.15, HIP 7.2.53211 · run 2026-10-18 22:16 UTC</sub>

| Batch | Workers | Status | img/s | Dev img/s | p50 ms | p95 ms | Wait | Peak mem |  |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | ok | 124.4 | 124.5 | 8.0 | 8.6 | 1% | 274 MiB (1%) |  |
| 2 | 1 | ok | 162.7 | 163.4 | 12.2 | 12.9 | 1% | 514 MiB (2%) |  |
| 4 | 1 | ok | 219.5 | 221.9 | 18.0 | 18.2 | 1% | 930 MiB (3%) |  |
| 8 | 1 | ok | 140.1 | 185.6 | 43.1 | 44.0 | 25% | 1.7 GiB (5%) |  |
| 16 | 1 | ok | 136.6 | 200.8 | 79.7 | 81.1 | 32% | 3.5 GiB (11%) |  |
| 32 | 1 | ok | 130.8 | 213.2 | 150.1 | 150.8 | 39% | 6.6 GiB (21%) |  |
| 64 | 1 | ok | 145.2 | 221.9 | 288.4 | 291.5 | 35% | 13.2 GiB (42%) |  |
| 128 | 1 | ok | 146.7 | 229.9 | 556.8 | 561.2 | 36% | 27.0 GiB (85%) |  |
| 144 | 1 | ok | 141.8 | 230.5 | 624.7 | 627.6 | 38% | 30.3 GiB (96%) |  |
| 160 | 1 | oom | - | - | - | - | - | 31.2 GiB (98%) | OutOfMemoryError: CUDA out of memory. Tried to allocate 1.25 GiB. GPU 0 has a total capacity of 31.86 GiB of which 160.0 |
| 192 | 1 | oom | - | - | - | - | - | 27.5 GiB (87%) | OutOfMemoryError: CUDA out of memory. Tried to allocate 6.00 GiB. GPU 0 has a total capacity of 31.86 GiB of which 5.94  |
| 256 | 1 | oom | - | - | - | - | - | 20.7 GiB (65%) | OutOfMemoryError: CUDA out of memory. Tried to allocate 16.00 GiB. GPU 0 has a total capacity of 31.86 GiB of which 13.5 |
| 1 | 2 | ok | 121.7 | 124.0 | 8.1 | 9.0 | 1% | 278 MiB (1%) |  |
| 2 | 2 | ok | 169.5 | 167.9 | 11.9 | 12.3 | 1% | 538 MiB (2%) |  |
| 4 | 2 | ok | 221.3 | 223.2 | 17.9 | 18.2 | 1% | 1002 MiB (3%) |  |
| 8 | 2 | ok | 232.2 | 233.3 | 34.3 | 34.5 | 1% | 1.8 GiB (6%) | **recommended** |
| 16 | 2 | ok | 237.0 | 237.9 | 67.3 | 67.6 | 0% | 3.6 GiB (11%) | fastest |
| 32 | 2 | ok | 233.9 | 234.3 | 136.6 | 137.2 | 0% | 7.1 GiB (22%) |  |
| 64 | 2 | ok | 230.4 | 231.0 | 277.0 | 279.6 | 0% | 14.1 GiB (44%) |  |
| 128 | 2 | ok | 231.5 | 231.7 | 552.4 | 554.1 | 0% | 28.0 GiB (88%) |  |
| 144 | 2 | ok | 230.1 | 231.7 | 621.5 | 643.0 | 0% | 29.4 GiB (93%) |  |
| 160 | 2 | oom | - | - | - | - | - | 30.0 GiB (95%) | OutOfMemoryError: CUDA out of memory. Tried to allocate 5.00 GiB. GPU 0 has a total capacity of 31.86 GiB of which 4.90  |
| 192 | 2 | oom | - | - | - | - | - | 30.0 GiB (95%) | OutOfMemoryError: CUDA out of memory. Tried to allocate 6.00 GiB. GPU 0 has a total capacity of 31.86 GiB of which 5.64  |
| 256 | 2 | oom | - | - | - | - | - | 24.0 GiB (76%) | OutOfMemoryError: CUDA out of memory. Tried to allocate 16.00 GiB. GPU 0 has a total capacity of 31.86 GiB of which 13.1 |
| 1 | 4 | ok | 122.5 | 129.5 | 7.7 | 9.8 | 1% | 278 MiB (1%) |  |
| 2 | 4 | ok | 172.2 | 167.7 | 11.9 | 13.0 | 1% | 538 MiB (2%) |  |
| 4 | 4 | ok | 221.6 | 224.3 | 17.8 | 18.5 | 1% | 1002 MiB (3%) |  |
| 8 | 4 | ok | 232.9 | 233.8 | 34.2 | 34.5 | 0% | 1.8 GiB (6%) |  |
| 16 | 4 | ok | 236.9 | 237.2 | 67.4 | 67.8 | 0% | 3.6 GiB (11%) |  |
| 32 | 4 | ok | 233.1 | 233.5 | 137.0 | 137.6 | 0% | 7.1 GiB (22%) |  |
| 64 | 4 | ok | 230.5 | 230.7 | 277.5 | 279.0 | 0% | 14.1 GiB (44%) |  |
| 128 | 4 | ok | 231.7 | 231.8 | 552.2 | 553.3 | 0% | 28.0 GiB (88%) |  |
| 144 | 4 | ok | 231.2 | 231.5 | 622.0 | 626.6 | 0% | 29.4 GiB (93%) |  |
| 160 | 4 | oom | - | - | - | - | - | 30.0 GiB (95%) | OutOfMemoryError: CUDA out of memory. Tried to allocate 5.00 GiB. GPU 0 has a total capacity of 31.86 GiB of which 4.90  |
| 192 | 4 | oom | - | - | - | - | - | 30.0 GiB (95%) | OutOfMemoryError: CUDA out of memory. Tried to allocate 6.00 GiB. GPU 0 has a total capacity of 31.86 GiB of which 5.64  |
| 256 | 4 | oom | - | - | - | - | - | 24.0 GiB (76%) | OutOfMemoryError: CUDA out of memory. Tried to allocate 16.00 GiB. GPU 0 has a total capacity of 31.86 GiB of which 13.1 |

**Observations**

- **Flat from batch 8 up.** With 2 workers, every batch from 8 to 144 gets 230.1–237.0 img/s, within 3% of the peak at 16. Device time per image settles at 4.2–4.3 ms, so bigger batches add only latency and memory: step p50 is 34.3 ms at the pick and 552.4 ms at 128.
- **GPU-bound with 2 or more workers.** Data wait is ≤1.1% at every size, and 4 workers are within 0.5% of 2 from batch 8 up.
- **One worker can't keep up past batch 4.** It peaks at 219.5 img/s at batch 4, then falls to 130.8–146.7 img/s, 37–44% below 2 workers, with the GPU waiting 25–39% of the time.
- **Memory sets the upper limit, not throughput.** With 2 workers, each image adds about 223 MiB: 1.8 GiB (6%) at the pick, 28.0 GiB (88%) at 128 and 29.4 GiB (93%) at 144, the largest batch that fit. Batch 160 ran out of memory.
- **Against the M4 Pro:** 2.5× its pick (232.2 vs. 94.4 img/s), and throughput holds as batches grow where the M4 Pro's fell 65% by batch 128. Peak memory at 128 is 28.0 GiB here vs. 17.7 GiB there, but ROCm reads PyTorch's peak counters while MPS is sampled after each step, so treat that gap as approximate. Precision differs: bf16 here, fp16 on the M4 Pro.
- **Steps are steady.** From batch 4 up, p95 is within 3.7% of p50 at every worker count.

**Reproduce**

```bash
uv run batch-bench run -m segformer-b0 --precision bf16 --num-workers 1,2,4 --max-batch-size 256
```

<details>
<summary>All runs (1)</summary>

| Run | Batch sizes | Recommended | Fastest | Data |
| --- | ---: | ---: | ---: | --- |
| 2026-10-18 22:16 UTC | 1–256 | 8 (232.2 img/s) | 16 (237.0 img/s) | [JSON](https://github.com/justinrmiller/batch-bench/blob/main/benchmarks/amd-r9700/20261018-221627-rocm0.json) · [CSV](https://github.com/justinrmiller/batch-bench/blob/main/benchmarks/amd-r9700/20261018-221627-rocm0.csv) |

</details>

## segformer-b5

[`nvidia/segformer-b5-finetuned-ade-640-640`](https://huggingface.co/nvidia/segformer-b5-finetuned-ade-640-640) · SegFormer-B5 semantic segmentation, ADE20k, 640x640

### Apple M4 Pro (MPS)

_No results yet._ Run `uv run batch-bench run -m segformer-b5` on this machine.

### AMD Radeon AI PRO R9700 (ROCm)

_No results yet._ Run `uv run batch-bench run -m segformer-b5` on this machine.

## upernet-convnext-small

[`openmmlab/upernet-convnext-small`](https://huggingface.co/openmmlab/upernet-convnext-small) · UperNet + ConvNeXt-S semantic segmentation, ADE20k

### Apple M4 Pro (MPS)

_No results yet._ Run `uv run batch-bench run -m upernet-convnext-small` on this machine.

### AMD Radeon AI PRO R9700 (ROCm)

_No results yet._ Run `uv run batch-bench run -m upernet-convnext-small` on this machine.

## mask2former-swin-tiny

[`facebook/mask2former-swin-tiny-coco-instance`](https://huggingface.co/facebook/mask2former-swin-tiny-coco-instance) · Mask2Former + Swin-T instance segmentation, COCO

### Apple M4 Pro (MPS)

_No results yet._ Run `uv run batch-bench run -m mask2former-swin-tiny` on this machine.

### AMD Radeon AI PRO R9700 (ROCm)

_No results yet._ Run `uv run batch-bench run -m mask2former-swin-tiny` on this machine.
