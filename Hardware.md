The machines behind the results. Software versions come from the latest run on each machine.

## Apple M4 Pro (MPS)

|  |  |
| --- | --- |
| **Chip** | Apple M4 Pro: 12-core CPU (8 performance + 4 efficiency), 16-core GPU |
| **Memory** | 48 GB unified |
| **Backend** | PyTorch MPS (`uv sync --extra mps`) |
| **batch-bench default workers** | 11 (CPUs − 1) |
| **OS** | macOS 27.0.1 |
| **Memory budget** | 37.4 GiB |
| **Software** | Python 3.12.11, torch 2.14.1, transformers 5.20.1, batch-bench 0.1.0 |
| **Models run** | `clip-vit-b32`, `segformer-b0` |

- The memory budget is Metal's recommended working set, not the full 48 GB. batch-bench caps MPS at 1.0× of it so an oversized batch fails with out-of-memory instead of swapping.
- MPS has no peak-memory counters. batch-bench polls `driver_allocated_memory()` after every step, so peak memory is approximate and moves in coarse steps.
- DataLoader workers start with `spawn` and share unified memory with the GPU.

## AMD Radeon AI PRO R9700 (ROCm)

|  |  |
| --- | --- |
| **GPU** | AMD Radeon AI PRO R9700: RDNA 4 (`gfx1201`), 64 compute units, 32 GB |
| **Host** | AMD Ryzen 5 5600X (6 cores, 12 threads), 64 GB RAM, Ubuntu 26.04.1 LTS |
| **Backend** | PyTorch ROCm 7.2 wheels (`uv sync --extra rocm`) |
| **batch-bench default workers** | 11 (CPUs − 1) |
| **OS** | Linux-7.0.0-38-generic-x86_64-with-glibc2.43 |
| **Arch** | `gfx1201` |
| **Memory budget** | 23.9 GiB of the 31.9 GiB the device reports |
| **Software** | Python 3.12.15, torch 2.14.1+rocm7.2, transformers 5.20.1, batch-bench 0.1.0 |
| **Models run** | `clip-vit-b32`, `clip-vit-l14`, `detr-resnet-50`, `dfine-small`, `dinov2-base`, `dinov2-small`, `mask2former-swin-tiny`, `rtdetr-r50`, `rtdetr-v2-r18`, `segformer-b0`, `segformer-b5`, `siglip2-base`, `upernet-convnext-small`, `yolos-small` |

- MIOpen searches for kernels the first time it sees each batch shape. Warmup absorbs it, so the numbers are unaffected, but first runs take longer.
- The card also drives the desktop, so runs use 75% of it (`--memory-fraction`'s default), a 23.9 GiB budget. Sweeps that filled it crashed GNOME Shell, and the ROCm runtime uses another 1–4.6 GiB beyond PyTorch's cap.
- PyTorch's ROCm build drives the GPU through the `torch.cuda` API, so out-of-memory errors in the results tables read *CUDA out of memory*.
- The DataLoader workers share a 6-core CPU with the process that feeds the GPU, so input-bound models are limited by the host, not the card.
