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
| **GPU** | AMD Radeon AI PRO R9700: RDNA 4 (`gfx1201`), 32 GB |
| **Backend** | PyTorch ROCm 7.2 wheels (`uv sync --extra rocm`) |
| **Host** | _To be added with the first results._ |
| **Results** | _None yet._ |

- MIOpen searches for kernels the first time it sees each batch shape. Warmup absorbs it, so the numbers are unaffected, but first runs take longer.
