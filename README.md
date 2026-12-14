# 2D Heat Equation Solver: C++ and CUDA

A 2D heat diffusion solver using an explicit finite-difference (5-point stencil) scheme. The same algorithm is implemented as a single-threaded C++ baseline, an OpenMP multi-threaded CPU version, and a CUDA GPU kernel, then validated and benchmarked against each other. Developed on Linux (Ubuntu under WSL2) with an NVIDIA GeForce RTX 5060 Laptop GPU.

I built this project to learn GPU programming, performance measurement, and the Linux tooling used in HPC workflows. Stencil computations are a core pattern in scientific computing (PDE solvers, image processing, simulations), which makes them a good way to study how memory access affects performance.

<!-- Once you have a chart, add it here: ![Runtime comparison](results/runtime.png) -->

## Status

<!-- Tick boxes only for what is actually finished and working. Delete the stretch items you don't complete, or leave them unchecked as honest "planned" work. -->

- [ ] Single-threaded CPU baseline
- [ ] OpenMP CPU version
- [ ] Naive CUDA kernel (global memory)
- [ ] Validation of GPU output against CPU reference
- [ ] Benchmark script and results
- [ ] *(Stretch)* Shared-memory tiled CUDA kernel
- [ ] *(Stretch)* `compute-sanitizer` check of the CUDA kernels
- [ ] *(Stretch)* Nsight Compute profiling comparison

## The Problem

The 2D heat equation describes how temperature `u(x, y, t)` diffuses over time:

$$\frac{\partial u}{\partial t} = \alpha \left( \frac{\partial^2 u}{\partial x^2} + \frac{\partial^2 u}{\partial y^2} \right)$$

where `alpha` is the thermal diffusivity.

### Numerical method

I use the explicit forward-time, centered-space (FTCS) scheme on a uniform grid with equal spacing in x and y (`dx = dy`):

$$u_{i,j}^{n+1} = u_{i,j}^{n} + \frac{\alpha \, \Delta t}{\Delta x^2}\left(u_{i+1,j}^{n} + u_{i-1,j}^{n} + u_{i,j+1}^{n} + u_{i,j-1}^{n} - 4u_{i,j}^{n}\right)$$

Each cell is updated from its four neighbors (a 5-point stencil).

**Stability:** the explicit scheme is only stable when

$$\Delta t \le \frac{\Delta x^2}{4\alpha}$$

The code [checks this condition / picks dt automatically] so the solution does not blow up.

**Boundary conditions:** [e.g. fixed-temperature (Dirichlet) edges held at ___].
**Initial condition:** [e.g. a hot square in the center of a cold grid].

## Implementations

| Version | Description |
|---|---|
| `cpu` | Single-threaded C++ baseline. The grid is one contiguous 1D `std::vector<float>` (`idx = row * width + col`) with double buffering via a pointer swap. |
| `omp` | The same algorithm parallelized with OpenMP (`#pragma omp parallel for`), so the GPU is compared against a fair multi-threaded CPU. |
| `gpu_naive` | One CUDA thread per grid cell, reading neighbors directly from global memory, with boundary guards. |
| `gpu_tiled` | *(Stretch, include only if completed.)* Each thread block loads a tile plus a one-cell halo into `__shared__` memory and synchronizes with `__syncthreads()`. |

<!-- Optionally note your CUDA block size (e.g. 16x16) and why you chose it. -->

## Repository Structure

<!-- Adjust to match your real layout. -->

```
.
├── src/         # C++ and CUDA source files
├── include/     # Headers (CUDA_CHECK macro, shared utilities)
├── scripts/     # Benchmark and plotting scripts
├── results/     # CSV output and charts
├── Makefile
└── README.md
```

## Requirements

- Linux (developed on Ubuntu under WSL2)
- NVIDIA GPU with a recent driver
- CUDA Toolkit [version] (`nvcc`)
- `g++` with OpenMP support
- Python 3 with `pandas` and `matplotlib` (for plotting)

## Build

```bash
make            # build everything
```

The Makefile compiles CUDA code with `nvcc -O3 -arch=sm_120`. For a different GPU, change the architecture flag. You can look up your GPU's compute capability with:

```bash
nvidia-smi --query-gpu=name,compute_cap --format=csv
```

## Usage

<!-- Replace with your real binary name and arguments. -->

```bash
./heat --impl <cpu|omp|gpu_naive> --size 2048 --steps 1000
```

| Argument | Meaning |
|---|---|
| `--impl` | Which implementation to run |
| `--size` | Grid width and height (N x N) |
| `--steps` | Number of time steps |

## Validation

Each GPU result is compared against the single-threaded CPU output after the same number of steps. The maximum absolute difference was [value] (tolerance: [1e-5]). CPU and GPU results can differ slightly because of floating-point operation ordering and fused multiply-add, so I compare within a tolerance instead of requiring exact equality.

<!-- Only keep this if you ran it:
Memory safety of the CUDA kernels was checked with:

    compute-sanitizer ./heat --impl gpu_naive --size 512 --steps 10

Result: [no errors reported].
-->

## Benchmarking

```bash
./scripts/run_benchmarks.sh      # writes results/benchmark.csv
python3 scripts/plot_results.py  # writes results/runtime.png
```

**Methodology**

- Grid sizes: [1024, 2048, 4096] (N x N); steps: [N]
- Each configuration is run [N] times and the median is reported
- A warm-up run is performed before timing
- CPU time measured with `std::chrono`; GPU kernel time measured with `cudaEvent_t`
- Host-device transfer time is reported separately from kernel time
- Laptop plugged in, power mode: [___]

## Results

**Hardware and software**

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU (compute capability 12.0, 8 GB) |
| CPU | [CPU model, cores/threads] |
| OS | Ubuntu under WSL2 on Windows 11 |
| NVIDIA driver | 592.01 |
| CUDA Toolkit | [version] |
| Compiler | [g++ version] |

**Runtime at [N x N], [steps] steps**

| Implementation | Time (ms) | Speedup vs. single-thread CPU |
|---|---|---|
| CPU (single-thread) | [ ] | 1.0x |
| CPU (OpenMP, [ ] threads) | [ ] | [ ]x |
| GPU naive (kernel only) | [ ] | [ ]x |
| GPU naive (kernel + transfers) | [ ] | [ ]x |

<!-- Add the sweep chart: ![Runtime comparison](results/runtime.png) -->

**Notes**

- [State clearly whether each GPU number includes host-device transfers.]
- Measurements come from a laptop GPU, so thermal and power behavior may add run-to-run variation.

<!--
STRETCH SECTIONS: include the two sections below only if you completed them. Delete them otherwise.

## Shared-Memory Tiling

[What you implemented, tile size, how halo cells are loaded, and the measured result compared with the naive kernel. If the gain was small, say so and explain why, for example that GPU caches already capture much of the reuse in a 5-point stencil.]

## Profiling Findings

Profiled with Nsight Compute:

    ncu --set full -o results/profile ./heat --impl gpu_naive --size 4096 --steps 100

[Two or three metrics you compared (for example achieved memory bandwidth vs. the GPU's peak) and what they showed about whether the kernel is memory-bound.]
-->

## What I Learned

<!-- Write 3-5 honest bullets from your own experience. Examples:
- How host and device memory work together in CUDA, and why transfers matter for timing
- How thread/block indexing maps onto a 2D grid, and why boundary guards are needed
- Why a multi-threaded CPU baseline gives a fairer comparison than a single-threaded one
- Practical Linux workflow: Makefiles, Bash benchmark loops, Git -->

## Limitations and Future Work

- The explicit scheme limits the time step; an implicit method (for example ADI) would allow larger steps
- Shared-memory tiling and thread coarsening to reduce global memory traffic *(if not completed)*
- Profiling with Nsight Compute to identify bottlenecks *(if not completed)*
- Multi-GPU scaling with halo exchange (for example MPI plus CUDA)
- Double-precision and mixed-precision comparisons

## References

- NVIDIA CUDA C++ Programming Guide
- NVIDIA Developer Blog, *Finite Difference Methods in CUDA C/C++, Part 1*
- Kirk and Hwu, *Programming Massively Parallel Processors*
- OLCF/NVIDIA CUDA Training Series: https://github.com/olcf/cuda-training-series

## License

[Choose a license, for example MIT]