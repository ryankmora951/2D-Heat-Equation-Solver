# 2D Heat Equation Solver: C++ and CUDA
 
A 2D heat diffusion solver using an explicit finite-difference (5-point stencil) scheme. **This project is in progress.** The goal is to implement the same algorithm three ways (single-threaded C++, multi-threaded C++ with OpenMP, and a CUDA GPU kernel), check that the results agree, and measure how the versions compare. So far, both CPU versions are complete. The single-threaded version runs any number of time steps, rejects unstable settings, times the time loop, and takes the grid size and step count from the command line. The OpenMP version splits the update loop across CPU threads and gives the same result.
 
I'm building this project to learn C++, GPU programming, performance measurement, and the Linux tooling used in HPC workflows. Stencil computations are a core pattern in scientific computing (PDE solvers, image processing, simulations), which makes them a good way to study how memory access affects performance.
 
<!-- Once you have a chart, add it here: ![Runtime comparison](results/runtime.png) -->
 
## Status
 
- [x] Project setup: Makefile, CUDA error-checking macro, and a CUDA smoke test that runs on the GPU
- [x] CPU grid setup and a single heat update step
- [x] CPU time-stepping loop, stability check, timing, and command-line options
- [x] OpenMP CPU version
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
 
$$u_{i,j}^{n+1} = u_{i,j}^{n} + r\left(u_{i+1,j}^{n} + u_{i-1,j}^{n} + u_{i,j+1}^{n} + u_{i,j-1}^{n} - 4u_{i,j}^{n}\right), \quad r = \frac{\alpha \, \Delta t}{\Delta x^2}$$
 
Each cell is updated from its own value and its four neighbors (a 5-point stencil).
 
**Stability:** the explicit scheme is only stable when
 
$$\Delta t \le \frac{\Delta x^2}{4\alpha} \quad \text{(equivalently } r \le 0.25\text{)}$$
 
The code sets `r = 0.2` directly, which is within the limit. Before the time loop starts, the program stops with an error if `r` is above 0.25.
 
**Boundary conditions:** fixed-temperature (Dirichlet) edges held at 0.
 
**Initial condition:** a hot square (100) in the center of a cold grid (0).
 
## Implementation
 
**Current CPU code (`src/main.cpp`)**
 
- The grid is one contiguous 1D `std::vector<float>`, indexed as `row * N + col`.
- There are two grids. Each update reads only from `u` and writes only to `u_new`, so every cell uses values from the same time step.
- The update loops skip the outer edge, which stays at the fixed boundary temperature.
- Between steps the two grids are swapped with `std::swap`, which exchanges which memory each vector uses instead of copying every value.
- Only the time loop is timed (`std::chrono::steady_clock`), so setup and printing are not included.
- The grid size and number of steps come from the command line. The grid is printed only when it is 16 x 16 or smaller.
- The update's row loop is parallelized with OpenMP (`#pragma omp parallel for`). Each row reads only `u` and writes only its own cells of `u_new`, so rows can be split across threads safely. The swap stays outside the parallel loop and runs once per step.
 
**Versions**
 
| Version | Status | Description |
|---|---|---|
| `cpu` | Done | Single-threaded C++ baseline: the update step repeated over many time steps, swapping the two grids between steps. |
| `omp` | Done | The same algorithm parallelized with OpenMP (`#pragma omp parallel for`), so the GPU is compared against a fair multi-threaded CPU. |
| `gpu_naive` | Planned | One CUDA thread per grid cell, reading neighbors directly from global memory, with boundary guards. |
| `gpu_tiled` | *(Stretch)* | Each thread block loads a tile plus a one-cell halo into shared memory. |
 
## Repository Structure
 
```
.
├── src/
│   ├── main.cpp       # CPU heat solver (single-threaded and OpenMP)
│   └── hello.cu       # CUDA smoke test
├── include/
│   └── cuda_check.h   # CUDA_CHECK error-checking macro
├── Makefile           # Builds the CPU solver and the CUDA smoke test
├── LICENSE
└── README.md
```
 
## Requirements
 
- Linux (developed on Ubuntu under WSL2)
- `g++` with C++17 and OpenMP support
- `make`
 
For the CUDA smoke test:
 
- NVIDIA GPU with a recent driver
- CUDA Toolkit (developed with 13.1)
 
**Note on newer Ubuntu releases:** CUDA 13.1 failed to compile with glibc 2.43 on my machine, with an "exception specification is incompatible" error for `rsqrt` and `rsqrtf`. I worked around it by adding `noexcept (true)` to those two declarations in CUDA's `crt/math_functions.h`, after backing up the file.
 
## Build and Run
 
**CPU solver**
 
```bash
make bin/heat
./bin/heat
```
 
`make bin/heat` builds only the CPU solver. Plain `make` builds it and the CUDA smoke test, which needs `nvcc`.
 
With no options, it prints the number of OpenMP threads, runs 10 time steps on an 8 x 8 grid, and prints the grid followed by how long the time loop took:
 
```
Number of threads: <threads>
   0.0   0.0   0.0   0.0   0.0   0.0   0.0   0.0
   0.0   2.3   4.3   5.5   5.5   4.3   2.3   0.0
   0.0   4.3   8.1  10.4  10.4   8.1   4.3   0.0
   0.0   5.5  10.4  13.4  13.4  10.4   5.5   0.0
   0.0   5.5  10.4  13.4  13.4  10.4   5.5   0.0
   0.0   4.3   8.1  10.4  10.4   8.1   4.3   0.0
   0.0   2.3   4.3   5.5   5.5   4.3   2.3   0.0
   0.0   0.0   0.0   0.0   0.0   0.0   0.0   0.0
Time Loop duration: <time> ms
```
 
As a hand check, after one step (`--steps 1`) the four center cells, which started at 100, are each 60: every one has two hot and two cold neighbors, so it becomes `100 + 0.2 * (200 - 400) = 60`.
 
**Options**
 
```bash
./bin/heat --size 1024 --steps 500
```
 
| Argument | Meaning | Default |
|---|---|---|
| `--size` | Grid width and height (N x N) | 8 |
| `--steps` | Number of time steps | 10 |
 
The options can be given in either order. A missing value or an unknown option prints an error and exits with status 1.

OpenMP uses all available CPU threads by default. To run the same program on one thread, which gives the single-threaded baseline, set `OMP_NUM_THREADS` for that run:

```bash
OMP_NUM_THREADS=1 ./bin/heat --size 1024 --steps 500
```
 
**CUDA smoke test**
 
```bash
make
./bin/hello
```
 
This should print 8 lines, one from each GPU thread. The Makefile targets `sm_120`. For a different GPU, look up its compute capability and pass it to `make`:
 
```bash
nvidia-smi --query-gpu=name,compute_cap --format=csv
make ARCH=sm_90   # example for compute capability 9.0
```
 
## Validation and Benchmarking
 
There are no GPU validation or performance results yet. The plan is to:
 
- Compare the GPU output with the single-threaded CPU output within a small tolerance, because floating-point operation order can differ slightly
- Time several grid sizes, with a warm-up run and the median of repeated runs
- Report GPU kernel time and host-device transfer time separately
 
<!--
VALIDATION: fill in after running it.
 
Each GPU result is compared against the single-threaded CPU output after the same number of steps. The maximum absolute difference was [value] (tolerance: [1e-5]).
 
Only keep this if you ran it on the real kernels:
 
    compute-sanitizer ./bin/heat --impl gpu_naive --size 512 --steps 10
 
Result: [no errors reported].
 
BENCHMARKING: fill in after running it.
 
    ./scripts/run_benchmarks.sh      # writes results/benchmark.csv
    python3 scripts/plot_results.py  # writes results/runtime.png
 
- Grid sizes: [1024, 2048, 4096] (N x N); steps: [N]
- Each configuration is run [N] times and the median is reported
- A warm-up run is performed before timing
- CPU time measured with `std::chrono`; GPU kernel time measured with `cudaEvent_t`
- Host-device transfer time is reported separately from kernel time
- Laptop plugged in, power mode: [___]
 
**Runtime at [N x N], [steps] steps**
 
| Implementation | Time (ms) | Speedup vs. single-thread CPU |
|---|---|---|
| CPU (single-thread) | [ ] | 1.0x |
| CPU (OpenMP, [ ] threads) | [ ] | [ ]x |
| GPU naive (kernel only) | [ ] | [ ]x |
| GPU naive (kernel + transfers) | [ ] | [ ]x |
 
- [State clearly whether each GPU number includes host-device transfers.]
- Measurements come from a laptop GPU, so thermal and power behavior may add run-to-run variation.
 
STRETCH SECTIONS: include only if completed.
 
Shared-Memory Tiling: [What you implemented, tile size, how halo cells are loaded, and the measured result compared with the naive kernel. If the gain was small, say so and explain why.]
 
Profiling Findings: [Two or three metrics you compared and what they showed about whether the kernel is memory-bound.]
 
    ncu -o results/profile ./bin/heat --impl gpu_naive --size 4096 --steps 100
-->
 
## Development Environment
 
| | |
|---|---|
| CPU | Intel Core Ultra 9 275HX (24 cores, 24 threads) |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU (compute capability 12.0, 8 GB) |
| OS | Ubuntu under WSL2 on Windows 11 |
| NVIDIA driver | 616.56 |
| CUDA Toolkit | 13.1 |
| C++ compiler | g++ 15.2.0 |
 
<!-- Add before benchmarking: laptop power mode -->
 
## What I've Learned So Far
 
- Storing a 2D grid in a 1D array keeps it contiguous in memory, and a cell's neighbors are at `i - 1`, `i + 1`, `i - N`, and `i + N`
- Updating a single grid in place would mix old and new values, so the solver needs two grids
- Assigning a `std::vector` in C++ copies the data, unlike Java, where both names would refer to the same object
- Swapping two `std::vector`s is almost instant at any size, because only their internal pointers are exchanged; copying moves every value
- Timings must use the same optimized build (`-O3`): an unoptimized build of the same code was many times slower on my machine
- How to tell a driver problem from a code problem: when my CUDA program suddenly stopped working, `nvidia-smi` failed in Windows as well as in WSL, which pointed to the driver
 
## Limitations and Future Work
 
- The explicit scheme limits the time step; an implicit method (for example ADI) would allow larger steps
- Multi-GPU scaling with halo exchange (for example MPI plus CUDA)
- Double-precision and mixed-precision comparisons
 
## References
 
- NVIDIA CUDA C++ Programming Guide
- NVIDIA Developer Blog, *Finite Difference Methods in CUDA C/C++, Part 1*
- Kirk and Hwu, *Programming Massively Parallel Processors*
- OLCF/NVIDIA CUDA Training Series: https://github.com/olcf/cuda-training-series
 
## License
 
MIT License. See [LICENSE](LICENSE).