# 2D Heat Equation Solver: C++ and CUDA

A 2D heat diffusion solver using an explicit finite-difference (5-point stencil) scheme. It implements the same algorithm three ways: single-threaded C++, multi-threaded C++ with OpenMP, and a CUDA GPU kernel. The GPU results match the CPU results to within `1e-5` on four grid sizes. On a 4096 x 4096 grid, the GPU is 4.4 times faster than 24 CPU threads and 14.4 times faster than one, not counting transfers.

I built this project to learn C++, GPU programming, performance measurement, and the Linux tooling used in HPC workflows. Stencil computations are a core pattern in scientific computing (PDE solvers, image processing, simulations), which makes them a good way to study how memory access affects performance.

![Time for 5000 steps on three grid sizes, for one CPU thread, OpenMP and the GPU](results/runtime.png)

## Status

- [x] Project setup: Makefile, CUDA error-checking macro, and a CUDA smoke test that runs on the GPU
- [x] CPU grid setup and a single heat update step
- [x] CPU time-stepping loop, stability check, timing, and command-line options
- [x] OpenMP CPU version
- [x] CUDA kernel (one thread per cell, global memory)
- [x] Validation of GPU output against the CPU version
- [x] GPU timing, with loop and transfer times reported separately
- [x] Benchmark script and results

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

All versions are in `src/main.cu` and share the same setup, starting grid, and output.

**CPU version**

- The grid is one contiguous 1D `std::vector<float>`, indexed as `row * N + col`.
- There are two grids. Each update reads only from `u` and writes only to `u_new`, so every cell uses values from the same time step.
- The update loops skip the outer edge, which stays at the fixed boundary temperature.
- Between steps the two grids are swapped with `std::swap`, which exchanges which memory each vector uses instead of copying every value.
- Only the time loop is timed (`std::chrono::steady_clock`), so setup and printing are not included.
- The implementation, grid size, and number of steps come from the command line. The grid is printed only when it is 16 x 16 or smaller.
- The update's row loop is parallelized with OpenMP (`#pragma omp parallel for`). Each row reads only `u` and writes only its own cells of `u_new`, so rows can be split across threads safely. The swap stays outside the parallel loop and runs once per step.
- Extremely small (subnormal) numbers are treated as 0, because they slow the CPU down a lot. See [Benchmarking](#benchmarking).

**CUDA version**

- The `heat_step` kernel uses one thread per grid cell, in blocks of 16 x 16 threads. The block count rounds up, `(N + 15) / 16` in each direction, so the blocks always cover the whole grid.
- Each thread works out its own `row` and `col`. The column comes from the `.x` index, so neighboring threads read neighboring memory addresses.
- A guard skips the fixed edges and any threads that fall past the end of the grid.
- Both GPU grids start as full copies of the starting grid, because the kernel never writes the edges.
- The two GPU pointers are swapped after each step, so no grid data is copied between the CPU and GPU inside the time loop.
- The GPU loop is timed with CUDA events (`cudaEvent_t`), which are recorded on the GPU itself. Launches are asynchronous, so the program waits for the last event before reading the time.
- The copies to and from the GPU are timed separately with `std::chrono`, so the loop time does not include them.
- Every CUDA call is checked with the `CUDA_CHECK` macro, which prints the error, file, and line, then stops the program.

**Versions**

| Version | How to run it | Status | Description |
|---|---|---|---|
| Single-threaded CPU | `OMP_NUM_THREADS=1 ./bin/heat` | Done | The baseline: the update step repeated over many time steps. |
| OpenMP CPU | `./bin/heat` | Done | The same code with its row loop split across CPU threads, so the GPU is compared against a fair multi-threaded CPU. |
| CUDA GPU | `./bin/heat --impl gpu` | Done | One thread per grid cell, reading neighbors directly from global memory. |

## Repository Structure

```
.
├── src/
│   ├── main.cu        # Heat solver: CPU (OpenMP) and CUDA versions
│   └── hello.cu       # CUDA smoke test
├── include/
│   └── cuda_check.h   # CUDA_CHECK error-checking macro
├── scripts/
│   ├── run_benchmarks.sh   # Times every version and writes the CSV
│   └── plot_results.py     # Prints the results table and draws the chart
├── results/
│   ├── benchmark.csv  # Every timed run
│   └── runtime.png    # The chart above
├── Makefile           # Builds the solver and the CUDA smoke test
├── LICENSE
└── README.md
```

## Requirements

- Linux (developed on Ubuntu under WSL2)
- NVIDIA GPU with a recent driver
- CUDA Toolkit (developed with 13.1)
- `g++` with C++17 and OpenMP support
- `make`
- Python 3 with `matplotlib` (only for the chart)

**Note on newer Ubuntu releases:** CUDA 13.1 failed to compile with glibc 2.43 on my machine, with an "exception specification is incompatible" error for `rsqrt` and `rsqrtf`. I worked around it by adding `noexcept (true)` to those two declarations in CUDA's `crt/math_functions.h`, after backing up the file.

## Build and Run

```bash
make
./bin/heat
```

`make` builds the solver (`bin/heat`) and the CUDA smoke test (`bin/hello`). Both need `nvcc`.

With no options, the solver runs the CPU version. It prints the number of OpenMP threads, runs 10 time steps on an 8 x 8 grid, and prints the grid followed by how long the time loop took:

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
./bin/heat --impl gpu --size 1024 --steps 500
```

| Argument | Meaning | Default |
|---|---|---|
| `--size` | Grid width and height (N x N) | 8 |
| `--steps` | Number of time steps | 10 |
| `--impl` | Which version runs: `cpu` or `gpu` | `cpu` |
| `--validate` | With `--impl gpu`, also runs the CPU version and prints the largest difference | off |

The options can be given in any order. A missing value or an unknown option prints an error and exits with status 1.

**GPU version**

```bash
./bin/heat --impl gpu
```

This prints the same grid as the CPU version, along with two times: `Transfer time` for copying the grids to the GPU and back, and `Time Loop duration` for the time steps alone.

To compare the GPU with the CPU on a grid too large to print:

```bash
./bin/heat --impl gpu --validate --size 1000 --steps 50
```

**Single-threaded baseline**

The CPU version uses all available CPU threads by default. To run it on one thread, set `OMP_NUM_THREADS` for that run:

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

## Validation

`--validate` runs the GPU and CPU versions from the same starting grid, then prints the largest absolute difference over all cells. The target is below `1e-5`. Results after 50 steps with `r = 0.2`:

| Grid size | Max difference | Result |
|---|---|---|
| 20 x 20 | 1.907e-06 | Pass |
| 40 x 40 | 9.537e-07 | Pass |
| 513 x 513 | 3.815e-06 | Pass |
| 1000 x 1000 | 3.815e-06 | Pass |

The results are not expected to match exactly, because the GPU can round differently, for example by combining a multiply and an add into one operation.

**Does the check catch a broken kernel?** To find out, I changed the block count on purpose so that it rounded down (`N / 16`), which leaves the last rows and columns without any threads:

| Grid size | Max difference with the wrong block count | Caught? |
|---|---|---|
| 20 x 20 | 5.583 | Yes |
| 40 x 40 | 3.445 | Yes |
| 513 x 513 | 3.815e-06 | No |
| 1000 x 1000 | 3.815e-06 | No |

The large grids miss the bug. At 513, the only skipped row and column are the fixed edge, which never changes. At 1000, the skipped cells are at least 368 cells from the hot square, and heat moves at most one cell per step, so it cannot reach them in 50 steps. That is why the tests include small sizes that are not multiples of 16.

## Benchmarking

Each version ran 5000 steps on each grid size. The times below are the median of 5 runs, after one warm-up run that was thrown away.

| Grid size | Version | Time (ms) | Speedup vs. 1 thread | Speedup vs. OpenMP |
|---|---|---|---|---|
| 1024 x 1024 | CPU, 1 thread | 1005.6 | 1.0x | |
| 1024 x 1024 | CPU, OpenMP (24 threads) | 116.4 | 8.6x | 1.0x |
| 1024 x 1024 | GPU, loop only | 98.1 | 10.3x | 1.2x |
| 1024 x 1024 | GPU, loop + transfers | 99.8 | 10.1x | 1.2x |
| 2048 x 2048 | CPU, 1 thread | 6427.4 | 1.0x | |
| 2048 x 2048 | CPU, OpenMP (24 threads) | 583.0 | 11.0x | 1.0x |
| 2048 x 2048 | GPU, loop only | 295.9 | 21.7x | 2.0x |
| 2048 x 2048 | GPU, loop + transfers | 301.3 | 21.3x | 1.9x |
| 4096 x 4096 | CPU, 1 thread | 38326.4 | 1.0x | |
| 4096 x 4096 | CPU, OpenMP (24 threads) | 11777.0 | 3.3x | 1.0x |
| 4096 x 4096 | GPU, loop only | 2653.3 | 14.4x | 4.4x |
| 4096 x 4096 | GPU, loop + transfers | 2674.2 | 14.3x | 4.4x |

"Loop + transfers" adds the time to copy the grids to the GPU and the result back.

**Why the GPU's lead grows with the grid.** Each update does little math for the data it reads, so speed depends mostly on how fast data can be moved. The two grids take about 8 MB at 1024, 34 MB at 2048, and 134 MB at 4096. The CPU has 36 MB of L3 cache, so the two smaller sizes fit and the CPU keeps up. At 4096, both processors have to use their main memory, and the GPU's is faster. This is the most likely explanation from the sizes and times. I have not confirmed it with a profiler.

**A problem I fixed first.** In my first benchmark, one CPU thread took longer per cell at 2048 than at 4096, which did not make sense. Far from the hot square, the temperatures are so close to 0 that they become subnormal numbers, which are very slow for the CPU to work with. The CPU version now treats them as 0. The results still match, but OpenMP became about 7 times faster at 2048, and the GPU's lead over it there dropped from 14.2x to 2.0x. The table above was measured after the fix.

**Limits of these numbers**

- The GPU's times at 1024 x 1024 fell into two groups, about 73 ms and about 99 ms, so its 1.2x lead there is only approximate.
- These are results from one laptop. Heat and power settings can change them.
- Setup: plugged in, Lenovo Performance mode, 105 W GPU power limit, other apps closed.

To repeat the benchmark:

```bash
./scripts/run_benchmarks.sh          # writes results/benchmark.csv
python3 scripts/plot_results.py      # prints the table and draws results/runtime.png
```

## Development Environment

| | |
|---|---|
| CPU | Intel Core Ultra 9 275HX (24 cores, 24 threads, 36 MB L3 cache) |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU (compute capability 12.0, 8 GB) |
| OS | Ubuntu under WSL2 on Windows 11 |
| NVIDIA driver | 616.56 |
| CUDA Toolkit | 13.1 |
| C++ compiler | g++ 15.2.0 (used by `nvcc` for the CPU code) |

## What I've Learned

- Storing a 2D grid in a 1D array keeps it contiguous in memory, and a cell's neighbors are at `i - 1`, `i + 1`, `i - N`, and `i + N`
- Updating a single grid in place would mix old and new values, so the solver needs two grids
- Assigning a `std::vector` in C++ copies the data, unlike Java, where both names would refer to the same object
- Swapping two `std::vector`s is almost instant at any size, because only their internal pointers are exchanged; copying moves every value
- Timings must use the same optimized build (`-O3`): an unoptimized build of the same code was many times slower on my machine
- How to tell a driver problem from a code problem: when my CUDA program suddenly stopped working, `nvidia-smi` failed in Windows as well as in WSL, which pointed to the driver
- The CPU and GPU have separate memories. `d_u` holds a GPU address, so a CPU loop that reads `d_u[i]` crashes; the data has to come back through `cudaMemcpy` first
- CPU loops become checks on the GPU: the loops only visit valid cells, but GPU threads also land on the edges and past the grid, so each one has to test its own position
- A larger test is not always a better one: with a deliberately wrong block count, my two largest grids still passed validation
- A result that looks too good is worth checking: most of the GPU's first lead at 2048 x 2048 came from a problem that slowed down the CPU

## Limitations and Future Work

- The explicit scheme limits the time step; an implicit method (for example ADI) would allow larger steps
- A shared-memory tiled kernel, where each thread block loads a tile plus a one-cell halo, compared with the current kernel
- A `compute-sanitizer` check of the kernel and Nsight Compute profiling
- Multi-GPU scaling with halo exchange (for example MPI plus CUDA)
- Double-precision and mixed-precision comparisons

## References

- NVIDIA CUDA C++ Programming Guide
- NVIDIA Developer Blog, *Finite Difference Methods in CUDA C/C++, Part 1*
- Kirk and Hwu, *Programming Massively Parallel Processors*
- OLCF/NVIDIA CUDA Training Series: https://github.com/olcf/cuda-training-series

## License

MIT License. See [LICENSE](LICENSE).