#!/usr/bin/env bash
# Times the three versions of the solver and saves every run to a CSV file.
#
#   ./scripts/run_benchmarks.sh
#
# Quick test run, which leaves the real results alone:
#   SIZES="256 512" STEPS=100 RUNS=2 OUT=results/test.csv ./scripts/run_benchmarks.sh

# Stop at the first error, including an error inside a pipe
set -euo pipefail
shopt -s inherit_errexit             # also stop on errors inside $( ... )

# Work from the project folder, wherever the script was started
cd "$(dirname "$0")/.."

# ---- Settings (each one can be changed from the command line, as above) ----
SIZES="${SIZES:-1024 2048 4096}"        # grid sizes, N x N
STEPS="${STEPS:-5000}"                  # same number of steps for every version
RUNS="${RUNS:-5}"                       # timed runs, after one warm-up run
OUT="${OUT:-results/benchmark.csv}"
THREADS="$(nproc)"                      # number of CPU threads on this machine

# ---- Build, then start a new CSV file with a header row ----
make bin/heat
mkdir -p "$(dirname "$OUT")"
echo "version,size,steps,run,loop_ms,transfer_ms" > "$OUT"

# ---- Runs the solver once and prints "loop_ms,transfer_ms" ----
time_once() {
    local version="$1" size="$2" output loop transfer

    case "$version" in
        cpu_1thread) output="$(OMP_NUM_THREADS=1 ./bin/heat --impl cpu --size "$size" --steps "$STEPS")" ;;
        cpu_openmp)  output="$(OMP_NUM_THREADS="$THREADS" ./bin/heat --impl cpu --size "$size" --steps "$STEPS")" ;;
        gpu)         output="$(./bin/heat --impl gpu --size "$size" --steps "$STEPS")" ;;
    esac

    # Find each line by its label and keep only the number
    loop="$(echo "$output" | awk '/Time Loop duration/ {print $4}')"
    transfer="$(echo "$output" | awk '/Transfer time/ {print $3}')"

    if [ -z "$loop" ]; then
        echo "No time found for $version at size $size" >&2
        return 1
    fi

    echo "$loop,${transfer:-0}"         # the CPU versions have no transfer, so 0
}

# ---- Every size, every version: one warm-up run, then the timed runs ----
for size in $SIZES; do
    for version in cpu_1thread cpu_openmp gpu; do
        echo "$version, $size x $size, $STEPS steps"

        warmup="$(time_once "$version" "$size")"
        echo "  warm-up (not saved): $warmup"

        for run in $(seq 1 "$RUNS"); do
            result="$(time_once "$version" "$size")"
            echo "$version,$size,$STEPS,$run,$result" >> "$OUT"
            echo "  run $run: $result"
        done
    done
done

echo "Done. Results are in $OUT"
