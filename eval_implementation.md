# Implementing the evaluation

Use one local benchmark command, one thin Slurm wrapper, and the existing plotter. A **slice** is one experiment on one saved PBBS input, for example `scaling/pbbs_cube/n10000`. It contains the sweep, references, and repeat timings needed for that comparison. The directory name tells you what to rerun. The six experiment definitions and accuracy rules live in [eval.md](eval.md).

The commands below describe the proposed interface.

## Everyday commands

```sh
# Run one slice locally, including its pilot and publication measurements.
python3 bench/evaluate.py run scaling pbbs_cube/n10000 --data results/evaluation/paper

# Run the same slice on the cluster.
sbatch --cpus-per-task=16 bench/evaluate.sbatch scaling pbbs_cube/n10000 --data results/evaluation/paper

# List the inputs for an experiment. Submit one job per printed input.
python3 bench/evaluate.py list distribution |
while read -r input; do
    sbatch --cpus-per-task=8 bench/evaluate.sbatch distribution "$input" --data results/evaluation/paper
done

# Render everything from saved measurements, or just one exhibit.
python3 figures/plot.py --evaluation results/evaluation/paper
python3 figures/plot.py --evaluation results/evaluation/paper --only distribution
```

## Benchmark scripts

Add `bench/evaluate.py`. Give it a short function for each experiment and keep the input lists, parameter grids, and repetition counts next to those functions. Both `list` and `run` should use those definitions. Use the same command locally and under Slurm so a small slice can be debugged without submitting a job.

| Experiment name | Work done for one input | Paper output |
| --- | --- | --- |
| `scaling` | Calibrate force settings, select them from trajectory pilots, then time the frozen settings across thread counts. Use one warmup and five fresh samples per reported point. | Figure 1 |
| `force` | Evaluate direct, the Barnes–Hut theta sweep, and fixed FMM on common snapshots. Retain achieved error and fresh force latency. | Figure 2 |
| `distribution` | Calibrate on this family and time qualifying trajectories at eight threads. Across the five input families, these slices supply the rows of the table. | Table 1 |
| `timesteps` | Run the global and per-particle study, compare with the direct reference at each horizon, and save time and error per policy and setting. | Figure 3 |
| `profile` | Select a one-thread BH/FMM pair at matched force error. Collect unprofiled time and sampled phase shares for that pair. | Figure 4 |
| `external` | Run the REBOUND and ExaFMM-t comparisons. Keep fresh force calls and fixed-horizon trajectories as separate workloads. | Table 2 |

Share small functions for direct references, force calibration, error matching, and timing summaries. Each slice should compute its own required inputs by default, so submitting a profile job or reproducing one distribution row never requires running the rest of the paper. The tradeoff is some repeated calibration. Start there before adding cross-job dependencies.

Use the current C23 drivers. The fixed-step runner already accepts `BENCH_BIN` and `OUTPUT_DIR`. For a single selected solver, call `distribution_bench` directly. Give the adaptive study and external runner an explicit output directory so concurrent slices and study repetitions cannot overwrite each other. Preserve their existing defaults for standalone use. [Fixed-step runner](bench/run_distributions.sh) · [Adaptive study](src/study.c) · [External comparison](bench/compare_external.py)

## Slurm submissions

Build once on the cluster with a C23/OpenMP toolchain. Keep that build fixed while its jobs run. Build the external drivers and their dependencies for the external comparison. The proposed `bench/evaluate.sbatch` should load the matching environment, set OpenMP placement, and invoke `srun python3 bench/evaluate.py run "$@"`. Reuse the placement settings in the [existing worker](bench/engaging_worker.sbatch).

Submit one job per experiment and input. Request enough physical cores for the largest team in that slice. Run its thread counts, candidate settings, and repetitions sequentially within the allocation. This keeps each strong-scaling curve on one node. Use submission flags for longer 100k jobs or for a profiler-capable node. All jobs point at the same shared `--data` root.

## Shared data files

```text
results/evaluation/paper/
  scaling/pbbs_cube/n10000/
    settings.json
    samples.csv
    summary.csv
    raw/
  distribution/pbbs_shell/n10000/
    ...
```

| File | Contents |
| --- | --- |
| `settings.json` | Exact rerun command, input path, effective sweep and accuracy settings, source revision and working-tree status, build flags, compiler, CPU, and thread placement. |
| `samples.csv` | One row per measured repetition, identifying the configuration, pilot or publication phase, sample number, timing scope, and elapsed seconds. |
| `summary.csv` | One row per configuration and comparison, with relevant parameters, sample count, mean and SD with units, error metric and value, and selection outcome. Include the target or budget and a partner label for matched pairs. Add experiment-specific columns such as horizon and active updates, or phase and sample share. |
| `raw/` | Native logs, final states, acceleration files, snapshots, and traces as applicable. Save the six component KS distances for the final-state comparisons as CSV data. |

Each job writes under its own slice directory. Write `summary.csv` last, after validating sample counts, required outputs, and references. Preserve the completed coarse sweep, including candidates that missed the accuracy band. A completed sweep with no match has a valid summary and an explicit outcome.

To reproduce any slice, use the command in its settings and a fresh named data root such as `results/evaluation/check`. This preserves the paper data and makes the two summaries easy to compare. For an intentional refresh of the paper dataset, replace just that slice after the rerun succeeds. Other jobs can continue populating their own folders.

## Plotter

Extend [figures/plot.py](figures/plot.py) with `--evaluation ROOT` and optional `--only EXPERIMENT`. Read the saved summaries for that experiment under the supplied root and sort by explicit columns such as body count and thread count. A directory scan is sufficient. Each plotting function should read the selection outcomes and achieved errors saved by the benchmark. The full force-error curve uses all measured settings. A matched-speedup annotation uses the pair marked as matched.

Generate figures at 600 dpi directly in `figures/` and the two paper tables as LaTeX under `figures/report/`. Give each exhibit a predictable filename so a rerender updates the file used by the paper. For a full-paper render, list any expected slices that are missing. For a partial rerender, `--only` limits that check to the requested exhibit. Preserve a recorded *no match* as a labeled table entry or plot annotation. Copying the settings and summary CSVs with their directory structure should be sufficient to render the paper on a machine without Slurm.

## Implementation order

1. Implement one force slice locally, write the three data files, and render Figure 2 from the saved summary. Change a plot label and rerender to verify the benchmark is independent.
2. Add scaling and distribution using the same calibration routines. Run two different slices concurrently through the Slurm wrapper, then reproduce one in a fresh root.
3. Add timestep, profile, and external slices. Check that the full render produces four figures and two tables, and that `--only` reproduces each exhibit from the same data.
