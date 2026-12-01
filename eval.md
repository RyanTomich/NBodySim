# Evaluation plan

**When should we use direct summation, Barnes–Hut, or FMM, and how does that choice change with the accuracy requirement and timestep policy?** Two figures anchor the evaluation. The first locates solver crossovers at a specified force accuracy. The second measures the time each timestep policy needs to reach a specified trajectory accuracy. The thresholds and run counts below are proposed experimental settings. Solver rankings will come from measurements.

Force and trajectory accuracy answer different questions. At a fixed snapshot, direct summation gives a reference acceleration for each particle. Over a trajectory, even direct summation accumulates integration error. GADGET-4 compares tree and FMM computation time at an achieved percentile of force error. Pelupessy et al. evaluate timestep policies using integration error versus elapsed time over a common physical interval. [GADGET-4, Figs. 10–13](https://wwwmpa.mpa-garching.mpg.de/gadget4/gadget4-code-paper.pdf#page=17) · [Pelupessy et al., Fig. 7](https://arxiv.org/pdf/1205.5668#page=14)

### How to compare runs at comparable accuracy

Use a **work–precision curve** for calibration. Each measured point pairs a configuration’s achieved error with its time for the workload being compared. Dehnen’s force benchmark illustrates the procedure. Two methods needed different opening angles to reach about 1% error at the 99th percentile. Their times at that accuracy supported the speed comparison. [Dehnen, Fig. 2](https://courses.physics.ucsd.edu/2017/Winter/physics141/Lectures/Lecture15/2000ApJ...536L..39W.pdf#page=3)

| Question | Selection rule for this study |
| --- | --- |
| Which solver should a user choose for an error budget? | At a predetermined ceiling, select the configuration with the lowest **mean pilot time** among those with measured error at or below the ceiling. Report the achieved error, including when a solver substantially exceeds the accuracy requirement. |
| How much faster is one implementation at comparable achieved error? | Declare an anchor and a relative matching band before tuning. For a positive anchor error `e`, accept a measured partner between `0.9e` and `1.1e`. For example, 0.08% admits 0.072%–0.088%. The ±10% band is a proposed reporting convention. When the comparison also claims a budget, both runs must pass that ceiling. |

For each saved input and body count, start with the listed coarse sweep. Where possible, bracket the target with two measured errors, try an intermediate setting, and measure again. Keep the full sweep. Use interpolation only to choose the next measurement. Select settings using pilot means for the **actual workload** (force call or integrated trajectory), freeze them, and collect fresh repetitions for published times. Recheck achieved errors on the selected runs. Record *no measured match*, *exceeds budget*, or *unmeasured* when applicable. Give speed ratios only for eligible measurements, and record the numerator and denominator.

## 1. Body-count and thread scaling

**Experimental design.** Within each distribution, vary body count and solver at eight threads while holding the timestep, step count, softening, and force-error budget fixed. This locates runtime crossovers as the problem grows. For strong scaling, freeze the input and solver settings and vary only the thread count to measure parallel speedup.

### 1. Run settings and sweep

| Setting | Value |
| --- | --- |
| Runner and inputs | `bench/run_distributions.sh` on `pbbs_cube` and `pbbs_plummer` |
| Body counts | 1,024, 4,096, 10,000, 50,000, 100,000 |
| Solvers and threads | Direct, Barnes–Hut, FMM. Use `THREADS="1 4 8 16"` up to the available physical cores. |
| Physics and duration | Global leapfrog, `EPS=0.002 DT=0.001 STEPS=64`, ending at physical time 0.064 |
| Repetitions | `WARMUPS=1 SAMPLES=5` per reported point, with fresh measurements after tuning |
| Accuracy selection | Use section 2 to qualify settings at a 1% force-error ceiling and repeat selection at 0.1%. For each input, solver, and ceiling, select the fastest qualifying setting in an eight-thread pilot and hold it fixed across thread counts. |

For each family and body count, use section 2’s snapshot sweep to find candidates at both ceilings and a Barnes–Hut setting near FMM’s achieved error. Pilot the **64-step trajectories** at eight threads for those candidates. Select the budget winners and matched pair separately. Carry the union of those settings into the thread sweep. At each thread count verify snapshot errors with that team size. If a setting falls outside its budget or matching band, flag the point and preserve the fixed configuration for the strong-scaling series.

Record the host CPU, core counts and types, RAM, compiler version, optimization and LTO flags, OpenMP runtime, and thread placement once per build and host. [Distribution runner](bench/run_distributions.sh) · [Integration defaults and timing boundaries](src/integrate.c)

### 2. Output data and selection

- Keep the five whole-run wall times, input path, solver settings, thread count, both snapshot errors, and qualification status. Convert each sample to ms/step before taking the mean and sample SD.
- Keep the final state and observed rebuild count from each configuration. The 0.064 time interval spans the configured rebuild interval of 1/32. The runner logs the last trajectory’s rebuild count in `stderr.log`.
- Compute strong speedup as the same solver’s one-thread mean time divided by its mean time at the requested thread count. Mark a missing one-thread timing as *unmeasured* and a measured setting above the ceiling as *exceeds tolerance*.

The summary should contain one row per `family, N, solver, setting, threads`, with pilot and publication samples distinguished. Link qualifying rows to their selection purpose (`1% budget`, `0.1% budget`, or `FMM-matched`). Use the eight-thread budget selections for the body-count curves. Form each strong-scaling ratio only from the same input and frozen setting at one and multiple threads. For the matched BH/FMM ratio use their fresh mean times at the same thread count and store both achieved errors.

### 3. Plot and presentation

**Figure 1.** Give the cube and Plummer distribution one column each. In the top row, plot mean ms/step against body count at eight threads with one curve per solver and error bars of one sample SD. In the bottom row, plot strong speedup against threads at 10,000 and 100,000 bodies. Show the 1% ceiling in the main panels and report any change in the winner at 0.1% in the caption. Label the top row as time at the stated force-error budget. Give the matched BH/FMM timing ratio and both errors at the sizes bracketing a change in winner in a caption or inset. Direct is the force-reference runtime and qualifies for either budget. Bracket each crossover by the two measured sizes on either side.

## 2. Force error and the cost of tighter tolerances

**Experimental design.** On each fixed snapshot, hold particle positions, softening, and thread count constant. Vary the Barnes–Hut opening angle and compare with fixed FMM and direct evaluations. Measuring force latency and error on identical positions isolates the cost of force accuracy from trajectory integration.

### 1. Run settings and sweep

- **Inputs and timing.** Use `pbbs_cube/n10000.txt` and `pbbs_plummer/n10000.txt` for the figure. Run `build/nbody_force INPUT OUTPUT METHOD THETA 0.002` with eight threads, three discarded warmups, and ten measured force evaluations per setting. The timed region includes a fresh tree build where applicable.
- **Force sweep.** Use direct as the reference on identical particle positions. Sweep Barnes–Hut theta over 0.1, 0.2, 0.3, 0.4, 0.6, and 0.8. The driver accepts a theta argument for each method. FMM uses its built-in `theta_fmm=0.5`.
- **Qualification for sections 1 and 3.** For every input used there, evaluate the candidate settings on the saved initial state and on the matching direct final snapshot. A setting qualifies when its 90th-percentile error meets the ceiling on both snapshots.
- **Refinement.** Use the larger of the two snapshot 90th percentiles as the configuration’s calibration error. FMM supplies a single measured anchor per input. Refine BH theta around that error and around the 1% and 0.1% boundaries. Check intermediate theta values directly because measured errors can vary irregularly.
- **KS measurement.** For each approximate fixed-step trajectory in those sections, pair its final state with the direct final state for the same input, thread count, softening, timestep, and step count. Run `python3 figures/plot.py --compare-states ACTUAL_FINAL.txt DIRECT_FINAL.txt` and retain its numeric output for each pair. [Force driver](bench/comparison/nbody_force.c) · [Solver defaults](src/integrate.c) · [State comparison tool](figures/plot.py)

### 2. Output data and selection

- Save evaluation times and per-particle acceleration vectors. Compute each particle’s relative force error as the norm of its acceleration difference from direct divided by the norm of its direct acceleration. Give each particle equal weight. Record the 90th and 99th percentiles by snapshot. If a direct acceleration is zero, report its absolute error separately.
- Record six full-sample Kolmogorov–Smirnov (KS) distances per final-state pair, one each for `x`, `y`, `z`, `ax`, `ay`, and `az`. Save the component, distance, input, solver configuration, and reference state together. These distances describe distributional agreement after evolution; the matched-particle force percentiles determine qualification.

Keep one force-summary row per input, body count, solver, setting, thread count, and snapshot. Include sample count, mean and SD in ms/evaluation, both error percentiles, and the reference path. Join the two snapshot rows to select budget winners by mean initial-snapshot force time for this figure and to identify BH points within the FMM matching band. Select the fastest pilot BH point in that band for the pair. The same snapshot errors qualify candidates for sections 1 and 3, which use their own trajectory pilot timings.

### 3. Plot and presentation

**Figure 2.** Use one panel per distribution. Plot mean initial-snapshot force time against the larger of the two snapshot 90th-percentile errors on log axes. Name both quantities on the axes so the plotted ceilings reproduce the selection rule. Show one point per Barnes–Hut theta, one FMM point, and a horizontal line for direct runtime. Show every measured setting, mark the 1% and 0.1% ceilings, and highlight the measured FMM–BH pair. Give their achieved errors, time ratio, and worst-snapshot 99th-percentile errors in the caption. A single FMM point supports a match only near its measured accuracy. Keep KS distances in the results CSV only. Omit CDF plots throughout the paper.

## 3. Distribution comparison

**Experimental design.** Vary the PBBS distribution while holding body count, thread count, softening, timestep, duration, and force-error budget fixed. Tune each solver on each input, then compare runtimes within that input. Changes in the ranking show how solver choice depends on the five saved particle distributions.

### 1. Run settings and sweep

Run `bench/run_distributions.sh` on all five PBBS families at 10,000 bodies: `pbbs_cube`, `pbbs_ball`, `pbbs_shell`, `pbbs_plummer`, and `pbbs_kuzmin`. Use eight threads, `EPS=0.002 DT=0.001 STEPS=64 WARMUPS=3 SAMPLES=10`. For each family, run section 2’s coarse BH sweep and refine near the 1% ceiling and the family’s FMM anchor. Pilot the 64-step trajectory times at the candidate settings. Reuse existing calibration measurements only when input, physics, thread count, and measured workload agree. Each family and size has one saved realization. [Scenario catalog and provenance](gen-scenario/README.md)

### 2. Output data and selection

Save the ten timings per configuration, mean and sample SD in ms/step, selected settings, and the larger of the initial and final 90th-percentile force errors. Compute the speed ratio for each solver as the direct mean time divided by that solver’s mean time on the same input at eight threads. The SD measures timing variability for that particular realization.

Keep one summary row per family, solver, and tried setting. From these rows select (a) the fastest pilot trajectory per solver under 1% and (b) the fastest BH pilot trajectory in the family’s FMM matching band. Time those selected settings afresh. Record the budget speedups over direct and, separately, the ratio of BH to FMM mean time for the matched pair. Include both measured errors and match status. The FMM anchor can differ across families.

### 3. Table and presentation

**Table 1.** Give each PBBS family one row and each solver a speedup column, with direct at 1.00×. Give the selected setting and achieved error beside each approximate solver’s budget speedup. Add a separate BH-time/FMM-time column for the matched pair, with both errors. Label a missing match explicitly. Mark any solver that misses the ceiling. The table tests whether the fastest qualifying solver changes across a cube, ball, shell, centrally concentrated sphere, and thin disk.

## 4. Dynamic timesteps and trajectory accuracy

**Experimental design.** Within each solver, hold the initial state, force settings, thread count, and physical end time fixed. Vary the global step size or the per-particle accuracy parameter. Comparing wall time and particle updates at matched position error isolates the effect of timestep policy on the cost of reaching that horizon.

### 1. Run settings and sweep

| Setting | Value |
| --- | --- |
| Runner | For example, `OMP_NUM_THREADS=8 OMP_DYNAMIC=FALSE ./build/simulate pbbs_plummer/n1024` |
| Inputs | `pbbs_cube` and `pbbs_plummer` at 1,024 bodies first, then 10,000 where the direct reference is feasible |
| Global steps | Barnes–Hut and FMM with fixed steps of 1/128, 1/256, and 1/512 |
| Per-particle steps | Barnes–Hut and FMM with timestep accuracy parameter η of 0.01, 0.02, and 0.04 |
| Force settings | Study defaults of `eps=0.002`, `theta_bh=0.4`, and `theta_fmm=0.5` for both policies |
| Reference and horizons | Compare with the unperturbed direct study trajectory at η = 0.0005 and physical times 1 and 8. Check reference convergence on the smaller input before interpreting differences near the ceiling. |
| Repetitions | Five fresh study repetitions per input after the pilot. Preserve each run’s outputs before repeating because filenames are reused. |

Use the built-in six settings per approximate solver as the pilot grid. Hold force settings fixed within each global/adaptive comparison. Establish the reference at each reported horizon by checking the study reference against a finer direct solution in the same center-of-mass frame. For example, halve a fixed direct step while doubling the step count until successive reference positions differ by much less than the matching band in normalized RMS units. The perturbed-direct run measures sensitivity to changed initial conditions. Preserve it separately from this convergence check.

The study sweeps timestep policy for Barnes–Hut and FMM. Direct supplies the reference trajectories. A speedup claim for adaptive direct would require the corresponding direct sweep. [Study configurations](src/study.c) · [Counters, snapshots, and timing boundaries](src/integrate.c)

### 2. Output data and selection

- Save the trajectory snapshots and cumulative `wall`, `events`, `updates`, `rebuilds`, and `dE` from each study CSV. The `wall` column times integration intervals, excluding initial force setup and exact-force checks at output. Use this timing boundary for both policies.
- At each horizon, compute matched-particle RMS position error divided by the initial RMS radius about the center of mass. Record the maximum sampled absolute relative energy change through the horizon. At time 8, also record the normalized separation between the perturbed and unperturbed direct references to show sensitivity to initial conditions.
- For each solver and policy, select the fastest setting with normalized RMS position error at or below 1%. Record mean wall time, updates per body, and mean active fraction, defined as total updates divided by body count times event count. Compute global-to-adaptive wall-time speedup when both policies qualify.

Keep one row per input, body count, horizon, solver, policy, and step setting, linked to the five publication wall times and the reference used. For a **matched-policy speedup**, anchor on the fastest qualifying global pilot at that horizon. Select the fastest measured adaptive setting within ±10% of its achieved position error and under the same 1% ceiling. Compute global time divided by adaptive time using the fresh means. The current study hard-codes the timestep grid. If the grid misses the band, retain both curves and report only the supported budget result. If reference refinement cannot resolve the band, mark the match unresolved.

### 3. Plot and presentation

**Figure 3.** Plot mean cumulative integration time against normalized RMS position error. Give the two PBBS inputs and the two physical horizons separate panels at each reported body count. Use color for solver, marker shape for timestep policy, and a vertical line at the 1% trajectory ceiling. Highlight the measured matched pair and print its global/adaptive time ratio and both errors. Use a separate marker for each policy’s fastest run under the 1% budget when it differs from the match. Annotate the selected runs with updates per body and mean active fraction so readers can see whether time savings track the reduction in work. Mark a missed ceiling explicitly.

## 5. Algorithm profiles

**Experimental design.** On each input, switch between Barnes–Hut and FMM at matched force error while holding the trajectory length, timestep, softening, and single-thread execution fixed. Estimate time per phase to identify which operations account for the observed runtime gap.

### 1. Run settings and sweep

Profile Barnes–Hut and FMM in the current `build/distribution_bench` on `pbbs_cube/n10000.txt` and `pbbs_plummer/n10000.txt`. Use the matched settings from section 1’s thread sweep and its fixed-step trajectory at one thread. Verify the match at one thread. If necessary, repeat the BH theta refinement against the one-thread FMM anchor on that input, then collect a fresh unprofiled baseline for the selected setting. The profiling sweep is the two inputs crossed with the two matched solvers. Use a sampling profiler such as Instruments Time Profiler on macOS. Restrict samples to the timed integration region, including initial force setup. Repeat trajectories until the leading phases have stable sample shares. Use the unprofiled mean time for each selected one-thread configuration to set the absolute scale. [Current benchmark](src/benchmark.c) · [Force kernels](src/forces.c)

### 2. Output data and selection

Keep the profile traces, sample count and share per phase, unprofiled mean ms/step, and rebuild count per trajectory. Assign each sample to one phase so nested calls count once. Group samples into tree and interaction-list construction, traversal or expansion work, direct near-field interactions, and integration or other work.

Produce one row per input, solver, setting, and phase, linked to the unprofiled timing and the two snapshot errors. Select only traces whose input, settings, and thread count match the measured timing pair. Compute estimated ms/step for a phase as its share of samples multiplied by unprofiled mean ms/step. If one input has no measured match, keep its traces as diagnostics and omit the paired phase comparison for that input.

### 3. Plot and presentation

**Figure 4.** Draw one stacked bar per solver and input. Scale each bar to the unprofiled ms/step and divide it using the phase sample shares. Label the bars with achieved force error, total ms/step, and rebuilds per trajectory. Identify the segments as estimates from sampling. The segment sizes show which phase accounts for the observed runtime gap.

## 6. Comparison with external solvers

**Experimental design.** Within each gravity method, vary the implementation while holding the input, force law, and thread count fixed. Tune force settings to match acceleration error for a single evaluation. For trajectories, also vary the timestep at a fixed end time and match position error, so the measured cost includes each implementation’s integrator.

### 1. Run settings and sweep

- Use `bench/compare_external.py` on `pbbs_cube` and `pbbs_plummer` at 1,024 and 10,000 bodies. Use `--threads 8 --samples 10 --warmups 3 --eps 0`. Zero softening matches ExaFMM-t’s Laplace kernel across the table.
- Run `--steps 0` for fresh force evaluations, then `--steps 64 --dt 0.001` for trajectories to time 0.064. Use section 2’s Barnes–Hut theta sweep and ExaFMM-t orders 4, 6, and 8. Choose qualifying settings independently for each implementation and workload.
- Use direct forces on identical positions for force accuracy. For trajectory accuracy, use a timestep-refined direct trajectory with the same softening and horizon. The external runner’s built-in summary uses same-step direct. [External runner](bench/compare_external.py) · [External benchmark setup and timing definitions](gen-scenario/README.md#compare-with-rebound-and-exafmm-t)
- **Refinement.** For the force workload, refine each implementation’s BH theta or test adjacent supported integer ExaFMM-t orders where measurements bracket the target. For the trajectory workload, start with the same settings at 64 steps. To match trajectory error more closely, also try 32, 128, and 256 steps with `dt = 0.064 / steps`. Every run must land at the same physical time. A result from this joint sweep measures the cost of the complete implementation and integrator. Retain the original 64-step series for a fixed-step comparison.

### 2. Output data and selection

Save implementation and build versions, solver parameters, input, raw timings, acceleration arrays, and final states. For each setting, report mean and sample SD for force time and trajectory time. Derive the section 2 force percentile and section 4 normalized RMS position error.

Produce one row per input, body count, implementation, method, workload, force setting, timestep, and step count. Include the reference identifier, achieved error, pilot mean, publication mean and SD, and selection status. Make the following selections independently for force and trajectory.

- **Budget rows.** For each implementation and method, choose the fastest pilot setting that passes the workload’s 1% ceiling. Rerun to report its timing and achieved error.
- **Matched rows.** In each method pair anchor on the NBodySim budget selection and tune the external implementation to its measured error. Require the partner to pass the same ceiling and matching band. For the two direct force kernels, compare times at the same inputs and force law, recording agreement to numerical precision. A relative band around zero is undefined. Direct trajectories still use the trajectory matching rule. If a discrete FMM order or timestep misses the band, retain its budget row and mark the matched ratio unavailable.

### 3. Table and presentation

**Table 2.** Pair NBodySim direct with REBOUND direct, NBodySim Barnes–Hut with REBOUND tree, and NBodySim FMM with ExaFMM-t. Use separate panels for fresh force calls and complete trajectories. Show input, body count, selected setting, time, and achieved error for each budget selection. In a separate column show external time divided by NBodySim time for the measured match, alongside the settings and errors used for that ratio. In the caption, identify REBOUND’s drift–kick–drift ordering, NBodySim’s additional jerk and potential outputs, and the inclusion of ExaFMM-t matrix precomputation in trajectory timing.

## Paper layout

Lead with the scaling and timestep figures and keep the distribution table in the main text. If space is tight, fold the force-accuracy plot into the scaling figure and move the phase profiles and external comparison to the appendix.
