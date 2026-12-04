#include "force_io.h"
/* run() exposes no setup timer. Use its integration routines directly so
   the benchmark can report setup and stepping separately from file I/O. */
#include "integrate.c"

static void run_trajectory(Params p)
{
    params = p;
    load_particles(p.input);
    /* The study loader recenters the input. Evaluation compares endpoints in
       the saved frame, including against REBOUND, so restore the raw state. */
    int count;
    ForceBody *input = force_read(p.input, &count);
    if (count != N) force_fail("Inconsistent trajectory input");
    for (int i = 0; i < N; ++i)
        for (int axis = 0; axis < 3; ++axis) {
            motion.x[axis][i] = input[i].x[axis];
            motion.v[axis][i] = input[i].v[axis];
        }
    free(input);

    const double setup_start = omp_get_wtime();
    allocate();
    for (int i = 0; i < N; ++i) {
        max_speed = fmax(max_speed, speed_of(i));
        bucket_insert(i);
    }
    if (p.method != DIRECT) {
        forces_init(N + n_twins);
        build_tree(0);
    }
    gather_active(0);
    forces_of_active();
    release_active();
    const double setup = omp_get_wtime() - setup_start;
    for (int i = 0; i < N; ++i) choose_level(i, 0, true);
    assign_strata();
    for (int i = 0; i < N + n_twins; ++i)
        close_half[i] = open_half[i] = old_open_half[i] = 0.5;

    make_directories(p.output_dir);
    FILE *snap = open_output(".snap"), *cost = open_output(".csv"), *groups = open_output("_groups.csv");
    const double initial_energy = totals().energy;
    fwrite(&N, sizeof N, 1, snap);
    write_snapshot(snap);
    fprintf(cost, "t,events,updates,rebuilds,wall,dE,eta\n0,0,0,0,0,0,%.4g\n", p.eta);
    fprintf(groups, "t,g,Ng,O,Dwin,total,E,noise_E\n");

    const double start = omp_get_wtime();
    integrate_interval(0, TICKS);
    const double wall = omp_get_wtime() - start;
    write_snapshot(snap);
    const double change = totals().energy - initial_energy;
    fprintf(cost, "1,%lld,%lld,%lld,%.17g,%.4e,%.4g\n", n_events, n_updates,
            n_rebuilds, wall, change / fabs(initial_energy), p.eta);
    measure_twins();
    double noise = 0;
    write_groups(groups, 1, change, &noise);
    fclose(snap);
    fclose(cost);
    fclose(groups);
    printf("%.17g\n", setup + wall);
}

int main(int argc, char **argv)
{
    if (argc != 7) {
        fprintf(stderr, "Usage: %s INPUT OUTPUT_DIR direct|barnes-hut|fmm fixed|dynamic STEP THETA\n", argv[0]);
        return 2;
    }
    Params p = {.input = argv[1], .output_dir = argv[2], .name = "trajectory",
                .t_end = 1, .eps = 0.002, .theta_bh = 0.4};
    if (strcmp(argv[3], "direct") == 0) p.method = DIRECT;
    else if (strcmp(argv[3], "barnes-hut") == 0) p.method = BH;
    else if (strcmp(argv[3], "fmm") == 0) p.method = FMM;
    else force_fail("Unknown timestep solver");
    const double theta = force_theta(argv[6]);
    if (p.method == BH) p.theta_bh = theta;
    if (p.method == FMM && theta != THETA_FMM) force_fail("FMM uses a fixed opening angle of 0.5");
    double step = force_theta(argv[5]);
    if (step <= 0 || step > 1) force_fail("Expected step in (0, 1]");
    if (strcmp(argv[4], "fixed") == 0) {
        p.fixed = true;
        p.fixed_level = -ilogb(step);
        if (p.fixed_level > MAX_LEVEL || step != step_of(p.fixed_level) ||
            (p.method != DIRECT && p.fixed_level == 0))
            force_fail("Fixed step must be a supported power of two");
    } else if (strcmp(argv[4], "dynamic") == 0) {
        p.eta = step;
    } else force_fail("Unknown timestep policy");
    run_trajectory(p);
    return 0;
}
