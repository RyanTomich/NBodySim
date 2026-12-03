#include "nbody.h"
#include "force_io.h"

/* One study run per process, using the same integration timer for both policies. */
int main(int argc, char **argv)
{
    if (argc != 7) {
        fprintf(stderr, "Usage: %s INPUT OUTPUT_DIR direct|barnes-hut|fmm fixed|dynamic STEP THETA\n", argv[0]);
        return 2;
    }
    Params p = default_params();
    p.input = argv[1];
    p.output_dir = argv[2];
    p.name = "trajectory";
    p.t_end = p.dt_output = 1;
    p.recenter = false;
    p.eps = 0.002;
    p.online_target = 0;
    if (strcmp(argv[3], "direct") == 0) p.method = DIRECT;
    else if (strcmp(argv[3], "barnes-hut") == 0) p.method = BH;
    else if (strcmp(argv[3], "fmm") == 0) p.method = FMM;
    else force_fail("Unknown timestep solver");
    double step = force_theta(argv[5]);
    if (step <= 0 || step > 1) force_fail("Expected step in (0, 1]");
    if (strcmp(argv[4], "fixed") == 0) {
        p.mode = GLOBAL;
        p.dt_global = step;
    } else if (strcmp(argv[4], "dynamic") == 0) {
        p.mode = PER_PARTICLE;
        p.step_accuracy = step;
    } else force_fail("Unknown timestep policy");
    double theta = force_theta(argv[6]);
    if (p.method == BH) p.theta_bh = theta;
    if (p.method == FMM) p.theta_fmm = theta;
    printf("%.17g\n", run(p));
    return 0;
}
