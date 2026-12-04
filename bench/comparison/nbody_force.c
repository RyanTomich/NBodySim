#include "nbody.h"
#include "force_io.h"

static double direct_accelerations(ForceBody *bodies)
{
    double *mass = malloc(N * sizeof(*mass));
    double *acc = calloc((size_t)N * 3, sizeof(*acc));
    if (!mass || !acc) force_fail("Cannot allocate direct force workspace");
    for (int i = 0; i < N; ++i) mass[i] = bodies[i].mass;
    const double start = omp_get_wtime();
    kick_everyone(motion.x[0], motion.x[1], motion.x[2], mass, 1, acc);
    const double elapsed = omp_get_wtime() - start;
    for (int i = 0; i < N; ++i) memcpy(bodies[i].acc, acc + 3 * i, sizeof(bodies[i].acc));
    free(acc);
    free(mass);
    return elapsed;
}

static double tree_accelerations(ForceBody *bodies)
{
    particles = calloc(N, sizeof(*particles));
    motion.t0 = calloc(N, sizeof(*motion.t0));
    int *ids = malloc(N * sizeof(*ids));
    Force *out = malloc(N * sizeof(*out));
    if (!particles || !motion.t0 || !ids || !out) force_fail("Cannot allocate tree force workspace");
    for (int i = 0; i < N; ++i) {
        ids[i] = i;
        particles[i].m = bodies[i].mass;
    }
    for (int axis = 0; axis < 3; ++axis) {
        motion.v[axis] = malloc(N * sizeof(double));
        if (!motion.v[axis]) force_fail("Cannot allocate velocities");
        for (int i = 0; i < N; ++i) motion.v[axis][i] = bodies[i].v[axis];
    }
    forces_init(N);
    const double start = omp_get_wtime();
    build_tree(0);
    compute_forces(N, ids, 0, out);
    const double elapsed = omp_get_wtime() - start;
    for (int i = 0; i < N; ++i) memcpy(bodies[i].acc, out[i].acc, sizeof(out[i].acc));
    for (int axis = 0; axis < 3; ++axis) free(motion.v[axis]);
    free(out);
    free(ids);
    free(motion.t0);
    free(particles);
    return elapsed;
}

int main(int argc, char **argv)
{
    if (argc != 5 && argc != 6)
        force_fail("Usage: nbody_force INPUT OUTPUT direct|barnes-hut|fmm THETA [EPS]");
    params.fixed = true;
    params.eps = argc == 6 ? force_softening(argv[5]) : 0;
    params.theta_bh = force_theta(argv[4]);
    if (strcmp(argv[3], "direct") == 0) params.method = DIRECT;
    else if (strcmp(argv[3], "barnes-hut") == 0) params.method = BH;
    else if (strcmp(argv[3], "fmm") == 0) params.method = FMM;
    else force_fail("Unknown NBodySim force method");

    ForceBody *bodies = force_read(argv[1], &N);
    for (int axis = 0; axis < 3; ++axis) {
        motion.x[axis] = malloc(N * sizeof(double));
        if (!motion.x[axis]) force_fail("Cannot allocate positions");
        for (int i = 0; i < N; ++i) motion.x[axis][i] = bodies[i].x[axis];
    }
    const double elapsed = params.method == DIRECT ? direct_accelerations(bodies) : tree_accelerations(bodies);
    force_write(argv[2], bodies, N);
    printf("%.17g\n", elapsed);
    for (int axis = 0; axis < 3; ++axis) free(motion.x[axis]);
    free(bodies);
    return 0;
}
