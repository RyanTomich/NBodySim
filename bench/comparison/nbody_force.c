#include "nbody.h"
#include "force_io.h"

int main(int argc, char **argv)
{
    if (argc != 5 && argc != 6)
        force_fail("Usage: nbody_force INPUT OUTPUT direct|barnes-hut|fmm THETA [EPS]");
    params = default_params();
    params.eps = argc == 6 ? force_softening(argv[5]) : 0;
    params.theta_bh = force_theta(argv[4]);
    if (strcmp(argv[3], "direct") == 0) params.method = DIRECT;
    else if (strcmp(argv[3], "barnes-hut") == 0) params.method = BH;
    else if (strcmp(argv[3], "fmm") == 0) params.method = FMM;
    else force_fail("Unknown NBodySim force method");

    ForceBody *bodies = force_read(argv[1], &N);
    particles = calloc(N, sizeof(*particles));
    int *ids = malloc(N * sizeof(*ids));
    Force *out = malloc(N * sizeof(*out));
    if (!particles || !ids || !out) force_fail("Cannot allocate force workspace");
    for (int i = 0; i < N; ++i) {
        ids[i] = i;
        particles[i].m = bodies[i].mass;
        memcpy(particles[i].x, bodies[i].x, sizeof(bodies[i].x));
        memcpy(particles[i].v, bodies[i].v, sizeof(bodies[i].v));
    }
    forces_init();
    const double start = omp_get_wtime();
    build_tree(0);
    compute_forces(N, ids, 0, out);
    const double elapsed = omp_get_wtime() - start;
    for (int i = 0; i < N; ++i)
        memcpy(bodies[i].acc, out[i].acc, sizeof(bodies[i].acc));
    force_write(argv[2], bodies, N);
    printf("%.17g\n", elapsed);
    forces_free();
    free(out);
    free(ids);
    free(particles);
    free(bodies);
    return 0;
}
