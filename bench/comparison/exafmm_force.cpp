#include "force_io.h"
#include "build_tree.h"
#include "build_list.h"
#include "laplace.h"

using namespace exafmm_t;

static double evaluate(ForceBody *bodies, Bodies<real_t>& sources, Bodies<real_t>& targets,
                       LaplaceFmm& fmm, bool precompute)
{
    for (size_t i = 0; i < sources.size(); ++i)
        for (int k = 0; k < 3; ++k) {
            sources[i].X[k] = bodies[sources[i].ibody].x[k];
            targets[i].X[k] = bodies[targets[i].ibody].x[k];
        }
    NodePtrs<real_t> leaves, branches;
    // Upstream Laplace matrices depend on the root radius. Use a unit root
    // for every kick, then convert its gradient back to physical units.
    vec3 center;
    real_t radius;
    get_bounds(sources, targets, center, radius);
    if (!std::isfinite(radius) || radius <= 0) force_fail("Invalid ExaFMM root radius");
    for (size_t i = 0; i < sources.size(); ++i) {
        sources[i].X = (sources[i].X - center) / radius;
        targets[i].X = (targets[i].X - center) / radius;
    }
    fmm.x0 = 0;
    fmm.r0 = 1;
    auto nodes = build_tree(sources, targets, leaves, branches, fmm);
    build_list(nodes, fmm);
    fmm.M2L_setup(branches);
    const double start = omp_get_wtime();
    if (precompute) fmm.precompute();
    const double precompute_seconds = omp_get_wtime() - start;
    fmm.upward_pass(nodes, leaves);
    fmm.downward_pass(nodes, leaves);

    // The upstream gradient of the positive Laplace kernel is in units of 1/(4 pi).
    const double gravity_scale = 4 * acos(-1.0) / radius / radius;
    for (const auto *leaf : leaves)
        for (size_t j = 0; j < leaf->itrgs.size(); ++j)
            for (int k = 0; k < 3; ++k)
                bodies[leaf->itrgs[j]].acc[k] = gravity_scale * leaf->trg_value[4 * j + k + 1];
    return precompute_seconds;
}

int main(int argc, char **argv)
{
    if (argc != 4 && argc != 6) force_fail("Usage: exafmm_force INPUT OUTPUT ORDER [DT STEPS]");
    char *end;
    const long order = strtol(argv[3], &end, 10);
    if (end == argv[3] || *end || order < 2 || order > 16)
        force_fail("ExaFMM order must be between 2 and 16");
    double dt = 0;
    int steps = 0;
    if (argc == 6) trajectory_args(argv[4], argv[5], &dt, &steps);
    int count;
    ForceBody *bodies = force_read(argv[1], &count);
    Bodies<real_t> sources(count), targets(count);
    for (int i = 0; i < count; ++i) {
        sources[i].ibody = targets[i].ibody = i;
        sources[i].q = bodies[i].mass;
    }

    // An empty filename selects upstream's cache for the force-only workload.
    std::string matrix_file;
    if (steps) {
        matrix_file = std::string(argv[2]) + ".matrices";
        if (FILE *existing = fopen(matrix_file.c_str(), "r")) {
            fclose(existing);
            force_fail("ExaFMM trajectory matrix cache already exists");
        }
    }
    LaplaceFmm fmm(static_cast<int>(order), 400, matrix_file);
    init_rel_coord();
    // Suppress upstream per-pass timer output during the measured integration.
    std::cout.setstate(std::ios_base::failbit);
    const double start = omp_get_wtime();
    const double precompute_seconds = evaluate(bodies, sources, targets, fmm, true);
    for (int step = 0; step < steps; ++step) {
        for (int i = 0; i < count; ++i)
            for (int k = 0; k < 3; ++k) {
                bodies[i].v[k] += 0.5 * dt * bodies[i].acc[k];
                bodies[i].x[k] += dt * bodies[i].v[k];
            }
        evaluate(bodies, sources, targets, fmm, false);
        for (int i = 0; i < count; ++i)
            for (int k = 0; k < 3; ++k)
                bodies[i].v[k] += 0.5 * dt * bodies[i].acc[k];
    }
    const double elapsed = omp_get_wtime() - start;
    if (steps) {
        remove(matrix_file.c_str());
        trajectory_write(argv[2], bodies, count);
    } else {
        force_write(argv[2], bodies, count);
    }
    printf("%.17g\n", steps ? elapsed : elapsed - precompute_seconds);
    free(bodies);
    return 0;
}
