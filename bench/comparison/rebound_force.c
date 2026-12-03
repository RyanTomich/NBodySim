#include "force_io.h"
#include <omp.h>
#include <rebound.h>
#include <string.h>

int main(int argc, char **argv)
{
    if (argc != 5 && argc != 6 && argc != 8 && argc != 9)
        force_fail("Usage: rebound_force INPUT OUTPUT direct|barnes-hut THETA [EPS] [DT STEPS BOX_SIZE]");
    double dt = 0;
    int steps = 0;
    const int has_eps = argc == 6 || argc == 9;
    const int trajectory = 5 + has_eps;
    if (argc >= 8) trajectory_args(argv[trajectory], argv[trajectory + 1], &dt, &steps);
    int count;
    ForceBody *bodies = force_read(argv[1], &count);
    struct reb_simulation *sim = reb_simulation_create();
    if (!sim) force_fail("Cannot create REBOUND simulation");
    sim->G = 1;
    sim->softening = has_eps ? force_softening(argv[5]) : 0;
    double theta = force_theta(argv[4]);
    sim->opening_angle2 = theta * theta;
    if (strcmp(argv[3], "direct") == 0) sim->gravity = REB_GRAVITY_BASIC;
    else if (strcmp(argv[3], "barnes-hut") == 0) sim->gravity = REB_GRAVITY_TREE;
    else force_fail("Unknown REBOUND gravity method");

    double extent = 0;
    for (int i = 0; i < count; ++i)
        for (int k = 0; k < 3; ++k)
            extent = fmax(extent, fabs(bodies[i].x[k]));
    sim->root_size = steps ? force_theta(argv[trajectory + 2]) : 2 * extent * 1.01;
    if (sim->gravity == REB_GRAVITY_TREE && sim->root_size <= 2 * extent)
        force_fail("REBOUND box must contain initial positions");
    if (steps) {
        sim->dt = dt;
        sim->save_messages = 1;
        struct reb_integrator_leapfrog_state *leapfrog = reb_simulation_set_integrator(sim, "leapfrog");
        if (!leapfrog) force_fail("Cannot enable REBOUND leapfrog");
        leapfrog->order = 2;
    }
    for (int i = 0; i < count; ++i) {
        const ForceBody *b = &bodies[i];
        reb_simulation_add(sim, (struct reb_particle){
            .m = b->mass, .x = b->x[0], .y = b->x[1], .z = b->x[2],
            .vx = b->v[0], .vy = b->v[1], .vz = b->v[2],
            .ap = &bodies[i],
        });
    }
    const double start = omp_get_wtime();
    enum REB_STATUS status = REB_STATUS_SUCCESS;
    if (steps) status = reb_simulation_steps(sim, steps);
    else reb_simulation_update_acceleration(sim);
    const double elapsed = omp_get_wtime() - start;
    if (status != REB_STATUS_SUCCESS || sim->steps_done != (size_t)steps ||
        (sim->messages && sim->messages[0])) {
        if (sim->messages && sim->messages[0]) fprintf(stderr, "REBOUND: %s\n", sim->messages[0] + 1);
        force_fail("REBOUND did not complete the requested trajectory");
    }
    if (sim->N != (size_t)count) force_fail("REBOUND body count changed");
    if (steps && fabs(sim->t - steps * dt) > (double)steps * 1e-14 * steps * dt)
        force_fail("REBOUND did not reach the requested time");
    for (int i = 0; i < count; ++i) {
        const struct reb_particle *p = &sim->particles[i];
        if (p->ap != &bodies[i] || p->m != bodies[i].mass || (!steps &&
            (p->x != bodies[i].x[0] || p->y != bodies[i].x[1] || p->z != bodies[i].x[2])))
            force_fail("REBOUND body order changed");
        if (steps) {
            bodies[i].x[0] = p->x; bodies[i].x[1] = p->y; bodies[i].x[2] = p->z;
            bodies[i].v[0] = p->vx; bodies[i].v[1] = p->vy; bodies[i].v[2] = p->vz;
        }
        bodies[i].acc[0] = p->ax;
        bodies[i].acc[1] = p->ay;
        bodies[i].acc[2] = p->az;
    }
    if (steps) trajectory_write(argv[2], bodies, count);
    else force_write(argv[2], bodies, count);
    printf("%.17g\n", elapsed);
    reb_simulation_free(sim);
    free(bodies);
    return 0;
}
