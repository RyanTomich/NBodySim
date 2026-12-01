#ifndef FORCE_COMPARISON_IO_H
#define FORCE_COMPARISON_IO_H
#include <math.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    double mass, x[3], v[3], acc[3];
} ForceBody;

static inline void force_fail(const char *message)
{
    fprintf(stderr, "%s\n", message);
    exit(EXIT_FAILURE);
}

static inline ForceBody *force_read(const char *path, int *count)
{
    FILE *file = fopen(path, "r");
    if (!file || fscanf(file, "%d", count) != 1 || *count < 2)
        force_fail("Cannot read force comparison input");
    ForceBody *bodies = (ForceBody *)calloc((size_t)*count, sizeof(*bodies));
    if (!bodies) force_fail("Cannot allocate force comparison input");
    for (int i = 0; i < *count; ++i) {
        ForceBody *b = &bodies[i];
        if (fscanf(file, "%lf%lf%lf%lf%lf%lf%lf%lf%lf%lf", &b->mass,
                   &b->x[0], &b->x[1], &b->x[2], &b->v[0], &b->v[1], &b->v[2],
                   &b->acc[0], &b->acc[1], &b->acc[2]) != 10
            || !(b->mass > 0) || !isfinite(b->mass))
            force_fail("Invalid force comparison body");
        for (int axis = 0; axis < 3; ++axis)
            if (!isfinite(b->x[axis]) || !isfinite(b->v[axis]))
                force_fail("Invalid force comparison coordinates");
    }
    fclose(file);
    return bodies;
}

static inline void force_write(const char *path, const ForceBody *bodies, int count)
{
    FILE *file = fopen(path, "w");
    if (!file) force_fail("Cannot open acceleration output");
    for (int i = 0; i < count; ++i) {
        const double *a = bodies[i].acc;
        if (!isfinite(a[0]) || !isfinite(a[1]) || !isfinite(a[2]))
            force_fail("Nonfinite acceleration");
        fprintf(file, "%.17g,%.17g,%.17g\n", a[0], a[1], a[2]);
    }
    if (fclose(file)) force_fail("Cannot write acceleration output");
}

static inline void trajectory_args(const char *timestep, const char *steps, double *dt, int *count)
{
    char *end;
    *dt = strtod(timestep, &end);
    if (end == timestep || *end || !isfinite(*dt) || *dt <= 0)
        force_fail("Invalid trajectory timestep");
    const long value = strtol(steps, &end, 10);
    if (end == steps || *end || value < 1 || value > INT_MAX || !isfinite(*dt * value))
        force_fail("Invalid trajectory step count or duration");
    *count = (int)value;
}

static inline void trajectory_write(const char *path, const ForceBody *bodies, int count)
{
    FILE *file = fopen(path, "w");
    if (!file) force_fail("Cannot open trajectory output");
    fprintf(file, "%d\n", count);
    for (int i = 0; i < count; ++i) {
        fprintf(file, "%.17g", bodies[i].mass);
        for (int k = 0; k < 3; ++k) {
            if (!isfinite(bodies[i].x[k])) force_fail("Nonfinite final position");
            fprintf(file, " %.17g", bodies[i].x[k]);
        }
        for (int k = 0; k < 3; ++k) {
            if (!isfinite(bodies[i].v[k])) force_fail("Nonfinite final velocity");
            fprintf(file, " %.17g", bodies[i].v[k]);
        }
        for (int k = 0; k < 3; ++k) {
            if (!isfinite(bodies[i].acc[k])) force_fail("Nonfinite final acceleration");
            fprintf(file, " %.17g", bodies[i].acc[k]);
        }
        fputc('\n', file);
    }
    if (fclose(file)) force_fail("Cannot write trajectory output");
}

static inline double force_theta(const char *text)
{
    char *end;
    double value = strtod(text, &end);
    if (end == text || *end || !isfinite(value) || value < 0)
        force_fail("Invalid opening angle");
    return value;
}
static inline double force_softening(const char *text)
{
    char *end;
    double value = strtod(text, &end);
    if (end == text || *end || value < 0 || !isfinite(value * value)
        || (value > 0 && value * value == 0))
        force_fail("Invalid softening length");
    return value;
}
#endif
