#ifndef NBODY_H
#define NBODY_H
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#else
#include <time.h>
static inline int omp_get_max_threads(void) { return 1; }
static inline int omp_get_num_threads(void) { return 1; }
static inline int omp_get_thread_num(void) { return 0; }
static inline double omp_get_wtime(void) {
  struct timespec now;
  clock_gettime(CLOCK_MONOTONIC, &now);
  return now.tv_sec + now.tv_nsec * 1e-9;
}
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef enum { DIRECT, BH, FMM } Method;

constexpr int MAX_LEVEL = 40;
constexpr int64_t TICKS = INT64_C(1) << MAX_LEVEL;
constexpr double TICK_TIME = 1.0 / TICKS;
constexpr int N_STRATA = 6;
constexpr double NEAR_RADIUS = 0.02;
constexpr double PAIR_TOLERANCE = 100;
constexpr double THETA_FMM = 0.5;
constexpr double REBUILD_INTERVAL = 1.0 / 32;
constexpr double LIST_SPEED_MARGIN = 0.5;
constexpr int FMM_MIN_SHARE = 2;
constexpr int LEAF_SIZE = 16;
constexpr int TWINS_PER_GROUP = 64;

typedef struct {
  const char *name, *input, *output_dir;
  Method method;
  bool fixed;
  int fixed_level;
  double eps, theta_bh, eta, t_end, perturbation, target;
} Params;

typedef struct {
  double m;
  int level, stratum, slot;
  double acc[3], pot, far_acc[3], far_pot, natural_step;
} Particle;

typedef struct {
  double *x[3], *v[3];
  int64_t *t0;
} Motion;

typedef struct {
  double acc[3], pot, near_acc[3], near_pot;
} Force;

typedef struct {
  int i, j;
} NearPair;

extern Params params;
extern int N, n_twins;
extern Particle *particles;
extern Motion motion;

static inline double step_of(int level) { return (double)(TICKS >> level) * TICK_TIME; }
static inline double time_of(int64_t tick) { return (double)tick * TICK_TIME; }
static inline void position_at(int i, int64_t t, double *x) {
  const double dt = (double)(t - motion.t0[i]) * TICK_TIME;
  for (int c = 0; c < 3; ++c) x[c] = motion.x[c][i] + motion.v[c][i] * dt;
}
static inline void velocity_of(int i, double *v) {
  for (int c = 0; c < 3; ++c) v[c] = motion.v[c][i];
}
static inline void kick(int i, int64_t t, const double *dv) {
  const double dt = (double)(t - motion.t0[i]) * TICK_TIME;
  for (int c = 0; c < 3; ++c) {
    motion.x[c][i] += motion.v[c][i] * dt;
    motion.v[c][i] += dv[c];
  }
  motion.t0[i] = t;
}

void run(Params p);

typedef struct {
  const double *m, *close_half, *open_half, *old_open_half;
  const bool *is_active;
  int64_t now;
  double *x, *y, *z;
} DirectPass;
double direct_pass(const DirectPass *pass, int n, const int *ids, double *dv, double *acc,
                   double *pot, double *far_acc, double *far_pot);
void direct_field(const DirectPass *pass, int n, const int *ids, double *acc, double *pot,
                  double *far_acc, double *far_pot);
void direct_correction(const DirectPass *pass, int n, const int *ids, const bool *is_changed,
                       double *dv);
void direct_candidates(const DirectPass *pass, const double *y, double reach, int self,
                       void (*visit)(int j, void *context), void *context);
void kick_everyone(const double *x, const double *y, const double *z, const double *m,
                   double weight, double *dv);

extern long long n_rebuilds;
void forces_init(int n_all);
void build_tree(double t);
bool rebuild_due(double t);
void update_tree_after_kicks(const int *kicked, int n, double t);
void compute_forces(int n, const int *ids, int64_t tick, Force *out);
void tree_neighbors(const double *y, double reach, double t, int self,
                    void (*visit)(int j, void *context), void *context);

static inline double dot3(const double *a, const double *b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
static inline double norm3(const double *a) { return sqrt(dot3(a, a)); }
static inline void sub3(const double *a, const double *b, double *c) {
  for (int k = 0; k < 3; ++k) c[k] = a[k] - b[k];
}
static inline void add_scaled3(double *a, double s, const double *b) {
  for (int k = 0; k < 3; ++k) a[k] += s * b[k];
}
static inline double dist2(const double *a, const double *b) {
  double d[3];
  sub3(a, b, d);
  return dot3(d, d);
}
static inline void *reserve(void *array, int *capacity, int n, size_t size) {
  if (n <= *capacity) return array;
  *capacity = n > 2 * *capacity ? n : 2 * *capacity;
  return realloc(array, size * *capacity);
}
static inline int compare_doubles(const void *a, const void *b) {
  const double p = *(const double *)a, q = *(const double *)b;
  return (p > q) - (p < q);
}
static inline double smaller(double a, double b) { return a < b ? a : b; }
static inline double softened(double d2, double *inv_r) {
  const double inv_r2 = 1 / (d2 + params.eps * params.eps);
  *inv_r = sqrt(inv_r2);
  return *inv_r * inv_r2;
}
static inline double near_fraction(double d2) {
  constexpr double outer2 = NEAR_RADIUS * NEAR_RADIUS;
  constexpr double inner2 = 0.25 * outer2;
  const double raw = (d2 - inner2) / (outer2 - inner2), x = raw < 0 ? 0 : raw > 1 ? 1 : raw;
  return 1 - x * x * x * (10 - 15 * x + 6 * x * x);
}
#endif
