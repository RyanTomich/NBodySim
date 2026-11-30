#ifndef NBODY_H
#define NBODY_H
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef enum { DIRECT, BH, FMM } Method;
typedef enum { GLOBAL, PER_PARTICLE } StepMode;

constexpr int N_STRATA = 5;
constexpr long long TICKS_PER_OUTPUT = 1LL << 30;

typedef struct {
  const char *name;
  const char *input;
  const char *output_dir;
  Method method;
  StepMode mode;
  double eps;
  double step_fraction;
  double t_end;
  double dt_output;
  double dt_global;

  double theta_bh;
  double theta_fmm;
  int fmm_min_share;
  int leaf_size;
  double rebuild_interval;
  double list_speed_margin;
  double grid_subwork;
} Params;

typedef struct {
  double m, x[3], v[3];
  double x_time;
  double acc[3][3], t_acc[3];
  double pot;
  double natural_step;
  long long step_ticks;
  int next_in_group;
  int stratum;
} Particle;

typedef struct {
  double acc[3], pot;
} Force;

typedef struct {
  double dv[3], dx[3];
  double noise;
} StepError;

extern Params params;
extern int N;
extern Particle *particles;
Params default_params(void);
void run(Params p);

extern long long n_rebuilds;
void forces_init(void);
void forces_free(void);
void build_tree(double t);
bool rebuild_due(double t);
void update_tree_after_kicks(const int *kicked, int n, double t);
void compute_forces(int n, const int *ids, double t, Force *out);
void exact_forces(int n, const int *ids, double t, Force *out);

void online_init(const Force *exact);
void online_free(void);
void record_step_error(int i, const StepError *e);
double probe_force_error(const Force *exact, const Force *method, double dt);
double online_end_of_interval(double t, const Force *exact, const Force *method, FILE *groups_file);
void write_groups_header(FILE *groups_file);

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
static inline double median_of(double *a, int n) {
  qsort(a, n, sizeof(double), compare_doubles);
  return n ? a[n / 2] : 0;
}
#endif
