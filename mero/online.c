#include "nbody.h"

static constexpr double STRATUM_FRACTION[N_STRATA] = {0.02, 0.10, 0.25, 0.5, 1.0};
constexpr int N_PROJECTIONS = 4;
constexpr int N_LEVELS = 64;

typedef struct {
  double energy, lag;
} ErrorRecord;
static ErrorRecord *total, *interval;

typedef struct {
  double energy;
  int i;
} EnergyIndex;

static int compare_energy(const void *a, const void *b) {
  const double p = ((const EnergyIndex *)a)->energy, q = ((const EnergyIndex *)b)->energy;
  return (p > q) - (p < q);
}

void online_init(const Force *exact) {
  total = calloc(N, sizeof *total);
  interval = calloc(N, sizeof *interval);
  EnergyIndex *by_energy = malloc(sizeof *by_energy * N);
  for (int i = 0; i < N; ++i)
    by_energy[i] = (EnergyIndex){0.5 * dot3(particles[i].v, particles[i].v) + exact[i].pot, i};
  qsort(by_energy, N, sizeof *by_energy, compare_energy);
  for (int rank = 0, s = 0; rank < N; ++rank) {
    while (rank >= STRATUM_FRACTION[s] * N) ++s;
    particles[by_energy[rank].i].stratum = s;
  }
  free(by_energy);
}

void online_free(void) {
  free(total);
  free(interval);
}

void record_step_error(int i, const double *dx, const double *dv) {
  const Particle *p = &particles[i];
  const double phi = fabs(p->pot), orbital_time2 = phi / (dot3(p->acc, p->acc) + 1e-300);
  interval[i].energy += dot3(p->v, dv) - dot3(p->acc, dx);
  interval[i].lag -= (dot3(dx, p->v) + orbital_time2 * dot3(dv, p->acc)) / (dot3(p->v, p->v) + phi);
}

static void corrected_projections(const Particle *p, ErrorRecord e, double *run, double *truth) {
  const double *x = p->x, *v = p->v, *a = p->acc;
  const double L[3] = {x[1] * v[2] - x[2] * v[1], x[2] * v[0] - x[0] * v[2],
                       x[0] * v[1] - x[1] * v[0]};
  const double torque[3] = {x[1] * a[2] - x[2] * a[1], x[2] * a[0] - x[0] * a[2],
                            x[0] * a[1] - x[1] * a[0]};
  const double r = norm3(x), speed = norm3(v), angular_momentum = norm3(L);
  run[0] = 0.5 * speed * speed + p->pot;
  run[1] = angular_momentum;
  run[2] = r;
  run[3] = speed;
  truth[0] = run[0] - e.energy;
  truth[1] = run[1] + e.lag * dot3(L, torque) / (angular_momentum + 1e-300);
  truth[2] = run[2] + e.lag * dot3(x, v) / (r + 1e-300);
  truth[3] = run[3] + e.lag * dot3(v, a) / (speed + 1e-300);
}

static int level_index(const double *level, double y) {
  int lo = 0, hi = N_LEVELS;
  while (lo < hi) {
    const int mid = (lo + hi) / 2;
    if (level[mid] < y)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}

static double paired_test(const double *run, const double *truth, int n, double *sorted) {
  memcpy(sorted, truth, sizeof *sorted * n);
  qsort(sorted, n, sizeof *sorted, compare_doubles);
  double level[N_LEVELS];
  for (int l = 0; l < N_LEVELS; ++l)
    level[l] = sorted[(int)((0.01 + 0.98 * l / (N_LEVELS - 1)) * (n - 1))];
  int run_below[N_LEVELS + 1] = {}, truth_below[N_LEVELS + 1] = {};
  int low_below[N_LEVELS + 1] = {}, high_below[N_LEVELS + 1] = {};
  for (int q = 0; q < n; ++q) {
    ++run_below[level_index(level, run[q])];
    ++truth_below[level_index(level, truth[q])];
    ++low_below[level_index(level, fmin(run[q], truth[q]))];
    ++high_below[level_index(level, fmax(run[q], truth[q]))];
  }
  double worst = 0;
  for (int l = 0; l < N_LEVELS; ++l) {
    if (l > 0) {
      run_below[l] += run_below[l - 1];
      truth_below[l] += truth_below[l - 1];
      low_below[l] += low_below[l - 1];
      high_below[l] += high_below[l - 1];
    }
    const int difference = run_below[l] - truth_below[l], crossings = low_below[l] - high_below[l];
    worst = fmax(worst, abs(difference) - 3 * sqrt(fmax(crossings, 1)));
  }
  return sqrt(n / 2.0) * worst / n;
}

static double group_test(int g, const ErrorRecord *records, double *values) {
  double *run = values, *truth = values + N_PROJECTIONS * N,
         *scratch = values + 2 * N_PROJECTIONS * N;
  int n = 0;
  for (int i = 0; i < N; ++i) {
    if (g < N_STRATA && particles[i].stratum != g) continue;
    double run_i[N_PROJECTIONS], truth_i[N_PROJECTIONS];
    corrected_projections(&particles[i], records[i], run_i, truth_i);
    for (int k = 0; k < N_PROJECTIONS; ++k) {
      run[k * N + n] = run_i[k];
      truth[k * N + n] = truth_i[k];
    }
    ++n;
  }
  double worst = 0;
#pragma omp parallel for reduction(max : worst)
  for (int k = 0; k < N_PROJECTIONS; ++k)
    worst = fmax(worst, paired_test(run + k * N, truth + k * N, n, scratch + k * N));
  return worst;
}

void write_groups_header(FILE *groups_file) { fprintf(groups_file, "t,g,Ng,O,Dwin\n"); }

double online_end_of_interval(double t, FILE *groups_file) {
  double *values = malloc(sizeof *values * 3 * N_PROJECTIONS * N), predicted_end = 0;
  for (int i = 0; i < N; ++i) {
    total[i].energy += interval[i].energy;
    total[i].lag += interval[i].lag;
  }
  for (int g = 0; g <= N_STRATA; ++g) {
    int n = 0;
    for (int i = 0; i < N; ++i) n += g == N_STRATA || particles[i].stratum == g;
    const double value = group_test(g, total, values), window = group_test(g, interval, values);
    predicted_end = fmax(predicted_end, window * params.t_end / params.dt_output);
    fprintf(groups_file, "%.5f,%d,%d,%.4g,%.4g\n", t, g, n, value, window);
  }
  memset(interval, 0, sizeof *interval * N);
  free(values);
  return predicted_end;
}
