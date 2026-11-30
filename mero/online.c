#include "nbody.h"

static constexpr double STRATUM_FRACTION[N_STRATA] = {0.02, 0.10, 0.25, 0.5, 1.0};

typedef struct {
  double total;
  double interval;
} EnergyError;
static EnergyError *track;

typedef struct {
  double energy;
  int i;
} EnergyIndex;

static int compare_energy(const void *a, const void *b) {
  const double p = ((const EnergyIndex *)a)->energy, q = ((const EnergyIndex *)b)->energy;
  return (p > q) - (p < q);
}

static double energy_of(int i, const Force *exact) {
  return 0.5 * dot3(particles[i].v, particles[i].v) + exact[i].pot;
}

void online_init(const Force *exact) {
  track = calloc(N, sizeof *track);
  EnergyIndex *by_energy = malloc(sizeof *by_energy * N);
  for (int i = 0; i < N; ++i) by_energy[i] = (EnergyIndex){energy_of(i, exact), i};
  qsort(by_energy, N, sizeof *by_energy, compare_energy);
  for (int rank = 0, s = 0; rank < N; ++rank) {
    while (rank >= STRATUM_FRACTION[s] * N) ++s;
    particles[by_energy[rank].i].stratum = s;
  }
  free(by_energy);
}

void online_free(void) { free(track); }

static void add_energy_error(int i, const double *dv, const double *dx) {
  track[i].interval += dot3(particles[i].v, dv) - dot3(particles[i].acc[0], dx);
}

void record_step_error(int i, const StepError *e) {
  add_energy_error(i, e->dv, e->dx);
  track[i].interval += 0.5 * fmax(dot3(e->dv, e->dv) - e->noise * e->noise, 0);
}

double probe_force_error(const Force *exact, const Force *method, double dt) {
  double *relative_error = malloc(sizeof *relative_error * N);
  for (int i = 0; i < N; ++i) {
    double da[3];
    sub3(method[i].acc, exact[i].acc, da);
    track[i].interval += dot3(particles[i].v, da) * dt;
    relative_error[i] = norm3(da) / norm3(exact[i].acc);
  }
  const double median = median_of(relative_error, N);
  free(relative_error);
  return median;
}

typedef struct {
  double lower_bound;
  double estimate;
  double shift;
  double shift_error;
  double tail;
} GroupStats;

static GroupStats group_statistics(const double *e, int n, double iqr) {
  double sum = 0, sum2 = 0;
  int n_up = 0, n_down = 0;
  for (int q = 0; q < n; ++q) {
    sum += e[q];
    sum2 += e[q] * e[q];
    n_up += e[q] > iqr;
    n_down += e[q] < -iqr;
  }
  const double p = 0.5 / iqr, scale = sqrt(n / 2.0), mean = sum / n;
  const double se = sqrt(fmax(sum2 / n - mean * mean, 0) / (n - 1));
  return (GroupStats){
      .lower_bound = scale * p * fmax(fabs(mean) - 3 * se, 0),
      .estimate = scale * p * fabs(mean),
      .shift = -scale * p * mean,
      .shift_error = scale * p * se,
      .tail = fmax(abs(n_up - n_down) - 3 * sqrt(n_up + n_down), 0) / sqrt(2.0 * n),
  };
}

void write_groups_header(FILE *groups_file) {
  fprintf(groups_file, "t,g,Ng,LB,tail,Dwin,O,sE,seE\n");
}

double online_end_of_interval(double t, const Force *exact, const Force *method,
                              FILE *groups_file) {
  const double force_error = probe_force_error(exact, method, params.dt_output);
  double *energy = malloc(sizeof *energy * 3 * N), *total = energy + N, *interval = energy + 2 * N;
  for (int g = 0; g <= N_STRATA; ++g) {
    int n = 0;
    for (int i = 0; i < N; ++i) {
      if (g < N_STRATA && particles[i].stratum != g) continue;
      energy[n] = energy_of(i, exact);
      total[n] = track[i].total + track[i].interval;
      interval[n] = track[i].interval;
      ++n;
    }
    qsort(energy, n, sizeof *energy, compare_doubles);
    const double iqr = fmax(energy[3 * n / 4] - energy[n / 4], 1e-300);
    const GroupStats s = group_statistics(total, n, iqr);
    fprintf(groups_file, "%.5f,%d,%d,%.4g,%.4g,%.4g,%.4g,%.4g,%.4g\n", t, g, n, s.lower_bound,
            s.tail, group_statistics(interval, n, iqr).estimate, fmax(s.lower_bound, s.tail),
            s.shift, s.shift_error);
  }
  for (int i = 0; i < N; ++i) {
    track[i].total += track[i].interval;
    track[i].interval = 0;
  }
  free(energy);
  return force_error;
}
