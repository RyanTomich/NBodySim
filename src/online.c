#include "nbody.h"

static constexpr double STRATUM_FRACTION[N_STRATA] = {0.02, 0.10, 0.25, 0.5, 1.0};
static double *total, *interval;

typedef struct {
  double energy;
  int i;
} EnergyIndex;

static int compare_energy(const void *a, const void *b) {
  const double p = ((const EnergyIndex *)a)->energy, q = ((const EnergyIndex *)b)->energy;
  return (p > q) - (p < q);
}

void online_init(void) {
  total = malloc(sizeof *total * N);
  interval = malloc(sizeof *interval * N);
  EnergyIndex *by_energy = malloc(sizeof *by_energy * N);
  for (int i = 0; i < N; ++i) {
    total[i] = interval[i] = 0;
    by_energy[i] = (EnergyIndex){0.5 * dot3(particles[i].v, particles[i].v) + particles[i].pot, i};
  }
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
  interval[i] += dot3(particles[i].v, dv) - dot3(particles[i].acc, dx);
}

void write_groups_header(FILE *groups_file) { fprintf(groups_file, "t,g,Ng,O,Dwin\n"); }

double online_end_of_interval(double t, FILE *groups_file) {
  double *energies = malloc(sizeof *energies * 3 * N), predicted_end = 0;
  double *totals = energies + N, *intervals = energies + 2 * N;
  for (int g = 0; g <= N_STRATA; ++g) {
    int n = 0;
    for (int i = 0; i < N; ++i) {
      if (g < N_STRATA && particles[i].stratum != g) continue;
      energies[n] = 0.5 * dot3(particles[i].v, particles[i].v) + particles[i].pot;
      totals[n] = total[i] + interval[i];
      intervals[n++] = interval[i];
    }
    qsort(energies, n, sizeof *energies, compare_doubles);
    const double width = 2 * (energies[3 * n / 4] - energies[n / 4]);
    double total_sum = 0, interval_sum = 0;
    for (int q = 0; q < n; ++q) {
      total_sum += fmax(-width, fmin(width, totals[q]));
      interval_sum += fmax(-width, fmin(width, intervals[q]));
    }
    const double scale = sqrt(n / 2.0) / width / n;
    const double value = scale * fabs(total_sum), window = scale * fabs(interval_sum);
    predicted_end = fmax(predicted_end, window * params.t_end / params.dt_output);
    fprintf(groups_file, "%.5f,%d,%d,%.4g,%.4g\n", t, g, n, value, window);
  }
  for (int i = 0; i < N; ++i) {
    total[i] += interval[i];
    interval[i] = 0;
  }
  free(energies);
  return predicted_end;
}
