#include "nbody.h"
#include <sys/stat.h>

Params params;
int N, n_twins;
Particle *particles;
Motion motion;

static double *dv, *px, *py, *pz, *pm, *close_half, *open_half, *old_open_half;
static double *rule_acc, *rule_pot, *rule_far_acc, *rule_far_pot;
static Force *tree_force;
static bool *is_active, *is_changed, *is_kicked;
static int *active, *changed, *kicked;
static int n_active, n_real_active, n_changed, n_kicked, n_pairs;
static long long n_events, n_updates, n_pair_kicks;
static int64_t now;
static double max_mass, max_speed;

static int *bucket[2][MAX_LEVEL + 1], bucket_n[2][MAX_LEVEL + 1], bucket_capacity[2][MAX_LEVEL + 1];
static NearPair *pair_list[MAX_LEVEL + 1];
static int pair_count[MAX_LEVEL + 1], pair_capacity[MAX_LEVEL + 1];
static int **partner, *n_partners, *partner_capacity;
static int *sample;
static double *twin_error;

[[noreturn]] static void fail(const char *what, const char *path) {
  fprintf(stderr, "cannot %s %s\n", what, path);
  exit(1);
}

static double random_uniform(unsigned long long *state) {
  unsigned long long z = (*state += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return ((z ^ (z >> 31)) >> 11) * 0x1p-53;
}

static int group_of_rank(int rank) {
  static const double fraction[N_STRATA] = {0.005, 0.02, 0.10, 0.25, 0.5, 1.0};
  int g = 0;
  while (rank >= fraction[g] * N) ++g;
  return g;
}

static void load_particles(const char *path) {
  FILE *file = fopen(path, "r");
  if (!file || fscanf(file, "%d", &N) != 1 || N < 2) fail("read", path);
  int group_size[N_STRATA] = {};
  for (int rank = 0; rank < N; ++rank) ++group_size[group_of_rank(rank)];
  for (int g = 0; g < N_STRATA; ++g)
    n_twins += 2 * (group_size[g] < TWINS_PER_GROUP ? group_size[g] : TWINS_PER_GROUP);
  const int n_all = N + n_twins;
  particles = calloc(n_all, sizeof *particles);
  for (int c = 0; c < 3; ++c) {
    motion.x[c] = calloc(n_all, sizeof(double));
    motion.v[c] = calloc(n_all, sizeof(double));
  }
  motion.t0 = calloc(n_all, sizeof *motion.t0);
  double center[3] = {}, velocity[3] = {}, mass = 0;
  for (int i = 0; i < N; ++i) {
    double x[3], v[3];
    if (fscanf(file, "%lf %lf %lf %lf %lf %lf %lf %*f %*f %*f", &particles[i].m, &x[0], &x[1],
               &x[2], &v[0], &v[1], &v[2]) != 7)
      fail("read", path);
    for (int c = 0; c < 3; ++c) {
      motion.x[c][i] = x[c];
      motion.v[c][i] = v[c];
    }
    add_scaled3(center, particles[i].m, x);
    add_scaled3(velocity, particles[i].m, v);
    mass += particles[i].m;
  }
  fclose(file);
  unsigned long long state = 1;
  for (int i = 0; i < N; ++i)
    for (int c = 0; c < 3; ++c) {
      motion.x[c][i] += -1 / mass * center[c];
      motion.v[c][i] += -1 / mass * velocity[c];
    }
  for (int i = 0; i < N; ++i)
    for (int c = 0; c < 3; ++c)
      motion.x[c][i] += params.perturbation * (2 * random_uniform(&state) - 1);
}

static void allocate(void) {
  const int n_all = N + n_twins;
  double **arrays[] = {&pm, &close_half, &open_half, &old_open_half, &rule_pot, &rule_far_pot};
  for (size_t k = 0; k < sizeof arrays / sizeof *arrays; ++k)
    *arrays[k] = calloc(n_all, sizeof(double));
  px = calloc(N, sizeof *px);
  py = calloc(N, sizeof *py);
  pz = calloc(N, sizeof *pz);
  twin_error = calloc(n_twins / 2 + 1, sizeof(double));
  sample = calloc(n_twins / 2 + 1, sizeof *sample);
  dv = calloc(3 * (size_t)n_all, sizeof *dv);
  rule_acc = calloc(3 * (size_t)n_all, sizeof *rule_acc);
  rule_far_acc = calloc(3 * (size_t)n_all, sizeof *rule_far_acc);
  tree_force = calloc(n_all, sizeof *tree_force);
  is_active = calloc(n_all, sizeof *is_active);
  is_changed = calloc(n_all, sizeof *is_changed);
  is_kicked = calloc(n_all, sizeof *is_kicked);
  active = calloc(n_all, sizeof *active);
  changed = calloc(n_all, sizeof *changed);
  kicked = calloc(n_all, sizeof *kicked);
  partner = calloc(n_all, sizeof *partner);
  n_partners = calloc(n_all, sizeof *n_partners);
  partner_capacity = calloc(n_all, sizeof *partner_capacity);
  for (int i = 0; i < N; ++i) {
    pm[i] = particles[i].m;
    max_mass = fmax(max_mass, pm[i]);
  }
}

static double speed_of(int i) {
  double v[3];
  velocity_of(i, v);
  return norm3(v);
}

static double eta_of(int i) { return i < N ? params.eta : params.eta * (1 + (i - N) % 2); }

static void bucket_insert(int i) {
  Particle *p = &particles[i];
  const int kind = i >= N, level = p->level;
  bucket[kind][level] = reserve(bucket[kind][level], &bucket_capacity[kind][level],
                                bucket_n[kind][level] + 1, sizeof(int));
  p->slot = bucket_n[kind][level];
  bucket[kind][level][bucket_n[kind][level]++] = i;
}

static void set_level(int i, int level) {
  Particle *p = &particles[i];
  if (level == p->level) return;
  const int kind = i >= N, last = bucket[kind][p->level][--bucket_n[kind][p->level]];
  bucket[kind][p->level][p->slot] = last;
  particles[last].slot = p->slot;
  p->level = level;
  bucket_insert(i);
  close_half[i] = open_half[i] = old_open_half[i] = 0.5 * step_of(level);
}

static int aligned_level(int64_t t_in_interval) {
  return t_in_interval == 0 ? 0 : MAX_LEVEL - __builtin_ctzll((unsigned long long)t_in_interval);
}

static int choose_level(int i, int64_t t_in_interval, bool first) {
  Particle *p = &particles[i];
  if (params.fixed) return params.fixed_level - (i >= N && (i - N) % 2);
  const double a = norm3(p->far_acc);
  p->natural_step = a > 0 ? eta_of(i) * sqrt(fabs(p->far_pot)) / a : 1;
  int level = p->natural_step >= 1 ? 0 : (int)ceil(log2(1 / p->natural_step));
  if (level < aligned_level(t_in_interval)) level = aligned_level(t_in_interval);
  if (!first && level < p->level - 1) level = p->level - 1;
  return level < MAX_LEVEL ? level : MAX_LEVEL;
}

static void store_rule(int i, const double *acc, double pot, const double *far_acc,
                       double far_pot) {
  Particle *p = &particles[i];
  for (int c = 0; c < 3; ++c) {
    p->acc[c] = acc[c];
    p->far_acc[c] = far_acc[c];
  }
  p->pot = pot;
  p->far_pot = far_pot;
}

static DirectPass direct_setup(void) {
  return (DirectPass){pm, close_half, open_half, old_open_half, is_active, now, px, py, pz};
}

static int original_of(int twin) { return sample[(twin - N) / 2]; }

static void remove_original(int twin) {
  Particle *p = &particles[twin];
  const int i = original_of(twin);
  double x[3], y[3], r[3];
  position_at(i, now, x);
  position_at(twin, now, y);
  sub3(x, y, r);
  const double d2 = dot3(r, r);
  if (params.method == DIRECT && d2 == 0) return;
  double inv_r;
  const double mk = particles[i].m * softened(d2, &inv_r), far = 1 - near_fraction(d2);
  for (int c = 0; c < 3; ++c) {
    p->acc[c] -= mk * r[c];
    p->far_acc[c] -= far * mk * r[c];
  }
  p->pot += particles[i].m * inv_r;
  p->far_pot += far * particles[i].m * inv_r;
}

static void forces_of_active(void) {
  if (params.method == DIRECT) {
    const DirectPass pass = direct_setup();
    const int r = n_real_active;
    if (r)
      max_speed =
          sqrt(direct_pass(&pass, r, active, dv, rule_acc, rule_pot, rule_far_acc, rule_far_pot));
    direct_field(&pass, n_active - r, active + r, rule_acc + 3 * r, rule_pot + r,
                 rule_far_acc + 3 * r, rule_far_pot + r);
    for (int q = 0; q < n_active; ++q)
      store_rule(active[q], rule_acc + 3 * q, rule_pot[q], rule_far_acc + 3 * q, rule_far_pot[q]);
    for (int q = r; q < n_active; ++q) remove_original(active[q]);
    return;
  }
  if (n_active == 0) return;
  if (n_real_active && rebuild_due(time_of(now))) build_tree(time_of(now));
  compute_forces(n_active, active, now, tree_force);
  for (int q = 0; q < n_active; ++q) {
    const Force *f = &tree_force[q];
    double far_acc[3];
    for (int c = 0; c < 3; ++c) far_acc[c] = f->acc[c] - f->near_acc[c];
    store_rule(active[q], f->acc, f->pot, far_acc, f->pot - f->near_pot);
  }
  for (int q = n_real_active; q < n_active; ++q) remove_original(active[q]);
}

static void mark_kicked(int i) {
  if (is_kicked[i]) return;
  is_kicked[i] = true;
  kicked[n_kicked++] = i;
}

static void add_partner(int i, int j) {
  partner[i] = reserve(partner[i], &partner_capacity[i], n_partners[i] + 1, sizeof(int));
  partner[i][n_partners[i]++] = j;
}

static void remove_partner(int i, int j) {
  for (int k = 0; k < n_partners[i]; ++k)
    if (partner[i][k] == j) {
      partner[i][k] = partner[i][--n_partners[i]];
      return;
    }
}

static bool paired(int i, int j) {
  for (int k = 0; k < n_partners[i]; ++k)
    if (partner[i][k] == j) return true;
  return false;
}

static void list_pair(int i, int j, int level) {
  pair_list[level] =
      reserve(pair_list[level], &pair_capacity[level], pair_count[level] + 1, sizeof(NearPair));
  pair_list[level][pair_count[level]++] = (NearPair){i, j};
}

static void unpair(int i, int j) {
  remove_partner(i, j);
  remove_partner(j, i);
  n_pairs -= i < N;
}

static void pair_state(int i, int j, double *r, double *u) {
  double ri[3], rj[3], vi[3], vj[3];
  position_at(i, now, ri);
  position_at(j, now, rj);
  velocity_of(i, vi);
  velocity_of(j, vj);
  sub3(rj, ri, r);
  sub3(vj, vi, u);
}

static double pair_step(int i, int j, const double *r, const double *u) {
  const double soft2 = dot3(r, r) + params.eps * params.eps, soft = sqrt(soft2), speed = norm3(u);
  const double fall = sqrt(soft2 * soft / (particles[i].m + particles[j].m));
  const double encounter = speed > 0 ? fmin(soft / speed, fall) : fall;
  const double tolerance_i = norm3(particles[i].far_acc) * soft2 / particles[j].m;
  const double tolerance_j =
      particles[i].m > 0 ? norm3(particles[j].far_acc) * soft2 / particles[i].m : tolerance_i;
  return encounter * fmax(eta_of(i), eta_of(j)) *
         sqrt(PAIR_TOLERANCE * fmin(tolerance_i, tolerance_j));
}

static double coarse_step(int i, int j) {
  return fmin(step_of(particles[i].level), step_of(particles[j].level));
}

static bool resolved_at(int i, int j, const double *r, const double *u, double h, double slack) {
  double r_end[3];
  for (int c = 0; c < 3; ++c) r_end[c] = r[c] + u[c] * h;
  return fmin(pair_step(i, j, r, u), pair_step(i, j, r_end, u)) >= slack * h;
}

static bool pair_needed(int i, int j, double h, double slack) {
  double r[3], u[3];
  pair_state(i, j, r, u);
  return !resolved_at(i, j, r, u, h, slack);
}

static int pair_level(int i, int j, int64_t t_in_interval) {
  double r[3], u[3];
  pair_state(i, j, r, u);
  int level = aligned_level(t_in_interval);
  if (level < particles[i].level) level = particles[i].level;
  if (level < particles[j].level) level = particles[j].level;
  while (level < MAX_LEVEL && !resolved_at(i, j, r, u, step_of(level), 1)) ++level;
  return level;
}

static double search_reach(int i, double h) {
  const double a = fmax(norm3(particles[i].far_acc), 1e-30), speed = speed_of(i) + max_speed;
  const double tolerance = eta_of(i) * eta_of(i) * PAIR_TOLERANCE * a;
  const double flyby = pow(max_mass * h * h * speed * speed / tolerance, 0.25);
  const double fall = pow(2 * max_mass * max_mass * h * h / tolerance, 0.2);
  return fmax(flyby, fall) + speed * h;
}

static double coarse_half(int self, int other, const double *halves) {
  if (params.method == DIRECT && self < N)
    return is_active[self] || is_active[other] ? fmin(halves[self], halves[other]) : 0;
  return is_active[self] ? halves[self] : 0;
}

static void pair_impulse(int i, int j, double fine_close, double fine_open, bool closing,
                         bool opening) {
  double r[3], u[3];
  pair_state(i, j, r, u);
  double inv_r, wi = 0, wj = 0;
  const double k3 = softened(dot3(r, r), &inv_r);
  if (closing) {
    wi += fine_close - coarse_half(i, j, close_half);
    wj += fine_close - coarse_half(j, i, close_half);
  }
  if (opening) {
    wi += fine_open - coarse_half(i, j, open_half);
    wj += fine_open - coarse_half(j, i, open_half);
  }
  for (int c = 0; c < 3; ++c) {
    const double to_i = particles[j].m * k3 * wi * r[c], to_j = -particles[i].m * k3 * wj * r[c];
#pragma omp atomic
    dv[3 * i + c] += to_i;
#pragma omp atomic
    dv[3 * j + c] += to_j;
  }
}

static void kick_due_pairs(int64_t t_in_interval, bool at_start, bool at_end) {
  static NearPair *due;
  static int *due_level, *new_level, due_capacity, level_capacity, new_capacity;
  int n_due = 0;
  for (int level = at_start ? 0 : aligned_level(t_in_interval); level <= MAX_LEVEL; ++level) {
    due = reserve(due, &due_capacity, n_due + pair_count[level], sizeof *due);
    due_level = reserve(due_level, &level_capacity, n_due + pair_count[level], sizeof *due_level);
    for (int k = 0; k < pair_count[level]; ++k, ++n_due) {
      due[n_due] = pair_list[level][k];
      due_level[n_due] = level;
    }
    pair_count[level] = 0;
  }
  new_level = reserve(new_level, &new_capacity, n_due, sizeof *new_level);
#pragma omp parallel for schedule(dynamic, 32) if (n_due > 64)
  for (int d = 0; d < n_due; ++d) {
    const int i = due[d].i, j = due[d].j;
    const bool keep =
        at_end || !(is_active[i] || is_active[j]) || pair_needed(i, j, coarse_step(i, j), 2);
    new_level[d] = !keep ? -1 : at_end ? due_level[d] : pair_level(i, j, t_in_interval);
    pair_impulse(i, j, 0.5 * step_of(due_level[d]), keep ? 0.5 * step_of(new_level[d]) : 0,
                 !at_start, keep && !at_end);
  }
  for (int d = 0; d < n_due; ++d) {
    const int i = due[d].i, j = due[d].j;
    mark_kicked(i);
    if (i < N) mark_kicked(j);
    if (new_level[d] >= 0)
      list_pair(i, j, new_level[d]);
    else
      unpair(i, j);
    n_pair_kicks += i < N;
  }
}

typedef struct {
  int *items, n, capacity;
} Found;

static void found_add(int j, void *context) {
  Found *found = context;
  found->items = reserve(found->items, &found->capacity, found->n + 1, sizeof(int));
  found->items[found->n++] = j;
}

static void find_new_pairs(int64_t t_in_interval) {
  static int *candidates, candidates_capacity;
  int n_candidates = 0;
  const DirectPass pass = direct_setup();
#pragma omp parallel if (n_active > 16)
  {
    Found found = {}, mine = {};
#pragma omp for schedule(dynamic, 8) nowait
    for (int q = 0; q < n_active; ++q) {
      const int i = active[q];
      const double reach = search_reach(i, step_of(particles[i].level));
      double y[3];
      position_at(i, now, y);
      found.n = 0;
      if (params.method == DIRECT)
        direct_candidates(&pass, y, reach, i, found_add, &found);
      else
        tree_neighbors(y, reach, time_of(now), i, found_add, &found);
      for (int k = 0; k < found.n; ++k) {
        const int j = found.items[k];
        if ((i < N && is_active[j] && j < i) || (i >= N && j == original_of(i)) ||
            !pair_needed(i, j, coarse_step(i, j), 1))
          continue;
        found_add(i, &mine);
        found_add(j, &mine);
        found_add(pair_level(i, j, t_in_interval), &mine);
      }
    }
#pragma omp critical
    {
      candidates =
          reserve(candidates, &candidates_capacity, n_candidates + mine.n, sizeof *candidates);
      memcpy(candidates + n_candidates, mine.items, sizeof(int) * mine.n);
      n_candidates += mine.n;
    }
    free(mine.items);
    free(found.items);
  }
  int n_new = 0;
  for (int c = 0; c < n_candidates; c += 3) {
    const int i = candidates[c], j = candidates[c + 1];
    if (paired(i, j)) continue;
    list_pair(i, j, candidates[c + 2]);
    add_partner(i, j);
    add_partner(j, i);
    n_pairs += i < N;
    n_pair_kicks += i < N;
    mark_kicked(i);
    if (i < N) mark_kicked(j);
    for (int k = 0; k < 3; ++k) candidates[3 * n_new + k] = candidates[c + k];
    ++n_new;
  }
#pragma omp parallel for schedule(dynamic, 32) if (n_new > 64)
  for (int c = 0; c < n_new; ++c)
    pair_impulse(candidates[3 * c], candidates[3 * c + 1], 0, 0.5 * step_of(candidates[3 * c + 2]),
                 false, true);
}

static void apply_kicks(void) {
  for (int q = 0; q < n_kicked; ++q) {
    const int i = kicked[q];
    kick(i, now, dv + 3 * i);
    for (int c = 0; c < 3; ++c) dv[3 * i + c] = 0;
    if (i < N) max_speed = fmax(max_speed, speed_of(i));
  }
  if (params.method != DIRECT) update_tree_after_kicks(kicked, n_kicked, time_of(now));
  for (int q = 0; q < n_kicked; ++q) is_kicked[kicked[q]] = false;
  n_kicked = 0;
}

static void gather_active(int from_level) {
  n_active = 0;
  for (int kind = 0; kind < 2; ++kind) {
    for (int level = from_level; level <= MAX_LEVEL; ++level)
      for (int k = 0; k < bucket_n[kind][level]; ++k) {
        active[n_active++] = bucket[kind][level][k];
        is_active[bucket[kind][level][k]] = true;
      }
    if (kind == 0) n_real_active = n_active;
  }
}

static void release_active(void) {
  for (int q = 0; q < n_active; ++q) is_active[active[q]] = false;
}

static void resync_twins(void) {
  for (int k = 0; k < n_twins; ++k) {
    const int t = N + k, i = sample[k / 2], level = particles[t].level, slot = particles[t].slot;
    double x[3];
    position_at(i, now, x);
    for (int c = 0; c < 3; ++c) {
      motion.x[c][t] = x[c];
      motion.v[c][t] = motion.v[c][i];
    }
    motion.t0[t] = now;
    particles[t] = particles[i];
    particles[t].m = 0;
    particles[t].level = level;
    particles[t].slot = slot;
  }
  for (int level = 0; level <= MAX_LEVEL; ++level) {
    int kept = 0;
    for (int k = 0; k < pair_count[level]; ++k) {
      const NearPair pair = pair_list[level][k];
      if (pair.i < N)
        pair_list[level][kept++] = pair;
      else
        unpair(pair.i, pair.j);
    }
    pair_count[level] = kept;
  }
}

static void event(int64_t start, int64_t end) {
  const bool at_start = now == start, at_end = now == end;
  gather_active(at_start || at_end ? 0 : aligned_level(now - start));
  for (int q = 0; q < n_active; ++q) {
    const int i = active[q];
    open_half[i] = old_open_half[i] = at_end ? 0 : close_half[i];
    mark_kicked(i);
  }
  if (!at_start) forces_of_active();
  if (at_start && params.method != DIRECT) {
    max_speed = 0;
    for (int i = 0; i < N; ++i) max_speed = fmax(max_speed, speed_of(i));
  }
  n_changed = 0;
  for (int q = 0; q < n_active && !at_end; ++q) {
    const int i = active[q], level = choose_level(i, now - start, at_start);
    if (level == particles[i].level && !at_start) continue;
    const double closing = at_start ? 0 : close_half[i], guess = at_start ? 0 : old_open_half[i];
    set_level(i, level);
    close_half[i] = closing;
    old_open_half[i] = guess;
    if (i >= N) continue;
    is_changed[i] = true;
    changed[n_changed++] = i;
  }
  if (params.method == DIRECT) {
    const DirectPass pass = direct_setup();
    direct_correction(&pass, n_changed, changed, is_changed, dv);
  }
  for (int q = params.method == DIRECT ? n_real_active : 0; q < n_active; ++q)
    add_scaled3(dv + 3 * active[q], close_half[active[q]] + open_half[active[q]],
                particles[active[q]].acc);
  for (int q = 0; q < n_changed; ++q) is_changed[changed[q]] = false;
  if (!params.fixed) {
    kick_due_pairs(now - start, at_start, at_end);
    if (!at_end && n_active) find_new_pairs(now - start);
  }
  apply_kicks();
  for (int q = 0; q < n_active; ++q) {
    const int i = active[q];
    close_half[i] = open_half[i] = old_open_half[i] = 0.5 * step_of(particles[i].level);
  }
  release_active();
  ++n_events;
  if (!at_start) n_updates += n_real_active;
}

static int64_t next_event(void) {
  int finest = MAX_LEVEL;
  while (finest > 0 && !bucket_n[0][finest] && !bucket_n[1][finest] && !pair_count[finest])
    --finest;
  return now + (TICKS >> finest);
}

static void integrate_fixed(int64_t start, int64_t end) {
  const int64_t step = TICKS >> params.fixed_level;
  const double h = step_of(params.fixed_level);
  for (now = start; now <= end; now += step) {
    const DirectPass pass = direct_setup();
    for (int i = 0; i < N; ++i) {
      double x[3];
      position_at(i, now, x);
      px[i] = x[0];
      py[i] = x[1];
      pz[i] = x[2];
    }
    const double edge = now == start || now == end ? 0.5 : 1;
    kick_everyone(px, py, pz, pm, edge * h, dv);
    n_active = 0;
    for (int k = 0; k < n_twins; ++k)
      if (k % 2 == 0 || (now - start) % (2 * step) == 0) active[n_active++] = N + k;
    direct_field(&pass, n_active, active, rule_acc, rule_pot, rule_far_acc, rule_far_pot);
    for (int q = 0; q < n_active; ++q) {
      store_rule(active[q], rule_acc + 3 * q, rule_pot[q], rule_far_acc + 3 * q, rule_far_pot[q]);
      remove_original(active[q]);
      add_scaled3(dv + 3 * active[q], edge * h * (1 + (active[q] - N) % 2),
                  particles[active[q]].acc);
    }
    for (int i = 0; i < N + n_twins; ++i) {
      kick(i, now, dv + 3 * i);
      for (int c = 0; c < 3; ++c) dv[3 * i + c] = 0;
    }
    ++n_events;
    if (now > start) n_updates += N;
  }
  now = end;
  for (int i = 0; i < N; ++i) close_half[i] = open_half[i] = old_open_half[i] = 0;
  gather_active(0);
  forces_of_active();
  release_active();
}

static void integrate_interval(int64_t start, int64_t end) {
  now = start;
  resync_twins();
  if (params.fixed && params.method == DIRECT) {
    integrate_fixed(start, end);
    return;
  }
  for (event(start, end); now != end;) {
    now = next_event();
    event(start, end);
  }
}

static void make_directories(const char *path) {
  char directory[512];
  snprintf(directory, sizeof directory, "%s", path);
  for (char *c = directory + 1; *c; ++c)
    if (*c == '/') {
      *c = '\0';
      mkdir(directory, 0755);
      *c = '/';
    }
  mkdir(directory, 0755);
}

static FILE *open_output(const char *suffix) {
  char file_name[512];
  snprintf(file_name, sizeof file_name, "%s/%s%s", params.output_dir, params.name, suffix);
  FILE *file = fopen(file_name, suffix[1] == 's' ? "wb" : "w");
  if (!file) fail("write", file_name);
  return file;
}

static double energy_of(int i) {
  double v[3];
  velocity_of(i, v);
  return 0.5 * dot3(v, v) + particles[i].pot;
}

typedef struct {
  double energy, momentum[3], angular[3], momentum_scale, angular_scale;
} Totals;

static Totals totals(void) {
  Totals s = {};
  for (int i = 0; i < N; ++i) {
    const Particle *p = &particles[i];
    double x[3], v[3], l[3];
    position_at(i, now, x);
    velocity_of(i, v);
    l[0] = x[1] * v[2] - x[2] * v[1];
    l[1] = x[2] * v[0] - x[0] * v[2];
    l[2] = x[0] * v[1] - x[1] * v[0];
    s.energy += p->m * (0.5 * dot3(v, v) + 0.5 * p->pot);
    add_scaled3(s.momentum, p->m, v);
    add_scaled3(s.angular, p->m, l);
    s.momentum_scale += p->m * norm3(v);
    s.angular_scale += p->m * norm3(l);
  }
  return s;
}

static void write_snapshot(FILE *file) {
  double *frame = malloc(sizeof *frame * 9 * N), time = time_of(now);
  for (int i = 0; i < N; ++i) {
    const Particle *p = &particles[i];
    double x[3], v[3];
    position_at(i, now, x);
    velocity_of(i, v);
    for (int c = 0; c < 3; ++c) {
      frame[3 * i + c] = x[c];
      frame[3 * N + 3 * i + c] = v[c];
    }
    frame[6 * N + i] = p->pot;
    frame[7 * N + i] = p->natural_step;
    frame[8 * N + i] = p->stratum;
  }
  fwrite(&time, sizeof time, 1, file);
  fwrite(frame, sizeof *frame, 9 * N, file);
  free(frame);
}

static int by_energy(const void *a, const void *b) {
  const double p = energy_of(*(const int *)a), q = energy_of(*(const int *)b);
  return (p > q) - (p < q);
}

static void assign_strata(void) {
  int *order = malloc(sizeof *order * N), n_samples = 0;
  for (int i = 0; i < N; ++i) order[i] = i;
  qsort(order, N, sizeof *order, by_energy);
  for (int rank = 0; rank < N; ++rank) particles[order[rank]].stratum = group_of_rank(rank);
  for (int first = 0, last; first < N; first = last) {
    for (last = first; last < N && group_of_rank(last) == group_of_rank(first);) ++last;
    const int k = last - first < TWINS_PER_GROUP ? last - first : TWINS_PER_GROUP;
    for (int s = 0; s < k; ++s)
      sample[n_samples++] = order[first + (int)((last - first) * (2 * s + 1) / (2.0 * k))];
  }
  for (int k = 0; k < n_twins; ++k) {
    particles[N + k].level = 0;
    bucket_insert(N + k);
  }
  free(order);
}

static void measure_twins(void) {
  for (int s = 0; s < n_twins / 2; ++s)
    twin_error[s] += (energy_of(N + 2 * s + 1) - energy_of(N + 2 * s)) / 3;
}

static double write_groups(FILE *file, double t, double energy_change, double *worst_noise) {
  double worst = 0, *values = malloc(sizeof *values * N), mass = 0, all_shift = 0, all_spread2 = 0;
  for (int i = 0; i < N; ++i) mass += particles[i].m;
  for (int g = 0; g <= N_STRATA; ++g) {
    int n = 0, k = 0;
    for (int i = 0; i < N; ++i)
      if (g == N_STRATA || particles[i].stratum == g) values[n++] = energy_of(i);
    qsort(values, n, sizeof *values, compare_doubles);
    const double scale = sqrt(n / 2.0) * 0.5 / (values[3 * n / 4] - values[n / 4]);
    double sum = 0, sum2 = 0;
    for (int s = 0; s < n_twins / 2; ++s)
      if (particles[sample[s]].stratum == g) {
        sum += twin_error[s];
        sum2 += twin_error[s] * twin_error[s];
        ++k;
      }
    double shift = k ? sum / k : 0,
           spread2 = k > 1 ? fmax(sum2 / k - shift * shift, 0) / (k - 1) : 0;
    if (g < N_STRATA) {
      all_shift += shift * n / N;
      all_spread2 += spread2 * n / N * n / N;
    } else {
      shift = all_shift;
      spread2 = all_spread2;
    }
    const double total = scale * 3 * fabs(energy_change) / mass, twins = fabs(shift) * scale;
    const double noise = sqrt(spread2) * scale, online = fmax(total, twins - 2 * noise);
    fprintf(file, "%.5f,%d,%d,%.4g,%.4g,%.4g,%.4g,%.4g\n", t, g, n, online, online, total, twins,
            noise);
    if (g < N_STRATA && online >= worst) {
      worst = online;
      *worst_noise = noise;
    }
  }
  free(values);
  return worst;
}

static void control_eta(int output, double online, double noise, double interval_wall) {
  constexpr double POWER = 3;
  constexpr double LARGEST_ETA = 0.2;
  constexpr double SMALLEST_ETA = 0.01;
  static double spent, fit_numerator, fit_denominator, last_wall, last_eta;
  const double eta = params.eta, goal = params.target - fmin(noise, 0.5 * params.target);
  const bool costlier = eta > last_eta && interval_wall > last_wall;
  spent += pow(eta, POWER);
  fit_numerator += online * spent;
  fit_denominator += spent * spent;
  last_wall = interval_wall;
  last_eta = eta;
  const double rate = fit_numerator / fit_denominator, used = rate * spent;
  const double remaining = params.t_end - output;
  if (remaining < 1 || used >= goal) return;
  double wanted = rate > 0 ? pow((goal - used) / (rate * remaining), 1 / POWER) : 2 * eta;
  wanted = fmin(fmax(wanted, 0.5 * eta), 2 * eta);
  if (costlier) wanted = fmin(wanted, eta);
  params.eta = fmax(fmin(wanted, LARGEST_ETA), SMALLEST_ETA);
}

void run(Params p) {
  params = p;
  load_particles(params.input);
  params.eps *= cbrt(4096.0 / N);
  allocate();
  for (int i = 0; i < N; ++i) max_speed = fmax(max_speed, speed_of(i));
  for (int i = 0; i < N; ++i) bucket_insert(i);
  if (params.method != DIRECT) {
    forces_init(N + n_twins);
    build_tree(0);
  }
  gather_active(0);
  forces_of_active();
  release_active();
  for (int i = 0; i < N; ++i) choose_level(i, 0, true);
  assign_strata();
  for (int i = 0; i < N + n_twins; ++i) close_half[i] = open_half[i] = old_open_half[i] = 0.5;
  const Totals start = totals();

  make_directories(params.output_dir);
  FILE *snap_file = open_output(".snap"), *cost_file = open_output(".csv"),
       *groups_file = open_output("_groups.csv");
  fwrite(&N, sizeof N, 1, snap_file);
  write_snapshot(snap_file);
  fprintf(cost_file, "t,events,updates,rebuilds,wall,dE,eta,dP,dL,pairs,pair_kicks\n");
  fprintf(cost_file, "0,0,0,0,0,0,%.4g,0,0,0,0\n", params.eta);
  fprintf(groups_file, "t,g,Ng,O,Dwin,total,E,noise_E\n");
  double wall = 0;
  for (int output = 1; output <= params.t_end + 1e-9; ++output) {
    const double wall_start = omp_get_wtime(), wall_before = wall;
    integrate_interval((int64_t)(output - 1) * TICKS, (int64_t)output * TICKS);
    wall += omp_get_wtime() - wall_start;
    measure_twins();
    const Totals totals_now = totals();
    double dp[3], dl[3];
    sub3(totals_now.momentum, start.momentum, dp);
    sub3(totals_now.angular, start.angular, dl);
    write_snapshot(snap_file);
    fprintf(cost_file, "%.5f,%lld,%lld,%lld,%.4f,%.4e,%.4g,%.3e,%.3e,%d,%lld\n", (double)output,
            n_events, n_updates, n_rebuilds, wall,
            (totals_now.energy - start.energy) / fabs(start.energy), params.eta,
            norm3(dp) / start.momentum_scale, norm3(dl) / start.angular_scale, n_pairs,
            n_pair_kicks);
    double noise = 0;
    const double online =
        write_groups(groups_file, output, totals_now.energy - start.energy, &noise);
    if (params.target > 0) control_eta(output, online, noise, wall - wall_before);
    fflush(cost_file);
    fflush(groups_file);
  }
  printf("%-22s wall %7.2f s  events %8lld  updates/N %7.1f  pair kicks/N %7.1f\n", params.name,
         wall, n_events, (double)n_updates / N, (double)n_pair_kicks / N);
  fclose(snap_file);
  fclose(cost_file);
  fclose(groups_file);
}
