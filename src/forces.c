#include "nbody.h"
#include <stdint.h>

constexpr int N_LOCAL = 40;
constexpr int N_LOCAL_RATE = 13;

long long n_rebuilds;

typedef struct {
  double mass;
  double D[2][3];
  double S[3][9];
} Moments;

typedef struct {
  int child[8];
  int parent;
  int first, count;
  int n_active;
  double center[3];
  double half_size;
  double radius;
  double max_speed;
  double list_speed;
  Moments moments;
} Cell;

typedef struct {
  int *item, n, capacity;
} IntList;

typedef struct {
  IntList m2l;
  IntList p2p;
  double local[N_LOCAL], local_rate[N_LOCAL_RATE];
  int n_users;
} FmmCell;

static Cell *cells;
static FmmCell *fmm_cells;
static int n_cells, cell_capacity, fmm_capacity;
static bool lists_stale, with_jerk;
static double t_build, eps2, theta2;
static int *tree_order, *place_in_tree, *leaf_of;
static int *bh_slots, *bh_leaves;
static double *line_x, *line_v, *line_m;
static bool *active_in_tree;
static Force *direct_sums;
static size_t direct_capacity;

void forces_init(void) {
  tree_order = malloc(sizeof(int) * N);
  place_in_tree = malloc(sizeof(int) * N);
  leaf_of = malloc(sizeof(int) * N);
  if (params.method == BH) {
    bh_slots = malloc(sizeof *bh_slots * N);
    bh_leaves = malloc(sizeof *bh_leaves * N);
  }
  line_x = malloc(sizeof(double) * 3 * N);
  line_v = malloc(sizeof(double) * 3 * N);
  line_m = malloc(sizeof(double) * N);
  eps2 = params.eps * params.eps;
  with_jerk = params.mode == PER_PARTICLE;
  theta2 = params.theta_bh * params.theta_bh;
  n_rebuilds = 0;
}

void forces_free(void) {
  free(tree_order);
  free(place_in_tree);
  free(leaf_of);
  free(bh_slots);
  free(bh_leaves);
  bh_slots = bh_leaves = NULL;
  free(line_x);
  free(line_v);
  free(line_m);
  free(active_in_tree);
  free(direct_sums);
  active_in_tree = NULL;
  direct_sums = NULL;
  direct_capacity = 0;
}

static void push(IntList *list, int value) {
  list->item = reserve(list->item, &list->capacity, list->n + 1, sizeof *list->item);
  list->item[list->n++] = value;
}

static int new_cell(int parent, const double *center, double half_size, int first, int count) {
  cells = reserve(cells, &cell_capacity, n_cells + 1, sizeof *cells);
  Cell *c = &cells[n_cells];
  *c = (Cell){.parent = parent, .first = first, .count = count, .half_size = half_size};
  memcpy(c->center, center, sizeof c->center);
  for (int k = 0; k < 8; ++k) c->child[k] = -1;
  return n_cells++;
}

static inline bool is_leaf(const Cell *c) {
  for (int k = 0; k < 8; ++k)
    if (c->child[k] >= 0) return false;
  return true;
}

static void add_line(Moments *mo, double w, const double *d, const double *u) {
  for (int a = 0; a < 3; ++a) {
    mo->D[0][a] += w * d[a];
    mo->D[1][a] += w * u[a];
    for (int b = 0; b < 3; ++b) {
      mo->S[0][3 * a + b] += w * d[a] * d[b];
      mo->S[1][3 * a + b] += w * (d[a] * u[b] + u[a] * d[b]);
      mo->S[2][3 * a + b] += w * u[a] * u[b];
    }
  }
}

static inline int octant(const double *p, const double *c) {
  return (p[0] > c[0]) | (p[1] > c[1]) << 1 | (p[2] > c[2]) << 2;
}

static void split_cell(int ci, const double *pos, int *scratch, int depth) {
  const int first = cells[ci].first, count = cells[ci].count;
  const double half = cells[ci].half_size;
  double center[3];
  memcpy(center, cells[ci].center, sizeof center);
  if (count <= params.leaf_size || depth > 40) return;
  int n_in[8] = {}, start[8], next[8];
  for (int q = first; q < first + count; ++q) n_in[octant(pos + 3 * tree_order[q], center)]++;
  start[0] = first;
  for (int k = 1; k < 8; ++k) start[k] = start[k - 1] + n_in[k - 1];
  memcpy(next, start, sizeof next);
  for (int q = first; q < first + count; ++q)
    scratch[next[octant(pos + 3 * tree_order[q], center)]++] = tree_order[q];
  memcpy(tree_order + first, scratch + first, sizeof(int) * count);
  for (int k = 0; k < 8; ++k) {
    if (!n_in[k]) continue;
    double child_center[3];
    for (int d = 0; d < 3; ++d) child_center[d] = center[d] + (k >> d & 1 ? 0.5 : -0.5) * half;
    const int c = new_cell(ci, child_center, half / 2, start[k], n_in[k]);
    cells[ci].child[k] = c;
    split_cell(c, pos, scratch, depth + 1);
  }
}

static void build_fmm_lists(void);

static void add_child_moments(Cell *parent, const Cell *child) {
  Moments *p = &parent->moments;
  const Moments *c = &child->moments;
  double h[3];
  sub3(child->center, parent->center, h);
  p->mass += c->mass;
  for (int a = 0; a < 3; ++a) {
    p->D[0][a] += c->D[0][a] + c->mass * h[a];
    p->D[1][a] += c->D[1][a];
    for (int b = 0; b < 3; ++b) {
      const int ab = 3 * a + b;
      p->S[0][ab] += c->S[0][ab] + h[a] * c->D[0][b] + c->D[0][a] * h[b]
                      + c->mass * h[a] * h[b];
      p->S[1][ab] += c->S[1][ab] + h[a] * c->D[1][b] + c->D[1][a] * h[b];
      p->S[2][ab] += c->S[2][ab];
    }
  }
}

static void summarize_cell(int ci, const double *pos, int task_grain) {
  Cell *c = &cells[ci];
  double radius2 = 0;
  if (is_leaf(c)) {
    double speed2 = 0;
    for (int q = c->first; q < c->first + c->count; ++q) {
      const int j = tree_order[q];
      const Particle *p = &particles[j];
      double d[3];
      sub3(pos + 3 * j, c->center, d);
      c->moments.mass += p->m;
      add_line(&c->moments, p->m, d, p->v);
      radius2 = fmax(radius2, dot3(d, d));
      speed2 = fmax(speed2, dot3(p->v, p->v));
      leaf_of[j] = ci;
    }
    c->max_speed = sqrt(speed2);
  } else {
    for (int k = 0; k < 8; ++k) {
      const int child = c->child[k];
      if (child < 0) continue;
      if (task_grain && cells[child].count >= task_grain) {
#pragma omp task firstprivate(child, pos, task_grain)
        summarize_cell(child, pos, task_grain);
      } else {
        summarize_cell(child, pos, 0);
      }
    }
    // The opening test uses the farthest particle from this cell's own center.
    for (int q = c->first; q < c->first + c->count; ++q)
      radius2 = fmax(radius2, dist2(pos + 3 * tree_order[q], c->center));
    // Only this task writes the parent. Combine completed children in octant order.
    if (task_grain) {
#pragma omp taskwait
    }
    for (int k = 0; k < 8; ++k) {
      if (c->child[k] < 0) continue;
      const Cell *child = &cells[c->child[k]];
      add_child_moments(c, child);
      c->max_speed = fmax(c->max_speed, child->max_speed);
    }
  }
  c->radius = sqrt(radius2);
  c->list_speed = (1 + params.list_speed_margin) * c->max_speed;
}

void build_tree(double t) {
  double *pos = malloc(sizeof(double) * 3 * N), center[3], extent = 0;
  double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
  int *scratch = malloc(sizeof(int) * N);
  for (int j = 0; j < N; ++j) {
    const Particle *p = &particles[j];
    for (int k = 0; k < 3; ++k) {
      pos[3 * j + k] = p->x[k] + p->v[k] * (t - p->x_time);
      lo[k] = fmin(lo[k], pos[3 * j + k]);
      hi[k] = fmax(hi[k], pos[3 * j + k]);
    }
    tree_order[j] = j;
  }
  for (int k = 0; k < 3; ++k) {
    center[k] = (lo[k] + hi[k]) / 2;
    extent = fmax(extent, hi[k] - lo[k]);
  }
  n_cells = 0;
  new_cell(-1, center, extent / 2 * 1.0001 + 1e-12, 0, N);
  split_cell(0, pos, scratch, 0);

#pragma omp parallel if (N >= 256 && omp_get_max_threads() > 1)
  {
#pragma omp single
    {
      const int workers = omp_get_num_threads();
      const int bodies_per_worker = N / workers / 4;
      const int task_grain = workers == 1 ? 0 : (bodies_per_worker > 64 ? bodies_per_worker : 64);
      summarize_cell(0, pos, task_grain);
    }
#pragma omp for schedule(static)
    for (int q = 0; q < N; ++q) {
      const int j = tree_order[q];
      place_in_tree[j] = q;
      line_m[q] = particles[j].m;
      memcpy(line_x + 3 * q, pos + 3 * j, sizeof(double) * 3);
      memcpy(line_v + 3 * q, particles[j].v, sizeof(double) * 3);
    }
  }
  free(pos);
  free(scratch);
  t_build = t;
  ++n_rebuilds;
  lists_stale = false;
  if (params.method == FMM) build_fmm_lists();
}

bool rebuild_due(double t) { return t - t_build > params.rebuild_interval || lists_stale; }

void update_tree_after_kicks(const int *kicked, int n, double t) {
  const double dt = t - t_build;
  bool stale = false;
#pragma omp parallel if (n > 16) reduction(|| : stale)
  {
    const int thread = omp_get_thread_num(), n_threads = omp_get_num_threads();
    for (int q = 0; q < n; ++q) {
      const Particle *p = &particles[kicked[q]];
      const int place = place_in_tree[kicked[q]];
      const double speed = norm3(p->v);
      double new_x[3];
      for (int k = 0; k < 3; ++k) new_x[k] = p->x[k] - p->v[k] * dt;
      for (int ci = leaf_of[kicked[q]]; ci >= 0; ci = cells[ci].parent) {
        if (ci % n_threads != thread) continue;
        Cell *c = &cells[ci];
        double old_d[3], new_d[3];
        sub3(line_x + 3 * place, c->center, old_d);
        sub3(new_x, c->center, new_d);
        add_line(&c->moments, -p->m, old_d, line_v + 3 * place);
        add_line(&c->moments, p->m, new_d, p->v);
        c->max_speed = fmax(c->max_speed, speed);
        stale = stale || c->max_speed > c->list_speed;
      }
    }
  }
  lists_stale = lists_stale || stale;
  for (int q = 0; q < n; ++q) {
    const Particle *p = &particles[kicked[q]];
    const int place = place_in_tree[kicked[q]];
    for (int k = 0; k < 3; ++k) {
      line_x[3 * place + k] = p->x[k] - p->v[k] * dt;
      line_v[3 * place + k] = p->v[k];
    }
  }
}

typedef struct {
  double inv_r, inv_r3, jerk_direction[3];
} PlummerPair;

// Geometry shared by both endpoints. r and u point from target to source.
static inline PlummerPair plummer_pair(const double *r, const double *u) {
  const double inv_r2 = 1 / (dot3(r, r) + eps2), inv_r = sqrt(inv_r2);
  PlummerPair pair = {.inv_r = inv_r, .inv_r3 = inv_r * inv_r2};
  if (!u) return pair;
  const double radial = 3 * dot3(r, u) * inv_r2;
  for (int k = 0; k < 3; ++k) pair.jerk_direction[k] = u[k] - radial * r[k];
  return pair;
}

static void sum_lines(const double *y, const double *w, int q_begin, int q_end, int self,
                      double dt, Force *f) {
  double ax = 0, ay = 0, az = 0, jx = 0, jy = 0, jz = 0, pot = 0;
#pragma omp simd reduction(+ : ax, ay, az, jx, jy, jz, pot)
  for (int q = q_begin; q < q_end; ++q) {
    if (q == self) continue;
    double r[3], u[3];
    for (int k = 0; k < 3; ++k) {
      r[k] = line_x[3 * q + k] + line_v[3 * q + k] * dt - y[k];
      u[k] = line_v[3 * q + k] - w[k];
    }
    const PlummerPair pair = plummer_pair(r, u);
    const double scale = line_m[q] * pair.inv_r3;
    ax += scale * r[0];
    ay += scale * r[1];
    az += scale * r[2];
    if (with_jerk) {
      jx += scale * pair.jerk_direction[0];
      jy += scale * pair.jerk_direction[1];
      jz += scale * pair.jerk_direction[2];
    }
    pot -= line_m[q] * pair.inv_r;
  }
  f->acc[0] += ax;
  f->acc[1] += ay;
  f->acc[2] += az;
  f->jerk[0] += jx;
  f->jerk[1] += jy;
  f->jerk[2] += jz;
  f->pot += pot;
}

static inline void moments_at(const Moments *mo, double dt, double *D, double *S, double *dD,
                              double *dS) {
  for (int k = 0; k < 3; ++k) {
    D[k] = mo->D[0][k] + dt * mo->D[1][k];
    dD[k] = mo->D[1][k];
  }
  for (int k = 0; k < 9; ++k) {
    S[k] = mo->S[0][k] + dt * (mo->S[1][k] + dt * mo->S[2][k]);
    dS[k] = mo->S[1][k] + 2 * dt * mo->S[2][k];
  }
}

static void multipole_to_local(double *L, const double *center_a, const double *center_b, double M,
                               const double *D, const double *S, int order) {
  double R[3], SR[3];
  sub3(center_a, center_b, R);
  const double g1 = 1 / sqrt(dot3(R, R) + eps2), inv_R2 = g1 * g1;
  const double g3 = g1 * inv_R2, g5 = g3 * inv_R2, g7 = g5 * inv_R2;
  for (int i = 0; i < 3; ++i) SR[i] = dot3(S + 3 * i, R);
  const double RD = dot3(R, D), RSR = dot3(R, SR), trace_S = S[0] + S[4] + S[8];
  L[0] += M * g1 + RD * g3 + 0.5 * (3 * RSR * g5 - trace_S * g3);
  for (int i = 0; i < 3; ++i) {
    L[1 + i] += -M * R[i] * g3 - 3 * R[i] * RD * g5 + D[i] * g3 +
                0.5 * (-15 * R[i] * RSR * g7 + 3 * (2 * SR[i] + R[i] * trace_S) * g5);
    if (order < 2) continue;
    for (int j = 0; j < 3; ++j) {
      L[4 + 3 * i + j] += M * (3 * R[i] * R[j] * g5 - (i == j) * g3) + 15 * R[i] * R[j] * RD * g7 -
                          3 * ((i == j) * RD + R[i] * D[j] + D[i] * R[j]) * g5;
      if (order < 3) continue;
      for (int k = 0; k < 3; ++k)
        L[13 + 9 * i + 3 * j + k] +=
            M * (-15 * R[i] * R[j] * R[k] * g7 +
                 3 * ((i == j) * R[k] + (i == k) * R[j] + (j == k) * R[i]) * g5);
    }
  }
}

static void evaluate_local(const double *L, const double *dL, const double *r, const double *w,
                           Force *f) {
  double L2r[3] = {}, L3rr[3] = {}, dL2r[3] = {}, gradient_w[3] = {};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      double L3r = 0;
      for (int k = 0; k < 3; ++k) L3r += L[13 + 9 * i + 3 * j + k] * r[k];
      L2r[i] += L[4 + 3 * i + j] * r[j];
      L3rr[i] += L3r * r[j];
      if (!with_jerk) continue;
      dL2r[i] += dL[4 + 3 * i + j] * r[j];
      gradient_w[i] += (L[4 + 3 * i + j] + L3r) * w[j];
    }
  for (int i = 0; i < 3; ++i) {
    f->acc[i] += L[1 + i] + L2r[i] + 0.5 * L3rr[i];
    if (with_jerk) f->jerk[i] += dL[1 + i] + dL2r[i] + gradient_w[i];
  }
  f->pot -= L[0] + dot3(r, L + 1) + 0.5 * dot3(r, L2r) + dot3(r, L3rr) / 6;
}

static inline bool bh_accepts(const Cell *c, const double *y, double dt) {
  const double R = c->radius + c->max_speed * fabs(dt);
  return R * R < theta2 * dist2(y, c->center);
}

static inline void add_point_moments(const double *y, const double *w, const Cell *c,
                                     const double *D, const double *S, const double *dD, Force *f) {
  const double M = c->moments.mass;
  double L[4] = {}, r[3], u[3];
  multipole_to_local(L, y, c->center, M, D, S, 1);
  add_scaled3(f->acc, 1, L + 1);
  f->pot -= L[0];
  if (!with_jerk) return;
  for (int k = 0; k < 3; ++k) {
    r[k] = c->center[k] + D[k] / M - y[k];
    u[k] = dD[k] / M - w[k];
  }
  const double inv_r2 = 1 / (dot3(r, r) + eps2), m_r3 = M * inv_r2 * sqrt(inv_r2);
  const double rv3 = 3 * dot3(r, u) * inv_r2;
  for (int k = 0; k < 3; ++k) f->jerk[k] += m_r3 * (u[k] - rv3 * r[k]);
}

static void multipole_to_point(const double *y, const double *w, const Cell *c, double dt,
                               Force *f) {
  double D[3], S[9], dD[3], dS[9];
  moments_at(&c->moments, dt, D, S, dD, dS);
  add_point_moments(y, w, c, D, S, dD, f);
}

static double window_radius(const Cell *c) {
  return c->radius + c->list_speed * params.rebuild_interval;
}

static void build_lists(int a, const IntList *candidates) {
  const Cell *A = &cells[a];
  IntList open = {}, left = {};
  for (int k = 0; k < candidates->n; ++k) push(&open, candidates->item[k]);
  fmm_cells[a].m2l.n = fmm_cells[a].p2p.n = 0;
  while (open.n) {
    const int b = open.item[--open.n];
    const Cell *B = &cells[b];
    const double ra = window_radius(A), rb = window_radius(B);
    if (ra + rb < params.theta_fmm * sqrt(dist2(A->center, B->center))) {
      push(&fmm_cells[a].m2l, b);
    } else if (is_leaf(A) && is_leaf(B)) {
      push(&fmm_cells[a].p2p, b);
    } else if (is_leaf(A) || (!is_leaf(B) && rb > ra)) {
      for (int k = 0; k < 8; ++k)
        if (B->child[k] >= 0) push(&open, B->child[k]);
    } else {
      push(&left, b);
    }
  }
  for (int k = 0; k < 8; ++k) {
    const int c = A->child[k];
    if (c < 0) continue;
#pragma omp task if (cells[c].count > N / 512)
    build_lists(c, &left);
  }
#pragma omp taskwait
  free(open.item);
  free(left.item);
}

static void build_fmm_lists(void) {
  const int old_capacity = fmm_capacity;
  fmm_cells = reserve(fmm_cells, &fmm_capacity, n_cells, sizeof *fmm_cells);
  memset(fmm_cells + old_capacity, 0, sizeof(FmmCell) * (fmm_capacity - old_capacity));
  int root = 0;
  const IntList all = {&root, 1, 1};
#pragma omp parallel
#pragma omp single
  build_lists(0, &all);
}

static IntList used_cells;
static void prepare_local_expansions(int n, const int *ids, double dt) {
  for (int j = 0; j < n; ++j)
    for (int c = leaf_of[ids[j]]; c >= 0; c = cells[c].parent)
      if (fmm_cells[c].n_users++ == 0) push(&used_cells, c);
#pragma omp parallel for schedule(dynamic, 1)
  for (int q = 0; q < used_cells.n; ++q) {
    const double *center = cells[used_cells.item[q]].center;
    FmmCell *a = &fmm_cells[used_cells.item[q]];
    if (a->n_users < params.fmm_min_share) continue;
    memset(a->local, 0, sizeof a->local);
    memset(a->local_rate, 0, sizeof a->local_rate);
    for (int k = 0; k < a->m2l.n; ++k) {
      const Cell *b = &cells[a->m2l.item[k]];
      double D[3], S[9], dD[3], dS[9];
      moments_at(&b->moments, dt, D, S, dD, dS);
      multipole_to_local(a->local, center, b->center, b->moments.mass, D, S, 3);
      if (with_jerk) multipole_to_local(a->local_rate, center, b->center, 0, dD, dS, 2);
    }
  }
}

static void bh_walk(const double *y, const double *w, int c, int self, double dt, Force *f) {
  int stack[512], top = 0;
  stack[top++] = c;
  while (top) {
    const Cell *cell = &cells[stack[--top]];
    if ((self < cell->first || self >= cell->first + cell->count) && bh_accepts(cell, y, dt)) {
      multipole_to_point(y, w, cell, dt, f);
    } else if (is_leaf(cell)) {
      sum_lines(y, w, cell->first, cell->first + cell->count, self, dt, f);
    } else {
      for (int k = 0; k < 8; ++k)
        if (cell->child[k] >= 0) stack[top++] = cell->child[k];
    }
  }
}

static void bh_walk_leaf(const Cell *leaf, const int *ids, double dt, Force *out) {
  const int *slots = bh_slots + leaf->first;
  const double *first = particles[ids[slots[0]]].x;
  double lo[3], hi[3];
  memcpy(lo, first, sizeof lo);
  memcpy(hi, first, sizeof hi);
  for (int a = 1; a < leaf->n_active; ++a) {
    const double *x = particles[ids[slots[a]]].x;
    for (int k = 0; k < 3; ++k) {
      lo[k] = fmin(lo[k], x[k]);
      hi[k] = fmax(hi[k], x[k]);
    }
  }
  const double span = fmax(hi[0] - lo[0], fmax(hi[1] - lo[1], hi[2] - lo[2]));
  if (leaf->n_active == 1 || span > 2 * leaf->half_size) {
    for (int a = 0; a < leaf->n_active; ++a) {
      const Particle *p = &particles[ids[slots[a]]];
      const int self = eps2 == 0 ? place_in_tree[ids[slots[a]]] : -1;
      bh_walk(p->x, p->v, 0, self, dt, &out[slots[a]]);
    }
    return;
  }

  int stack[512], top = 0;
  stack[top++] = 0;
  while (top) {
    const Cell *c = &cells[stack[--top]];
    const bool disjoint = c->first + c->count <= leaf->first || leaf->first + leaf->count <= c->first;
    double nearest[3];
    for (int k = 0; k < 3; ++k) nearest[k] = fmax(lo[k], fmin(hi[k], c->center[k]));
    if (disjoint && bh_accepts(c, nearest, dt)) {
      double D[3], S[9], dD[3], dS[9];
      moments_at(&c->moments, dt, D, S, dD, dS);
      for (int a = 0; a < leaf->n_active; ++a) {
        const Particle *p = &particles[ids[slots[a]]];
        add_point_moments(p->x, p->v, c, D, S, dD, &out[slots[a]]);
      }
    } else if (is_leaf(c)) {
      for (int a = 0; a < leaf->n_active; ++a) {
        const Particle *p = &particles[ids[slots[a]]];
        const int self = eps2 == 0 ? place_in_tree[ids[slots[a]]] : -1;
        sum_lines(p->x, p->v, c->first, c->first + c->count, self, dt, &out[slots[a]]);
      }
    } else {
      for (int k = 0; k < 8; ++k)
        if (c->child[k] >= 0) stack[top++] = c->child[k];
    }
  }
}

static void fmm_sum(const double *y, const double *w, int leaf, int self, double dt, Force *f) {
  for (int c = leaf; c >= 0; c = cells[c].parent) {
    const FmmCell *fc = &fmm_cells[c];
    if (fc->n_users >= params.fmm_min_share) {
      double r[3];
      sub3(y, cells[c].center, r);
      evaluate_local(fc->local, fc->local_rate, r, w, f);
    } else {
      for (int k = 0; k < fc->m2l.n; ++k) multipole_to_point(y, w, &cells[fc->m2l.item[k]], dt, f);
    }
  }
  const IntList *near = &fmm_cells[leaf].p2p;
  for (int k = 0; k < near->n; ++k) {
    const Cell *b = &cells[near->item[k]];
    if (near->item[k] != leaf && bh_accepts(b, y, dt))
      multipole_to_point(y, w, b, dt, f);
    else
      sum_lines(y, w, b->first, b->first + b->count, self, dt, f);
  }
}

typedef struct {
  int j, c;
} WorkItem;
static WorkItem *items;
static int n_items, items_capacity;

static void add_item(int j, int c) {
  items = reserve(items, &items_capacity, n_items + 1, sizeof *items);
  items[n_items++] = (WorkItem){j, c};
}

static void split_into_subtrees(int j, const double *y, int c, int depth, double dt) {
  const Cell *cell = &cells[c];
  if (depth == 2 || is_leaf(cell) || bh_accepts(cell, y, dt)) {
    add_item(j, c);
    return;
  }
  for (int k = 0; k < 8; ++k)
    if (cell->child[k] >= 0) split_into_subtrees(j, y, cell->child[k], depth + 1, dt);
}

static inline void direct_single(int target, double dt, Force *f) {
  const Particle *p = &particles[target];
  const int self = place_in_tree[target];
  double ax = 0, ay = 0, az = 0, jx = 0, jy = 0, jz = 0, pot = 0;
#pragma omp simd reduction(+ : ax, ay, az, jx, jy, jz, pot)
  for (int q = 0; q < N; ++q) {
    if (q == self) continue;
    double r[3], u[3];
    for (int k = 0; k < 3; ++k) {
      r[k] = line_x[3 * q + k] + dt * line_v[3 * q + k] - p->x[k];
      u[k] = line_v[3 * q + k] - p->v[k];
    }
    const PlummerPair pair = plummer_pair(r, u);
    const double scale = line_m[q] * pair.inv_r3;
    ax += scale * r[0];
    ay += scale * r[1];
    az += scale * r[2];
    if (with_jerk) {
      jx += scale * pair.jerk_direction[0];
      jy += scale * pair.jerk_direction[1];
      jz += scale * pair.jerk_direction[2];
    }
    pot -= line_m[q] * pair.inv_r;
  }
  f->acc[0] += ax;
  f->acc[1] += ay;
  f->acc[2] += az;
  f->jerk[0] += jx;
  f->jerk[1] += jy;
  f->jerk[2] += jz;
  f->pot += pot;
}

static constexpr int DIRECT_BLOCK_SIZE = 64;

// Pack a source block for this worker's target rows; SIMD lanes span sources.
[[gnu::always_inline]] static inline void direct_block(int n, const int *ids, int begin,
    bool paired, bool need_jerk, double dt, int first_target, int target_stride, Force *local)
{
  const int limit = paired ? n : N;
  double x[3][DIRECT_BLOCK_SIZE], v[3][DIRECT_BLOCK_SIZE], mass[DIRECT_BLOCK_SIZE];
  double reaction_a[3][DIRECT_BLOCK_SIZE] = {}, reaction_j[3][DIRECT_BLOCK_SIZE] = {};
  double reaction_p[DIRECT_BLOCK_SIZE] = {};
  int count = 0;
  for (int i = begin; i < limit && i - begin < DIRECT_BLOCK_SIZE; ++i) {
    if (!paired && active_in_tree[i]) continue;
    const Particle *p = paired ? &particles[ids[i]] : NULL;
    for (int k = 0; k < 3; ++k) {
      x[k][count] = paired ? p->x[k] : line_x[3 * i + k] + dt * line_v[3 * i + k];
      if (need_jerk) v[k][count] = paired ? p->v[k] : line_v[3 * i + k];
    }
    mass[count] = paired ? p->m : line_m[i];
    ++count;
  }
  if (!count) return;
  // For active sources, evaluate only pairs with an earlier target in ids.
  const int targets = paired ? begin + count - 1 : n;
  for (int64_t i = first_target; i < targets; i += target_stride) {
    const Particle *p = &particles[ids[i]];
    const int first = paired && i >= begin ? (int)(i - begin) + 1 : 0;
    double a[3] = {}, jerk[3] = {}, pot = 0;
#pragma omp simd reduction(+ : a[:3], jerk[:3], pot)
    for (int j = first; j < count; ++j) {
      double r[3], u[3];
      for (int k = 0; k < 3; ++k) {
        r[k] = x[k][j] - p->x[k];
        if (need_jerk) u[k] = v[k][j] - p->v[k];
      }
      const PlummerPair pair = plummer_pair(r, need_jerk ? u : NULL);
      const double scale = mass[j] * pair.inv_r3;
      add_scaled3(a, scale, r);
      if (need_jerk) add_scaled3(jerk, scale, pair.jerk_direction);
      pot -= mass[j] * pair.inv_r;
      if (paired) {
        const double reaction_scale = p->m * pair.inv_r3;
        for (int k = 0; k < 3; ++k) {
          reaction_a[k][j] -= reaction_scale * r[k];
          if (need_jerk) reaction_j[k][j] -= reaction_scale * pair.jerk_direction[k];
        }
        reaction_p[j] -= p->m * pair.inv_r;
      }
    }
    add_scaled3(local[i].acc, 1, a);
    if (need_jerk) add_scaled3(local[i].jerk, 1, jerk);
    local[i].pot += pot;
  }
  if (!paired) return;
  for (int j = 0; j < count; ++j) {
    Force *f = &local[begin + j];
    for (int k = 0; k < 3; ++k) {
      f->acc[k] += reaction_a[k][j];
      if (need_jerk) f->jerk[k] += reaction_j[k][j];
    }
    f->pot += reaction_p[j];
  }
}

void exact_forces(int n, const int *ids, double t, Force *out) {
  if (n == 0) return;
  const double dt = t - t_build;
  if (n == 1) {
    *out = (Force){};
    direct_single(ids[0], dt, out);
    return;
  }
  const size_t workers = omp_get_max_threads();
  if (workers > SIZE_MAX / sizeof *direct_sums / n) abort();
  const size_t needed = workers > 1 ? workers * n : 0;
  if (needed > direct_capacity) {
    direct_sums = realloc(direct_sums, needed * sizeof *direct_sums);
    if (!direct_sums) abort();
    direct_capacity = needed;
  }
  if (n < N) {
    if (!active_in_tree) active_in_tree = calloc(N, sizeof *active_in_tree);
    if (!active_in_tree) abort();
    for (int i = 0; i < n; ++i) active_in_tree[place_in_tree[ids[i]]] = true;
  }
#pragma omp parallel if (workers > 1)
  {
    const int worker = omp_get_thread_num(), team = omp_get_num_threads();
    Force *local = team == 1 ? out : direct_sums + (size_t)worker * n;
    memset(local, 0, n * sizeof *local);
    // A paired target row belongs to the same worker across all source blocks.
    if (worker < n - 1) {
      for (int b = 0; b < (n - 1) / DIRECT_BLOCK_SIZE + 1; ++b) {
        const int begin = b * DIRECT_BLOCK_SIZE;
        // Literal mode arguments specialize the SIMD loop before entering a block.
        if (with_jerk)
          direct_block(n, ids, begin, true, true, dt, worker, team, local);
        else
          direct_block(n, ids, begin, true, false, dt, worker, team, local);
      }
    }
    if (n < N) {
#pragma omp for schedule(static) nowait
      for (int b = 0; b < (N - 1) / DIRECT_BLOCK_SIZE + 1; ++b) {
        const int begin = b * DIRECT_BLOCK_SIZE;
        if (with_jerk)
          direct_block(n, ids, begin, false, true, dt, 0, 1, local);
        else
          direct_block(n, ids, begin, false, false, dt, 0, 1, local);
      }
    }
    if (team > 1) {
      // Finish both pair passes before reading other workers' sums or clearing flags.
#pragma omp barrier
#pragma omp for schedule(static) nowait
      for (int j = 0; j < n; ++j) {
        Force f = {};
        for (int w = 0; w < team; ++w) {
          const Force *part = &direct_sums[(size_t)w * n + j];
          add_scaled3(f.acc, 1, part->acc);
          if (with_jerk) add_scaled3(f.jerk, 1, part->jerk);
          f.pot += part->pot;
        }
        out[j] = f;
        if (n < N) active_in_tree[place_in_tree[ids[j]]] = false;
      }
    } else if (n < N) {
      for (int j = 0; j < n; ++j) active_in_tree[place_in_tree[ids[j]]] = false;
    }
  }
}

void compute_forces(int n, const int *ids, double t, Force *out) {
  static Force *partial;
  static int partial_capacity;
  if (params.method == DIRECT) {
    exact_forces(n, ids, t, out);
    return;
  }
  const double dt = t - t_build;
  const int n_threads = omp_get_max_threads();
  if (params.method == BH && n >= 4 * n_threads) {
    int n_leaves = 0;
    for (int j = 0; j < n; ++j) {
      const int ci = leaf_of[ids[j]];
      Cell *leaf = &cells[ci];
      if (!leaf->n_active) bh_leaves[n_leaves++] = ci;
      // Each leaf owns a disjoint slice large enough for all its active targets.
      bh_slots[leaf->first + leaf->n_active++] = j;
      out[j] = (Force){};
    }
#pragma omp parallel for schedule(dynamic, 1 + n_leaves / (256 * n_threads))
    for (int q = 0; q < n_leaves; ++q) {
      Cell *leaf = &cells[bh_leaves[q]];
      bh_walk_leaf(leaf, ids, dt, out);
      leaf->n_active = 0;
    }
    if (params.eps > 0)
      for (int j = 0; j < n; ++j) out[j].pot += particles[ids[j]].m / params.eps;
    return;
  }
  const bool use_fmm = params.method == FMM && fabs(dt) <= params.rebuild_interval;
  n_items = 0;
  for (int j = 0; j < n; ++j) {
    if (use_fmm || n >= 4 * n_threads)
      add_item(j, 0);
    else
      split_into_subtrees(j, particles[ids[j]].x, 0, 0, dt);
  }
  if (use_fmm) prepare_local_expansions(n, ids, dt);
  partial = reserve(partial, &partial_capacity, n_items, sizeof *partial);
#pragma omp parallel for schedule(dynamic, 1 + n_items / (256 * n_threads))
  for (int w = 0; w < n_items; ++w) {
    const int i = ids[items[w].j];
    Force f = {};
    const double *y = particles[i].x, *v = particles[i].v;
    // Predicted source coordinates may differ from the target by roundoff.
    const int self = eps2 == 0 ? place_in_tree[i] : -1;
    if (use_fmm)
      fmm_sum(y, v, leaf_of[i], self, dt, &f);
    else
      bh_walk(y, v, items[w].c, self, dt, &f);
    partial[w] = f;
  }
  memset(out, 0, sizeof(Force) * n);
  for (int w = 0; w < n_items; ++w) {
    add_scaled3(out[items[w].j].acc, 1, partial[w].acc);
    add_scaled3(out[items[w].j].jerk, 1, partial[w].jerk);
    out[items[w].j].pot += partial[w].pot;
  }
  if (params.eps > 0)
    for (int j = 0; j < n; ++j) out[j].pot += particles[ids[j]].m / params.eps;
  for (int q = 0; q < used_cells.n; ++q) fmm_cells[used_cells.item[q]].n_users = 0;
  used_cells.n = 0;
}
