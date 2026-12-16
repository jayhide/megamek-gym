/*
 * Compiled form of movement._facing_bfs_deque, of the landing-hex loop of
 * movement._enumerate_jump_moves (enumerate_jump_moves, below) and of
 * movement._build_moves_deque (build_moves, below): optional C extension.
 *
 * facing_bfs_deque:
 *
 * The same search as the Python function, step for step: the same queue
 * (heapq order on (mp, -hexes, insertion seq) for the RL list's search, Java's
 * PriorityQueue sifts for java_search), the same lazy relaxation against each
 * node's deque top, the same neighbour generation and the same output pass
 * (Java's HashMap order over the accepted paths). It returns the same Python
 * objects: (best_walk, best_run, accepted) where accepted is the dict
 * movement._facing_bfs_deque puts into accepted_out (or None). Two optional
 * trailing arguments, movement._building_step_table's (steps, tall), switch on
 * its java_bsteps building steps for a java_search (an illegal climb is an
 * accepted entry with run_blocked 2: no neighbours, never an output; no turn
 * on a roof the path backed onto).
 *
 * movement._facing_bfs_deque calls it when the module (top-level
 * _megamek_pathfind) is importable and was built from the sources beside it --
 * SOURCE_HASH is the fingerprint of this file, movement.py and board.py
 * (megamek_gym/sim/pathfind_source.py), compiled in by tools/build_pathfind.py
 * -- and falls back to the Python body otherwise (or with
 * MEGAMEK_PURE_PYTHON_PATHFIND=1).
 *
 * Inputs: movement._compiled_search passes only what this file reproduces
 * exactly (exact ints, the start hex on the board, facings 0..5) and runs the
 * Python body for anything else. Called directly, out-of-range arguments raise
 * ValueError. The board tables are read with bounds checks; a table entry this
 * file cannot reproduce (not an exact list / tuple / int, a neighbour off the
 * W x H grid, a value out of range) makes it decline: it returns None with no
 * exception set, and the Python body runs instead (as for a path longer than
 * MAX_PATH or a queue counter that would overflow its key field).
 * tests/test_pathfind_ext.py compares the two on random searches (the jump
 * loop and the move dicts: tests/test_pathfind_moves.py) and
 * tests/data/game_hashes.json pins whole games; change both together.
 *
 * Build: python tools/build_pathfind.py (setuptools + a C compiler).
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* step types, as movement._STEP_* */
enum { S_NONE = 0, S_FWD = 1, S_TL = 2, S_TR = 3, S_JSL = 4, S_JSR = 5,
       S_PRONE = 6, S_PTR = 7, S_PTL = 8 };
#define MAXC 3
#define MAX_PATH 60     /* longer paths (never seen): the Python body runs */

typedef struct {
    int64_t key;
    int mp, hm, x, y, f;
    double psr;
    int step, consec;
    int path;           /* path-node index, -1 = empty path */
    int plen;
    int rb, bwd;
    uint64_t bmask;
} Entry;

typedef struct { int x, y, parent; } PathNode;

typedef struct {
    int x, y, f, mp, hm;
    double psr;
    int path, plen, rb;
    uint64_t bmask;
    int next;           /* next accepted entry of the same Java node, -1 */
} Acc;

/* the board side of a hex step from (x, y) at facing f */
typedef struct {
    signed char state;  /* 0 unknown, 1 no step, 2 step */
    signed char wet, back, has_mult;
    int nx, ny, cost;
    double mult;
} Step;

/* a step by movement._building_step (java_bsteps) */
typedef struct {
    signed char state;  /* 0 unknown, 1 regular (step_target decides), 2 no step, 3 step */
    signed char back, illegal;
    int nx, ny, cost;
} BStep;
#define BSTEP_REGULAR (-3)  /* movement._BSTEP_REGULAR */

typedef struct {
    void *p;
    Py_ssize_t n, cap, size;
} Vec;

static int vec_grow(Vec *v) {
    Py_ssize_t cap = v->cap ? v->cap * 2 : 256;
    void *p = realloc(v->p, (size_t)cap * (size_t)v->size);
    if (!p) { PyErr_NoMemory(); return -1; }
    v->p = p; v->cap = cap;
    return 0;
}

/* Board-table access. 0 = ok, -2 = decline (an entry this file does not
 * reproduce: no exception set, the Python body runs), -1 = error (exception set).
 * Containers must be exact lists or tuples, values exact ints. */
#define DECLINE (-2)
#define VAL_LIMIT (1L << 20)

static PyObject *seq_item(PyObject *o, Py_ssize_t i) {     /* borrowed, or NULL */
    if (PyList_CheckExact(o)) return i < PyList_GET_SIZE(o) ? PyList_GET_ITEM(o, i) : NULL;
    if (PyTuple_CheckExact(o)) return i < PyTuple_GET_SIZE(o) ? PyTuple_GET_ITEM(o, i) : NULL;
    return NULL;
}

static int as_long(PyObject *v, long *out) {
    if (!v || !PyLong_CheckExact(v)) return DECLINE;
    int overflow = 0;
    long r = PyLong_AsLongAndOverflow(v, &overflow);
    if (overflow) return DECLINE;
    if (r == -1 && PyErr_Occurred()) return -1;
    *out = r;
    return 0;
}

static int get2(PyObject *lst, int a, int b, long *out) {
    PyObject *col = seq_item(lst, a);
    return as_long(col ? seq_item(col, b) : NULL, out);
}

static int get3(PyObject *lst, int a, int b, int c, long *out) {
    PyObject *col = seq_item(lst, a);
    PyObject *row = col ? seq_item(col, b) : NULL;
    return as_long(row ? seq_item(row, c) : NULL, out);
}

/* neighbor_table[x][y][d]: (nx, ny), nx < 0 off the board, else on the grid */
static int neighbor(PyObject *nb, int W, int H, int x, int y, int d, int *nx, int *ny) {
    PyObject *col = seq_item(nb, x);
    PyObject *row = col ? seq_item(col, y) : NULL;
    PyObject *t = row ? seq_item(row, d) : NULL;
    if (!t || !PyTuple_CheckExact(t) || PyTuple_GET_SIZE(t) != 2) return DECLINE;
    long a, b;
    int r = as_long(PyTuple_GET_ITEM(t, 0), &a);
    if (r < 0) return r;
    r = as_long(PyTuple_GET_ITEM(t, 1), &b);
    if (r < 0) return r;
    if (a < 0) { *nx = -1; *ny = -1; return 0; }     /* off the board: no step */
    if (a >= W || b < 0 || b >= H) return DECLINE;
    *nx = (int)a; *ny = (int)b;
    return 0;
}

typedef struct {
    /* inputs */
    PyObject *nb, *cost, *elev_diff, *bridge_cf, *bldg_cf, *depth;
    int W, H;
    int backward, blocked_x, blocked_y, blocked_ok;
    long tonnage;
    double mults[4];    /* success probability factor entering water of depth 1, 2, 3+ */
    PyObject *bst, *tall;   /* movement._building_step_table, or NULL */
    /* state */
    Step *steps;
    BStep *bsteps;
    int declined;       /* a table entry this file does not reproduce */
} Ctx;

/* step_target: a failed table read leaves the memo entry unknown and returns
 * NULL, with c->declined set for a decline */
#define TRY(expr)                                   \
    do {                                            \
        int r_ = (expr);                            \
        if (r_ < 0) {                               \
            s->state = 0;                           \
            c->declined = r_ == DECLINE;            \
            return NULL;                            \
        }                                           \
    } while (0)

static Step *step_target(Ctx *c, int x, int y, int f) {
    Step *s = &c->steps[(x * c->H + y) * 6 + f];
    if (s->state) return s;
    s->state = 1;
    int back = 0, move_dir = f, nx, ny;
    if (c->backward) {
        int rear = (f + 3) % 6, rx, ry;
        TRY(neighbor(c->nb, c->W, c->H, x, y, rear, &rx, &ry));
        back = rx >= 0;
        move_dir = back ? rear : f;
    }
    TRY(neighbor(c->nb, c->W, c->H, x, y, move_dir, &nx, &ny));
    if (nx < 0) return s;
    if (nx == c->blocked_x && ny == c->blocked_y && !c->blocked_ok) return s;
    long cf;
    TRY(get2(c->bridge_cf, nx, ny, &cf));
    long bridge = cf;
    if (c->tonnage > 0 && cf > 0 && c->tonnage > cf) return s;
    TRY(get2(c->bldg_cf, nx, ny, &cf));
    if (c->tonnage > 0 && cf > 0 && c->tonnage > cf) return s;
    if (back) {
        long ed;
        TRY(get3(c->elev_diff, x, y, move_dir, &ed));
        if (ed != 0) return s;
    }
    long cost;
    TRY(get3(c->cost, x, y, move_dir, &cost));
    if (cost < 0) return s;
    if (cost > VAL_LIMIT) { s->state = 0; c->declined = 1; return NULL; }
    long dep;
    TRY(get2(c->depth, nx, ny, &dep));
    /* Board.on_bridge_deck */
    int on_bridge = bridge > 0;
    s->wet = dep > 0 && !on_bridge;
    s->has_mult = s->wet;
    /* water_psr_modifier: depth 1, 2, and 3 for every deeper hex */
    if (s->wet) s->mult = c->mults[dep >= 3 ? 3 : dep];
    s->nx = nx; s->ny = ny; s->cost = (int)cost; s->back = back;
    s->state = 2;
    return s;
}

/* movement._building_step: the memo entry, or NULL (c->declined set for a decline) */
#define BTRY(expr)                                  \
    do {                                            \
        int r_ = (expr);                            \
        if (r_ < 0) {                               \
            b->state = 0;                           \
            c->declined = r_ == DECLINE;            \
            return NULL;                            \
        }                                           \
    } while (0)

static BStep *building_step(Ctx *c, int x, int y, int f) {
    BStep *b = &c->bsteps[(x * c->H + y) * 6 + f];
    if (b->state) return b;
    b->state = 1;
    int back = 0, move_dir = f, nx, ny;
    if (c->backward) {
        int rear = (f + 3) % 6, rx, ry;
        BTRY(neighbor(c->nb, c->W, c->H, x, y, rear, &rx, &ry));
        back = rx >= 0;
        move_dir = back ? rear : f;
    }
    long v;
    BTRY(get3(c->bst, x, y, move_dir, &v));
    if (v == BSTEP_REGULAR) return b;
    if (v < -1 || v > VAL_LIMIT) { b->state = 0; c->declined = 1; return NULL; }
    BTRY(neighbor(c->nb, c->W, c->H, x, y, move_dir, &nx, &ny));
    if (nx < 0) { b->state = 0; c->declined = 1; return NULL; }  /* the table never says so */
    if (nx == c->blocked_x && ny == c->blocked_y) return b;
    b->state = 2;
    if (v < 0 || (back && !(v & 1))) return b;
    b->nx = nx; b->ny = ny; b->cost = (int)(v >> 2); b->back = back;
    b->illegal = (v & 2) != 0;
    b->state = 3;
    return b;
}

/* ---- queues ---------------------------------------------------------- */

/* heapq order: keys are unique, so any binary heap pops them in key order */
static int min_push(Vec *q, const Entry *e) {
    if (q->n == q->cap && vec_grow(q) < 0) return -1;
    Entry *h = (Entry *)q->p;
    Py_ssize_t k = q->n++;
    while (k > 0) {
        Py_ssize_t parent = (k - 1) >> 1;
        if (e->key >= h[parent].key) break;
        h[k] = h[parent];
        k = parent;
    }
    h[k] = *e;
    return 0;
}

static void min_pop(Vec *q, Entry *out) {
    Entry *h = (Entry *)q->p;
    *out = h[0];
    Entry last = h[--q->n];
    Py_ssize_t n = q->n, k = 0;
    if (!n) return;
    for (;;) {
        Py_ssize_t child = 2 * k + 1;
        if (child >= n) break;
        if (child + 1 < n && h[child + 1].key < h[child].key) child++;
        if (last.key <= h[child].key) break;
        h[k] = h[child];
        k = child;
    }
    h[k] = last;
}

/* java.util.PriorityQueue.offer (siftUpUsingComparator) */
static int java_push(Vec *q, const Entry *e) {
    if (q->n == q->cap && vec_grow(q) < 0) return -1;
    Entry *h = (Entry *)q->p;
    Py_ssize_t k = q->n++;
    while (k > 0) {
        Py_ssize_t parent = (k - 1) >> 1;
        if (e->key >= h[parent].key) break;
        h[k] = h[parent];
        k = parent;
    }
    h[k] = *e;
    return 0;
}

/* java.util.PriorityQueue.poll (siftDownUsingComparator) */
static void java_pop(Vec *q, Entry *out) {
    Entry *h = (Entry *)q->p;
    *out = h[0];
    Entry item = h[--q->n];
    Py_ssize_t n = q->n;
    if (!n) return;
    Py_ssize_t k = 0, half = n >> 1;
    while (k < half) {
        Py_ssize_t child = 2 * k + 1, right = child + 1;
        Entry *c = &h[child];
        if (right < n && c->key > h[right].key) { child = right; c = &h[right]; }
        if (item.key <= c->key) break;
        h[k] = *c;
        k = child;
    }
    h[k] = item;
}

/* ---- output ----------------------------------------------------------- */

typedef struct { uint32_t bucket; int idx; int jnode; } Order;

static int order_cmp(const void *a, const void *b) {
    const Order *x = a, *y = b;
    if (x->bucket != y->bucket) return x->bucket < y->bucket ? -1 : 1;
    return x->idx < y->idx ? -1 : (x->idx > y->idx);
}

/* ---- java.util.HashMap with tree bins (movement._java_hashmap_tree_order) --
 * The whole table of OpenJDK 21's HashMap (default constructor) for distinct
 * keys of spread hashes sp[] put in order: putVal / treeifyBin / resize and
 * TreeNode treeify / putTreeVal / balanceInsertion / rotateLeft / rotateRight
 * / moveRootToFront / split / untreeify, node indices for pointers (-1 null).
 * Tree comparisons on the spread hash as a signed int; two keys of one hash in
 * a tree bin (Java: identity tie-break, not reproducible) set tie: decline. */
typedef struct { int nxt, prv, left, right, par; char red, tree; } HNode;
typedef struct { HNode *N; const uint32_t *sp; int *tab; uint32_t cap; int tie; } HMap;

static int hm_rot_left(HNode *N, int root, int p) {
    int r = N[p].right;
    if (r != -1) {
        int rl = N[p].right = N[r].left;
        if (rl != -1) N[rl].par = p;
        int pp = N[r].par = N[p].par;
        if (pp == -1) { root = r; N[r].red = 0; }
        else if (N[pp].left == p) N[pp].left = r;
        else N[pp].right = r;
        N[r].left = p;
        N[p].par = r;
    }
    return root;
}

static int hm_rot_right(HNode *N, int root, int p) {
    int l = N[p].left;
    if (l != -1) {
        int lr = N[p].left = N[l].right;
        if (lr != -1) N[lr].par = p;
        int pp = N[l].par = N[p].par;
        if (pp == -1) { root = l; N[l].red = 0; }
        else if (N[pp].right == p) N[pp].right = l;
        else N[pp].left = l;
        N[l].right = p;
        N[p].par = l;
    }
    return root;
}

static int hm_balance(HNode *N, int root, int x) {
    N[x].red = 1;
    for (;;) {
        int xp = N[x].par, xpp, xppl, xppr;
        if (xp == -1) { N[x].red = 0; return x; }
        if (!N[xp].red || (xpp = N[xp].par) == -1) return root;
        if (xp == (xppl = N[xpp].left)) {
            if ((xppr = N[xpp].right) != -1 && N[xppr].red) {
                N[xppr].red = 0; N[xp].red = 0; N[xpp].red = 1; x = xpp;
            } else {
                if (x == N[xp].right) {
                    root = hm_rot_left(N, root, x = xp);
                    xp = N[x].par;
                    xpp = xp == -1 ? -1 : N[xp].par;
                }
                if (xp != -1) {
                    N[xp].red = 0;
                    if (xpp != -1) { N[xpp].red = 1; root = hm_rot_right(N, root, xpp); }
                }
            }
        } else {
            if (xppl != -1 && N[xppl].red) {
                N[xppl].red = 0; N[xp].red = 0; N[xpp].red = 1; x = xpp;
            } else {
                if (x == N[xp].left) {
                    root = hm_rot_right(N, root, x = xp);
                    xp = N[x].par;
                    xpp = xp == -1 ? -1 : N[xp].par;
                }
                if (xp != -1) {
                    N[xp].red = 0;
                    if (xpp != -1) { N[xpp].red = 1; root = hm_rot_left(N, root, xpp); }
                }
            }
        }
    }
}

static void hm_to_front(HMap *m, int root) {
    HNode *N = m->N;
    uint32_t index = m->sp[root] & (m->cap - 1);
    int first = m->tab[index];
    if (root != first) {
        m->tab[index] = root;
        int rp = N[root].prv, rn = N[root].nxt;
        if (rn != -1) N[rn].prv = rp;
        if (rp != -1) N[rp].nxt = rn;
        if (first != -1) N[first].prv = root;
        N[root].nxt = first;
        N[root].prv = -1;
    }
}

static void hm_treeify(HMap *m, int head) {
    HNode *N = m->N;
    int root = -1;
    for (int x = head, next; x != -1; x = next) {
        next = N[x].nxt;
        N[x].left = N[x].right = -1;
        if (root == -1) { N[x].par = -1; N[x].red = 0; root = x; continue; }
        int32_t h = (int32_t)m->sp[x];
        for (int p = root;;) {
            int32_t ph = (int32_t)m->sp[p];
            if (ph == h) m->tie = 1;
            int xp = p;
            p = ph > h ? N[p].left : N[p].right;
            if (p == -1) {
                N[x].par = xp;
                if (ph > h) N[xp].left = x; else N[xp].right = x;
                root = hm_balance(N, root, x);
                break;
            }
        }
    }
    hm_to_front(m, root);
}

static void hm_put_tree(HMap *m, int head, int i) {
    HNode *N = m->N;
    int root = head;
    while (N[root].par != -1) root = N[root].par;
    int32_t h = (int32_t)m->sp[i];
    for (int p = root;;) {
        int32_t ph = (int32_t)m->sp[p];
        if (ph == h) m->tie = 1;
        int xp = p;
        p = ph > h ? N[p].left : N[p].right;
        if (p == -1) {
            int xpn = N[xp].nxt;
            N[i].nxt = xpn;
            if (ph > h) N[xp].left = i; else N[xp].right = i;
            N[xp].nxt = i;
            N[i].par = N[i].prv = xp;
            N[i].tree = 1;
            if (xpn != -1) N[xpn].prv = i;
            hm_to_front(m, hm_balance(N, root, i));
            return;
        }
    }
}

static int hm_resize(HMap *m) {
    HNode *N = m->N;
    uint32_t bit = m->cap, cap = m->cap * 2;
    int *old = m->tab, *tab = malloc(sizeof(int) * cap);
    if (!tab) { PyErr_NoMemory(); return -1; }
    for (uint32_t j = 0; j < cap; j++) tab[j] = -1;
    m->tab = tab;
    m->cap = cap;
    for (uint32_t j = 0; j < bit; j++) {
        int e = old[j];
        if (e == -1) continue;
        if (N[e].nxt == -1) { tab[m->sp[e] & (cap - 1)] = e; continue; }
        int is_tree = N[e].tree;
        int lh = -1, lt = -1, hh = -1, ht = -1, lc = 0, hc = 0;
        for (int x = e, next; x != -1; x = next) {
            next = N[x].nxt;
            N[x].nxt = -1;
            if (!(m->sp[x] & bit)) {
                if ((N[x].prv = lt) == -1) lh = x; else N[lt].nxt = x;
                lt = x; lc++;
            } else {
                if ((N[x].prv = ht) == -1) hh = x; else N[ht].nxt = x;
                ht = x; hc++;
            }
        }
        int heads[2] = {lh, hh}, counts[2] = {lc, hc};
        uint32_t idx[2] = {j, j + bit};
        for (int s = 0; s < 2; s++) {
            int hd = heads[s];
            if (hd == -1) continue;
            tab[idx[s]] = hd;
            if (!is_tree) continue;
            if (counts[s] <= 6) {                       /* untreeify */
                for (int x = hd; x != -1; x = N[x].nxt) N[x].tree = 0;
            } else if (heads[1 - s] != -1) {
                hm_treeify(m, hd);
            }
        }
    }
    free(old);
    return 0;
}

/* values() order of the map into out[0..n). 0, -1 (memory: PyErr set) or
 * DECLINE (a tie in a tree bin). */
static int java_hashmap_tree_order(const uint32_t *sp, int n, int *out) {
    HMap m = {NULL, sp, NULL, 16, 0};
    int rc = -1;
    m.N = malloc(sizeof(HNode) * (size_t)(n + 1));
    m.tab = malloc(sizeof(int) * 16);
    if (!m.N || !m.tab) { PyErr_NoMemory(); goto out; }
    for (int j = 0; j < 16; j++) m.tab[j] = -1;
    int64_t size = 0, thr = 12;
    for (int i = 0; i < n; i++) {
        HNode *N = m.N;
        N[i] = (HNode){-1, -1, -1, -1, -1, 0, 0};
        uint32_t index = sp[i] & (m.cap - 1);
        int p = m.tab[index];
        if (p == -1) {
            m.tab[index] = i;
        } else if (N[p].tree) {
            hm_put_tree(&m, p, i);
        } else {
            int count = 1;
            while (N[p].nxt != -1) { p = N[p].nxt; count++; }
            N[p].nxt = i;
            N[i].prv = p;
            if (count >= 8) {                       /* treeifyBin */
                if (m.cap < 64) {
                    if (hm_resize(&m) < 0) goto out;
                    thr *= 2;
                } else {
                    int head = m.tab[index], prev = -1;
                    for (int x = head; x != -1; x = N[x].nxt) {
                        N[x].prv = prev;
                        N[x].tree = 1;
                        prev = x;
                    }
                    hm_treeify(&m, head);
                }
            }
        }
        if (++size > thr) {
            if (hm_resize(&m) < 0) goto out;
            thr *= 2;
        }
    }
    int k = 0;
    for (uint32_t j = 0; j < m.cap; j++)
        for (int x = m.tab[j]; x != -1; x = m.N[x].nxt) out[k++] = x;
    rc = k == n ? (m.tie ? DECLINE : 0) : DECLINE;
out:
    free(m.N);
    free(m.tab);
    return rc;
}

static PyObject *build_path(PathNode *pn, PyObject **cache, PyObject **hexes, int H,
                            int idx, int len) {
    if (idx < 0) return PyTuple_New(0);
    if (cache[idx]) { Py_INCREF(cache[idx]); return cache[idx]; }
    PyObject *t = PyTuple_New(len);
    if (!t) return NULL;
    int i = len - 1, j = idx;
    while (j >= 0 && i >= 0) {
        int hi = pn[j].x * H + pn[j].y;
        if (!hexes[hi]) {
            hexes[hi] = Py_BuildValue("(ii)", pn[j].x, pn[j].y);
            if (!hexes[hi]) { Py_DECREF(t); return NULL; }
        }
        Py_INCREF(hexes[hi]);
        PyTuple_SET_ITEM(t, i, hexes[hi]);
        j = pn[j].parent;
        i--;
    }
    cache[idx] = t;
    Py_INCREF(t);
    return t;
}

static PyObject *facing_bfs_deque(PyObject *self, PyObject *args) {
    PyObject *nb, *cost_t, *elev_diff, *bridge_cf, *bldg_cf, *depth, *facings;
    int W, H, sx, sy, walk_mp, run_mp, free_turns, backward, bx, by, blocked_ok;
    int has_just_stood, java_search, prone_stand_cost, want_acc, initial_step;
    long tonnage;
    double m1, m2, m3;
    PyObject *bst = Py_None, *tall = Py_None;    /* optional: java_bsteps */
    if (!PyArg_ParseTuple(args, "OOOOOOiiiiOiiiiiiiliiiiiddd|OO",
                          &nb, &cost_t, &elev_diff, &bridge_cf, &bldg_cf, &depth,
                          &W, &H, &sx, &sy, &facings, &initial_step,
                          &walk_mp, &run_mp, &free_turns, &backward,
                          &bx, &by, &tonnage, &blocked_ok, &has_just_stood,
                          &java_search, &prone_stand_cost, &want_acc,
                          &m1, &m2, &m3, &bst, &tall))
        return NULL;
    int java_bsteps = java_search && bst != Py_None;
    if (java_bsteps && tall == Py_None) {
        PyErr_SetString(PyExc_ValueError, "the building step table needs its tall table");
        return NULL;
    }
    if (!PyList_Check(facings)) {
        PyErr_SetString(PyExc_TypeError, "facings must be a list");
        return NULL;
    }
    /* movement._compiled_search never passes these: it runs the Python body for a
     * board outside 1..2**20 hexes and for an off-board start */
    if (W <= 0 || H <= 0 || (int64_t)W * H > (1 << 20)) {
        PyErr_SetString(PyExc_ValueError, "board size out of range");
        return NULL;
    }
    if (sx < 0 || sx >= W || sy < 0 || sy >= H) {
        PyErr_SetString(PyExc_ValueError, "start hex off the board");
        return NULL;
    }
    if (walk_mp < -VAL_LIMIT || walk_mp > VAL_LIMIT || run_mp < -VAL_LIMIT
            || run_mp > VAL_LIMIT || prone_stand_cost < -VAL_LIMIT
            || prone_stand_cost > VAL_LIMIT) {
        PyErr_SetString(PyExc_ValueError, "MP out of range");
        return NULL;
    }
    if (initial_step != S_NONE && initial_step != S_FWD) {
        PyErr_SetString(PyExc_ValueError, "initial_step must be 0 or 1");
        return NULL;
    }
    if (!((bx == -1 && by == -1) || (bx >= 0 && bx < W && by >= 0 && by < H))) {
        PyErr_SetString(PyExc_ValueError, "blocked hex must be on the board or (-1, -1)");
        return NULL;
    }
    for (Py_ssize_t i = 0; i < PyList_GET_SIZE(facings); i++) {
        PyObject *fo = PyList_GET_ITEM(facings, i);
        long sf = PyLong_CheckExact(fo) ? PyLong_AsLong(fo) : -1;
        if (sf == -1 && PyErr_Occurred()) return NULL;
        if (sf < 0 || sf > 5) {
            PyErr_SetString(PyExc_ValueError, "facings must be ints 0..5");
            return NULL;
        }
    }

    PyObject *result = NULL;
    Ctx c = {nb, cost_t, elev_diff, bridge_cf, bldg_cf, depth, W, H, backward, bx, by,
             blocked_ok, tonnage, {0.0, m1, m2, m3}, java_bsteps ? bst : NULL,
             java_bsteps ? tall : NULL, NULL, NULL, 0};
    Py_ssize_t n_nodes = (Py_ssize_t)W * H * 6;
    c.steps = calloc((size_t)n_nodes, sizeof(Step));
    if (java_bsteps) c.bsteps = calloc((size_t)n_nodes, sizeof(BStep));
    /* per node (jnode * 2 + run_blocked): deque top */
    int *top_mp = malloc(sizeof(int) * 2 * n_nodes);
    int *top_hm = malloc(sizeof(int) * 2 * n_nodes);
    signed char *top_state = calloc((size_t)(2 * n_nodes), 1);   /* 0 none, 1 set, 2 prone top */
    signed char *top_bwd = malloc((size_t)(2 * n_nodes));
    int *acc_head = malloc(sizeof(int) * n_nodes), *acc_tail = malloc(sizeof(int) * n_nodes);
    int *acc_order = malloc(sizeof(int) * n_nodes);
    int n_acc_nodes = 0;
    Vec q = {NULL, 0, 0, sizeof(Entry)};
    Vec paths = {NULL, 0, 0, sizeof(PathNode)};
    Vec accs = {NULL, 0, 0, sizeof(Acc)};
    PyObject **path_cache = NULL, **hexes = NULL;
    Order *order = NULL;
    int *best_idx[2] = {NULL, NULL}, *best_order[2] = {NULL, NULL};
    int n_best[2] = {0, 0};
    PyObject *dicts[2] = {NULL, NULL}, *acc_dict = NULL;
    if (!c.steps || (java_bsteps && !c.bsteps) || !top_mp || !top_hm || !top_state || !top_bwd || !acc_head || !acc_tail
            || !acc_order) {
        PyErr_NoMemory();
        goto done;
    }
    for (Py_ssize_t i = 0; i < n_nodes; i++) acc_head[i] = -1;

    int turn_cost = free_turns ? 0 : 1;
    int eff_run_mp = backward ? walk_mp : run_mp;
    int split_rb = !java_search;
    int prone_search = java_search && has_just_stood && prone_stand_cost > 0;
    const int64_t SEQ = (int64_t)1 << 32;
    int64_t seq = 0;
    int (*push)(Vec *, const Entry *) = java_search ? java_push : min_push;
    void (*pop)(Vec *, Entry *) = java_search ? java_pop : min_pop;
    int too_long = 0;   /* decline: the Python body runs */

    for (Py_ssize_t i = 0; i < PyList_GET_SIZE(facings); i++) {
        long sf = PyLong_AsLong(PyList_GET_ITEM(facings, i));
        if (sf == -1 && PyErr_Occurred()) goto done;
        Entry e = {0};
        e.mp = prone_search ? -prone_stand_cost : 0;
        e.step = prone_search ? S_PRONE : initial_step;
        e.key = java_search ? (int64_t)e.mp * 1024 : (int64_t)e.mp * 1024 * SEQ + seq;
        e.x = sx; e.y = sy; e.f = (int)sf; e.psr = 1.0; e.path = -1;
        seq++;
        /* the start entries all have the same (mp, hexes): appended in order */
        if (q.n == q.cap && vec_grow(&q) < 0) goto done;
        ((Entry *)q.p)[q.n++] = e;
    }

    Entry e;
    while (q.n > 0) {
        /* the insertion counter must stay below its key field (SEQ), and the
         * node / path indices in int: otherwise decline */
        if (seq >= SEQ - 4 || paths.n >= INT32_MAX - 1 || accs.n >= INT32_MAX - 1) {
            too_long = 1;
            break;
        }
        pop(&q, &e);
        int kf = e.bwd ? (e.f + 3) % 6 : e.f;
        int jnode = (e.x * H + e.y) * 6 + kf;
        int node = jnode * 2 + ((e.rb && split_rb) ? 1 : 0);
        Entry n;
        if (e.step >= S_PRONE) {
            if (top_state[node]) continue;
            top_state[node] = 2; top_mp[node] = e.mp; top_hm[node] = e.hm; top_bwd[node] = e.bwd;
            n = e;
            n.hm = 0; n.path = -1; n.plen = 0; n.rb = 0; n.bwd = 0; n.bmask = 0;
            if (e.step != S_PTL && !(e.step == S_PTR && e.consec >= MAXC) && e.mp + 1 <= eff_run_mp) {
                n.mp = e.mp + 1; n.key = (int64_t)n.mp * 1024; n.f = (e.f + 1) % 6;
                n.step = S_PTR; n.consec = e.step == S_PTR ? e.consec + 1 : 1;
                if (push(&q, &n) < 0) goto done;
            }
            if (e.step != S_PTR && !(e.step == S_PTL && e.consec >= MAXC) && e.mp + 1 <= eff_run_mp) {
                n.mp = e.mp + 1; n.key = (int64_t)n.mp * 1024; n.f = (e.f + 5) % 6;
                n.step = S_PTL; n.consec = e.step == S_PTL ? e.consec + 1 : 1;
                if (push(&q, &n) < 0) goto done;
            }
            if (e.mp + prone_stand_cost <= eff_run_mp) {
                n.mp = e.mp + prone_stand_cost; n.key = (int64_t)n.mp * 1024; n.f = e.f;
                n.step = initial_step; n.consec = 0;
                if (push(&q, &n) < 0) goto done;
            }
            continue;
        }
        if (top_state[node] == 1) {
            int tmp = top_mp[node], thm = top_hm[node], tbwd = top_bwd[node];
            if (tmp > e.mp || thm > e.hm || (thm == e.hm ? tbwd == e.bwd : tmp == e.mp))
                continue;
        }
        top_state[node] = 1; top_mp[node] = e.mp; top_hm[node] = e.hm; top_bwd[node] = e.bwd;

        /* accepted under its Java node */
        if (accs.n == accs.cap && vec_grow(&accs) < 0) goto done;
        Acc *a = &((Acc *)accs.p)[accs.n];
        a->x = e.x; a->y = e.y; a->f = e.f; a->mp = e.mp; a->hm = e.hm; a->psr = e.psr;
        a->path = e.path; a->plen = e.plen; a->rb = e.rb; a->bmask = e.bmask; a->next = -1;
        int ai = (int)accs.n++;
        if (acc_head[jnode] < 0) {
            acc_head[jnode] = ai;
            acc_order[n_acc_nodes++] = jnode;
        } else {
            ((Acc *)accs.p)[acc_tail[jnode]].next = ai;
        }
        acc_tail[jnode] = ai;
        if (java_bsteps) {
            /* an illegal climb, or a roof over 2 levels: no step (_building_step_table) */
            if (e.rb == 2) continue;
            long t;
            int r = get2(c.tall, e.x, e.y, &t);
            if (r < 0) {
                if (r == DECLINE) { too_long = 1; break; }
                goto done;
            }
            if (t) continue;
        }

        int is_js, eff_last;
        if (e.step == S_JSL) { is_js = 1; eff_last = S_TL; }
        else if (e.step == S_JSR) { is_js = 1; eff_last = S_TR; }
        else {
            eff_last = e.step;
            is_js = has_just_stood && e.step == S_FWD && e.plen == 0 && e.x == sx && e.y == sy;
        }
        int cur_cap = (e.rb && split_rb) ? walk_mp : eff_run_mp;
        int new_mp_t = is_js ? e.mp : e.mp + turn_cost;
        /* on a roof it backed onto no turn (java_bsteps; movement.py turns_ok) */
        int turns_ok = 1;
        if (java_bsteps && e.bwd) {
            long bcf;
            int r = get2(c.bldg_cf, e.x, e.y, &bcf);
            if (r < 0) {
                if (r == DECLINE) { too_long = 1; break; }
                goto done;
            }
            turns_ok = bcf <= 0;
        }

        n = e;
        if (turns_ok && eff_last != S_TL && !(eff_last == S_TR && e.consec >= MAXC) && new_mp_t <= cur_cap) {
            seq++;
            n.mp = new_mp_t;
            n.key = java_search ? (int64_t)new_mp_t * 1024 - e.hm
                                : ((int64_t)new_mp_t * 1024 - e.hm) * SEQ + seq;
            n.f = (e.f + 1) % 6; n.step = is_js ? S_JSR : S_TR;
            n.consec = eff_last == S_TR ? e.consec + 1 : 1;
            if (push(&q, &n) < 0) goto done;
        }
        if (turns_ok && eff_last != S_TR && !(eff_last == S_TL && e.consec >= MAXC) && new_mp_t <= cur_cap) {
            seq++;
            n.mp = new_mp_t;
            n.key = java_search ? (int64_t)new_mp_t * 1024 - e.hm
                                : ((int64_t)new_mp_t * 1024 - e.hm) * SEQ + seq;
            n.f = (e.f + 5) % 6; n.step = is_js ? S_JSL : S_TL;
            n.consec = eff_last == S_TL ? e.consec + 1 : 1;
            if (push(&q, &n) < 0) goto done;
        }

        if (java_bsteps) {
            BStep *b = building_step(&c, e.x, e.y, e.f);
            if (!b) {
                if (c.declined) { too_long = 1; break; }
                goto done;
            }
            if (b->state == 3) {
                int new_mp_f = e.mp + b->cost;
                if (new_mp_f <= eff_run_mp) {
                    if (e.plen >= MAX_PATH) { too_long = 1; break; }
                    int new_hm = b->back == e.bwd ? e.hm + 1 : 1;
                    seq++;
                    if (paths.n == paths.cap && vec_grow(&paths) < 0) goto done;
                    PathNode *pn = &((PathNode *)paths.p)[paths.n];
                    pn->x = b->nx; pn->y = b->ny; pn->parent = e.path;
                    n.path = (int)paths.n++;
                    n.plen = e.plen + 1;
                    n.mp = new_mp_f; n.hm = new_hm;
                    n.key = (int64_t)new_mp_f * 1024 - new_hm;
                    n.x = b->nx; n.y = b->ny; n.f = e.f;
                    n.psr = e.psr;
                    n.step = S_FWD; n.consec = 0; n.rb = b->illegal ? 2 : e.rb;
                    n.bwd = b->back;
                    n.bmask = b->back ? (e.bmask | ((uint64_t)1 << e.plen)) : e.bmask;
                    if (push(&q, &n) < 0) goto done;
                }
            }
            if (b->state != 1) continue;
        }
        Step *st = step_target(&c, e.x, e.y, e.f);
        if (!st) {
            if (c.declined) { too_long = 1; break; }
            goto done;
        }
        if (st->state == 2) {
            int new_rb = e.rb || st->wet;
            int new_mp_f = e.mp + st->cost;
            int mp_cap;
            if (java_search) mp_cap = eff_run_mp;
            else if (e.plen == 0 && new_rb && !e.rb) mp_cap = eff_run_mp;
            else if (new_rb) mp_cap = walk_mp;
            else mp_cap = eff_run_mp;
            if (new_mp_f <= mp_cap) {
                if (e.plen >= MAX_PATH) { too_long = 1; break; }
                int new_hm = st->back == e.bwd ? e.hm + 1 : 1;
                seq++;
                if (paths.n == paths.cap && vec_grow(&paths) < 0) goto done;
                PathNode *pn = &((PathNode *)paths.p)[paths.n];
                pn->x = st->nx; pn->y = st->ny; pn->parent = e.path;
                n.path = (int)paths.n++;
                n.plen = e.plen + 1;
                n.mp = new_mp_f; n.hm = new_hm;
                n.key = java_search ? (int64_t)new_mp_f * 1024 - new_hm
                                    : ((int64_t)new_mp_f * 1024 - new_hm) * SEQ + seq;
                n.x = st->nx; n.y = st->ny; n.f = e.f;
                n.psr = st->has_mult ? e.psr * st->mult : e.psr;
                n.step = S_FWD; n.consec = 0; n.rb = new_rb; n.bwd = st->back;
                n.bmask = st->back ? (e.bmask | ((uint64_t)1 << e.plen)) : e.bmask;
                if (push(&q, &n) < 0) goto done;
            }
        }
    }
    if (too_long) { Py_INCREF(Py_None); result = Py_None; goto done; }

    /* ---- output ---- */
    Acc *A = (Acc *)accs.p;
    PathNode *PN = (PathNode *)paths.p;
    path_cache = calloc((size_t)(paths.n + 1), sizeof(PyObject *));
    hexes = calloc((size_t)W * H, sizeof(PyObject *));
    order = malloc(sizeof(Order) * (size_t)(n_acc_nodes + 1));
    for (int b = 0; b < 2; b++) {
        best_idx[b] = malloc(sizeof(int) * n_nodes);
        best_order[b] = malloc(sizeof(int) * n_nodes);
    }
    if (!path_cache || !hexes || !order || !best_idx[0] || !best_idx[1] || !best_order[0]
            || !best_order[1]) {
        PyErr_NoMemory();
        goto done;
    }
    for (Py_ssize_t i = 0; i < n_nodes; i++) best_idx[0][i] = best_idx[1][i] = -1;
    /* java.util.HashMap order (movement._java_node_order): the bucket at the
       final capacity (movement._java_hashmap_capacity: doubled when the size
       passes 0.75 of it, or early when a bin of a table under 64 reaches 9
       keys); a map with a treeified bin (9 keys in one bin of a table of
       64+) is simulated whole (java_hashmap_tree_order) */
    for (int i = 0; i < n_acc_nodes; i++) {
        int jn = acc_order[i];
        int f = jn % 6, x = jn / 6 / H, y = jn / 6 % H;
        int64_t h64 = 31 * (31 * (31 + (int64_t)x) + y) + f;
        uint32_t h = (uint32_t)h64;
        order[i].bucket = h ^ (h >> 16);     /* the spread hash, masked below */
        order[i].idx = i;
        order[i].jnode = jn;
    }
    uint32_t cap = 16;
    int treeified = 0;
    {
        int64_t size = 0;
        int *counts = calloc(cap, sizeof(int));
        if (!counts) { PyErr_NoMemory(); goto done; }
        for (int i = 0; i < n_acc_nodes; i++) {
            int c0 = counts[order[i].bucket & (cap - 1)]++;
            size++;
            int resize = 0;
            if (c0 >= 8) {
                if (cap >= 64) { treeified = 1; break; }
                resize = 1;
            }
            if (resize || size * 4 > (int64_t)cap * 3) {
                cap *= 2;
                free(counts);
                counts = calloc(cap, sizeof(int));
                if (!counts) { PyErr_NoMemory(); goto done; }
                for (int j = 0; j <= i; j++) counts[order[j].bucket & (cap - 1)]++;
            }
        }
        free(counts);
    }
    if (treeified) {
        uint32_t *sp = malloc(sizeof(uint32_t) * (size_t)(n_acc_nodes + 1));
        int *perm = malloc(sizeof(int) * (size_t)(n_acc_nodes + 1));
        int r = -1;
        if (!sp || !perm) PyErr_NoMemory();
        else {
            for (int i = 0; i < n_acc_nodes; i++) sp[i] = order[i].bucket;
            r = java_hashmap_tree_order(sp, n_acc_nodes, perm);
            if (r == 0) {
                Order *sorted = malloc(sizeof(Order) * (size_t)(n_acc_nodes + 1));
                if (!sorted) { PyErr_NoMemory(); r = -1; }
                else {
                    for (int i = 0; i < n_acc_nodes; i++) sorted[i] = order[perm[i]];
                    memcpy(order, sorted, sizeof(Order) * (size_t)n_acc_nodes);
                    free(sorted);
                }
            }
        }
        free(sp); free(perm);
        if (r == DECLINE) too_long = 1;     /* a tie in a tree bin: the Python body raises */
        else if (r < 0) goto done;
    } else {
        for (int i = 0; i < n_acc_nodes; i++) order[i].bucket &= cap - 1;
        qsort(order, (size_t)n_acc_nodes, sizeof(Order), order_cmp);
    }
    if (too_long) { Py_INCREF(Py_None); result = Py_None; goto done; }
    for (int i = 0; i < n_acc_nodes; i++) {
        for (int ai = acc_head[order[i].jnode]; ai >= 0; ai = A[ai].next) {
            Acc *x = &A[ai];
            if (x->rb == 2) continue;   /* an illegal climb (java_bsteps) */
            int b = x->mp > walk_mp ? 1 : 0;
            int ok = (x->x * H + x->y) * 6 + x->f;
            int cur = best_idx[b][ok];
            if (cur < 0) {
                best_order[b][n_best[b]++] = ok;
                best_idx[b][ok] = ai;
            } else {
                Acc *y = &A[cur];
                if (x->hm != y->hm ? x->hm > y->hm : x->psr > y->psr) best_idx[b][ok] = ai;
            }
        }
    }
    for (int b = 0; b < 2; b++) {
        dicts[b] = PyDict_New();
        if (!dicts[b]) goto done;
        for (int i = 0; i < n_best[b]; i++) {
            int ok = best_order[b][i];
            Acc *x = &A[best_idx[b][ok]];
            PyObject *path = build_path(PN, path_cache, hexes, H, x->path, x->plen);
            if (!path) goto done;
            PyObject *k = Py_BuildValue("(iii)", x->x, x->y, x->f);
            PyObject *v = k ? Py_BuildValue("(iidNK)", x->mp, x->hm, x->psr, path,
                                            (unsigned long long)x->bmask) : NULL;
            if (!v) { Py_XDECREF(k); if (!k) Py_DECREF(path); goto done; }
            int r = PyDict_SetItem(dicts[b], k, v);
            Py_DECREF(k); Py_DECREF(v);
            if (r < 0) goto done;
        }
    }
    if (want_acc) {
        acc_dict = PyDict_New();
        if (!acc_dict) goto done;
        for (int i = 0; i < n_acc_nodes; i++) {
            int jn = acc_order[i];
            PyObject *lst = PyList_New(0);
            if (!lst) goto done;
            for (int ai = acc_head[jn]; ai >= 0; ai = A[ai].next) {
                Acc *x = &A[ai];
                PyObject *path = build_path(PN, path_cache, hexes, H, x->path, x->plen);
                if (!path) { Py_DECREF(lst); goto done; }
                PyObject *rbo = x->rb == 2 ? PyLong_FromLong(2)
                                : (Py_INCREF(x->rb ? Py_True : Py_False), x->rb ? Py_True : Py_False);
                if (!rbo) { Py_DECREF(path); Py_DECREF(lst); goto done; }
                PyObject *t = Py_BuildValue("(iiiiidNKN)", x->x, x->y, x->f, x->mp, x->hm,
                                            x->psr, path, (unsigned long long)x->bmask, rbo);
                if (!t || PyList_Append(lst, t) < 0) { Py_XDECREF(t); Py_DECREF(lst); goto done; }
                Py_DECREF(t);
            }
            PyObject *k = Py_BuildValue("(iii)", jn / 6 / H, jn / 6 % H, jn % 6);
            int r = k ? PyDict_SetItem(acc_dict, k, lst) : -1;
            Py_XDECREF(k); Py_DECREF(lst);
            if (r < 0) goto done;
        }
    } else {
        Py_INCREF(Py_None);
        acc_dict = Py_None;
    }
    result = PyTuple_Pack(3, dicts[0], dicts[1], acc_dict);

done:
    Py_XDECREF(dicts[0]); Py_XDECREF(dicts[1]); Py_XDECREF(acc_dict);
    if (path_cache) {
        for (Py_ssize_t i = 0; i < paths.n; i++) Py_XDECREF(path_cache[i]);
        free(path_cache);
    }
    if (hexes) {
        for (Py_ssize_t i = 0; i < (Py_ssize_t)W * H; i++) Py_XDECREF(hexes[i]);
        free(hexes);
    }
    free(order);
    for (int b = 0; b < 2; b++) { free(best_idx[b]); free(best_order[b]); }
    free(c.steps); free(c.bsteps); free(top_mp); free(top_hm); free(top_state); free(top_bwd);
    free(acc_head); free(acc_tail); free(acc_order);
    free(q.p); free(paths.p); free(accs.p);
    return result;
}

/* ---- jump enumeration -------------------------------------------------- */

/* move-dict keys of movement._enumerate_jump_moves, in its insertion order */
enum { K_DEST_X, K_DEST_Y, K_FACING, K_MP_USED, K_HEXES_MOVED, K_SUCCESS, K_PATH, K_IS_JUMP,
       N_KEYS,
       /* the further keys of a ground move (movement._emit_walk_run) and its
        * bfs_pass values */
       K_BACKWARD_MASK = N_KEYS, K_BFS_PASS, K_IS_SPRINT, V_FORWARD, V_BACKWARD, N_STRINGS };
static const char *const key_names[N_STRINGS] = {
    "dest_x", "dest_y", "facing", "mp_used", "hexes_moved", "success_probability", "path",
    "is_jump", "backward_mask", "bfs_pass", "is_sprint", "forward", "backward"};
static PyObject *keys[N_STRINGS];

/* a board value this file reproduces: an exact int within +-VAL_LIMIT */
static int get2_val(PyObject *lst, int a, int b, long *out) {
    int r = get2(lst, a, b, out);
    if (r == 0 && (*out < -VAL_LIMIT || *out > VAL_LIMIT)) return DECLINE;
    return r;
}

#define JTRY(expr)                                  \
    do {                                            \
        int r_ = (expr);                            \
        if (r_ == DECLINE) goto decline;            \
        if (r_ < 0) goto done;                      \
    } while (0)

/*
 * Compiled form of the landing-hex loop of movement._enumerate_jump_moves
 * (the caller works out the jump MP, the altitude cap, the unit's rolls and
 * whether the enemy's hex may be entered):
 *
 * - layers: layer 0 is the start hex; layer d (1 <= d < reach) holds the
 *   neighbours n of a layer d-1 hex with dist(start, n) == d and
 *   elev[n] + bldg_elev[n] <= max_alt. A hex is in at most one layer (its
 *   distance), so the layers are one int per hex.
 * - landing hexes in column order (x, then y): dist in 1..reach; not the
 *   enemy's hex unless enemy_ok; bldg_cf, then bridge_cf (cf > 0 and tonnage
 *   > cf: skipped); elev + bldg_elev <= max_alt; for dist > 1 a neighbour in
 *   layer dist-1.
 * - success probability: damage_prob * water factor, the water factor
 *   mults[depth] (depth 3 for every deeper hex: water_psr_modifier) when
 *   depth > 0 and the hex has no bridge (Board.on_bridge_deck), else 1.0 --
 *   one multiplication, as the Python body.
 * - one dict per landing hex and facing 0..5, keys in the Python body's order.
 *
 * Returns the list, or None (no exception) when a table entry is not one this
 * file reproduces: the Python body runs instead.
 */
static PyObject *enumerate_jump_moves(PyObject *self, PyObject *args) {
    PyObject *nb, *elev, *bldg_elev, *bldg_cf, *bridge_cf, *depth, *dist_t;
    int W, H, sx, sy, reach, stand_cost, ex, ey, enemy_ok;
    long wh, max_alt, tonnage;
    double damage_prob, m1, m2, m3;
    if (!PyArg_ParseTuple(args, "OOOOOOOiiliiiilliiidddd",
                          &nb, &elev, &bldg_elev, &bldg_cf, &bridge_cf, &depth, &dist_t,
                          &W, &H, &wh, &sx, &sy, &reach, &stand_cost, &max_alt, &tonnage,
                          &ex, &ey, &enemy_ok, &damage_prob, &m1, &m2, &m3))
        return NULL;
    if (W <= 0 || H <= 0 || (int64_t)W * H > (1 << 20)) {
        PyErr_SetString(PyExc_ValueError, "board size out of range");
        return NULL;
    }
    if (sx < 0 || sx >= W || sy < 0 || sy >= H) {
        PyErr_SetString(PyExc_ValueError, "start hex off the board");
        return NULL;
    }
    if (reach < 0 || reach > VAL_LIMIT || stand_cost < -VAL_LIMIT || stand_cost > VAL_LIMIT
            || max_alt < -4 * VAL_LIMIT || max_alt > 4 * VAL_LIMIT
            || tonnage < -VAL_LIMIT || tonnage > VAL_LIMIT) {
        PyErr_SetString(PyExc_ValueError, "MP, altitude or tonnage out of range");
        return NULL;
    }
    if (!((ex == -1 && ey == -1) || (ex >= 0 && ex < W && ey >= 0 && ey < H))) {
        PyErr_SetString(PyExc_ValueError, "enemy hex must be on the board or (-1, -1)");
        return NULL;
    }
    if (wh < 0 || wh > (1 << 20)) {
        PyErr_SetString(PyExc_ValueError, "distance table stride out of range");
        return NULL;
    }

    const double mults[4] = {1.0, m1, m2, m3};
    Py_ssize_t n_hex = (Py_ssize_t)W * H;
    PyObject *result = NULL, *list = NULL, *start = NULL;
    PyObject *facing_objs[6] = {NULL, NULL, NULL, NULL, NULL, NULL};
    int *dist = malloc(sizeof(int) * (size_t)n_hex);
    int *layer = malloc(sizeof(int) * (size_t)n_hex);      /* -1: in no layer */
    int *frontier = malloc(sizeof(int) * (size_t)n_hex);
    int *next = malloc(sizeof(int) * (size_t)n_hex);
    if (!dist || !layer || !frontier || !next) { PyErr_NoMemory(); goto done; }

    /* Board.hex_distance(sx, sy, x, y) = dist_table[(sy * W + sx) * wh + y * W + x] */
    if (!PyList_CheckExact(dist_t)) goto decline;
    {
        int64_t base = ((int64_t)sy * W + sx) * wh;
        Py_ssize_t size = PyList_GET_SIZE(dist_t);
        for (int x = 0; x < W; x++) {
            for (int y = 0; y < H; y++) {
                int64_t idx = base + (int64_t)y * W + x;
                long d;
                if (idx >= size) goto decline;
                JTRY(as_long(PyList_GET_ITEM(dist_t, (Py_ssize_t)idx), &d));
                if (d < 0 || d > VAL_LIMIT) goto decline;
                dist[x * H + y] = (int)d;
                layer[x * H + y] = -1;
            }
        }
    }
    if (dist[sx * H + sy] != 0) goto decline;

    /* layers */
    int n_front = 1;
    frontier[0] = sx * H + sy;
    layer[sx * H + sy] = 0;
    for (int d = 1; d < reach && n_front > 0; d++) {
        int n_next = 0;
        for (int i = 0; i < n_front; i++) {
            int cx = frontier[i] / H, cy = frontier[i] % H;
            for (int dir = 0; dir < 6; dir++) {
                int nx, ny;
                long e, be;
                JTRY(neighbor(nb, W, H, cx, cy, dir, &nx, &ny));
                if (nx < 0) continue;
                int hi = nx * H + ny;
                if (dist[hi] != d) continue;
                JTRY(get2_val(elev, nx, ny, &e));
                JTRY(get2_val(bldg_elev, nx, ny, &be));
                if (e + be > max_alt) continue;
                if (layer[hi] != d) {
                    layer[hi] = d;
                    next[n_next++] = hi;
                }
            }
        }
        int *t = frontier; frontier = next; next = t;
        n_front = n_next;
    }

    list = PyList_New(0);
    start = Py_BuildValue("(ii)", sx, sy);
    if (!list || !start) goto done;
    for (int f = 0; f < 6; f++) {
        facing_objs[f] = PyLong_FromLong(f);
        if (!facing_objs[f]) goto done;
    }
    for (int x = 0; x < W; x++) {
        for (int y = 0; y < H; y++) {
            int d = dist[x * H + y];
            if (d == 0 || d > reach) continue;
            if (x == ex && y == ey && !enemy_ok) continue;
            long cf, bridge, e, be, dep;
            JTRY(get2(bldg_cf, x, y, &cf));
            if (cf > 0 && tonnage > cf) continue;
            JTRY(get2(bridge_cf, x, y, &bridge));
            if (bridge > 0 && tonnage > bridge) continue;
            JTRY(get2_val(elev, x, y, &e));
            JTRY(get2_val(bldg_elev, x, y, &be));
            if (e + be > max_alt) continue;
            if (d > 1) {
                int found = 0;
                for (int dir = 0; dir < 6 && !found; dir++) {
                    int nx, ny;
                    JTRY(neighbor(nb, W, H, x, y, dir, &nx, &ny));
                    if (nx >= 0 && layer[nx * H + ny] == d - 1) found = 1;
                }
                if (!found) continue;
            }
            JTRY(get2(depth, x, y, &dep));
            double water = (dep > 0 && !(bridge > 0)) ? mults[dep >= 3 ? 3 : dep] : 1.0;
            double sp = damage_prob * water;

            PyObject *vals[N_KEYS] = {NULL};
            PyObject *tmpl = NULL;
            int ok = 0;
            vals[K_DEST_X] = PyLong_FromLong(x);
            vals[K_DEST_Y] = PyLong_FromLong(y);
            vals[K_FACING] = facing_objs[0];
            Py_INCREF(vals[K_FACING]);
            vals[K_MP_USED] = PyLong_FromLong((long)d + stand_cost);
            vals[K_HEXES_MOVED] = PyLong_FromLong(d);
            vals[K_SUCCESS] = PyFloat_FromDouble(sp);
            vals[K_PATH] = Py_BuildValue("(O(ii))", start, x, y);
            vals[K_IS_JUMP] = Py_True;
            Py_INCREF(Py_True);
            tmpl = PyDict_New();
            if (tmpl) {
                ok = 1;
                for (int k = 0; k < N_KEYS && ok; k++)
                    if (!vals[k] || PyDict_SetItem(tmpl, keys[k], vals[k]) < 0) ok = 0;
            }
            for (int k = 0; k < N_KEYS; k++) Py_XDECREF(vals[k]);
            /* facing 0 is the template itself; 1..5 are copies with the facing replaced */
            if (ok && PyList_Append(list, tmpl) < 0) ok = 0;
            for (int f = 1; f < 6 && ok; f++) {
                PyObject *m = PyDict_Copy(tmpl);
                if (!m || PyDict_SetItem(m, keys[K_FACING], facing_objs[f]) < 0
                        || PyList_Append(list, m) < 0)
                    ok = 0;
                Py_XDECREF(m);
            }
            Py_XDECREF(tmpl);
            if (!ok) goto done;
        }
    }
    result = list;
    list = NULL;
    goto done;

decline:
    if (!PyErr_Occurred()) { Py_INCREF(Py_None); result = Py_None; }
done:
    Py_XDECREF(list); Py_XDECREF(start);
    for (int f = 0; f < 6; f++) Py_XDECREF(facing_objs[f]);
    free(dist); free(layer); free(frontier); free(next);
    return result;
}


/* ---- ground move dicts --------------------------------------------------- */

/* A result dict of movement._facing_bfs_deque as this file reads it: an exact
 * dict of exact 5-tuples (mp, hexes, psr, path, backward_mask), mp and hexes
 * exact ints, under exact (x, y, facing) keys of exact ints, x and y in
 * 0..GRID_LIMIT-1, facing 0..5. scan_results checks one and widens the grid
 * (*W, *H) to hold its keys; place_results puts its results by end state: slot
 * ((x * H + y) * 6 + f) * 6 + which, which = pass * 3 + tier. Anything else
 * declines. */
#define GRID_LIMIT 4096

static int scan_results(PyObject *d, int *W, int *H) {
    if (!PyDict_CheckExact(d)) return DECLINE;
    Py_ssize_t pos = 0;
    PyObject *k, *v;
    while (PyDict_Next(d, &pos, &k, &v)) {
        long x, y, f, n;
        if (!PyTuple_CheckExact(k) || PyTuple_GET_SIZE(k) != 3) return DECLINE;
        int r = as_long(PyTuple_GET_ITEM(k, 0), &x);
        if (r < 0) return r;
        r = as_long(PyTuple_GET_ITEM(k, 1), &y);
        if (r < 0) return r;
        r = as_long(PyTuple_GET_ITEM(k, 2), &f);
        if (r < 0) return r;
        if (x < 0 || x >= GRID_LIMIT || y < 0 || y >= GRID_LIMIT || f < 0 || f > 5)
            return DECLINE;
        if (!PyTuple_CheckExact(v) || PyTuple_GET_SIZE(v) != 5) return DECLINE;
        r = as_long(PyTuple_GET_ITEM(v, 0), &n);
        if (r < 0) return r;
        r = as_long(PyTuple_GET_ITEM(v, 1), &n);
        if (r < 0) return r;
        if (x >= *W) *W = (int)x + 1;
        if (y >= *H) *H = (int)y + 1;
    }
    return 0;
}

/* The slots and keys hold new references (released by build_moves): they live
 * across the allocations of emit_move, so no finalizer that changes a result
 * dict can leave one dangling. */
static void place_results(PyObject *d, int which, int H, PyObject **slots,
                          PyObject **key_of) {
    Py_ssize_t pos = 0;
    PyObject *k, *v;
    while (PyDict_Next(d, &pos, &k, &v)) {      /* shapes checked by scan_results */
        long x = PyLong_AsLong(PyTuple_GET_ITEM(k, 0));
        long y = PyLong_AsLong(PyTuple_GET_ITEM(k, 1));
        long f = PyLong_AsLong(PyTuple_GET_ITEM(k, 2));
        Py_ssize_t node = ((Py_ssize_t)x * H + y) * 6 + f;
        Py_INCREF(v);
        Py_XSETREF(slots[node * 6 + which], v);
        Py_INCREF(k);
        Py_XSETREF(key_of[node], k);
    }
}

static long item_long(PyObject *t, int i) {     /* a value place_results checked */
    return PyLong_AsLong(PyTuple_GET_ITEM(t, i));
}

/* One move dict of movement._emit_walk_run, appended to list. The dict is a
 * copy of *tmpl (made on first use: every key of this kind of move, in the
 * Python body's order, values to be replaced) with its values set: a copy
 * keeps the key order and replacing a value does not change it. */
static int emit_move(PyObject *list, PyObject **tmpl, PyObject *key, PyObject *data,
                     int sprint, int backward) {
    static const int order[] = {K_DEST_X, K_DEST_Y, K_FACING, K_MP_USED, K_HEXES_MOVED,
                                K_SUCCESS, K_PATH, K_BACKWARD_MASK};
    if (!*tmpl) {
        PyObject *t = PyDict_New();
        if (!t) return -1;
        int ok = 1;
        for (size_t i = 0; i < sizeof(order) / sizeof(order[0]) && ok; i++)
            ok = PyDict_SetItem(t, keys[order[i]], Py_None) == 0;
        ok = ok && (!sprint || PyDict_SetItem(t, keys[K_IS_SPRINT], Py_True) == 0)
            && PyDict_SetItem(t, keys[K_BFS_PASS], keys[backward ? V_BACKWARD : V_FORWARD]) == 0;
        if (!ok) { Py_DECREF(t); return -1; }
        *tmpl = t;
    }
    PyObject *m = PyDict_Copy(*tmpl);
    if (!m) return -1;
    int ok = PyDict_SetItem(m, keys[K_DEST_X], PyTuple_GET_ITEM(key, 0)) == 0
        && PyDict_SetItem(m, keys[K_DEST_Y], PyTuple_GET_ITEM(key, 1)) == 0
        && PyDict_SetItem(m, keys[K_FACING], PyTuple_GET_ITEM(key, 2)) == 0
        && PyDict_SetItem(m, keys[K_MP_USED], PyTuple_GET_ITEM(data, 0)) == 0
        && PyDict_SetItem(m, keys[K_HEXES_MOVED], PyTuple_GET_ITEM(data, 1)) == 0
        && PyDict_SetItem(m, keys[K_SUCCESS], PyTuple_GET_ITEM(data, 2)) == 0
        && PyDict_SetItem(m, keys[K_PATH], PyTuple_GET_ITEM(data, 3)) == 0
        && PyDict_SetItem(m, keys[K_BACKWARD_MASK], PyTuple_GET_ITEM(data, 4)) == 0
        && PyList_Append(list, m) == 0;
    Py_DECREF(m);
    return ok ? 0 : -1;
}

/*
 * Compiled form of movement._build_moves_deque after its first move (the
 * stand-still dict, which the caller passes): the end states of the six
 * result dicts in sorted (x, y, facing) order; per end state the forward
 * pass's moves, then the backward pass's (movement._emit_walk_run):
 *
 * - a walk result with mp == 0 at the start hex and facing is dropped (it is
 *   the stand-still move);
 * - a run result is dropped when there is a walk result with at least as
 *   many hexes; a sprint result when the walk or the remaining run result
 *   has at least as many;
 * - walk, run, sprint dicts in that order, their values the result tuples'
 *   own objects and the key's own ints.
 *
 * Returns the list (stand-still first), or None (no exception) when a dict,
 * key or result is not of the exact shape above: the Python body runs.
 */
static PyObject *build_moves(PyObject *self, PyObject *args) {
    PyObject *still, *d[6];
    int sx, sy, sf;
    if (!PyArg_ParseTuple(args, "OiiiOOOOOO", &still, &sx, &sy, &sf,
                          &d[0], &d[1], &d[2], &d[3], &d[4], &d[5]))
        return NULL;
    PyObject **slots = NULL, **key_of = NULL;       /* new references (place_results) */
    Py_ssize_t n_nodes = 0;                         /* key_of's length; slots' / 6 */
    PyObject *list = NULL, *result = NULL;
    PyObject *tmpl[2][2] = {{NULL, NULL}, {NULL, NULL}};    /* [pass][sprint] */
    int W = 1, H = 1;                               /* the grid that holds every key */
    for (int which = 0; which < 6; which++) {
        int r = scan_results(d[which], &W, &H);
        if (r == DECLINE || (r == 0 && (int64_t)W * H > (1 << 16))) {      /* 36 slots a hex */
            if (!PyErr_Occurred()) { Py_INCREF(Py_None); result = Py_None; }
            goto done;
        }
        if (r < 0) goto done;
    }
    n_nodes = (Py_ssize_t)W * H * 6;
    slots = calloc((size_t)n_nodes * 6, sizeof(PyObject *));
    key_of = calloc((size_t)n_nodes, sizeof(PyObject *));
    if (!slots || !key_of) { PyErr_NoMemory(); goto done; }
    for (int which = 0; which < 6; which++) place_results(d[which], which, H, slots, key_of);
    list = PyList_New(0);
    if (!list || PyList_Append(list, still) < 0) goto done;
    int start_on_board = sx >= 0 && sx < W && sy >= 0 && sy < H && sf >= 0 && sf < 6;
    Py_ssize_t start = start_on_board ? ((Py_ssize_t)sx * H + sy) * 6 + sf : -1;
    for (Py_ssize_t node = 0; node < n_nodes; node++) {
        PyObject *key = key_of[node];
        if (!key) continue;
        for (int pass = 0; pass < 2; pass++) {
            PyObject *walk = slots[node * 6 + pass * 3];
            PyObject *run = slots[node * 6 + pass * 3 + 1];
            PyObject *sprint = slots[node * 6 + pass * 3 + 2];
            if (walk && start_on_board && node == start && item_long(walk, 0) == 0) walk = NULL;
            if (walk && run && item_long(run, 1) <= item_long(walk, 1)) run = NULL;
            if (sprint) {
                long best = walk ? item_long(walk, 1) : -1;
                long r1 = run ? item_long(run, 1) : -1;
                if (r1 > best) best = r1;
                if (item_long(sprint, 1) <= best) sprint = NULL;
            }
            if (walk && emit_move(list, &tmpl[pass][0], key, walk, 0, pass) < 0) goto done;
            if (run && emit_move(list, &tmpl[pass][0], key, run, 0, pass) < 0) goto done;
            if (sprint && emit_move(list, &tmpl[pass][1], key, sprint, 1, pass) < 0) goto done;
        }
    }
    result = list;
    list = NULL;
done:
    Py_XDECREF(list);
    for (int i = 0; i < 4; i++) Py_XDECREF(tmpl[i / 2][i % 2]);
    if (slots && key_of)
        for (Py_ssize_t node = 0; node < n_nodes; node++) {
            for (int i = 0; i < 6; i++) Py_XDECREF(slots[node * 6 + i]);
            Py_XDECREF(key_of[node]);
        }
    free(slots); free(key_of);
    return result;
}


/* java_node_order(keys): insertion indices of distinct (x, y, facing) keys in
 * the values() order of a java.util.HashMap they were put into in order: the
 * output pass's order (capacity rule, else java_hashmap_tree_order), for
 * tests/test_hashmap_order.py. None on a tie in a tree bin. */
static PyObject *java_node_order(PyObject *self, PyObject *args) {
    PyObject *keys;
    if (!PyArg_ParseTuple(args, "O!", &PyList_Type, &keys)) return NULL;
    Py_ssize_t n = PyList_GET_SIZE(keys);
    if (n >= INT32_MAX - 1) { PyErr_SetString(PyExc_ValueError, "too many keys"); return NULL; }
    uint32_t *sp = malloc(sizeof(uint32_t) * (size_t)(n + 1));
    Order *order = malloc(sizeof(Order) * (size_t)(n + 1));
    PyObject *result = NULL;
    if (!sp || !order) { PyErr_NoMemory(); goto done; }
    for (Py_ssize_t i = 0; i < n; i++) {
        int x, y, f;
        if (!PyArg_ParseTuple(PyList_GET_ITEM(keys, i), "iii", &x, &y, &f)) goto done;
        uint32_t h = (uint32_t)(31 * (31 * (31 + (int64_t)x) + y) + f);
        sp[i] = h ^ (h >> 16);
        order[i].bucket = sp[i];
        order[i].idx = (int)i;
        order[i].jnode = 0;
    }
    uint32_t cap = 16;
    int treeified = 0;
    {
        int64_t size = 0;
        int *counts = calloc(cap, sizeof(int));
        if (!counts) { PyErr_NoMemory(); goto done; }
        for (Py_ssize_t i = 0; i < n; i++) {
            int c0 = counts[sp[i] & (cap - 1)]++;
            size++;
            int resize = 0;
            if (c0 >= 8) {
                if (cap >= 64) { treeified = 1; break; }
                resize = 1;
            }
            if (resize || size * 4 > (int64_t)cap * 3) {
                cap *= 2;
                free(counts);
                counts = calloc(cap, sizeof(int));
                if (!counts) { PyErr_NoMemory(); goto done; }
                for (Py_ssize_t j = 0; j <= i; j++) counts[sp[j] & (cap - 1)]++;
            }
        }
        free(counts);
    }
    PyObject *lst = PyList_New(n);
    if (!lst) goto done;
    if (treeified) {
        int *pm = malloc(sizeof(int) * (size_t)(n + 1));
        int r = pm ? java_hashmap_tree_order(sp, (int)n, pm) : -1;
        if (!pm) PyErr_NoMemory();
        if (r == 0)
            for (Py_ssize_t i = 0; i < n; i++) PyList_SET_ITEM(lst, i, PyLong_FromLong(pm[i]));
        free(pm);
        if (r != 0) {
            Py_DECREF(lst);
            if (r == DECLINE) { Py_INCREF(Py_None); result = Py_None; }
            goto done;
        }
    } else {
        for (Py_ssize_t i = 0; i < n; i++) order[i].bucket &= cap - 1;
        qsort(order, (size_t)n, sizeof(Order), order_cmp);
        for (Py_ssize_t i = 0; i < n; i++) PyList_SET_ITEM(lst, i, PyLong_FromLong(order[i].idx));
    }
    for (Py_ssize_t i = 0; i < n; i++)
        if (!PyList_GET_ITEM(lst, i)) { Py_DECREF(lst); goto done; }
    result = lst;
done:
    free(sp);
    free(order);
    return result;
}

static PyMethodDef methods[] = {
    {"java_node_order", java_node_order, METH_VARARGS,
     "Insertion indices of distinct (x, y, facing) keys in java.util.HashMap values() "
     "order (tree bins included; None on two keys of one hash in a tree bin)."},
    {"facing_bfs_deque", facing_bfs_deque, METH_VARARGS,
     "Compiled movement._facing_bfs_deque: (best_walk, best_run, accepted or None), "
     "or None when it declines (a path longer than MAX_PATH, a board-table entry it "
     "does not reproduce): the caller then runs the Python body."},
    {"enumerate_jump_moves", enumerate_jump_moves, METH_VARARGS,
     "Compiled landing-hex loop of movement._enumerate_jump_moves: the list of move "
     "dicts, or None when it declines (a board-table entry it does not reproduce): the "
     "caller then runs the Python body."},
    {"build_moves", build_moves, METH_VARARGS,
     "Compiled movement._build_moves_deque: the move list (the given stand-still dict "
     "first), or None when it declines (a dict, key or result of another shape): the "
     "caller then runs the Python body."},
    {NULL, NULL, 0, NULL}
};

#ifndef PATHFIND_SOURCE_HASH
#define PATHFIND_SOURCE_HASH ""
#endif
#ifndef PATHFIND_BUILD_ROOT
#define PATHFIND_BUILD_ROOT ""
#endif

static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_megamek_pathfind", NULL, -1, methods};

PyMODINIT_FUNC PyInit__megamek_pathfind(void) {
    for (int k = 0; k < N_STRINGS; k++) {
        if (!keys[k]) keys[k] = PyUnicode_InternFromString(key_names[k]);
        if (!keys[k]) return NULL;
    }
    PyObject *m = PyModule_Create(&module);
    if (m && (PyModule_AddStringConstant(m, "SOURCE_HASH", PATHFIND_SOURCE_HASH) < 0
              || PyModule_AddStringConstant(m, "BUILD_ROOT", PATHFIND_BUILD_ROOT) < 0)) {
        Py_DECREF(m);
        return NULL;
    }
    return m;
}
