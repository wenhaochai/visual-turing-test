/* Elastic ribbon with contact and friction, driven only by forces.
 *
 * The band is a closed ribbon of NL lanes x N cross-sections of point masses joined by
 * damped springs (stretch, shear, width), with elastic bending (flatwise and edgewise) and twist in
 * a material frame per cross-section, and straightness across the width. Symplectic Euler. Contact
 * is a penalty force along the signed-distance normal; friction is Coulomb with a tangential spring
 * (stick / slip).
 * Colliders: planes, finite cylinders and convex polyhedra, either fixed or carried by a robot body
 * whose pose follows the recorded motion. Nothing else ever touches the band's state.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* true if a is a finite number of magnitude below lim. Tests the bits: -ffast-math lets the compiler assume
 * that NaN never occurs, so ordinary comparisons cannot be trusted to catch a blown-up state. */
static inline int sane(double a, double lim) {
    union { double d; uint64_t u; } c = {a};
    union { double d; uint64_t u; } m = {lim};
    return (c.u & 0x7fffffffffffffffULL) < m.u;
}

typedef struct { double x, y, z; } v3;
static inline v3 V(double x, double y, double z) { v3 r = {x, y, z}; return r; }
static inline v3 add(v3 a, v3 b) { return V(a.x + b.x, a.y + b.y, a.z + b.z); }
static inline v3 sub(v3 a, v3 b) { return V(a.x - b.x, a.y - b.y, a.z - b.z); }
static inline v3 mul(v3 a, double s) { return V(a.x * s, a.y * s, a.z * s); }
static inline double dot(v3 a, v3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline v3 cross(v3 a, v3 b) { return V(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
static inline double norm(v3 a) { return sqrt(dot(a, a)); }

enum { PLANE = 0, CYL = 1, CONVEX = 2 };

typedef struct {
    int type, body;      /* body < 0: fixed in the world */
    int first, count;    /* planes of a convex polyhedron */
    double mu;
    v3 a, u;             /* plane: point, normal; cylinder: start, unit axis */
    double len, rad;     /* cylinder */
    v3 c;                /* bounding sphere (body frame) */
    double br;
} Collider;

typedef struct { double R[9]; v3 p; } Pose;   /* row-major rotation, translation */

static inline v3 rot(const double *R, v3 a) {
    return V(R[0] * a.x + R[1] * a.y + R[2] * a.z, R[3] * a.x + R[4] * a.y + R[5] * a.z, R[6] * a.x + R[7] * a.y + R[8] * a.z);
}
static inline v3 irot(const double *R, v3 a) {
    return V(R[0] * a.x + R[3] * a.y + R[6] * a.z, R[1] * a.x + R[4] * a.y + R[7] * a.z, R[2] * a.x + R[5] * a.y + R[8] * a.z);
}

/* signed distance of point q (collider frame) and outward normal */
static double sdf(const Collider *k, const double *planes, v3 q, v3 *n) {
    if (k->type == PLANE) {
        *n = k->u;
        return dot(sub(q, k->a), k->u);
    }
    if (k->type == CYL) {
        v3 d = sub(q, k->a);
        double t = dot(d, k->u);
        v3 r = sub(d, mul(k->u, t));
        double rr = norm(r);
        double dr = rr - k->rad;
        double da = (-t > t - k->len) ? -t : t - k->len;
        v3 nr = rr > 1e-9 ? mul(r, 1.0 / rr) : V(0, 0, 1);
        v3 na = (-t > t - k->len) ? mul(k->u, -1) : k->u;
        if (dr > 0 && da > 0) {
            double l = sqrt(dr * dr + da * da);
            *n = add(mul(nr, dr / l), mul(na, da / l));
            return l;
        }
        if (dr > da) { *n = nr; return dr; }
        *n = na;
        return da;
    }
    double best = -1e9;
    const double *pl = planes + 4 * k->first;
    int bi = 0;
    for (int i = 0; i < k->count; i++) {
        double d = pl[4 * i] * q.x + pl[4 * i + 1] * q.y + pl[4 * i + 2] * q.z - pl[4 * i + 3];
        if (d > best) { best = d; bi = i; }
    }
    *n = V(pl[4 * bi], pl[4 * bi + 1], pl[4 * bi + 2]);
    return best;
}

#define MAXC 6
typedef struct {
    int i0, i1;                 /* particles carrying the sample (equal for a particle sample) */
    int ncand;
    short cand[MAXC + 2];
    short id[MAXC];             /* active friction anchors */
    v3 anchor[MAXC];
} Sample;

/* parameter vector */
enum {
    P_DT, P_MASS, P_KS, P_KSHEAR, P_KWIDTH, P_KBEND, P_KCROSS, P_CDAMP, P_KC, P_CC, P_KT, P_CT,
    P_THICK, P_GRAV, P_KEDGE, P_SELF, P_KTWIST, P_NPAR
};

/* pose of body b at time t, linear interpolation of the sampled trajectory */
static void pose_at(const double *traj, int nt, int nb, double t0, double dtt, double t, int b, Pose *P) {
    double s = (t - t0) / dtt;
    if (s < 0) s = 0;
    if (s > nt - 1.000001) s = nt - 1.000001;
    int i = (int)s;
    double f = s - i;
    const double *a = traj + 12 * ((size_t)i * nb + b), *c = a + 12 * nb;
    for (int k = 0; k < 9; k++) P->R[k] = a[k] + f * (c[k] - a[k]);
    P->p = V(a[9] + f * (c[9] - a[9]), a[10] + f * (c[10] - a[10]), a[11] + f * (c[11] - a[11]));
}

/* x0: initial positions (NL*N,3), rows lane-major: index = i*NL + j.
 * edges: springs (i, j), rest length, stiffness class (0 stretch, 1 shear, 2 width)
 * kappa0: natural second difference per particle (flatwise, edgewise); tau0: natural twist per section
 * colliders: ncol x 16 doubles
 * out_times: sorted times at which positions are written to out (nout, NL*N, 3)
 * returns 0, or 1 if the state blew up (the remaining frames then repeat the last valid one) */
int simulate(int N, int NL, const double *x0, int ne, const int *eij, const double *erest, const int *eclass,
             const double *kappa0, const double *tau0, const double *par,
             int ncol, const double *coldata, const double *planes,
             int nt, int nbody, double t0, double dtt, const double *traj,
             double tstart, int nout, const double *out_times, double *out) {
    int np = N * NL;
    double dt = par[P_DT];
    double m = par[P_MASS] / np;
    double ks = par[P_KS] / NL, ksh = par[P_KSHEAR] / NL, kw = par[P_KWIDTH];
    double kb = par[P_KBEND] / NL, kx = par[P_KCROSS], cd = par[P_CDAMP];
    double kc = par[P_KC], cc = par[P_CC], kt = par[P_KT], ct = par[P_CT];
    double rp = 0.5 * par[P_THICK], g = par[P_GRAV];
    double kself = par[P_SELF];
    double ke = par[P_KEDGE] / NL, ktw = par[P_KTWIST];
    /* The bending moment saturates at sharp folds, as it does in the real woven elastic: the departure of the second
     * difference from its natural value is limited to one segment length (about 60 degrees per segment). Without this
     * a band folded hard under tension makes the roll couples (which grow with the square of the fold) too stiff for
     * the time step. */
    double h0 = 0;
    for (int e = 0; e < ne; e++) if (eclass[e] == 0) { h0 = erest[e]; break; }
    v3 *wsec = malloc(N * sizeof(v3)), *nsec = malloc(N * sizeof(v3)), *tsec = malloc(N * sizeof(v3)), *pull = malloc(N * sizeof(v3));
    double *wlen = malloc(N * sizeof(double)), *tlen = malloc(N * sizeof(double)), *shr = malloc(N * sizeof(double));
    double *roll = malloc(N * sizeof(double));

    v3 *x = malloc(np * sizeof(v3)), *v = calloc(np, sizeof(v3)), *f = malloc(np * sizeof(v3));
    for (int i = 0; i < np; i++) x[i] = V(x0[3 * i], x0[3 * i + 1], x0[3 * i + 2]);

    Collider *col = malloc(ncol * sizeof(Collider));
    for (int c = 0; c < ncol; c++) {
        const double *d = coldata + 16 * c;
        Collider *k = col + c;
        k->type = (int)d[0]; k->body = (int)d[1]; k->first = (int)d[2]; k->count = (int)d[3]; k->mu = d[4];
        k->a = V(d[5], d[6], d[7]); k->u = V(d[8], d[9], d[10]);
        k->len = d[11]; k->rad = d[12];
        k->c = V(d[13], d[14], d[15]);
        k->br = 0;
    }
    /* bounding spheres */
    for (int c = 0; c < ncol; c++) {
        Collider *k = col + c;
        if (k->type == CONVEX) k->br = k->len;   /* radius given in len */
        if (k->type == CYL) { k->c = add(k->a, mul(k->u, 0.5 * k->len)); k->br = sqrt(0.25 * k->len * k->len + k->rad * k->rad); }
    }

    /* contact samples: particles, midpoints along the band, midpoints across it */
    int nsm = np + N * NL + N * (NL - 1);
    Sample *sm = calloc(nsm, sizeof(Sample));
    int s = 0;
    for (int i = 0; i < np; i++, s++) { sm[s].i0 = sm[s].i1 = i; }
    for (int i = 0; i < N; i++)
        for (int j = 0; j < NL; j++, s++) { sm[s].i0 = i * NL + j; sm[s].i1 = ((i + 1) % N) * NL + j; }
    for (int i = 0; i < N; i++)
        for (int j = 0; j + 1 < NL; j++, s++) { sm[s].i0 = i * NL + j; sm[s].i1 = i * NL + j + 1; }
    for (int i = 0; i < nsm; i++) for (int q = 0; q < MAXC; q++) sm[i].id[q] = -1;

    /* self-contact candidate pairs */
    int maxpair = 40 * np, npair = 0;
    int *pairs = malloc(2 * maxpair * sizeof(int));

    Pose *now = malloc(nbody * sizeof(Pose)), *nxt = malloc(nbody * sizeof(Pose));
    double t = tstart;
    int io = 0, status = 0;
    const int REFRESH = 40;
    v3 *wc = malloc(ncol * sizeof(v3));
    long step = 0;
    double h = dt;
    for (int b = 0; b < nbody; b++) pose_at(traj, nt, nbody, t0, dtt, t, b, now + b);

    while (io < nout) {
        if (t >= out_times[io] - 0.5 * h) {
            for (int i = 0; i < np; i++)
                if (!(sane(x[i].x, 3) && sane(x[i].y, 3) && sane(x[i].z, 3))) status = 1;
            if (status) goto blown;
            for (int i = 0; i < np; i++) { out[3 * ((size_t)io * np + i)] = x[i].x; out[3 * ((size_t)io * np + i) + 1] = x[i].y; out[3 * ((size_t)io * np + i) + 2] = x[i].z; }
            io++;
            continue;
        }
        for (int b = 0; b < nbody; b++) pose_at(traj, nt, nbody, t0, dtt, t + h, b, nxt + b);

        if (step % REFRESH == 0) {
            /* broad phase */
            double margin = 0.006;
            for (int c = 0; c < ncol; c++) {
                Collider *k = col + c;
                wc[c] = k->body >= 0 ? add(rot(now[k->body].R, k->c), now[k->body].p) : k->c;
            }
            for (int si = 0; si < nsm; si++) {
                Sample *S = sm + si;
                v3 p = mul(add(x[S->i0], x[S->i1]), 0.5);
                int n = 0;
                for (int c = 0; c < ncol && n < MAXC + 2; c++) {
                    Collider *k = col + c;
                    /* flat surfaces are resolved by the particles alone */
                    if (k->type == PLANE && S->i0 != S->i1) continue;
                    if (k->type != PLANE) {
                        v3 d = sub(p, wc[c]);
                        double rr = k->br + rp + margin;
                        if (dot(d, d) > rr * rr) continue;
                    }
                    v3 q = p;
                    if (k->body >= 0) q = irot(now[k->body].R, sub(p, now[k->body].p));
                    v3 nn;
                    if (sdf(k, planes, q, &nn) < rp + margin) S->cand[n++] = (short)c;
                }
                S->ncand = n;
                for (int a = 0; a < MAXC; a++) {
                    if (S->id[a] < 0) continue;
                    int found = 0;
                    for (int j = 0; j < n; j++) if (S->cand[j] == S->id[a]) found = 1;
                    if (!found) S->id[a] = -1;
                }
            }
            if (step % (REFRESH * 4) == 0 && kself > 0) {
                npair = 0;
                double reach = 2 * rp + 0.004, reach2 = reach * reach;
                for (int i = 0; i < np; i++)
                    for (int j = i + 1; j < np; j++) {
                        int ci = i / NL, cj = j / NL, dc = abs(ci - cj);
                        if (dc > N / 2) dc = N - dc;
                        if (dc <= 3) continue;
                        v3 d = sub(x[i], x[j]);
                        if (dot(d, d) < reach2 && npair < maxpair) { pairs[2 * npair] = i; pairs[2 * npair + 1] = j; npair++; }
                    }
            }
        }

        /* gravity */
        for (int i = 0; i < np; i++) f[i] = V(0, 0, -m * g);

        /* springs */
        for (int e = 0; e < ne; e++) {
            int i = eij[2 * e], j = eij[2 * e + 1];
            double k = eclass[e] == 0 ? ks : (eclass[e] == 1 ? ksh : kw);
            v3 d = sub(x[j], x[i]);
            double l = norm(d);
            v3 u = mul(d, 1.0 / (l + 1e-12));
            double fm = k * (l - erest[e]) + cd * dot(sub(v[j], v[i]), u);
            v3 ff = mul(u, fm);
            f[i] = add(f[i], ff);
            f[j] = sub(f[j], ff);
        }

        /* Bending about both cross-section axes and twist, each about its natural value. Every section has a material
         * frame: t along the band (from the outer lanes of its two neighbours), w across the width (its own outer
         * lanes, made normal to t), n = t x w. The forces are the exact gradient of the elastic energy: the second
         * differences act on the particles directly, and the frame's dependence on the positions enters through
         * roll[] (dE/d angle of w about t) and pull[] (-dE/dt). */
        for (int i = 0; i < N; i++) {
            int a = ((i + N - 1) % N) * NL, b = i * NL, c = ((i + 1) % N) * NL;
            v3 tang = sub(add(x[c], x[c + NL - 1]), add(x[a], x[a + NL - 1]));
            v3 wid = sub(x[b + NL - 1], x[b]);
            double lt = norm(tang);
            tlen[i] = lt > 1e-3 ? lt : 1e-3;
            tang = mul(tang, 1.0 / (lt + 1e-12));
            double sh = dot(wid, tang);
            wid = sub(wid, mul(tang, sh));
            double lw = norm(wid);
            wlen[i] = lw > 0.004 ? lw : 0.004;    /* bounded lever arm: a section squeezed flat must not diverge */
            wid = mul(wid, 1.0 / (lw + 1e-12));
            wsec[i] = wid;
            nsec[i] = cross(tang, wid);
            tsec[i] = tang;
            shr[i] = sh / wlen[i];
            roll[i] = 0;
            pull[i] = V(0, 0, 0);
        }
        for (int i = 0; i < N; i++) {
            int a = ((i + N - 1) % N) * NL, b = i * NL, c = ((i + 1) % N) * NL;
            v3 w = wsec[i], nr = nsec[i], tang = tsec[i];
            for (int j = 0; j < NL; j++) {
                v3 dd = add(sub(x[a + j], mul(x[b + j], 2)), x[c + j]);
                v3 dv = add(sub(v[a + j], mul(v[b + j], 2)), v[c + j]);
                double kn0 = kappa0[2 * (b + j)], kw0 = kappa0[2 * (b + j) + 1];
                double dn = fmax(-h0, fmin(h0, dot(dd, nr) - kn0)), dw = fmax(-h0, fmin(h0, dot(dd, w) - kw0));
                double en = kb * dn, ew = ke * dw;
                roll[i] += ew * dot(dd, nr) - en * dot(dd, w);
                pull[i] = add(pull[i], mul(add(mul(nr, en), mul(w, ew)), dot(dd, tang)));
                v3 ff = add(mul(nr, en + 0.15 * cd * dot(dv, nr)), mul(w, ew + 0.15 * cd * dot(dv, w)));
                f[a + j] = sub(f[a + j], ff);
                f[b + j] = add(f[b + j], mul(ff, 2));
                f[c + j] = sub(f[c + j], ff);
            }

            /* twist between this section and the next: (w2 - w1).(n1 + n2) / 2 */
            int i2 = (i + 1) % N;
            v3 w2 = wsec[i2], n2 = nsec[i2], t2 = tsec[i2];
            double tau = 0.5 * (dot(w2, nr) - dot(w, n2));
            double et = ktw * (tau - tau0[i]);
            double q = et * 0.5 * (dot(w, w2) + dot(nr, n2));
            roll[i] -= q;
            roll[i2] += q;
            pull[i] = add(pull[i], mul(sub(mul(nr, dot(w2, tang)), mul(w, dot(n2, tang))), 0.5 * et));
            pull[i2] = add(pull[i2], mul(sub(mul(w2, dot(nr, t2)), mul(n2, dot(w, t2))), 0.5 * et));

            for (int j = 1; j + 1 < NL; j++) {
                v3 dd = add(sub(x[b + j - 1], mul(x[b + j], 2)), x[b + j + 1]);
                v3 ff = mul(dd, kx);
                f[b + j - 1] = sub(f[b + j - 1], ff);
                f[b + j] = add(f[b + j], mul(ff, 2));
                f[b + j + 1] = sub(f[b + j + 1], ff);
            }
        }
        for (int i = 0; i < N; i++) {
            int a = ((i + N - 1) % N) * NL, b = i * NL, c = ((i + 1) % N) * NL;
            /* rolling the section: a couple on its outer lanes */
            v3 fr = mul(nsec[i], roll[i] / wlen[i]);
            f[b + NL - 1] = sub(f[b + NL - 1], fr);
            f[b] = add(f[b], fr);
            /* tilting the tangent turns the frame; a sheared section also rolls with it */
            v3 turn = mul(add(pull[i], mul(nsec[i], roll[i] * shr[i])), 1.0 / tlen[i]);
            f[c] = add(f[c], turn);
            f[c + NL - 1] = add(f[c + NL - 1], turn);
            f[a] = sub(f[a], turn);
            f[a + NL - 1] = sub(f[a + NL - 1], turn);
        }

        /* band against band */
        for (int q = 0; q < npair; q++) {
            int i = pairs[2 * q], j = pairs[2 * q + 1];
            v3 d = sub(x[j], x[i]);
            double l2 = dot(d, d), r = 2 * rp + 0.0008;
            if (l2 < r * r && l2 > 1e-14) {
                double l = sqrt(l2);
                v3 u = mul(d, 1.0 / l);
                double fm = kself * (r - l) - 0.5 * cd * dot(sub(v[j], v[i]), u);
                if (fm > 0) {
                    v3 ff = mul(u, fm);
                    f[i] = sub(f[i], ff);
                    f[j] = add(f[j], ff);
                }
            }
        }

        /* contact and friction */
        for (int si = 0; si < nsm; si++) {
            Sample *S = sm + si;
            if (!S->ncand) continue;
            int i0 = S->i0, i1 = S->i1;
            v3 p = mul(add(x[i0], x[i1]), 0.5), vp = mul(add(v[i0], v[i1]), 0.5);
            v3 total = V(0, 0, 0);
            /* midpoint samples weigh less where they only duplicate the particles (flat contacts) */
            double wgt = i0 == i1 ? 1.0 : 0.5;
            for (int cj = 0; cj < S->ncand; cj++) {
                int c = S->cand[cj];
                Collider *k = col + c;
                v3 q = p;
                if (k->body >= 0) q = irot(now[k->body].R, sub(p, now[k->body].p));
                v3 nl;
                double d = sdf(k, planes, q, &nl) - rp;
                int slot = -1;
                for (int a = 0; a < MAXC; a++) if (S->id[a] == c) slot = a;
                if (d >= 0) {
                    if (slot >= 0) S->id[slot] = -1;
                    continue;
                }
                v3 nw = nl, surfv = V(0, 0, 0);
                if (k->body >= 0) {
                    nw = rot(now[k->body].R, nl);
                    v3 later = add(rot(nxt[k->body].R, q), nxt[k->body].p);
                    surfv = mul(sub(later, p), 1.0 / h);
                }
                v3 rv = sub(vp, surfv);
                double vn = dot(rv, nw);
                /* jaws have their own stiffness (a.x of a convex collider): the servo squeezes hard */
                double hard = k->type == CONVEX && k->a.x > 0 ? k->a.x : 1.0;
                double fn = wgt * (-kc * hard * d - cc * vn);
                if (fn < 0) fn = 0;
                if (slot < 0) {
                    for (int a = 0; a < MAXC; a++) if (S->id[a] < 0) { slot = a; break; }
                    if (slot >= 0) { S->id[slot] = (short)c; S->anchor[slot] = q; }
                }
                v3 ft = V(0, 0, 0);
                if (slot >= 0) {
                    v3 an = S->anchor[slot];
                    if (k->body >= 0) an = add(rot(now[k->body].R, an), now[k->body].p);
                    v3 dp = sub(p, an);
                    dp = sub(dp, mul(nw, dot(dp, nw)));
                    v3 vt = sub(rv, mul(nw, vn));
                    ft = add(mul(dp, -kt * hard * wgt), mul(vt, -ct * wgt));
                    double fl = norm(ft), lim = k->mu * fn;
                    if (fl > lim) {
                        double sc = lim / (fl + 1e-12);
                        ft = mul(ft, sc);
                        /* slip: drag the anchor so that the spring carries exactly the limit */
                        v3 newan = sub(p, mul(dp, sc));
                        S->anchor[slot] = k->body >= 0 ? irot(now[k->body].R, sub(newan, now[k->body].p)) : newan;
                    }
                }
                total = add(total, add(mul(nw, fn), ft));
            }
            if (i0 == i1) f[i0] = add(f[i0], total);
            else {
                v3 half = mul(total, 0.5);
                f[i0] = add(f[i0], half);
                f[i1] = add(f[i1], half);
            }
        }

        double inv = h / m;
        for (int i = 0; i < np; i++) {
            v[i] = add(v[i], mul(f[i], inv));
            x[i] = add(x[i], mul(v[i], h));
        }
        t += h;
        step++;
        memcpy(now, nxt, nbody * sizeof(Pose));
        if (step % 500 == 0) {
            for (int i = 0; i < np; i++)
                if (!(sane(x[i].x, 3) && sane(x[i].y, 3) && sane(x[i].z, 3) && sane(dot(v[i], v[i]), 1e4))) status = 1;
            if (status) {
            blown:
                for (; io < nout; io++)
                    for (int i = 0; i < 3 * np; i++)
                        out[(size_t)io * 3 * np + i] = io ? out[(size_t)(io - 1) * 3 * np + i] : x0[i];
                break;
            }
        }
    }
    free(wsec); free(nsec); free(tsec); free(pull); free(wlen); free(tlen); free(shr); free(roll); free(wc); free(x); free(v); free(f); free(col); free(sm); free(pairs); free(now); free(nxt);
    return status;
}

/* z-buffered triangle rasteriser. tri: (n,9) = per vertex (u, v, 1/depth); id written where the triangle is nearest.
 * Pixel (x,y) is sampled at integer coordinates; grow>0 lets a triangle cover pixels up to that distance outside. */
void rasterize(int n, const double *tri, const int *id, const double *grow, int w, int h, float *zbuf, int *idbuf) {
    for (int t = 0; t < n; t++) {
        const double *a = tri + 9 * t, *b = a + 3, *c = a + 6;
        if (a[2] <= 0 || b[2] <= 0 || c[2] <= 0) continue;
        int ok = 1;                              /* skip anything non-finite or absurdly far off the image */
        for (int k = 0; k < 9; k++) ok &= sane(a[k], 1e6);
        if (!ok) continue;
        double area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        if (fabs(area) < 1e-9) continue;
        if (area < 0) { const double *s = b; b = c; c = s; area = -area; }
        double gr = grow ? grow[t] : 0;
        double xmin = fmin(a[0], fmin(b[0], c[0])) - gr, xmax = fmax(a[0], fmax(b[0], c[0])) + gr;
        double ymin = fmin(a[1], fmin(b[1], c[1])) - gr, ymax = fmax(a[1], fmax(b[1], c[1])) + gr;
        if (xmax < 0 || ymax < 0 || xmin > w - 1 || ymin > h - 1) continue;
        int x0 = xmin < 0 ? 0 : (int)ceil(xmin), x1 = xmax > w - 1 ? w - 1 : (int)floor(xmax);
        int y0 = ymin < 0 ? 0 : (int)ceil(ymin), y1 = ymax > h - 1 ? h - 1 : (int)floor(ymax);
        double l0 = hypot(c[0] - b[0], c[1] - b[1]), l1 = hypot(a[0] - c[0], a[1] - c[1]), l2 = hypot(b[0] - a[0], b[1] - a[1]);
        for (int y = y0; y <= y1; y++)
            for (int x = x0; x <= x1; x++) {
                double w0 = (c[0] - b[0]) * (y - b[1]) - (c[1] - b[1]) * (x - b[0]);
                double w1 = (a[0] - c[0]) * (y - c[1]) - (a[1] - c[1]) * (x - c[0]);
                double w2 = (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]);
                if (w0 < -gr * l0 - 1e-9 || w1 < -gr * l1 - 1e-9 || w2 < -gr * l2 - 1e-9) continue;
                double iz = (w0 * a[2] + w1 * b[2] + w2 * c[2]) / area;
                float z = (float)iz;
                if (z > zbuf[y * w + x]) { zbuf[y * w + x] = z; idbuf[y * w + x] = id[t]; }
            }
    }
}
