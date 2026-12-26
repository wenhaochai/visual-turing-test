"""Start state of the band from the first mask: centre line of the loop on the board, plus the local tilt of the ribbon."""
import numpy as np
import cv2
from scipy import ndimage
import scene


def thin(img):
    """Zhang-Suen thinning."""
    im = np.pad(img.astype(np.uint8), 1)
    while True:
        changed = False
        for step in (0, 1):
            p = [np.roll(np.roll(im, dy, 0), dx, 1) for dy, dx in
                 ((1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1))]
            n = sum(p)
            a = sum(((p[i] == 0) & (p[(i + 1) % 8] == 1)).astype(np.uint8) for i in range(8))
            p2, p4, p6, p8 = p[0], p[2], p[4], p[6]
            if step == 0:
                c = (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                c = (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            d = (im == 1) & (n >= 2) & (n <= 6) & (a == 1) & c
            if d.any():
                im[d] = 0
                changed = True
        if not changed:
            return im[1:-1, 1:-1]


def skeleton_paths(sk):
    """Longest paths through the skeleton after removing short spurs -> list of pixel chains."""
    pts = [tuple(p) for p in np.argwhere(sk)]
    S = set(pts)

    def nb(p):
        y, x = p
        out = []
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            if (y + dy, x + dx) in S:
                out.append((y + dy, x + dx))
        for dy, dx in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            if (y + dy, x + dx) in S and (y + dy, x) not in S and (y, x + dx) not in S:
                out.append((y + dy, x + dx))
        return out

    # prune spurs
    for _ in range(4):
        ends = [p for p in S if len(nb(p)) == 1]
        for e in ends:
            if e not in S:
                continue
            chain = [e]
            prev, cur = None, e
            while len(chain) < 14:
                nx = [q for q in nb(cur) if q != prev and q not in chain]
                if len(nx) != 1:
                    break
                prev, cur = cur, nx[0]
                if len(nb(cur)) >= 3:
                    for q in chain:
                        S.discard(q)
                    break
                chain.append(cur)
    return S, nb


def ring_from_mask(mask):
    """Ordered closed loop of pixel coordinates (x,y) along the band."""
    m = (mask > 0).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    keep = [k for k in range(1, n) if st[k, 4] >= 60] or [k for k in range(1, n) if st[k, 4] >= 15]
    if not keep:
        raise ValueError('band mask is empty')
    chains = []
    for k in keep:
        comp = (lab == k).astype(np.uint8)
        comp = cv2.morphologyEx(comp, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        x, y, w, h = st[k, :4]
        sub = comp[max(0, y - 2):y + h + 2, max(0, x - 2):x + w + 2]
        sk = thin(sub)
        S, nb = skeleton_paths(sk)
        off = np.array([max(0, x - 2), max(0, y - 2)])
        chains += [[np.array([p[1], p[0]]) + off for p in path] for path in _trace(S, nb)]
    if not chains:
        raise ValueError('band mask holds no usable piece of the band')
    return _close(chains)


def _bfs(S, nb, s):
    from collections import deque
    par = {s: None}
    q = deque([s])
    last = s
    while q:
        last = q.popleft()
        for v in nb(last):
            if v not in par:
                par[v] = last
                q.append(v)
    return last, par


def _path(par, e):
    out = []
    while e is not None:
        out.append(e)
        e = par[e]
    return out[::-1]


def _trace(S, nb):
    """One chain per connected skeleton: the largest cycle if there is one, else the longest path."""
    out = []
    left = set(S)
    while left:
        s = next(iter(left))
        _, par = _bfs(S, nb, s)
        comp = set(par)
        left -= comp
        if len(comp) < 12:
            continue
        # largest cycle: for each non-tree edge of a BFS tree, the cycle it closes
        best = []
        for root in sorted(comp)[::max(1, len(comp) // 6)]:
            _, par = _bfs(S, nb, root)
            depth = {}
            for v in par:          # insertion order is BFS order
                depth[v] = 0 if par[v] is None else depth[par[v]] + 1
            for a in par:
                for b in nb(a):
                    if a < b and par[a] != b and par[b] != a and depth[a] + depth[b] > len(best):
                        pa, pb = _path(par, a), _path(par, b)
                        i = 0
                        while i < min(len(pa), len(pb)) and pa[i] == pb[i]:
                            i += 1
                        cyc = pa[i - 1:] + pb[i:][::-1]
                        if len(cyc) > len(best):
                            best = cyc
        a, _ = _bfs(S, nb, next(iter(comp)))
        b, par = _bfs(S, nb, a)
        path = _path(par, b)
        if len(best) > 0.75 * len(path) and len(best) > 40:
            out.append(best + [best[0]])
        else:
            out.append(path)
    return out


def _hermite(p0, t0, p1, t1, n):
    s = np.linspace(0, 1, n)[1:-1, None]
    L = np.linalg.norm(p1 - p0) * 1.3 + 1e-9
    h00 = 2 * s**3 - 3 * s**2 + 1
    h10 = s**3 - 2 * s**2 + s
    h01 = -2 * s**3 + 3 * s**2
    h11 = s**3 - s**2
    return h00 * p0 + h10 * L * t0 + h01 * p1 + h11 * L * t1


def _tangent_out(c, at_end):
    """Unit direction leaving the chain at one end."""
    k = min(18, len(c) - 1)
    j = min(3, k - 1)
    d = (c[-1 - j] - c[-1 - k]) if at_end else (c[j] - c[k])
    return d / (np.linalg.norm(d) + 1e-9)


def _close(chains):
    """Join the chains (gaps = parts hidden by the robot) into one closed loop."""
    closed = [c for c in chains if len(c) > 40 and np.array_equal(c[0], c[-1])]
    if closed:
        c = max(closed, key=len)
        if len(c) > 0.7 * sum(len(x) for x in chains):
            return np.array(c[:-1], float)
    chains = sorted([np.array(c, float) for c in chains], key=len, reverse=True)
    # drop the ragged pixels at the ends of each open chain
    chains = [c[3:-3] if len(c) > 30 else c for c in chains]
    loop = chains.pop(0)
    while chains:
        tail = loop[-1]
        best = None
        for i, c in enumerate(chains):
            for rev in (False, True):
                d = np.linalg.norm((c[::-1] if rev else c)[0] - tail)
                if best is None or d < best[0]:
                    best = (d, i, rev)
        d, i, rev = best
        c = chains.pop(i)
        c = c[::-1] if rev else c
        gap = _hermite(loop[-1], _tangent_out(loop, True), c[0], -_tangent_out(c, False), max(3, int(d) + 2))
        loop = np.concatenate([loop, gap, c])
    d = np.linalg.norm(loop[0] - loop[-1])
    if d > 2:
        gap = _hermite(loop[-1], _tangent_out(loop, True), loop[0], -_tangent_out(loop, False), int(d) + 2)
        loop = np.concatenate([loop, gap])
    return loop


def smooth_closed(P, sigma):
    return ndimage.gaussian_filter1d(P, sigma, axis=0, mode='wrap')


def resample_closed(P, n):
    Q = np.concatenate([P, P[:1]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    t = np.arange(n) * s[-1] / n
    return np.stack([np.interp(t, s, Q[:, k]) for k in range(Q.shape[1])], 1), s[-1]


def initial_band(mask, n, width, thick, dz=0.0):
    """-> centre points (n,3), unit width vectors (n,3), loop length (m). dz: fitted height of the board above TABLE_Z."""
    loop = ring_from_mask(mask)
    loop = smooth_closed(resample_closed(loop, 400)[0], 2.5)
    table = scene.TABLE_Z + dz
    z_mid = table + 0.5 * width
    P3 = scene.backproject_z(loop, z_mid)
    P3, length = resample_closed(P3, n)
    P3 = smooth_closed(P3, 0.7)
    # local apparent width of the mask across the centre line -> how far the ribbon leans from upright
    uv, depth = scene.project(P3)
    mm = mask > 0
    tang = np.roll(uv, -1, 0) - np.roll(uv, 1, 0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True) + 1e-9
    nor = np.stack([-tang[:, 1], tang[:, 0]], 1)
    s = np.arange(-16, 16.5, 0.5)
    lean = np.zeros(n)
    for i in range(n):
        q = uv[i] + s[:, None] * nor[i]
        xi = np.clip(np.round(q[:, 0]).astype(int), 0, mm.shape[1] - 1)
        yi = np.clip(np.round(q[:, 1]).astype(int), 0, mm.shape[0] - 1)
        v = mm[yi, xi]
        c = len(s) // 2
        if not v[c - 4:c + 5].any():
            lean[i] = np.nan
            continue
        on = np.flatnonzero(v[c - 4:c + 5]) + c - 4
        j = on[np.argmin(np.abs(on - c))]
        a = b = j
        while a > 0 and v[a - 1]:
            a -= 1
        while b < len(s) - 1 and v[b + 1]:
            b += 1
        lean[i] = (b - a + 1) * 0.5 * depth[i] / scene.F          # apparent width in metres
    known = ~np.isnan(lean)
    lean = np.interp(np.arange(n), np.flatnonzero(known), lean[known], period=n) if known.any() else np.zeros(n)
    lean = smooth_closed(lean, 1.5)
    # apparent width = width * |sin(lean - view angle)| + thickness
    t3 = np.roll(P3, -1, 0) - np.roll(P3, 1, 0)
    t3 /= np.linalg.norm(t3, axis=1, keepdims=True)
    view = scene.CAM_POS - P3
    view /= np.linalg.norm(view, axis=1, keepdims=True)
    up = np.array([0, 0, 1.0])
    side = np.cross(t3, up)
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    wdir = np.zeros((n, 3))
    phis = np.linspace(-1.45, 1.45, 59)
    for i in range(n):
        cand = np.cos(phis)[:, None] * up + np.sin(phis)[:, None] * side[i]
        v = view[i] - t3[i] * np.dot(view[i], t3[i])
        app = width * np.linalg.norm(np.cross(cand, v), axis=1) + thick
        cost = ((app - lean[i]) / 0.002) ** 2 + (phis / 0.8) ** 2
        wdir[i] = cand[np.argmin(cost)]
    wdir = smooth_closed(wdir, 1.0)
    wdir -= t3 * np.sum(wdir * t3, 1, keepdims=True)
    wdir /= np.linalg.norm(wdir, axis=1, keepdims=True)
    # centre height follows the lean so the lower edge rests on the board
    P3z = table + 0.5 * thick + 0.5 * width * np.abs(wdir[:, 2])
    P3 = scene.backproject_z(scene.project(P3)[0], P3z)
    return P3, wdir, length
