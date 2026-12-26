"""camera.mp4 (the recorded camera) and novel.mp4 (a view from the side).

The scene is drawn in 3-D: table, board, screw plates and wall are textured rectangles whose textures come from the
given first frame (what the robot, band and pins hide there is filled in from the surroundings); pins, arm and band
are z-buffered meshes. Nothing but the first frame, the robot motion and the simulation result goes in."""
import os
import cv2
import numpy as np
import imageio_ffmpeg
import scene
import render
import robotmodel

SS = 2                                      # supersampling
W, H = scene.W, scene.H_IMG
LIGHT = np.array([-0.45, -0.35, 0.82])
LIGHT /= np.linalg.norm(LIGHT)
UP = np.array([0.0, 0.0, 1.0])


def _org(u, v, z):
    return scene.BOARD_ORG + u * scene.AX_U + v * scene.AX_V + z * UP


# static rectangles: origin, first axis, second axis, size along each, texel size (m)
def surfaces(dz=0.0):
    """dz: the fitted height of the board above scene.TABLE_Z, where the physics has it."""
    U, V = scene.AX_U, scene.AX_V
    out = [
        dict(name='table', o=_org(-0.65, -0.55, -0.005), a=U, b=V, size=(1.30, 1.00), res=0.0012),
        dict(name='board', o=_org(-0.145, -0.175, 0.0), a=U, b=V, size=(0.298, 0.302), res=0.0006),
        dict(name='plate', o=_org(-0.103, -0.010, 0.002), a=U, b=V, size=(0.056, 0.020), res=0.0004),
        dict(name='plate', o=_org(0.043, -0.010, 0.002), a=U, b=V, size=(0.061, 0.020), res=0.0004),
        dict(name='wall', o=_org(-0.142, scene.WALL_V, 0.0), a=U, b=UP, size=(0.296, 0.290), res=0.0006),
    ]
    for s in out:
        s['o'] = s['o'] + dz * UP
    return out


class PinholeCamera:
    """Undistorted camera for the second view."""

    def __init__(self, pos, target, f):
        self.pos = np.asarray(pos, float)
        z = target - self.pos
        z = z / np.linalg.norm(z)
        x = np.cross(z, UP)
        x /= np.linalg.norm(x)
        self.R = np.stack([x, np.cross(z, x), z])
        self.f = f

    def project(self, P):
        X = (P - self.pos) @ self.R.T
        d = np.where(X[:, 2] > 1e-3, X[:, 2], 1e-3)
        return np.stack([self.f * X[:, 0] / d + (W - 1) / 2, self.f * X[:, 1] / d + (H - 1) / 2], 1), X[:, 2]

    def rays(self, uv):
        d = np.stack([(uv[:, 0] - (W - 1) / 2) / self.f, (uv[:, 1] - (H - 1) / 2) / self.f, np.ones(len(uv))], 1)
        return d @ self.R


class RealCamera:
    pos = scene.CAM_POS
    project = staticmethod(scene.project)
    rays = staticmethod(scene.ray_dirs)


def upscaled(cam):
    def project(P):
        uv, d = cam.project(P)
        return uv * SS + (SS - 1) / 2, d
    return render.Camera(project, cam.pos)


def cast(cam, S):
    """Per supersampled pixel: nearest static rectangle, position on it, and 1/depth."""
    xs, ys = np.meshgrid(np.arange(W * SS), np.arange(H * SS))
    uv = np.stack([(xs.ravel() - (SS - 1) / 2) / SS, (ys.ravel() - (SS - 1) / 2) / SS], 1)
    d = cam.rays(uv)
    best = np.full(len(d), np.inf)
    which = np.full(len(d), -1, np.int8)
    st = np.zeros((len(d), 2), np.float32)
    for k, s in enumerate(S):
        n = np.cross(s['a'], s['b'])
        den = d @ n
        t = ((s['o'] - cam.pos) @ n) / np.where(np.abs(den) > 1e-9, den, 1e-9)
        q = cam.pos + t[:, None] * d - s['o']
        a, b = q @ s['a'], q @ s['b']
        hit = (t > 0) & (t < best) & (a >= 0) & (a <= s['size'][0]) & (b >= 0) & (b <= s['size'][1])
        best[hit], which[hit] = t[hit], k
        st[hit, 0], st[hit, 1] = a[hit], b[hit]
    iz = np.zeros(len(d), np.float32)
    ok = which >= 0
    P = cam.pos + best[ok, None] * d[ok]
    iz[ok] = 1.0 / cam.project(P)[1]
    return which.reshape(H * SS, W * SS), st.reshape(H * SS, W * SS, 2), iz.reshape(H * SS, W * SS)


def textures(S, first, dynamic):
    """Texture of each static rectangle from the first frame; texels not seen there are filled from their surroundings."""
    which, _, _ = cast(RealCamera, S)
    which = which[SS // 2::SS, SS // 2::SS]
    out = []
    for k, s in enumerate(S):
        na = max(int(round(s['size'][0] / s['res'])), 2)
        nb = max(int(round(s['size'][1] / s['res'])), 2)
        a, b = np.meshgrid((np.arange(na) + 0.5) * s['res'], (np.arange(nb) + 0.5) * s['res'])
        P = s['o'] + a.ravel()[:, None] * s['a'] + b.ravel()[:, None] * s['b']
        uv, depth = scene.project(P)
        front = (depth > 0.02) & (uv[:, 0] >= 0) & (uv[:, 0] <= W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= H - 1)
        ui = np.clip(np.round(uv), 0, [W - 1, H - 1]).astype(int)
        seen = front & (which[ui[:, 1], ui[:, 0]] == k) & ~dynamic[ui[:, 1], ui[:, 0]]
        m = uv.astype(np.float32).reshape(nb, na, 2)
        tex = cv2.remap(first, m[..., 0], m[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        seen = seen.reshape(nb, na)
        m_tex = tex.copy()
        if s['name'] == 'table':
            seen &= tex.max(2) > 90                       # wood only, no dark edges of the board
            seen = cv2.erode(seen.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        if s['name'] == 'table' and seen.any():
            tile_rows(tex, seen)
            out.append(tex)
            continue
        if s['name'] == 'plate':
            shown = seen
            clean = not_specks(tex, seen, 35)
            fill_smooth(tex, clean)
            tex[shown] = m_tex[shown]
            draw_screws(tex, shown, s, screw_colour(first, dynamic))
        else:
            fill_smooth(tex, not_specks(tex, seen, 45))
        out.append(tex)
    return out


def tile_rows(tex, seen):
    """Continue the wood grain (it runs along the rows) over texels the camera never saw, by repeating what it saw."""
    good = np.flatnonzero(seen.sum(1) > 40)
    if not len(good):
        return
    for r in range(len(tex)):
        src = r if seen[r].sum() > 40 else good[r % len(good)]
        cols = np.flatnonzero(seen[src])
        hole = np.flatnonzero(~seen[r])
        k = hole % (2 * len(cols))
        tex[r, hole] = tex[src, cols[np.minimum(k, 2 * len(cols) - 1 - k)]]


def fill_smooth(tex, seen):
    """Fill the unseen texels of a plain surface with a seamless (harmonic) continuation of the seen ones: solve on a
    coarse grid first, then refine level by level."""
    if not seen.any():
        tex[:] = (35, 33, 32)
        return
    w = seen.astype(np.float32)
    levels = [(tex.astype(np.float32) * w[..., None], w)]
    while min(levels[-1][1].shape) > 3:
        c, w = levels[-1]
        size = ((w.shape[1] + 1) // 2, (w.shape[0] + 1) // 2)
        levels.append((cv2.resize(c, size, interpolation=cv2.INTER_AREA),
                       cv2.resize(w, size, interpolation=cv2.INTER_AREA)))
    cross = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], np.float32) / 4
    f = None
    for c, w in levels[::-1]:
        known = w > 0.25
        value = c / np.maximum(w, 1e-6)[..., None]
        if f is None:
            f = np.where(known[..., None], value, np.median(tex[seen], 0).astype(np.float32))
        else:
            f = cv2.resize(f, (w.shape[1], w.shape[0]), interpolation=cv2.INTER_LINEAR)
            f = np.where(known[..., None], value, f)
        for _ in range(40):
            f = np.where(known[..., None], value, cv2.filter2D(f, -1, cross, borderType=cv2.BORDER_REPLICATE))
    tex[~seen] = np.clip(f[~seen] + 0.5, 0, 255).astype(np.uint8)


def not_specks(tex, seen, above):
    """Drop texels much brighter than the surface (screws, fibres, glints) as sources for filling."""
    if not seen.any():
        return seen
    grey = tex.astype(np.float32).mean(2)
    return seen & (grey < np.median(grey[seen]) + above)


# screw heads on the two plates, where the camera sees them (pixels)
SCREWS = np.array([[191.4, 223.3], [212.4, 223.3], [234.3, 223.9], [255.8, 223.8],
                   [411.7, 226.0], [433.4, 226.5], [455.0, 227.1], [475.9, 227.6]])


def whole_screws(dynamic):
    """A screw head partly covered in the first frame is redrawn as a whole: add its whole disc to the covered pixels."""
    out = dynamic.astype(np.uint8)
    for c in np.round(SCREWS).astype(int):
        disc = np.zeros_like(out)
        cv2.circle(disc, (int(c[0]), int(c[1])), 7, 1, -1)
        if (disc & out).any():
            out |= disc
    return out > 0


def draw_screws(tex, seen, s, colour):
    """Redraw the plate screws that something covered in the first frame."""
    z = (s['o'] - scene.BOARD_ORG) @ UP + scene.BOARD_ORG[2]
    r = int(round(0.0027 / s['res']))
    for P in scene.backproject_z(SCREWS, z):
        x, y = int((P - s['o']) @ s['a'] / s['res']), int((P - s['o']) @ s['b'] / s['res'])
        if r <= x < tex.shape[1] - r and r <= y < tex.shape[0] - r and not seen[y - r:y + r + 1, x - r:x + r + 1].all():
            cv2.circle(tex, (x, y), r, colour, -1, cv2.LINE_AA)


def screw_colour(first, dynamic):
    """Colour of the screw heads the first frame shows."""
    found = [first[y, x] for x, y in np.round(SCREWS).astype(int) if not dynamic[y, x]]
    bright = [c for c in found if c.mean() > 120]
    return np.median(bright, 0).tolist() if bright else [200.0, 195.0, 190.0]


def static_layer(cam, S, T):
    which, st, iz = cast(cam, S)
    ramp = np.linspace(0.0, 1.0, H * SS)[:, None, None]
    img = ((1 - ramp) * np.array([78.0, 70, 64]) + ramp * np.array([38.0, 34, 32])) * np.ones((1, W * SS, 1))
    img = img.astype(np.uint8)
    for k, s in enumerate(S):
        m = which == k
        if not m.any():
            continue
        coords = (st[m] / s['res'] - 0.5).astype(np.float32)
        n = len(coords)
        pad = (-n) % 1024
        c = np.concatenate([coords, np.zeros((pad, 2), np.float32)]).reshape(-1, 1024, 2)
        col = cv2.remap(T[k], c[..., 0], c[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        img[m] = col.reshape(-1, 3)[:n]
    return img, iz


def shade(cam, T, colours, gloss=0.0, ambient=0.60):
    """Flat shading of triangles T with base colours (BGR)."""
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    view = cam.pos - T.mean(1)
    view /= np.linalg.norm(view, axis=1, keepdims=True)
    n = np.where((np.sum(n * view, 1) < 0)[:, None], -n, n)
    diff = np.clip(n @ LIGHT, 0, 1)
    half = view + LIGHT
    half /= np.linalg.norm(half, axis=1, keepdims=True)
    spec = gloss * np.clip(np.sum(n * half, 1), 0, 1) ** 20
    s = (ambient + 0.55 * diff)[:, None]
    return np.clip(colours * s + 255 * spec[:, None], 0, 255).astype(np.uint8)


def draw(cam, base_img, base_iz, meshes):
    """meshes: [(triangles, per-triangle colours)] drawn over the static layer with the z-buffer."""
    img, iz = base_img.copy(), base_iz.copy()
    T = np.concatenate([m[0] for m in meshes])
    C = np.concatenate([m[1] for m in meshes])
    ids = np.zeros((H * SS, W * SS), np.int32)
    render.raster(cam, T, np.arange(1, len(T) + 1), iz, ids)
    m = ids > 0
    img[m] = C[ids[m] - 1]
    return cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)


def base_mesh(floor):
    """The fixed foot of the arm, standing on the board."""
    out = []
    for x0, x1, y0, y1, z0, z1, col in ((-0.030, 0.075, -0.050, 0.050, floor, -0.020, robotmodel.PURPLE),
                                        (0.005, 0.070, -0.030, 0.030, -0.020, 0.035, robotmodel.BLACK)):
        V = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)])
        quads = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))
        F = np.array([f for a, b, c, d in quads for f in ((a, b, c), (a, c, d))])
        out.append((V[F], np.repeat([col], len(F), 0)))
    return out


def colour_of(img, mask, default):
    return np.median(img[mask], 0) if mask.sum() > 20 else np.array(default, float)


def render_videos(src, out, motion, times, X, p):
    first = cv2.imread(os.path.join(src, 'first.png'), cv2.IMREAD_COLOR)
    band_mask = cv2.imread(os.path.join(src, 'mask_band.png'), cv2.IMREAD_GRAYSCALE) > 127
    S = surfaces(p['table_dz'])
    solids = robotmodel.solids(robotmodel.BOXES, p, robotmodel.DETAILS)

    def pose_of(i):
        k = int(round(max(times[i] + scene.DELAY, 0) / motion.step))
        return motion.traj[min(k, len(motion.traj) - 1)]

    # what in the first frame is not static background
    hsv = cv2.cvtColor(first, cv2.COLOR_BGR2HSV)
    purple = (hsv[..., 0] > 112) & (hsv[..., 0] < 145) & (hsv[..., 1] > 110) & (hsv[..., 2] > 80)
    green = (hsv[..., 0] > 55) & (hsv[..., 0] < 95) & (hsv[..., 1] > 120) & (hsv[..., 2] > 60)
    robot0 = np.zeros((H, W), np.float32)
    ids = np.zeros((H, W), np.int32)
    T0 = robotmodel.world_triangles(solids, pose_of(0))[0]
    render.raster(render.real_camera(), T0, np.ones(len(T0), int), robot0, ids)
    pin_cover = np.zeros((H, W), np.float32)
    pin_ids = np.zeros((H, W), np.int32)
    pins = render.pin_mesh(scene.seen_pins(p))          # where the pictures show them
    render.raster(render.real_camera(), pins, np.ones(len(pins), int), pin_cover, pin_ids)

    def grow(m, r):
        return cv2.dilate(m.astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0

    robot_area = grow(ids > 0, 5) | grow(purple, 3)
    dynamic = grow(robot_area, 6) | grow(band_mask, 9) | grow(pin_ids > 0, 4) | grow(green, 3)
    dynamic = whole_screws(dynamic)
    tex = textures(S, first, dynamic)
    pin_colour = colour_of(first, green, (110, 200, 40)) * 0.95
    band_colour = np.minimum(colour_of(first, band_mask, (225, 210, 200)) * 1.05, 255)

    real = RealCamera()
    target = _org(0.0, 0.0, 0.075)
    a, e = np.radians(58.0), np.radians(30.0)
    pos = target + 0.60 * (np.cos(e) * (np.sin(a) * scene.AX_U - np.cos(a) * scene.AX_V) + np.sin(e) * UP)
    novel = PinholeCamera(pos, target, 700.0)

    views = []
    for name, cam in (('camera', real), ('novel', novel)):
        big = upscaled(cam)
        img, iz = static_layer(cam, S, tex)
        if name == 'camera':
            # the real pixels wherever they show static background
            keep = cv2.resize((~dynamic).astype(np.uint8), (W * SS, H * SS), interpolation=cv2.INTER_NEAREST) > 0
            sharp = cv2.resize(first, (W * SS, H * SS), interpolation=cv2.INTER_NEAREST)
            img[keep] = sharp[keep]
        # pins never move: draw them once
        mesh = pins if name == 'camera' else render.pin_mesh(p)        # side view: where the physics has them
        static_meshes = [(mesh, shade(cam, mesh, np.repeat([pin_colour], len(mesh), 0), gloss=0.12))]
        if name == 'novel':
            static_meshes += [(t, shade(cam, t, c.astype(float))) for t, c in base_mesh(scene.TABLE_Z + p['table_dz'])]
        T = np.concatenate([m[0] for m in static_meshes])
        C = np.concatenate([m[1] for m in static_meshes])
        ids = np.zeros((H * SS, W * SS), np.int32)
        render.raster(big, T, np.arange(1, len(T) + 1), iz, ids)
        m = ids > 0
        img[m] = C[ids[m] - 1]
        if name == 'camera':
            # where the first frame shows the pin itself, use its real shading
            real_pin = cv2.resize((green & ~robot_area & ~band_mask).astype(np.uint8), (W * SS, H * SS),
                                  interpolation=cv2.INTER_NEAREST) > 0
            m &= real_pin
            img[m] = sharp[m]
        writer = imageio_ffmpeg.write_frames(os.path.join(out, name + '.mp4'), (W, H), fps=10, pix_fmt_in='bgr24',
                                             codec='libx264', quality=8, output_params=['-threads', '1'])
        writer.send(None)
        views.append((cam, big, img, iz, writer))

    for i in range(len(times)):
        TR, CR = robotmodel.world_triangles(solids, pose_of(i))
        if X is None:
            TB, CB = np.zeros((0, 3, 3)), np.zeros((0, 3))
        else:
            mid = X[i][:, 1:2]                              # drawn at the real band's width of 12 mm
            TB, rim = render.band_triangles(mid + (X[i] - mid) * (0.012 / p['width']), half=0.001)
            CB = np.where(rim[:, None] > 0, band_colour * 0.88, band_colour)
        for cam, big, img, iz, writer in views:
            meshes = [(TR, shade(cam, TR, CR.astype(float), gloss=0.08)), (TB, shade(cam, TB, CB, ambient=0.78))]
            writer.send(np.ascontiguousarray(draw(big, img, iz, meshes)))
    for view in views:
        view[-1].close()
