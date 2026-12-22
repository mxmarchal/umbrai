"""Deterministic synthetic stress cases for projected shadows. No external models."""

from __future__ import annotations

import numpy as np
from numpy import cos, pi, sin

FAMILIES = (
    "knots",
    "basket",
    "branches",
    "chain",
    "lobed",
    "lamp",
    "spring",
    "rosette",
)
TAU = 2 * pi


def angles(n):
    return np.arange(n) * TAU / n


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-10)


def join_grid(grid, wrap):
    n, k, _ = grid.shape
    a = np.arange(n * k).reshape(n, k)
    b = np.roll(a, -1, axis=1)
    c, d = np.roll(b, -1, axis=0), np.roll(a, -1, axis=0)
    faces = np.stack([a, b, c, a, c, d], axis=-1)
    if not wrap:
        faces = faces[:-1]
    return grid.reshape(-1, 3), faces.reshape(-1, 3)


def ringpath(t, r, z):
    return np.stack(np.broadcast_arrays(cos(t) * r, sin(t) * r, z), axis=-1)


def rotate(pts, axis, t):
    p = pts.copy()
    i, j = (axis + 1) % 3, (axis + 2) % 3
    p[..., i] = pts[..., i] * cos(t) - pts[..., j] * sin(t)
    p[..., j] = pts[..., i] * sin(t) + pts[..., j] * cos(t)
    return p


class Shape:
    def __init__(self):
        self.items = []

    def tube(self, path, radius, k=8, loop=False):
        pts = np.asarray(path, dtype=float)
        tangent = (
            unit(np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0))
            if loop
            else unit(np.gradient(pts, axis=0))
        )
        # Parallel transport keeps the seam stable through nearly vertical tangents.
        base = np.eye(3)[np.argmin(abs(tangent[0]))]
        u = np.empty_like(pts)
        u[0] = unit(np.cross(tangent[0], base))
        for i in range(1, len(pts)):
            vec = u[i - 1] - tangent[i] * np.dot(u[i - 1], tangent[i])
            u[i] = vec / max(np.linalg.norm(vec), 1e-10)
        v = np.cross(tangent, u)
        theta = angles(k)[None, :]
        if loop:
            error = np.arctan2(v[-1] @ u[0], u[-1] @ u[0])
            theta = theta + error * np.arange(len(pts))[:, None] / len(pts)
        grid = pts[:, None, :] + np.asarray(radius).reshape(-1, 1, 1) * (
            u[:, None, :] * cos(theta)[..., None]
            + v[:, None, :] * sin(theta)[..., None]
        )
        verts, faces = join_grid(grid, loop)
        if not loop:
            # Cap both ends with triangle fans.
            a = np.arange(k)
            b = (a + 1) % k
            end = (len(pts) - 1) * k
            caps = np.r_[
                np.c_[b, a, np.full(k, len(verts))],
                np.c_[a + end, b + end, np.full(k, len(verts) + 1)],
            ]
            faces = np.vstack([faces, caps])
            verts = np.vstack([verts, pts[[0, -1]]])
        self.items.append((verts, faces))

    def base(self, r, h=0.095):
        self.tube([[0, 0, 0], [0, 0, h * 0.60], [0, 0, h]], [r, r, r * 0.84], k=32)

    def finish(self, rng):
        sizes = [len(x[0]) for x in self.items]
        v = np.vstack([x[0] for x in self.items])
        f = np.vstack(
            [
                x[1] + i
                for i, x in zip(np.cumsum([0, *sizes[:-1]]), self.items, strict=True)
            ]
        ).astype("<i4")
        v = rotate(v, 2, rng.uniform(-pi, pi))
        v *= rng.uniform([0.8, 0.85, 0.78], [1.22, 1.15, 1.3])
        v -= v.min(0)
        v /= np.ptp(v, axis=0).max()
        v[:, :2] -= v.max(0)[:2] / 2
        a, b, c = v[f].transpose(1, 0, 2)
        normals = np.cross(b - a, c - a)
        keep = np.linalg.norm(normals, axis=-1) > 1e-12
        f = f[keep]
        n = np.zeros_like(v)
        for j in range(3):
            np.add.at(n, f[:, j], normals[keep])
        buf = np.c_[v, unit(n), np.full_like(v, 0.65)].astype("<f4")
        if (
            len(f) > 16384
            or not np.isfinite(buf).all()
            or np.ptp(v, axis=0).min() < 0.025
        ):
            raise ValueError("Outside mesh limits")
        return buf, f


def generate(family, seed):
    rng = np.random.default_rng(222000 + seed + FAMILIES.index(family) * 10000)
    u = rng.uniform
    z = rng.integers
    obj = Shape()
    if family == "knots":
        p, q = [(2, 3), (2, 5), (3, 4), (3, 5), (3, 7), (4, 5), (4, 7)][z(7)]
        t = angles(224)
        r = u(0.26, 0.58)
        path = ringpath(p * t, 1 + r * cos(q * t), u(0.32, 0.76) * sin(q * t))
        path = rotate(path, 0, u(-1.4, 1.4))
        obj.tube(path, u(0.052, 0.15) * (1 + 0.19 * cos(z(2, 6) * t)), 10, True)
    elif family == "basket":
        n = z(7, 21)
        h = u(0.55, 1.75)
        twist = u(-1.6, 1.6)
        rad = u(0.46, 0.92)
        curve = u(-0.22, 0.26)
        gauge = u(0.018, 0.048)

        def profile(t):
            return rad + (1 - rad) * t + curve * sin(t * pi)

        for phi in angles(n):
            t = np.linspace(0, 1, 11)
            obj.tube(ringpath(phi + twist * t, profile(t), t * h + gauge), gauge, 6)
        for y in np.linspace(0, 1, z(2, 7)):
            obj.tube(
                ringpath(angles(44), profile(y), y * h + gauge), gauge * 1.08, 6, True
            )
        for phi in angles(6):
            obj.tube([[0, 0, gauge], ringpath(phi, rad, gauge)], gauge * 0.82, 6)
    elif family == "branches":
        obj.base(u(0.32, 0.57))
        height = u(1.1, 2.2)
        obj.tube([[0, 0, 0.06], [0, 0, height]], [0.072, 0.032], 10)
        for phi in angles(z(4, 10)):
            bottom = u(0.26, 0.85) * height
            length = u(0.45, 1.15)
            rise = u(0.18, 0.72)
            t = np.linspace(0, 1, 9)
            trunk = ringpath(phi + u(-0.4, 0.4) * t, length * t, bottom + rise * t**2)
            obj.tube(trunk, 0.043 - 0.024 * t, 7)
            for sign in [-1, 1]:
                origin = trunk[z(3, 7)]
                off = ringpath(
                    phi + sign * u(0.6, 1.4), u(0.18, 0.42) * t, u(0.22, 0.57) * t**1.3
                )
                obj.tube(origin + off, 0.024 - 0.013 * t, 6)
    elif family == "chain":
        a = u(0.42, 0.66)
        b = u(0.25, 0.33)
        g = u(0.044, 0.085)
        step = 2 * a - 2.4 * g
        t = angles(36)
        for j in range(z(3, 7)):
            tilt = pi / 4 + (j % 2) * pi / 2
            ring = rotate(np.c_[a * cos(t), b * sin(t), 0 * t], 0, tilt)
            obj.tube(ring + [j * step, 0, 0], g, 7, True)
    elif family == "lobed":
        n = z(3, 10)
        h = u(0.17, 0.80)
        amp = u(0.07, 0.23)
        shift = u(0, TAU)
        twist = u(-0.45, 0.45)
        theta = angles(96)
        thick = u(0.06, 0.14)
        foot = u(0.43, 0.70)
        height = h * (1 + u(0.07, 0.27) * sin(n * theta + shift))
        grid = []
        for r, y in [
            (foot, 0),
            (foot + 0.09, 0.06),
            (0.93, 0.48),
            (1.0, 1.0),
            (1 - thick, 1.0),
            (0.91 - thick, 0.48),
            (foot, 0.18),
        ]:
            angle = theta + twist * y
            grid.append(ringpath(angle, r * (1 + amp * cos(n * theta)), height * y))
        v, f = join_grid(np.stack(grid), False)
        k = len(theta)
        a = np.arange(k)
        b = (a + 1) % k
        cap = np.r_[
            np.c_[b, a, np.full(k, len(v))],
            np.c_[a + len(v) - k, b + len(v) - k, np.full(k, len(v) + 1)],
        ]
        obj.items.append(
            (np.vstack([v, [0, 0, 0], [0, 0, 0.18 * h]]), np.vstack([f, cap]))
        )
    elif family == "lamp":
        obj.base(u(0.36, 0.6))
        h = u(1.15, 2.1)
        obj.tube([[0, 0, 0.04], [0, 0, h]], [0.047, 0.025], 10)
        for phi in angles(z(2, 7)):
            start = u(0.24, 0.92) * h
            t = np.linspace(0, 1, 16)
            arch = ringpath(
                phi + u(-0.75, 0.75) * t,
                u(0.40, 1.25) * t,
                start + u(0.34, 0.88) * sin(t * pi * 0.82),
            )
            obj.tube(arch, u(0.018, 0.038), 7)
            rad = u(0.11, 0.27)
            tip = arch[-1]
            obj.tube(
                tip + np.array([[0, 0, 0.02], [0, 0, -0.09], [0, 0, -0.30]]),
                [0.045, rad * 0.6, rad],
                18,
            )
    elif family == "spring":
        turns = u(2.1, 6.9)
        t = np.linspace(0, 1, 196)
        h = u(0.40, 0.78) * turns
        radii = 1 + u(-0.36, 0.36) * sin(TAU * t) + u(-0.40, 0.40) * t
        path = ringpath(t * TAU * turns, radii, t * h)
        path[:, 0] += u(-0.6, 0.6) * t
        gauge = u(0.044, 0.16)
        obj.tube(path, gauge, 9)
        obj.tube(ringpath(angles(56), 1, 0), gauge, 9, True)
    elif family == "rosette":
        petals = z(3, 11)
        depth = u(0.08, 0.33)
        t = angles(38)
        length = u(0.41, 0.76)
        h = length * 2 + 0.31
        obj.base(0.37)
        obj.tube([[0, 0, 0.04], [0, 0, h]], 0.038)
        radius = u(0.018, 0.065)
        for phi in angles(petals):
            path = np.c_[
                length * (1 + cos(t)), depth * sin(2 * t), u(0.16, 0.39) * sin(t)
            ]
            path = rotate(path, 1, phi) + [0, 0, h]
            obj.tube(path, radius, 7, True)
    return obj.finish(rng)
