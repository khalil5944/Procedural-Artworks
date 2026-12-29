"""Tsukiyo (月夜) - une nuit de lune au Japon, peinte en caractères.

Pagode à cinq étages, cerisiers, mont enneigé, torii, pont, samouraï,
lanternes flottantes et reflets sur l'eau. Rendu : Python + NumPy + pygame-ce.

    python tsukiyo.py              -> écrit tsukiyo.png puis l'affiche
    python tsukiyo.py --no-show    -> écrit seulement le PNG
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import numpy as np
import pygame

# ----------------------------------------------------------------- réglages
WIDTH, HEIGHT = 1080, 1920
SEED = 1603

HORIZON = 1262.0                      # ligne d'eau
MOON_CENTER, MOON_RADIUS = (692.0, 512.0), 286.0
PAGODA_X, PAGODA_BASE = 312.0, 1226.0
TORII_X, TORII_BASE = 222.0, 1652.0

CHAR_SIZE, LINE_HEIGHT = 6.75, 0.90
CELL_SAMPLES = (3, 5)
CELL_FILL = 0.60
BRIGHTNESS = 1.24
SHARPNESS = 0.65
GLOW_TINT = 0.16
FONT_NAMES = "consolas,jetbrainsmono,dejavusansmono,menlo,couriernew,monospace"

SKY, MOON, PEAK, TEMPLE, BLOSSOM, WOOD, WATER, TORII, WARRIOR, LAMP, SPARK = range(11)
WORDS = {
    SKY: "kaze", MOON: "tsuki", PEAK: "yama", TEMPLE: "tera", BLOSSOM: "sakura",
    WOOD: "ki", WATER: "mizu", TORII: "torii", WARRIOR: "bushi", LAMP: "hikari",
    SPARK: "*+\u00b7",
}
EDGE_CHARS = "/\\|_-=()[]<>^v~'`\",.:;+*LJTYV7rjilcoxzbdpq"
LUMA = np.array([0.30, 0.59, 0.11], np.float32)
TAU = 2.0 * math.pi


# ------------------------------------------------------------------ outils
def rgb(*c) -> np.ndarray:
    return np.array(c, np.float32) / 255.0


def smoothstep(low, high, value):
    t = np.clip((value - low) / (high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def mix(a, b, t) -> np.ndarray:
    return a + (b - a) * np.asarray(t, np.float32)[..., None]


def value_noise(x, y, seed: int) -> np.ndarray:
    table = np.random.default_rng(seed).random((128, 128)).astype(np.float32)
    x, y = np.asarray(x, np.float32), np.asarray(y, np.float32)
    col, row = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = x - col, y - row
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    at = lambda i, j: table[(row + j) % 128, (col + i) % 128]
    top = at(0, 0) * (1 - fx) + at(1, 0) * fx
    bottom = at(0, 1) * (1 - fx) + at(1, 1) * fx
    return (top * (1 - fy) + bottom * fy).astype(np.float32)


def fbm(x, y, octaves: int, seed: int) -> np.ndarray:
    total, norm = 0.0, 0.0
    for i in range(octaves):
        total = total + value_noise(x * 2 ** i, y * 2 ** i, seed + i) * 0.5 ** i
        norm += 0.5 ** i
    return (total / norm).astype(np.float32)


def box_blur(image: np.ndarray, radius: int, axis: int) -> np.ndarray:
    pad = [(0, 0)] * image.ndim
    pad[axis] = (radius + 1, radius)
    total = np.cumsum(np.pad(image, pad, mode="edge"), axis=axis, dtype=np.float64)
    size, width = image.shape[axis], 2 * radius + 1
    high = np.take(total, np.arange(width, width + size), axis=axis)
    low = np.take(total, np.arange(size), axis=axis)
    return ((high - low) / width).astype(np.float32)


def soft_blur(image: np.ndarray, radius: int, passes: int = 3) -> np.ndarray:
    for _ in range(passes):
        image = box_blur(box_blur(image, radius, 0), radius, 1)
    return image


def catmull(points, per_segment: int = 40) -> np.ndarray:
    """Spline de Catmull-Rom passant par tous les points."""
    p = np.asarray(points, np.float32)
    p = np.concatenate([2 * p[:1] - p[1:2], p, 2 * p[-1:] - p[-2:-1]])
    t = np.linspace(0, 1, per_segment, endpoint=False, dtype=np.float32)[:, None]
    parts = []
    for a, b, c, d in zip(p[:-3], p[1:-2], p[2:-1], p[3:]):
        parts.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2
                            + (3 * b - a - 3 * c + d) * t ** 3))
    parts.append(p[-2:-1])
    return np.concatenate(parts).astype(np.float32)


def resample(path: np.ndarray, step: float) -> np.ndarray:
    length = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))])
    place = np.linspace(0, length[-1], max(2, math.ceil(length[-1] / step) + 1))
    return np.stack([np.interp(place, length, path[:, 0]),
                     np.interp(place, length, path[:, 1])], -1).astype(np.float32)


# ------------------------------------------------------------------ calque
class Layer:
    """Image flottante (couleur prémultipliée + alpha + matière).

    Toutes les coordonnées reçues sont exprimées en pixels 1080x1920 ;
    le calcul se fait à la résolution d'échantillonnage (facteur k).
    """

    def __init__(self, width: int, height: int):
        self.w, self.h = width, height
        self.k = width / WIDTH
        self.color = np.zeros((height, width, 3), np.float32)
        self.alpha = np.zeros((height, width), np.float32)
        self.kind = np.zeros((height, width), np.uint8)

    def window(self, left, top, right, bottom):
        """Découpe (tranches, x, y) d'un rectangle, ou None s'il est hors champ."""
        c0, c1 = max(0, int(left * self.k) - 1), min(self.w, int(right * self.k) + 2)
        r0, r1 = max(0, int(top * self.k) - 1), min(self.h, int(bottom * self.k) + 2)
        if c0 >= c1 or r0 >= r1:
            return None
        x = (np.arange(c0, c1, dtype=np.float32) + 0.5) / self.k
        y = (np.arange(r0, r1, dtype=np.float32) + 0.5) / self.k
        x, y = np.meshgrid(x, y)
        return (slice(r0, r1), slice(c0, c1)), x, y

    def over(self, where, color, alpha, kind: int) -> None:
        """Pose une couleur opaque avec la couverture alpha."""
        a = np.clip(alpha, 0, 1).astype(np.float32)
        self.color[where] = self.color[where] * (1 - a)[..., None] + color * a[..., None]
        self.alpha[where] = self.alpha[where] * (1 - a) + a
        self.kind[where] = np.where(a > 0.35, kind, self.kind[where])

    def add(self, where, light, kind: int | None = None, threshold: float = 0.12) -> None:
        """Ajoute de la lumière (halos, lueurs)."""
        self.color[where] += light
        if kind is not None:
            self.kind[where] = np.where(light.max(axis=-1) > threshold, kind, self.kind[where])

    def premultiplied(self, where, color, alpha, kind: int) -> None:
        self.color[where] = self.color[where] * (1 - alpha)[..., None] + color
        self.alpha[where] = self.alpha[where] * (1 - alpha) + alpha
        self.kind[where] = np.where(alpha > 0.35, kind, self.kind[where])

    def composite(self, other: "Layer") -> None:
        everything = (slice(None), slice(None))
        self.premultiplied(everything, other.color, other.alpha, 0)
        self.kind = np.where(other.alpha > 0.35, other.kind, self.kind)

    # -- formes --------------------------------------------------------
    def polygon(self, points, shade, kind: int, rim=None, rim_width=4.0, light=(0.7, -0.7)):
        """Polygone anticrénelé ; `shade(x, y)` donne la couleur ; liseré éclairé."""
        p = np.asarray(points, np.float32)
        box = self.window(*(p.min(0) - 2), *(p.max(0) + 2))
        if box is None:
            return
        where, x, y = box
        inside = np.zeros(x.shape, bool)
        best = np.full(x.shape, 1e9, np.float32)
        nx, ny = np.zeros_like(x), np.zeros_like(x)
        for (ax, ay), (bx, by) in zip(p, np.roll(p, -1, axis=0)):
            ex, ey = bx - ax, by - ay
            if ey != 0:
                inside ^= ((ay > y) != (by > y)) & (x < ax + (y - ay) * ex / ey)
            t = np.clip(((x - ax) * ex + (y - ay) * ey) / max(ex * ex + ey * ey, 1e-6), 0, 1)
            dx, dy = x - ax - t * ex, y - ay - t * ey
            dist = np.hypot(dx, dy)
            closer = dist < best
            best = np.where(closer, dist, best)
            nx, ny = np.where(closer, dx, nx), np.where(closer, dy, ny)
        signed = np.where(inside, best, -best)
        color = np.broadcast_to(shade(x, y), (*x.shape, 3)).astype(np.float32)
        if rim is not None:
            sign = np.where(inside, -1.0, 1.0) / np.maximum(best, 1e-3)
            facing = np.clip((nx * light[0] + ny * light[1]) * sign, 0, 1)
            edge = np.exp(-np.maximum(signed, 0) / rim_width) * (0.12 + 0.88 * facing)
            color = color + edge[..., None] * rim
        self.over(where, color, 0.5 + signed * self.k, kind)

    def stroke(self, points, widths, shade, kind: int, spline=True):
        """Trait épais effilé, traité comme un cylindre : `shade(s, v)` avec v dans [-1, 1]."""
        path = catmull(points) if spline else np.asarray(points, np.float32)
        path = resample(path, max(2.0, min(max(widths) * 0.6, 9.0)))
        radius = np.interp(np.linspace(0, 1, len(path)), np.linspace(0, 1, len(widths)), widths) / 2
        pad = radius.max() + 2
        box = self.window(*(path.min(0) - pad), *(path.max(0) + pad))
        if box is None:
            return
        where, x, y = box
        signed = np.full(x.shape, -1e9, np.float32)
        along, across = np.zeros_like(x), np.zeros_like(x)
        x0, y0 = x[0, 0], y[0, 0]
        for i in range(len(path) - 1):
            (ax, ay), (bx, by) = path[i], path[i + 1]
            r = max(radius[i], radius[i + 1]) + 2
            c0, c1 = max(0, int((min(ax, bx) - r - x0) * self.k)), int((max(ax, bx) + r - x0) * self.k) + 2
            r0, r1 = max(0, int((min(ay, by) - r - y0) * self.k)), int((max(ay, by) + r - y0) * self.k) + 2
            part = (slice(r0, max(r0, r1)), slice(c0, max(c0, c1)))
            px, py = x[part], y[part]
            if px.size == 0:
                continue
            ex, ey = bx - ax, by - ay
            t = np.clip(((px - ax) * ex + (py - ay) * ey) / max(ex * ex + ey * ey, 1e-6), 0, 1)
            dx, dy = px - ax - t * ex, py - ay - t * ey
            rad = radius[i] + (radius[i + 1] - radius[i]) * t
            sd = rad - np.hypot(dx, dy)
            better = sd > signed[part]
            signed[part] = np.where(better, sd, signed[part])
            along[part] = np.where(better, (i + t) / (len(path) - 1), along[part])
            side = (dx * ey - dy * ex) / max(math.hypot(ex, ey), 1e-6)
            across[part] = np.where(better, np.clip(side / np.maximum(rad, 0.5), -1, 1), across[part])
        self.over(where, shade(along, across), 0.5 + signed * self.k, kind)

    def glow(self, cx, cy, radius, color, power=1.0, kind: int | None = None):
        box = self.window(cx - radius * 2.6, cy - radius * 2.6, cx + radius * 2.6, cy + radius * 2.6)
        if box is None:
            return
        where, x, y = box
        d2 = ((x - cx) ** 2 + (y - cy) ** 2) / radius ** 2
        self.add(where, (np.exp(-d2) * power)[..., None] * color, kind, 0.3)


def flat(color):
    return lambda x, y: color


def cylinder(dark, pale, grain_seed=0, grain=0.0, rim=None):
    """Ombrage d'un cylindre éclairé par la droite, avec écorce optionnelle."""
    def shade(s, v):
        light = np.clip(0.42 - 0.55 * v, 0, 1) ** 1.6
        color = mix(dark, pale, light)
        if grain:
            noise = fbm(v * 3.0 + 11, s * 46.0, 3, SEED + grain_seed)
            color = color * (1 + grain * (noise - 0.5) * 2)[..., None]
        if rim is not None:
            color = color + (np.exp(-((v + 0.86) / 0.16) ** 2))[..., None] * rim
        return color.astype(np.float32)
    return shade


# ---------------------------------------------------------- surfaces 3D
class ZBuffer:
    """Nuage de points avec tampon de profondeur, suréchantillonné 2x."""

    def __init__(self, left, top, right, bottom, scale: float):
        self.left, self.top, self.scale = left, top, scale * 2
        self.w = 2 * math.ceil((right - left) * scale)
        self.h = 2 * math.ceil((bottom - top) * scale)
        self.color = np.zeros((self.w * self.h, 3), np.float32)
        self.alpha = np.zeros(self.w * self.h, np.float32)
        self.depth = np.full(self.w * self.h, -np.inf, np.float32)

    def add(self, x, y, z, color) -> None:
        col = ((x.ravel() - self.left) * self.scale).astype(np.int64)
        row = ((y.ravel() - self.top) * self.scale).astype(np.int64)
        ok = (col >= 0) & (col < self.w) & (row >= 0) & (row < self.h)
        index, z = (row * self.w + col)[ok], z.ravel()[ok].astype(np.float32)
        color = color.reshape(-1, 3)[ok]
        order = np.argsort(z, kind="stable")          # le plus proche gagne
        index, z, color = index[order], z[order], color[order]
        near = z >= self.depth[index]
        index, z, color = index[near], z[near], color[near]
        self.depth[index], self.color[index], self.alpha[index] = z, color, 1.0

    def resolve(self):
        """Renvoie (couleur prémultipliée, alpha) à l'échelle 1."""
        h, w = self.h // 2, self.w // 2
        color = self.color.reshape(h, 2, w, 2, 3).mean(axis=(1, 3))
        alpha = self.alpha.reshape(h, 2, w, 2).mean(axis=(1, 3))
        return color.astype(np.float32), alpha.astype(np.float32)


def rotation(ax: float, ay: float, az: float) -> np.ndarray:
    cx, sx, cy, sy, cz, sz = (math.cos(ax), math.sin(ax), math.cos(ay), math.sin(ay),
                              math.cos(az), math.sin(az))
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return (rz @ ry @ rx).astype(np.float32)


def lambert(points: np.ndarray, light) -> np.ndarray:
    """Éclairage diffus d'une surface paramétrique (normales par différences)."""
    normal = np.cross(np.gradient(points, axis=0), np.gradient(points, axis=1))
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-9)
    normal *= np.where(normal[..., 2:] < 0, -1.0, 1.0)
    light = np.asarray(light, np.float32) / np.linalg.norm(light)
    return np.clip(normal @ light, 0, 1).astype(np.float32)


# -------------------------------------------------------------- ciel, lune
def paint_sky(canvas: Layer) -> None:
    where, x, y = canvas.window(0, 0, WIDTH, HEIGHT)
    u, v = x / 420.0, y / 420.0
    warp = fbm(u * 1.3, v * 1.3, 4, SEED + 1)
    cloud = fbm(u * 1.4 + 1.8 * warp, v * 2.6 + 0.9 * warp, 5, SEED + 2)
    veil = smoothstep(0.40, 0.80, cloud) * smoothstep(1330, 750, y)
    lines = (0.5 + 0.5 * np.cos(TAU * 5 * cloud)) ** 6
    color = mix(rgb(22, 32, 68), rgb(66, 40, 82), smoothstep(0.3, 0.7, warp))
    light = color * (veil * (0.55 + 0.75 * lines))[..., None]
    dist = np.hypot(x - MOON_CENTER[0], y - MOON_CENTER[1])
    halo = 0.34 * np.exp(-np.maximum(dist - MOON_RADIUS, 0) / 95.0)
    ring = 0.07 * np.exp(-((dist - MOON_RADIUS * 1.55) / 16.0) ** 2)
    light += (halo * (0.7 + 0.6 * cloud) + ring)[..., None] * rgb(196, 160, 150)
    horizon = np.exp(-((y - HORIZON + 40) / 150.0) ** 2)
    light += (0.34 * horizon * (0.5 + cloud))[..., None] * rgb(108, 78, 130)
    canvas.over(where, light, np.ones_like(x), SKY)


def paint_stars(canvas: Layer) -> None:
    rng = np.random.default_rng(SEED + 3)
    for _ in range(900):
        x, y = rng.uniform(0, WIDTH), HORIZON * rng.random() ** 1.5 * 0.82
        if math.hypot(x - MOON_CENTER[0], y - MOON_CENTER[1]) < MOON_RADIUS * 1.15:
            continue
        light = rng.random() ** 3
        canvas.glow(x, y, rng.uniform(1.1, 2.0), mix(rgb(160, 186, 255), rgb(255, 226, 190), rng.random()),
                    0.25 + 1.1 * light, SPARK)


def paint_moon(canvas: Layer) -> None:
    cx, cy, r = *MOON_CENTER, MOON_RADIUS
    where, x, y = canvas.window(cx - r - 3, cy - r - 3, cx + r + 3, cy + r + 3)
    u, v = (x - cx) / r, (y - cy) / r
    dist = np.hypot(u, v)
    z = np.sqrt(np.clip(1 - dist ** 2, 0, 1))
    # coordonnées enroulées sur la sphère : les détails se tassent au bord
    su, sv = u / (0.55 + 0.45 * z), v / (0.55 + 0.45 * z)
    maria = smoothstep(0.46, 0.64, fbm(su * 2.1 + 7, sv * 2.1 + 3, 5, SEED + 4))
    grain = fbm(su * 13, sv * 13, 4, SEED + 5)
    relief = np.zeros_like(u)
    rng = np.random.default_rng(SEED + 6)
    for _ in range(95):
        a, b = rng.uniform(-0.9, 0.9, 2)
        size = 0.016 + 0.11 * rng.random() ** 3
        du, dv = (su - a) / size, (sv - b) / size
        d = np.hypot(du, dv)
        rim = np.exp(-((d - 1.0) / 0.22) ** 2)
        relief += rim * (du * 0.55 - dv * 0.65) * 0.38 - 0.10 * np.exp(-(d / 0.75) ** 4)
    lit = np.clip(0.50 + 0.50 * (0.35 * u - 0.30 * v + 0.89 * z), 0, 1)
    albedo = 1.0 - 0.36 * maria + 0.36 * (grain - 0.5) + relief
    color = mix(rgb(188, 118, 82), rgb(255, 232, 190), smoothstep(0.25, 0.95, lit))
    color = color * (albedo * (0.30 + 0.62 * lit))[..., None]
    color += (np.exp(-((dist - 0.985) / 0.022) ** 2) * 0.30)[..., None] * rgb(255, 214, 170)
    # fins nuages qui passent devant le disque
    bands = fbm(x / 190.0, y / 26.0, 4, SEED + 7)
    bands = smoothstep(0.54, 0.76, bands) * np.exp(-((y - cy - 0.45 * r) / (0.42 * r)) ** 2)
    color = mix(color, rgb(44, 34, 62), 0.86 * bands)
    canvas.over(where, color, 0.5 + (1 - dist) * r * canvas.k, MOON)


# --------------------------------------------------------------- montagnes
def paint_ridge(canvas, base, amp, scale, seed, dark, rim, mist) -> None:
    xs = np.linspace(-20, WIDTH + 20, 140, dtype=np.float32)
    crest = base - amp * (fbm(xs / scale, np.full_like(xs, seed * 0.37), 5, SEED + seed) - 0.25) * 1.9
    points = [*zip(xs, crest), (WIDTH + 20, HORIZON), (-20, HORIZON)]

    def shade(x, y):
        top = np.interp(x, xs, crest)
        ravine = fbm(x / 34.0 + (y - top) / 60.0, (y - top) / 130.0, 4, SEED + seed + 1)
        color = dark * (0.45 + 1.1 * ravine)[..., None]
        color = color + (np.exp(-(y - top) / 20.0) * 0.55)[..., None] * rim
        fog = smoothstep(HORIZON - 150, HORIZON, y) * (0.5 + fbm(x / 120.0, y / 40.0, 4, SEED + seed + 2))
        return mix(color, mist, np.clip(fog, 0, 1))

    canvas.polygon(points, shade, PEAK)


def paint_fuji(canvas: Layer) -> None:
    peak_x, peak_y = 838.0, 872.0
    left = [(470, HORIZON), (590, 1180), (690, 1070), (756, 980), (798, 884)]
    crater = [(816, 873), (832, 884), (850, 870), (872, 880)]
    right = [(896, 935), (960, 1035), (1040, 1140), (1140, 1215), (1160, HORIZON)]

    def shade(x, y):
        depth = y - peak_y
        angle = (x - peak_x) / np.maximum(depth + 90, 20)
        gully = fbm(angle * 9 + 20, depth / 210.0, 4, SEED + 20)
        sun = smoothstep(-0.6, 0.7, angle + 0.5 * (gully - 0.5))
        rock = mix(rgb(20, 24, 52), rgb(70, 58, 100), sun) * (0.6 + 0.9 * gully)[..., None]
        line = 82 + 170 * fbm(angle * 11 + 3, depth / 400.0, 4, SEED + 21) ** 2
        snow = smoothstep(line + 22, line - 8, depth)
        white = mix(rgb(88, 104, 170), rgb(232, 214, 226), sun) * (0.65 + 0.7 * gully)[..., None]
        color = mix(rock, white, snow)
        fog = smoothstep(1090, HORIZON, y) * (0.35 + fbm(x / 150.0, y / 44.0, 4, SEED + 22))
        return mix(color, rgb(54, 46, 86), np.clip(fog, 0, 1))

    canvas.polygon(left + crater + right, shade, PEAK, rgb(150, 122, 150), 3.0)


def paint_mist(canvas, y0, thickness, color, strength, seed) -> None:
    """Banc de brume horizontal, filamenteux."""
    box = canvas.window(0, y0 - 3 * thickness, WIDTH, y0 + 3 * thickness)
    where, x, y = box
    warp = fbm(x / 260.0, y / 90.0, 3, SEED + seed)
    wisps = fbm(x / 210.0 + 2 * warp, y / 34.0 + 1.5 * warp, 5, SEED + seed + 1)
    body = np.exp(-((y - y0 - 60 * (warp - 0.5)) / thickness) ** 2)
    alpha = np.clip(body * smoothstep(0.32, 0.78, wisps) * strength, 0, 0.95)
    canvas.color[where] = canvas.color[where] * (1 - alpha)[..., None] + color * alpha[..., None]


# ------------------------------------------------------------------- pins
def paint_pine(canvas, x, y, height, rng) -> None:
    canvas.stroke([(x, y), (x + 0.05 * height, y - 0.5 * height), (x - 0.02 * height, y - height)],
                  [0.07 * height, 0.012 * height], cylinder(rgb(12, 10, 14), rgb(72, 52, 50), 30, 0.4), WOOD)
    for level in range(9):
        t = level / 8
        top = y - height * (0.28 + 0.72 * t)
        span = height * 0.34 * (1 - 0.82 * t)
        for side in (-1, 1):
            tip = (x + side * span * rng.uniform(0.75, 1.15), top + span * rng.uniform(0.05, 0.25))
            xs = np.linspace(0, 1, 14)
            upper = [(x + (tip[0] - x) * s, top - 6 + (tip[1] - top) * s - 0.10 * span * math.sin(math.pi * s))
                     for s in xs]
            lower = [(x + (tip[0] - x) * s, top + (tip[1] - top) * s + (0.26 * span + 5) * (1 - s)
                      * (1.0 if i % 2 else 0.35) + 3) for i, s in enumerate(xs)]
            canvas.polygon(upper + lower[::-1], flat(rgb(13, 30, 40)), WOOD, rgb(70, 116, 122), 2.6, (0.3, -1))


def paint_hill(canvas: Layer) -> None:
    xs = np.linspace(-20, 640, 60, dtype=np.float32)
    crest = (PAGODA_BASE - 6 + 70 * smoothstep(410, 630, xs) + 26 * (fbm(xs / 45.0, xs * 0, 4, SEED + 40) - 0.5)
             - 10 * smoothstep(120, -20, xs))
    points = [*zip(xs, crest), (650, HORIZON + 14), (-20, HORIZON + 14)]

    def shade(x, y):
        rock = fbm(x / 22.0, y / 9.0, 5, SEED + 41)
        moss = fbm(x / 60.0, y / 30.0, 4, SEED + 42)
        color = mix(rgb(12, 14, 26), rgb(58, 52, 70), smoothstep(0.42, 0.72, rock))
        return mix(color, rgb(26, 50, 46), 0.6 * smoothstep(0.5, 0.7, moss))

    canvas.polygon(points, shade, PEAK, rgb(150, 126, 120), 3.0)
    rng = np.random.default_rng(SEED + 43)
    for x, size in ((46, 250), (104, 168), (528, 178), (574, 120), (16, 150)):
        paint_pine(canvas, x, float(np.interp(x, xs, crest)) + 8, size, rng)


# ------------------------------------------------------------------ pagode
def paint_pagoda(canvas: Layer) -> None:
    tiers = 5
    pad = 330
    buffer = ZBuffer(PAGODA_X - pad, 380, PAGODA_X + pad, PAGODA_BASE + 40, canvas.k)
    turn = rotation(math.radians(7), math.radians(31), 0)
    step = 0.55 / canvas.k
    light = (0.75, 0.55, 0.40)

    def project(p):
        q = p @ turn.T
        return PAGODA_X + q[..., 0], PAGODA_BASE - q[..., 1], q[..., 2], q

    def emit(points, color):
        x, y, z, _ = project(points)
        buffer.add(x, y, z, np.ascontiguousarray(color, np.float32))

    def quarter(points, side):
        return points @ rotation(0, side * math.pi / 2, 0).T

    def grid(nu, nv):
        return np.meshgrid(np.linspace(-1, 1, nu, dtype=np.float32), np.linspace(0, 1, nv, dtype=np.float32))

    def box(half, y0, y1, color_fn):
        u, v = grid(int(2 * half / step), int(max(6, (y1 - y0) / step)))
        for side in range(4):
            p = np.stack([u * half, y0 + (y1 - y0) * v, np.full_like(u, half)], -1)
            turned = quarter(p, side)
            _, _, _, q = project(turned)
            shade = 0.45 + 0.75 * lambert(q, light)
            emit(turned, color_fn(u, v, half) * shade[..., None])

    def wall(u, v, half):
        x = u * half
        color = np.broadcast_to(rgb(112, 30, 26), (*u.shape, 3)).copy()
        color *= (0.75 + 0.5 * value_noise(x / 3.0, v * 9, SEED + 50))[..., None]
        bay = np.abs(((u + 1) * 1.5) % 1.0 - 0.5)          # trois travées
        window = (bay < 0.34) & (v > 0.20) & (v < 0.74) & (np.abs(u) < 0.93)
        lattice = ((np.abs((x / 7.0) % 1.0 - 0.5) > 0.36) | (np.abs((v * 4.2) % 1.0 - 0.5) > 0.39))
        warm = mix(rgb(255, 128, 38), rgb(255, 232, 160), np.clip(1 - 2.6 * bay - 0.5 * np.abs(v - 0.45), 0, 1))
        color[window] = (warm * np.where(lattice, 0.22, 1.25)[..., None])[window]
        pillar = bay > 0.43
        color[pillar] = (rgb(188, 52, 34) * (0.7 + 0.6 * np.cos((bay - 0.47) * 24))[..., None])[pillar]
        color[(v > 0.86) & (np.abs((x / 11.0) % 1.0 - 0.5) < 0.28)] = rgb(206, 156, 92)   # consoles
        return color

    def roof(inner, outer, y_top, drop, lift):
        u, v = grid(int(2.3 * outer / step), int((outer - inner + drop) * 1.3 / step))
        half = inner + (outer - inner) * v
        height = y_top - drop * v ** 0.62 + lift * np.abs(u) ** 3.2 * v ** 1.6
        x = u * half
        ribs = np.cos(TAU * x / 13.0)
        for side in range(4):
            p = np.stack([x, height + 2.6 * np.clip(ribs, 0, 1), half], -1).astype(np.float32)
            turned = quarter(p, side)
            _, _, _, q = project(turned)
            lit = lambert(q, light)
            rows = 0.80 + 0.20 * ((v * (outer - inner) / 9.0) % 1.0)
            color = mix(rgb(12, 20, 44), rgb(72, 118, 150), lit ** 1.5) * ((0.62 + 0.48 * ribs) * rows)[..., None]
            hip = np.exp(-((1 - np.abs(u)) * half / 5.0) ** 2)
            color = color + (hip * (0.35 + 0.65 * lit))[..., None] * rgb(170, 178, 190)
            color[v > 0.955] = rgb(234, 190, 128) * 0.85         # bord de l'avant-toit
            emit(turned, color)
            # sous-face : chevrons rouges
            under = np.stack([x, height - 7 - 5 * (1 - v), half * 0.99], -1).astype(np.float32)
            rafters = np.where(np.cos(TAU * x / 15.0) > 0.1, 1.0, 0.32)
            emit(quarter(under, side), rgb(128, 42, 30) * (rafters * (0.35 + 0.65 * v))[..., None])

    def rail(half, y0):
        u, v = grid(int(2 * half / step), 26)
        bars = (np.abs((u * half / 14.0) % 1.0 - 0.5) < 0.12) | (v > 0.80) | (np.abs(v - 0.45) < 0.07)
        for side in range(4):
            p = np.stack([u * half, y0 + 20 * v, np.full_like(u, half)], -1)[bars].astype(np.float32)
            emit(quarter(p, side), np.broadcast_to(rgb(214, 74, 46), (len(p), 3)))

    # terrasse de pierre
    box(150, 0, 30, lambda u, v, h: mix(rgb(34, 34, 52), rgb(116, 104, 112),
                                        value_noise(u * h / 16 + np.floor(v * 3) * 5, v * 3, SEED + 51)))
    y = 30.0
    eaves = []
    for tier in range(tiers):
        body = 94 - 11 * tier
        height = 82 - 6 * tier
        outer = 188 - 17 * tier
        box(body, y, y + height, wall)
        rail(body + 22, y)
        top = y + height + 40
        roof(body * 0.58, outer, top, 40, 25)
        eaves.append((outer, top - 40 + 25))
        y = top - 6
    # flèche sorin : mât, anneaux, flamme
    t = np.linspace(0, 1, 500, dtype=np.float32)[:, None]
    a = np.linspace(0, TAU, 150, dtype=np.float32)[None]
    mast = 4.5 - 2.5 * t
    rings = np.where((t > 0.12) & (t < 0.74), 17 * (1 - 0.6 * t) * (np.abs((t * 14) % 1.0 - 0.5) < 0.17), 0)
    knob = 11 * np.exp(-((t - 0.90) / 0.035) ** 2) + 14 * np.exp(-((t - 0.03) / 0.05) ** 2)
    rad = np.maximum(np.maximum(mast, rings), knob)
    p = np.stack(np.broadcast_arrays(rad * np.cos(a), y + 118 * t, rad * np.sin(a)), -1).astype(np.float32)
    lit = lambert(p @ turn.T, light)
    emit(p, mix(rgb(84, 54, 30), rgb(255, 214, 128), lit))

    color, alpha = buffer.resolve()
    r0 = int(round(buffer.top * canvas.k))
    c0 = int(round(buffer.left * canvas.k))
    h, w = alpha.shape
    rs, cs = max(0, -r0), max(0, -c0)
    he, we = min(h, canvas.h - r0), min(w, canvas.w - c0)
    where = (slice(r0 + rs, r0 + he), slice(c0 + cs, c0 + we))
    canvas.premultiplied(where, color[rs:he, cs:we], alpha[rs:he, cs:we], TEMPLE)

    # lanternes suspendues aux quatre coins visibles de chaque toit
    for outer, height in eaves:
        corners = np.array([[sx * outer, height, sz * outer] for sx in (-1, 1) for sz in (-1, 1)], np.float32)
        xs, ys, zs, _ = project(corners)
        for x, y_, z in zip(xs, ys, zs):
            if z > -60:
                paint_chochin(canvas, float(x), float(y_) + 18, 8.5)


def paint_chochin(canvas, x, y, r) -> None:
    """Lanterne de papier à côtes, avec son halo."""
    canvas.glow(x, y, r * 2.8, rgb(255, 112, 36), 0.36)
    canvas.stroke([(x, y - r * 2.4), (x, y - r)], [2.0, 2.0], cylinder(rgb(70, 50, 30), rgb(190, 150, 90)),
                  WOOD, spline=False)
    angle = np.linspace(0, TAU, 28, endpoint=False)
    body = [(x + r * math.cos(a), y + 1.28 * r * math.sin(a)) for a in angle]

    def shade(px, py):
        d = np.clip(np.hypot((px - x) / r, (py - y) / (1.28 * r)), 0, 1)
        ribs = 0.80 + 0.20 * np.cos(TAU * (py - y) / max(r * 0.42, 3.2))
        return mix(rgb(255, 226, 150), rgb(206, 46, 22), smoothstep(0.15, 0.95, d)) * ribs[..., None] * 1.15

    canvas.polygon(body, shade, LAMP)
    for offset in (-1.3, 1.3):
        canvas.stroke([(x - 0.55 * r, y + offset * r), (x + 0.55 * r, y + offset * r)], [0.34 * r] * 2,
                      cylinder(rgb(20, 12, 10), rgb(120, 80, 48)), WOOD, spline=False)


# ------------------------------------------------------------------- torii
def paint_torii(canvas: Layer) -> None:
    x, base = TORII_X, TORII_BASE
    red = cylinder(rgb(58, 8, 14), rgb(255, 96, 46), 60, 0.22, rgb(255, 160, 110) * 0.4)

    def beam(x0, x1, y, thick, curve):
        s = np.linspace(-1, 1, 30)
        xs = x + (x0 + (x1 - x0) * (s + 1) / 2)
        lift = curve * np.abs(s) ** 2.6
        top = list(zip(xs, y - lift - thick / 2 - 0.25 * lift))
        low = list(zip(xs, y - lift + thick / 2))

        def shade(px, py):
            mid = y - curve * np.abs((px - x) / ((x1 - x0) / 2)) ** 2.6
            v = np.clip((py - mid) / thick + 0.5, 0, 1)
            wood = fbm(px / 60.0, py / 4.0, 4, SEED + 61)
            return mix(rgb(255, 104, 50), rgb(82, 10, 20), v) * (0.7 + 0.6 * wood)[..., None]

        canvas.polygon(top + low[::-1], shade, TORII, rgb(255, 188, 140), 2.5, (0.2, -1))

    for side in (-1, 1):
        canvas.stroke([(x + side * 118, base), (x + side * 110, base - 160), (x + side * 101, base - 318)],
                      [38, 30], red, TORII)
        canvas.stroke([(x + side * 118, base - 2), (x + side * 117, base - 42)], [52, 50],
                      cylinder(rgb(6, 6, 12), rgb(84, 78, 96)), TORII, spline=False)
    beam(-158, 158, base - 256, 22, 0)                     # nuki
    beam(-13, 13, base - 292, 54, 0)                       # plaque centrale
    beam(-176, 176, base - 320, 22, 17)                    # shimaki
    beam(-196, 196, base - 344, 25, 30)                    # kasagi
    canvas.polygon([(x - 9, base - 312), (x + 9, base - 312), (x + 9, base - 272), (x - 9, base - 272)],
                   flat(rgb(236, 190, 108)), LAMP)
    # shimenawa (corde sacrée) et bandes de papier
    rope = [(x - 108, base - 248), (x - 55, base - 224), (x, base - 215), (x + 55, base - 224), (x + 108, base - 248)]
    twist = lambda s, v: mix(rgb(96, 66, 36), rgb(236, 204, 142),
                             np.clip(0.55 + 0.45 * np.sin(150 * s + 3 * v) - 0.3 * v, 0, 1))
    canvas.stroke(rope, [7, 17, 7], twist, WOOD)
    for dx, dy in ((-58, -218), (-20, -210), (20, -210), (58, -218)):
        zig = [(x + dx, base + dy), (x + dx + 9, base + dy + 13), (x + dx - 2, base + dy + 25),
               (x + dx + 8, base + dy + 40), (x + dx - 8, base + dy + 26), (x + dx + 2, base + dy + 14)]
        canvas.polygon(zig, flat(rgb(222, 218, 232)), LAMP)


# ---------------------------------------------------------- pont, samouraï
def deck_y(x):
    return 1462.0 + 0.00052 * (np.asarray(x) - 790.0) ** 2


def paint_bridge(canvas: Layer) -> None:
    xs = np.linspace(470, 1110, 80)
    lacquer = cylinder(rgb(46, 6, 14), rgb(232, 74, 40), 70, 0.2)
    for x in (545, 660, 920, 1035):                        # piles
        canvas.stroke([(x, deck_y(x) + 20), (x, 1618)], [24, 29],
                      cylinder(rgb(10, 6, 14), rgb(118, 56, 50), 71, 0.3), TORII, spline=False)
    canvas.stroke([(545, 1570), (660, 1555)], [10, 10], lacquer, TORII, spline=False)
    canvas.stroke([(920, 1550), (1035, 1566)], [10, 10], lacquer, TORII, spline=False)
    body = [*zip(xs, deck_y(xs)), *zip(xs[::-1], deck_y(xs[::-1]) + 42)]

    def planks(x, y):
        v = np.clip((y - deck_y(x)) / 42.0, 0, 1)
        grain = 0.65 + 0.7 * fbm(x / 40.0, y / 4.0, 4, SEED + 72)
        color = mix(rgb(190, 60, 36), rgb(34, 6, 18), v) * grain[..., None]
        color[np.abs((x / 26.0) % 1.0 - 0.5) > 0.44] *= 0.45
        return color

    canvas.polygon(body, planks, TORII, rgb(255, 166, 112), 2.6, (0.1, -1))


def paint_rails(canvas: Layer, front: bool) -> None:
    offset = 26 if front else -4
    lacquer = cylinder(rgb(56, 8, 16), rgb(250, 90, 46), 73, 0.18, rgb(255, 190, 130) * 0.45)
    xs = np.linspace(485, 1100, 9)
    scale = 1.0 if front else 0.82
    for x in xs:
        foot = float(deck_y(x)) + offset
        canvas.stroke([(x, foot), (x, foot - 70 * scale)], [11 * scale] * 2, lacquer, TORII, spline=False)
        cap = foot - 76 * scale
        canvas.polygon([(x - 8, cap + 8), (x - 9, cap), (x, cap - 13 * scale), (x + 9, cap), (x + 8, cap + 8)],
                       flat(rgb(148, 108, 58)), LAMP, rgb(255, 226, 160), 3.0)
    for height, thick in ((62, 9), (34, 6)):
        line = np.linspace(470, 1110, 40)
        canvas.stroke(list(zip(line, deck_y(line) + offset - height * scale)), [thick * scale] * 2,
                      lacquer, TORII, spline=False)


def paint_samurai(canvas: Layer) -> None:
    """Samouraï de profil, tourné vers la lune : kasa, haori, hakama, sabres."""
    fx, fy, size = 722.0, float(deck_y(722.0)) + 10, 1.34
    at = lambda pts: [(fx + x * size, fy + y * size) for x, y in pts]
    rim = rgb(255, 196, 138)

    def cloth(dark, pale, folds, seed):
        def shade(x, y):
            u = (x - fx) / (60 * size) + 0.25 * (y - fy) / (130 * size) * np.sign(x - fx)
            crease = 0.5 + 0.5 * np.sin(u * folds + 2.5 * fbm(x / 30.0, y / 70.0, 3, SEED + seed))
            return mix(dark, pale, crease ** 3)
        return shade

    # ruban emporté par le vent, derrière lui
    silk = lambda s, v: mix(rgb(255, 92, 66), rgb(92, 8, 30), s) * (0.8 + 0.3 * np.sin(22 * s + 2 * v))[..., None]
    for bend, width in ((0, 13), (18, 7)):
        canvas.stroke(at([(-8, -214), (-48, -222 + bend), (-92, -200 + bend), (-132, -218 + bend),
                          (-176, -196 + 1.6 * bend)]), [width, width * 0.7, 2], silk, TORII)
    # sabres
    saya = cylinder(rgb(14, 6, 10), rgb(176, 66, 50))
    canvas.stroke(at([(18, -126), (-36, -104), (-112, -58)]), [10, 8], saya, WARRIOR)
    # hakama : deux jambes plissées, évasées par le vent
    canvas.polygon(at([(-26, -128), (24, -128), (34, -74), (52, -6), (14, -2), (2, -62), (-12, -46),
                       (-22, -3), (-72, -10), (-48, -68)]),
                   cloth(rgb(12, 12, 32), rgb(58, 62, 112), 17, 80), WARRIOR, rim, 3.4, (0.9, -0.4))
    canvas.polygon(at([(14, -3), (44, -5), (56, 5), (16, 6)]), flat(rgb(30, 20, 22)), WARRIOR, rim, 2.0)
    canvas.polygon(at([(-60, -11), (-32, -7), (-24, 3), (-64, 2)]), flat(rgb(30, 20, 22)), WARRIOR, rim, 2.0)
    # haori et manches amples
    canvas.polygon(at([(-12, -214), (16, -212), (28, -188), (32, -124), (22, -116), (-28, -118),
                       (-46, -102), (-38, -150), (-30, -196)]),
                   cloth(rgb(20, 14, 38), rgb(96, 46, 92), 12, 81), WARRIOR, rim, 3.6, (0.9, -0.45))
    canvas.polygon(at([(-6, -198), (16, -186), (36, -152), (48, -140), (38, -130), (20, -138),
                       (4, -104), (-22, -112), (-18, -170)]),
                   cloth(rgb(26, 16, 44), rgb(112, 54, 100), 15, 82), WARRIOR, rim, 3.2, (0.8, -0.6))
    canvas.polygon(at([(-30, -130), (30, -132), (30, -116), (-30, -114)]),
                   flat(rgb(150, 34, 36)), WARRIOR, rim, 2.2)                     # obi
    canvas.stroke(at([(30, -122), (66, -141)]), [9, 8], lambda s, v: mix(
        rgb(30, 20, 30), rgb(214, 176, 120), (np.sin(48 * s + 4 * np.abs(v)) > 0.25) * 0.8), WARRIOR, spline=False)
    canvas.stroke(at([(28, -115), (33, -131)]), [5, 5], cylinder(rgb(90, 60, 20), rgb(255, 214, 120)),
                  LAMP, spline=False)
    canvas.stroke(at([(38, -141), (48, -135)]), [11, 9], cylinder(rgb(84, 46, 40), rgb(232, 166, 128)),
                  WARRIOR, spline=False)
    # tête puis chapeau conique
    head = [(2 + 15 * math.cos(a), -228 + 17 * math.sin(a)) for a in np.linspace(0, TAU, 20, endpoint=False)]
    canvas.polygon(at(head), flat(rgb(42, 26, 34)), WARRIOR, rim, 3.0)

    def straw(x, y):
        angle = np.arctan2(x - (fx + 3 * size), y - (fy - 274 * size))
        weave = 0.75 + 0.25 * np.sin(angle * 46) + 0.25 * fbm(x / 6.0, y / 3.0, 3, SEED + 83)
        rings = 0.85 + 0.15 * np.sin((y - fy) / 2.0)
        return mix(rgb(48, 32, 28), rgb(206, 152, 90), smoothstep(-1.1, 1.1, angle)) * (weave * rings)[..., None]

    canvas.polygon(at([(3, -270), (30, -248), (59, -231), (40, -226), (3, -223), (-34, -227), (-55, -233),
                       (-24, -249)]), straw, WARRIOR, rim, 2.6, (0.6, -0.8))


# ----------------------------------------------------------------- cerisier
def petal_points(length, spin, matrix, lift, rng, rows=64, cols=56):
    """Pétale paramétrique : largeur en goutte, échancrure, forme en coupe."""
    s, v = np.meshgrid(np.linspace(0, 1, rows, dtype=np.float32), np.linspace(-1, 1, cols, dtype=np.float32),
                       indexing="ij")
    notch = 1 - 0.17 * np.exp(-(v / 0.20) ** 2) - 0.14 * np.abs(v) ** 3
    out = 0.06 + length * s * notch
    half = 0.47 * length * np.sin(math.pi * np.clip(s * 0.86 + 0.02, 0, 1)) ** 0.75 * smoothstep(0.0, 0.22, s) ** 0.6
    wobble = rng.uniform(0, TAU)
    z = lift * s ** 1.6 + 0.20 * half * v ** 2 + 0.035 * np.sin(5 * v + wobble) * s
    c, sn = math.cos(spin), math.sin(spin)
    p = np.stack([out * c - half * v * sn, out * sn + half * v * c, z], -1).astype(np.float32)
    return s, v, p @ matrix.T


def petal_color(s, v, p, tone, rng):
    lit = 0.34 + 0.80 * lambert(p, (0.45, -0.55, 0.70))
    veins = value_noise(v * 11 + rng.uniform(0, 50), s * 2.2, SEED + 90)
    deep, mid, pale = tone
    color = mix(deep, mid, smoothstep(0.05, 0.50, s))
    color = mix(color, pale, smoothstep(0.45, 1.0, s))
    color = color * (lit * (0.84 + 0.34 * veins))[..., None]
    rim = np.exp(-((1 - np.abs(v)) / 0.10) ** 2) * smoothstep(0.3, 0.8, s)
    return np.clip(color + (0.28 * rim)[..., None] * rgb(255, 240, 244), 0, 1.3)


TONES = (
    (rgb(186, 28, 88), rgb(250, 134, 172), rgb(255, 222, 234)),
    (rgb(160, 24, 74), rgb(236, 96, 142), rgb(255, 184, 208)),
    (rgb(206, 68, 110), rgb(255, 178, 200), rgb(255, 242, 244)),
)


def make_flower(rng, size: int = 96, petals: int = 5):
    """Fleur 3D pré-calculée (image prémultipliée RGB + alpha)."""
    buffer = ZBuffer(-1.15, -1.15, 1.15, 1.15, size / 2.3)
    if petals == 1:
        matrix = rotation(rng.uniform(-1.1, 1.1), rng.uniform(-1.1, 1.1), rng.uniform(0, TAU))
    else:
        matrix = rotation(rng.uniform(-0.85, 0.85), rng.uniform(-0.85, 0.85), 0)
    spin = rng.uniform(0, TAU)
    tone = TONES[rng.integers(0, 3)]
    for i in range(petals):
        s, v, p = petal_points(1.0, spin + TAU * i / 5 + rng.uniform(-0.08, 0.08), matrix,
                               rng.uniform(0.12, 0.36), rng, 110, 96)
        if petals == 1:
            p = p - p.mean(axis=(0, 1))
            p *= 1.6
        buffer.add(p[..., 0], p[..., 1], p[..., 2], petal_color(s, v, p, tone, rng))
    if petals > 1:                                        # étamines
        for _ in range(26):
            angle, reach = rng.uniform(0, TAU), rng.uniform(0.18, 0.44)
            t = np.linspace(0, 1, 90, dtype=np.float32)
            p = np.stack([reach * t * math.cos(angle), reach * t * math.sin(angle), 0.16 + 0.42 * t], -1) @ matrix.T
            buffer.add(p[:, 0], p[:, 1], p[:, 2], mix(rgb(160, 20, 66), rgb(255, 150, 170), t))
            a, r = np.meshgrid(np.linspace(0, TAU, 18), np.linspace(0, 0.036, 6))
            head = np.stack([r * np.cos(a), r * np.sin(a), np.full_like(r, 0.02)], -1) + p[-1]
            head = head.astype(np.float32)
            buffer.add(head[..., 0], head[..., 1], head[..., 2], np.broadcast_to(rgb(255, 214, 110), head.shape))
    color, alpha = buffer.resolve()
    levels = [np.concatenate([color, alpha[..., None]], -1)]
    while levels[-1].shape[0] >= 16 and levels[-1].shape[0] % 2 == 0:
        a = levels[-1]
        n = a.shape[0] // 2
        levels.append(a.reshape(n, 2, n, 2, 4).mean(axis=(1, 3)))
    return levels


def stamp(canvas: Layer, levels, x, y, radius, light=1.0, fade=1.0, soft=0, haze=None):
    """Dépose un sprite de rayon donné (interpolation bilinéaire, flou optionnel)."""
    diameter = 2.3 * radius * canvas.k
    size = max(3, int(round(diameter)))
    level = levels[0]
    for candidate in levels:
        if candidate.shape[0] >= size:
            level = candidate
    n = level.shape[0]
    place = np.clip((np.arange(size) + 0.5) * n / size - 0.5, 0, n - 1.001)
    low = place.astype(np.int64)
    f = (place - low).astype(np.float32)
    top = level[low][:, low] * (1 - f)[None, :, None] + level[low][:, low + 1] * f[None, :, None]
    bottom = level[low + 1][:, low] * (1 - f)[None, :, None] + level[low + 1][:, low + 1] * f[None, :, None]
    image = top * (1 - f)[:, None, None] + bottom * f[:, None, None]
    if soft:
        image = soft_blur(np.pad(image, ((2 * soft,) * 2, (2 * soft,) * 2, (0, 0))), soft, 2)
    h, w = image.shape[:2]
    r0, c0 = int(round(y * canvas.k - h / 2)), int(round(x * canvas.k - w / 2))
    rs, cs = max(0, -r0), max(0, -c0)
    re, ce = min(h, canvas.h - r0), min(w, canvas.w - c0)
    if rs >= re or cs >= ce:
        return
    part = image[rs:re, cs:ce]
    color, alpha = part[..., :3] * light, part[..., 3]
    if haze is not None:
        color = color * 0.6 + haze * alpha[..., None] * 0.4
    where = (slice(r0 + rs, r0 + re), slice(c0 + cs, c0 + ce))
    canvas.premultiplied(where, color * fade, alpha * fade, BLOSSOM)


BARK = cylinder(rgb(16, 8, 14), rgb(128, 78, 74), 95, 0.55, rgb(255, 170, 150) * 0.42)


def grow_branch(canvas, rng, sprites, points, width, density=1.0, size=1.0):
    """Branche maîtresse, rameaux aléatoires puis grappes de fleurs."""
    main = catmull(points)
    twigs, anchors = [], []
    count = int(len(points) * 3)
    for i in range(count):
        t = 0.12 + 0.88 * (i + rng.random()) / count
        index = min(len(main) - 2, int(t * (len(main) - 1)))
        start = main[index]
        ahead = main[index + 1] - start
        heading = math.atan2(ahead[1], ahead[0]) + rng.choice((-1, 1)) * rng.uniform(0.45, 1.25)
        path = [start]
        length = rng.uniform(55, 135) * size * (1.15 - 0.45 * t)
        for _ in range(4):
            heading += rng.uniform(-0.45, 0.45)
            path.append(path[-1] + length / 4 * np.array([math.cos(heading), math.sin(heading) + 0.12]))
        twigs.append((path, width * (0.42 - 0.22 * t)))
        anchors += [(p, 1.0) for p in path[2:]]
    anchors += [(main[int(t * (len(main) - 1))], 0.8) for t in np.linspace(0.3, 1.0, int(8 * len(points) / 2))]

    def cluster(anchor, amount, spread, back):
        for _ in range(amount):
            dx, dy = rng.normal(0, spread, 2)
            radius = rng.uniform(11, 22) * size * (0.78 if back else 1.0)
            sprite = sprites[rng.integers(0, len(sprites))]
            if back:
                stamp(canvas, sprite, anchor[0] + dx, anchor[1] + dy, radius, 0.42, 0.92, 1, rgb(72, 44, 100))
            else:
                light = rng.uniform(0.72, 1.14)
                stamp(canvas, sprite, anchor[0] + dx, anchor[1] + dy, radius, light)

    for anchor, weight in anchors:                        # fleurs du fond
        cluster(anchor, int(rng.integers(2, 6) * density * weight), 24 * size, True)
    for path, thick in twigs:
        canvas.stroke(path, [max(3.0, thick), 2.2], BARK, WOOD)
    canvas.stroke(points, [width, width * 0.62, width * 0.34, 4], BARK, WOOD)
    for anchor, weight in anchors:                        # fleurs de devant
        if rng.random() < 0.82:
            canvas.glow(anchor[0], anchor[1], 24 * size, rgb(150, 34, 86), 0.10)
            cluster(anchor, int(rng.integers(3, 8) * density * weight), 14 * size, False)


def paint_sakura(canvas: Layer, sprites) -> None:
    rng = np.random.default_rng(SEED + 100)
    grow_branch(canvas, rng, sprites,
                [(-60, 318), (90, 262), (206, 190), (340, 172), (452, 112), (590, 118)], 56, 1.05, 1.08)
    grow_branch(canvas, rng, sprites, [(-40, 290), (62, 352), (92, 462), (60, 560), (96, 660)], 30, 0.85, 0.9)
    grow_branch(canvas, rng, sprites, [(1140, 96), (1020, 160), (948, 158), (866, 226), (826, 250)], 30, 0.9, 0.95)
    grow_branch(canvas, rng, sprites,
                [(1150, 842), (1040, 884), (978, 968), (900, 990), (852, 1058)], 38, 0.95, 0.95)
    for x, y, r in ((236, 248, 17), (968, 1060, 18), (500, 190, 14)):
        paint_chochin(canvas, x, y + 38, r)
        canvas.stroke([(x, y - 34), (x, y + 6)], [2, 2], cylinder(rgb(70, 50, 40), rgb(200, 160, 120)),
                      WOOD, spline=False)


def paint_petals(canvas: Layer, petals) -> None:
    """Pétales emportés le long d'une spirale de vent."""
    rng = np.random.default_rng(SEED + 110)
    for i in range(300):
        t = rng.random()
        x = 40 + 1000 * t + rng.normal(0, 130)
        y = 260 + 1420 * t ** 1.35 + 150 * math.sin(6.5 * t) + rng.normal(0, 150)
        near = rng.random() ** 2.4
        stamp(canvas, petals[rng.integers(0, len(petals))], x, y, 5 + 13 * near, 0.55 + 0.65 * near,
              0.75 + 0.25 * near)
    for x, y, r in ((1052, 1782, 74), (988, 1884, 52), (30, 1500, 46), (1062, 1286, 34), (26, 820, 30)):
        stamp(canvas, petals[rng.integers(0, len(petals))], x, y, r, 0.72, 0.82, 4)


# --------------------------------------------------------------------- eau
def reflect(canvas: Layer, source: Layer, line: float, depth: float, strength: float) -> None:
    """Reflet ondulant de `source` sous la ligne d'eau `line`."""
    box = canvas.window(0, line, WIDTH, min(HEIGHT, line + depth))
    where, x, y = box
    d = np.maximum(y - line, 0)
    swell = fbm(x / 95.0, y / 9.0, 3, SEED + 120) - 0.5
    ripple = np.sin(y / (3.0 + d / 70.0) + 7 * fbm(x / 150.0, y / 30.0, 3, SEED + 121))
    sx = x + (2.0 + d * 0.055) * ripple + 36 * swell * smoothstep(0, 180, d)
    sy = line - d * 1.02 + 5 * ripple + 20 * swell
    col = np.clip((sx * canvas.k).astype(np.int64), 0, canvas.w - 1)
    row = np.clip((sy * canvas.k).astype(np.int64), 0, canvas.h - 1)
    broken = 0.62 + 0.38 * smoothstep(-0.5, 0.6, ripple)
    fade = strength * (1 - 0.65 * smoothstep(0, depth, d)) * broken * smoothstep(depth, depth * 0.7, d)
    color = source.color[row, col] * np.array([0.80, 0.86, 1.04], np.float32)
    alpha = source.alpha[row, col] * fade
    canvas.color[where] = canvas.color[where] * (1 - alpha)[..., None] + color * fade[..., None]
    canvas.kind[where] = np.where(alpha > 0.10, WATER, canvas.kind[where])


def paint_water(canvas: Layer, land: Layer) -> None:
    box = canvas.window(0, HORIZON, WIDTH, HEIGHT)
    where, x, y = box
    d = y - HORIZON
    scale = 1.0 / (1.0 + d / 210.0)                        # perspective
    wave = fbm(x * scale / 40.0 + 9, (d * scale) / 3.2, 4, SEED + 122)
    crest = smoothstep(0.55, 0.80, wave)
    color = mix(rgb(10, 16, 40), rgb(2, 4, 12), smoothstep(0, 620, d))
    color = color + (crest * 0.30 * (1 - 0.6 * smoothstep(0, 620, d)))[..., None] * rgb(92, 118, 190)
    canvas.over(where, color, smoothstep(-1.0, 3.0, d), WATER)
    reflect(canvas, land, HORIZON, 560, 0.62)
    # chemin de lune scintillant
    spread = 46 + d * 0.30
    path = np.exp(-((x - MOON_CENTER[0] - 34 * (wave - 0.5)) / spread) ** 2)
    glint = smoothstep(0.54, 0.74, fbm(x / 26.0, d / (3.4 + d / 90.0), 4, SEED + 123))
    shine = path * glint * (1.6 - 1.0 * smoothstep(0, 660, d)) * smoothstep(0, 8, d)
    canvas.add(where, shine[..., None] * rgb(255, 208, 150), WATER)
    edge = np.exp(-(d / 2.5) ** 2) * (0.25 + 0.5 * fbm(x / 60.0, x * 0, 3, SEED + 124))
    canvas.add(where, edge[..., None] * rgb(150, 140, 190))


def paint_floating_lanterns(canvas: Layer) -> None:
    """Tôrô nagashi : lanternes à la dérive, avec reflet et anneaux."""
    spots = [(560, 1318, 9), (634, 1345, 11), (436, 1372, 13), (428, 1668, 27), (566, 1706, 36),
             (792, 1672, 25), (70, 1748, 21), (940, 1770, 31), (704, 1828, 42), (318, 1760, 17),
             (866, 1352, 8), (490, 1460, 12), (1000, 1662, 17), (452, 1868, 24)]
    rng = np.random.default_rng(SEED + 130)
    for x, y, s in sorted(spots, key=lambda item: item[1]):
        canvas.glow(x, y - s * 0.9, s * 2.4, rgb(255, 122, 40), 0.30)
        box = canvas.window(x - 2.6 * s, y, x + 2.6 * s, y + 5.5 * s)
        if box is not None:                                # reflet en traits brisés
            where, px, py = box
            d = (py - y) / s
            wob = 0.24 * s * np.sin(py / 3.1 + x)
            streak = np.exp(-((px - x - wob) / (s * (0.65 + 0.12 * d))) ** 2) * np.exp(-d / 2.2)
            streak *= smoothstep(-0.35, 0.45, np.sin(py / 2.4 + 3 * np.sin(px / 17.0)))
            canvas.add(where, (0.95 * streak)[..., None] * rgb(255, 146, 58), LAMP)
            ring = np.hypot((px - x) / 2.0, (py - y) * 2.4) / s
            waves = (0.5 + 0.5 * np.cos(TAU * ring * 1.6)) ** 6 * np.exp(-((ring - 1.0) / 0.6) ** 2)
            canvas.add(where, (0.20 * waves)[..., None] * rgb(255, 170, 120))
        canvas.polygon([(x - 1.15 * s, y - 0.12 * s), (x, y - 0.45 * s), (x + 1.15 * s, y - 0.12 * s),
                        (x, y + 0.26 * s)], flat(rgb(52, 26, 20)), WOOD, rgb(255, 170, 90), 2.5, (0, -1))
        tilt = rng.uniform(-0.09, 0.09) * s
        front = [(x - 0.72 * s + tilt, y - 1.62 * s), (x + 0.20 * s + tilt, y - 1.48 * s),
                 (x + 0.20 * s, y - 0.10 * s), (x - 0.70 * s, y - 0.26 * s)]
        side = [front[1], (x + 0.76 * s + tilt, y - 1.62 * s), (x + 0.74 * s, y - 0.28 * s), front[2]]
        for face, power in ((front, 1.20), (side, 0.72)):
            mx, my = np.mean(face, axis=0)

            def paper(px, py, mx=mx, my=my, power=power, s=s):
                d = np.hypot((px - mx) / (0.6 * s), (py - my) / (0.9 * s))
                fiber = 0.85 + 0.3 * fbm(px / 5.0, py / 9.0, 3, SEED + 131)
                return mix(rgb(255, 232, 164), rgb(226, 74, 26), smoothstep(0.1, 1.25, d)) * (power * fiber)[..., None]

            canvas.polygon(face, paper, LAMP, rgb(90, 30, 12) * -1.0, 1.6)
        for a, b in ((front[0], front[3]), (front[1], front[2]), (side[1], side[2]),
                     (front[0], front[1]), (front[1], side[1])):
            canvas.stroke([a, b], [max(1.8, 0.09 * s)] * 2, cylinder(rgb(24, 10, 8), rgb(130, 66, 36)),
                          WOOD, spline=False)


# ------------------------------------------------------------ particules
def paint_wind(canvas: Layer) -> None:
    """Rubans de vent : faisceaux de fils lumineux torsadés."""
    rng = np.random.default_rng(SEED + 140)
    ribbons = (
        ([(-40, 760), (150, 690), (300, 752), (500, 668), (640, 720), (560, 800), (505, 735)], (255, 150, 186)),
        ([(1120, 640), (990, 720), (860, 690), (800, 610), (860, 560), (905, 615)], (255, 204, 130)),
        ([(1110, 1180), (940, 1112), (760, 1185), (560, 1118), (380, 1190), (240, 1120)], (150, 182, 255)),
        ([(-30, 1360), (90, 1430), (260, 1372), (420, 1508), (610, 1590), (850, 1650), (1120, 1540)],
         (255, 158, 190)),
    )
    acc = np.zeros((canvas.h, canvas.w, 3), np.float64)
    for points, tone in ribbons:
        path = resample(catmull(points, 80), 0.8 / canvas.k)
        along = np.gradient(path, axis=0)
        along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-6)
        normal = np.stack([-along[:, 1], along[:, 0]], -1)
        u = np.linspace(0, 1, len(path), dtype=np.float32)
        arch = np.clip(np.sin(math.pi * u), 0, None)        # évite sin(pi) < 0 en float32
        for strand in range(7):
            phase, spread = rng.uniform(0, TAU), rng.uniform(4, 22)
            offset = spread * np.sin(TAU * (rng.uniform(0.8, 2.2) * u) + phase) * arch ** 0.5
            p = (path + normal * offset[:, None]) * canvas.k
            power = (0.75 if strand == 0 else rng.uniform(0.12, 0.4)) * arch ** 1.4
            power *= 0.45 + 0.9 * (0.5 + 0.5 * np.cos(TAU * (2.3 * u + phase / TAU))) ** 3
            col, row = np.floor(p[:, 0]).astype(np.int64), np.floor(p[:, 1]).astype(np.int64)
            ok = (col >= 0) & (col < canvas.w) & (row >= 0) & (row < canvas.h)
            np.add.at(acc, (row[ok], col[ok]), power[ok, None] * rgb(*tone))
    light = acc.astype(np.float32)
    canvas.color += light + 0.8 * soft_blur(light, 3)
    canvas.kind = np.where(light.max(axis=2) > 0.2, SKY, canvas.kind)


def paint_fireflies(canvas: Layer) -> None:
    rng = np.random.default_rng(SEED + 150)
    for _ in range(95):
        x, y = rng.uniform(20, 1060), rng.triangular(760, 1300, 1880)
        power = rng.uniform(0.3, 1.0)
        tone = rgb(208, 255, 130) if rng.random() < 0.55 else rgb(255, 196, 92)
        canvas.glow(x, y, 9 + 9 * power, tone, 0.14 * power)
        canvas.glow(x, y, 2.2 + 1.6 * power, tone, 1.3 * power, SPARK)
    for _ in range(34):                                   # étoiles à quatre branches
        x, y, arm = rng.uniform(30, 1050), rng.uniform(40, 1180), rng.uniform(5, 15)
        if math.hypot(x - MOON_CENTER[0], y - MOON_CENTER[1]) < MOON_RADIUS * 1.08:
            continue
        where, px, py = canvas.window(x - 2 * arm, y - 2 * arm, x + 2 * arm, y + 2 * arm)
        dx, dy = px - x, py - y
        star = (np.exp(-(dy / 1.2) ** 2 - (dx / (0.7 * arm)) ** 2)
                + np.exp(-(dx / 1.2) ** 2 - (dy / (0.7 * arm)) ** 2))
        canvas.add(where, (star * rng.uniform(0.6, 1.1))[..., None] * rgb(255, 236, 220), SPARK, 0.3)


# ---------------------------------------------------------------- la scène
def render_scene(width: int, height: int, verbose: bool = True):
    """Compose tous les plans, du plus lointain au plus proche."""
    say = (lambda text: print("  -", text, flush=True)) if verbose else (lambda text: None)
    canvas = Layer(width, height)

    say("ciel, étoiles et lune")
    paint_sky(canvas)
    paint_stars(canvas)
    paint_moon(canvas)

    say("montagnes et brume")
    land = Layer(width, height)                            # tout ce qui se reflète
    paint_ridge(land, 1150, 120, 190, 10, rgb(28, 28, 62), rgb(108, 92, 150), rgb(52, 44, 84))
    paint_fuji(land)
    paint_mist(land, 1146, 34, rgb(104, 88, 140), 0.80, 160)
    paint_ridge(land, 1228, 82, 150, 14, rgb(14, 20, 44), rgb(92, 88, 134), rgb(56, 48, 88))
    paint_mist(land, 1228, 26, rgb(128, 104, 152), 0.80, 164)

    say("colline, pins et pagode")
    paint_hill(land)
    paint_pagoda(land)
    paint_mist(land, 1244, 24, rgb(122, 104, 156), 0.72, 168)

    moon_and_sky = Layer(width, height)
    moon_and_sky.composite(canvas)
    moon_and_sky.composite(land)
    canvas.composite(land)

    say("eau et reflets")
    paint_water(canvas, moon_and_sky)
    paint_mist(canvas, 1290, 24, rgb(92, 82, 134), 0.55, 172)

    say("torii")
    gate = Layer(width, height)
    paint_torii(gate)
    reflect(canvas, gate, TORII_BASE - 4, 340, 0.72)
    canvas.composite(gate)

    say("pont et samouraï")
    canvas.glow(728, 1270, 120, rgb(176, 140, 168), 0.46)   # brume claire : détache la silhouette
    paint_mist(canvas, 1322, 40, rgb(150, 126, 172), 0.62, 174)
    bridge = Layer(width, height)
    paint_rails(bridge, front=False)
    paint_bridge(bridge)
    paint_samurai(bridge)
    paint_rails(bridge, front=True)
    reflect(canvas, bridge, 1614, 300, 0.55)
    canvas.composite(bridge)
    paint_mist(canvas, 1612, 22, rgb(70, 68, 118), 0.60, 176)

    say("lanternes flottantes")
    paint_floating_lanterns(canvas)

    say("cerisiers en fleurs")
    rng = np.random.default_rng(SEED + 180)
    flowers = [make_flower(rng) for _ in range(30)]
    petals = [make_flower(rng, 96, 1) for _ in range(16)]
    paint_sakura(canvas, flowers)

    say("vent, pétales et lucioles")
    paint_wind(canvas)
    paint_petals(canvas, petals)
    paint_fireflies(canvas)
    return canvas.color, canvas.kind


# --------------------------------------------------------- rendu en lettres
class Painter:
    """Convertit l'image lumineuse en une mosaïque de caractères avec glow."""

    def __init__(self, width: int = WIDTH, height: int = HEIGHT):
        self.size = (width, height)
        size = max(5, round(CHAR_SIZE * width / WIDTH))
        font = pygame.font.Font(pygame.font.match_font(FONT_NAMES, bold=True), size)
        self.cell_w = font.size("0")[0]
        self.cell_h = max(1, round(size * LINE_HEIGHT))
        self.cols, self.rows = math.ceil(width / self.cell_w), math.ceil(height / self.cell_h)
        self.grid = (self.cols * self.cell_w, self.rows * self.cell_h)
        self.sample = (self.cols * CELL_SAMPLES[0], self.rows * CELL_SAMPLES[1])
        self.scene_size = (self.sample[0], round(self.sample[0] * self.grid[1] / self.grid[0]))
        self._build_atlas(font)

    def _build_atlas(self, font) -> None:
        chars = sorted(set(" " + "".join(WORDS.values()) + EDGE_CHARS))
        self.blank = chars.index(" ")
        self.atlas = np.zeros((len(chars), self.cell_w, self.cell_h), np.uint32)
        shapes = np.zeros((len(chars), CELL_SAMPLES[0] * CELL_SAMPLES[1]), np.float32)
        for i, char in enumerate(chars):
            cell = pygame.Surface((self.cell_w, self.cell_h), 0, 32)
            glyph = font.render(char, True, (255, 255, 255))
            cell.blit(glyph, (0, (self.cell_h - glyph.get_height()) // 2))
            self.atlas[i] = pygame.surfarray.array3d(cell)[:, :, 0].astype(np.uint32) * 0x010101
            small = pygame.transform.smoothscale(cell, CELL_SAMPLES)
            shapes[i] = pygame.surfarray.array3d(small)[:, :, 0].T.ravel() / 255.0
        self.edge_codes = np.array([chars.index(c) for c in dict.fromkeys(EDGE_CHARS)])
        shapes = shapes[self.edge_codes]
        shapes = shapes - shapes.mean(axis=1, keepdims=True)
        self.edge_shapes = (shapes / np.maximum(np.linalg.norm(shapes, axis=1, keepdims=True), 1e-6)).T
        row, col = np.mgrid[0:self.rows, 0:self.cols]
        self.letters = np.zeros((len(WORDS), self.rows, self.cols), np.int64)
        for kind, word in WORDS.items():
            codes = np.array([chars.index(c) for c in word])
            self.letters[kind] = codes[(col + 3 * row) % len(word)]

    @staticmethod
    def _bloom(image: np.ndarray) -> np.ndarray:
        shrink = 3
        h, w = image.shape[:2]
        sh, sw = math.ceil(h / shrink), math.ceil(w / shrink)
        padded = np.pad(np.minimum(image, 1.1), ((0, sh * shrink - h), (0, sw * shrink - w), (0, 0)), mode="edge")
        small = padded.reshape(sh, shrink, sw, shrink, 3).mean(axis=(1, 3))
        peak = small.max(axis=2, keepdims=True)
        bright = small * np.clip((peak - 0.30) / 0.70, 0, 1)
        glow = sum(g * soft_blur(bright, r) for r, g in ((2, 0.24), (6, 0.22), (20, 0.28)))
        glow = np.maximum(glow * np.array([1.0, 0.86, 0.88], np.float32) - 0.003, 0)
        up = pygame.surfarray.make_surface((np.clip(glow, 0, 1) * 255).astype(np.uint8).transpose(1, 0, 2))
        up = pygame.transform.smoothscale(up, (sw * shrink, sh * shrink))
        return (pygame.surfarray.array3d(up).transpose(1, 0, 2)[:h, :w] / 255.0).astype(np.float32)

    @staticmethod
    def _expose(color: np.ndarray) -> np.ndarray:
        color = color * BRIGHTNESS
        soft = np.where(color > 0.75, 1 - 0.25 * np.exp(-(np.maximum(color, 0.75) - 0.75) / 0.25), color)
        return soft

    def _layer(self, color: np.ndarray) -> pygame.Surface:
        pixels = (np.clip(color, 0, 1) * 255 + 0.5).astype(np.uint8).transpose(1, 0, 2)
        return pygame.transform.scale(pygame.surfarray.make_surface(pixels), self.grid)

    def draw(self, verbose: bool = True) -> tuple[pygame.Surface, int]:
        image, kind = render_scene(*self.scene_size, verbose=verbose)
        glow = self._bloom(image)
        image = image + GLOW_TINT * glow
        across, down = CELL_SAMPLES
        surface = pygame.surfarray.make_surface(
            (np.clip(image / 1.5, 0, 1) * 255).astype(np.uint8).transpose(1, 0, 2))
        surface = pygame.transform.smoothscale(surface, self.sample)
        image = pygame.surfarray.array3d(surface).transpose(1, 0, 2).astype(np.float32) * (1.5 / 255.0)
        blocks = image.reshape(self.rows, down, self.cols, across, 3).transpose(0, 2, 1, 3, 4)
        blocks = blocks.reshape(self.rows, self.cols, down * across, 3)
        row = (np.arange(self.sample[1]) + 0.5) * kind.shape[0] / self.sample[1]
        col = (np.arange(self.sample[0]) + 0.5) * kind.shape[1] / self.sample[0]
        kind = kind[row.astype(np.int64)[:, None], col.astype(np.int64)]
        # matière dominante de la cellule : son centre
        kind = kind[down // 2::down, across // 2::across]

        color = blocks.mean(axis=2)
        char = np.take_along_axis(self.letters, kind[None].astype(np.int64), axis=0)[0]
        char[color.max(axis=2) < 0.030] = self.blank
        level = np.maximum(color @ LUMA, 1e-4)
        around = box_blur(box_blur(level, 1, 0), 1, 1)
        color = color * np.clip(1 + SHARPNESS * (1 - around / level), 0.65, 1.5)[..., None]
        front = self._expose(color)
        back = front * CELL_FILL

        # cellules de contour : on choisit le caractère dont la forme épouse l'arête
        light = blocks @ LUMA
        low, high = light.min(axis=2), light.max(axis=2)
        edge = np.flatnonzero(((high - low) > np.maximum(0.09, 0.30 * high)).ravel())
        block = blocks.reshape(-1, across * down, 3)[edge]
        light = light.reshape(-1, across * down)[edge]
        low, high = low.ravel()[edge, None], high.ravel()[edge, None]
        share = (light - low) / (high - low)
        match = (share - share.mean(axis=1, keepdims=True)) @ self.edge_shapes
        keep = kind.ravel()[edge] == SPARK
        char.reshape(-1)[edge] = np.where(keep, char.ravel()[edge], self.edge_codes[np.argmax(match, axis=1)])
        bright = (block * (share ** 2)[..., None]).sum(1) / np.maximum((share ** 2).sum(1, keepdims=True), 1e-6)
        dark = (block * ((1 - share) ** 2)[..., None]).sum(1) / np.maximum(
            ((1 - share) ** 2).sum(1, keepdims=True), 1e-6)
        front.reshape(-1, 3)[edge] = self._expose(bright * 1.12)
        back.reshape(-1, 3)[edge] = self._expose(dark + (block.mean(1) - dark) * 0.35) * CELL_FILL

        ink = self.atlas[char.T].transpose(0, 2, 1, 3).reshape(self.grid)
        mask = pygame.Surface(self.grid, 0, 32)
        pygame.surfarray.blit_array(mask, ink)
        letters = self._layer(front)
        letters.blit(mask, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
        pygame.surfarray.blit_array(mask, 0xFFFFFF - ink)
        ground = self._layer(back)
        ground.blit(mask, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
        letters.blit(ground, (0, 0), special_flags=pygame.BLEND_RGB_ADD)

        canvas = pygame.Surface(self.size, 0, 32)
        canvas.fill((0, 0, 0))
        halo = pygame.surfarray.make_surface((np.clip(glow, 0, 1) * 255).astype(np.uint8).transpose(1, 0, 2))
        canvas.blit(pygame.transform.smoothscale(halo, self.grid), (0, 0))
        canvas.blit(letters, (0, 0), special_flags=pygame.BLEND_RGB_MAX)
        count = int((char != self.blank).sum())
        self._signature(canvas, count)
        return canvas, count

    def _signature(self, canvas: pygame.Surface, count: int) -> None:
        k = self.size[0] / WIDTH
        font = pygame.font.Font(pygame.font.match_font(FONT_NAMES), max(11, round(23 * k)))
        lines = (("tsukiyo \u00b7 nuit de lune", (228, 222, 228)), (f"{count:,} lettres", (134, 126, 150)))
        y = self.size[1] - round(46 * k) - len(lines) * round(30 * k)
        for i, (text, color) in enumerate(lines):
            canvas.blit(font.render(text, True, color), (round(48 * k), y + i * round(30 * k)))


# ---------------------------------------------------------------- programme
def show(image: pygame.Surface, title: str) -> None:
    pygame.display.init()
    desk_w, desk_h = pygame.display.get_desktop_sizes()[0]
    fit = min(1.0, desk_w * 0.95 / image.get_width(), desk_h * 0.88 / image.get_height())
    size = (round(image.get_width() * fit), round(image.get_height() * fit))
    window = pygame.display.set_mode(size)
    pygame.display.set_caption(f"{title} - Échap pour fermer")
    window.blit(pygame.transform.smoothscale(image, size), (0, 0))
    pygame.display.flip()
    while True:
        event = pygame.event.wait()
        if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
            return
        if event.type == pygame.WINDOWEXPOSED:
            pygame.display.flip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Génère l'œuvre « Tsukiyo ».")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_suffix(".png"), help="fichier PNG")
    parser.add_argument("--no-show", action="store_true", help="ne pas ouvrir de fenêtre")
    args = parser.parse_args()
    os.environ.setdefault("SDL_WINDOWS_DPI_AWARENESS", "permonitorv2")
    pygame.font.init()                      # pas besoin du module audio
    try:
        print("Peinture en cours...")
        image, count = Painter().draw()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        pygame.image.save(image, str(args.output))
        print(f"Enregistré : {args.output}  ({count:,} lettres)")
        if not args.no_show:
            try:
                show(image, args.output.name)
            except pygame.error as error:
                print(f"Affichage impossible ({error}). L'image est bien enregistrée.")
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
