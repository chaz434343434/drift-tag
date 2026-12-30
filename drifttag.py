#!/usr/bin/env python3
"""DRIFT TAG - top-down drift tag for up to 10 cars: 4 keyboard layouts, Xbox controllers, CPUs and online friends.

Run:       .venv\\Scripts\\python.exe drifttag.py
Self-test: ... drifttag.py --selftest OUTDIR [core items duel ten online]   (headless, no window; all parts by default)
"""
import os
import sys

HEADLESS = '--selftest' in sys.argv
if HEADLESS:
    os.environ['SDL_VIDEODRIVER'] = 'dummy'
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')

import cc_crash
from cc_version import NAME, VERSION
if __name__ == '__main__':
    cc_crash.install(NAME, VERSION)      # this early, so that a failing import below is written down too

import ctypes
import heapq
import json
import math
import random
import struct
import time
import warnings

warnings.filterwarnings('ignore')
import numpy as np
import pygame

import cc_promo
import cc_update
import drift_net as net

W, H = 1280, 800
HW = 46            # road half width
CR = 11            # car radius
ROUND_TIME = 60
WIN_ROUNDS = 3
DT = 1 / 120
TOP = 340          # top speed on tarmac
P1C, P2C = (255, 90, 78), (46, 200, 255)
YEL = (255, 225, 77)
INK = (238, 243, 234)
MUT = (169, 191, 174)
PX = 2             # screen pixels per art pixel
LW, LH = W // PX, H // PX

# ------------------------------------------------------------------ maps
GRASS_DEEP = 90     # px past the road edge where the rough is at its thickest
FC = 4              # distance field cell
FW, FH = W // FC, H // FC
_gx, _gy = np.meshgrid((np.arange(FW) + .5) * FC, (np.arange(FH) + .5) * FC)


def spline(p, closed):
    n, out = len(p), []
    g = (lambda i: p[i % n]) if closed else (lambda i: p[max(0, min(n - 1, i))])
    for i in range(n if closed else n - 1):
        a, b, c, d = g(i - 1), g(i), g(i + 1), g(i + 2)
        for k in range(16):
            t = k / 16
            t2, t3 = t * t, t * t * t
            out.append(tuple(.5 * (2 * b[j] + (c[j] - a[j]) * t + (2 * a[j] - 5 * b[j] + 4 * c[j] - d[j]) * t2
                                   + (3 * b[j] - a[j] - 3 * c[j] + d[j]) * t3) for j in (0, 1)))
    out.append(out[0] if closed else p[-1])
    return out


def poly(*p):
    """Straight road through the given points."""
    out = []
    for (x0, y0), (x1, y1) in zip(p, p[1:]):
        n = max(1, round(math.hypot(x1 - x0, y1 - y0) / 20))
        out += [(x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n) for i in range(n)]
    return out + [p[-1]]


def rect_loop(x0, y0, x1, y1, r):
    """A rectangle of road with rounded corners."""
    arc = lambda cx, cy, a: [(cx + math.cos(math.radians(a + k * 15)) * r, cy + math.sin(math.radians(a + k * 15)) * r)
                             for k in range(7)]
    p = arc(x0 + r, y0 + r, 180) + arc(x1 - r, y0 + r, 270) + arc(x1 - r, y1 - r, 0) + arc(x0 + r, y1 - r, 90)
    return poly(*p, p[0])


def _loop():
    s = [(220, 170), (700, 120), (1000, 210), (1400, 150), (1490, 450), (1400, 830), (1000, 880), (800, 760), (600, 880),
         (200, 850), (110, 500)]
    c = [[(1000, 210), (960, 465), (800, 760)], [(110, 500), (500, 520), (960, 465), (1490, 450)],
         [(220, 170), (400, 330), (500, 520)]]
    k = lambda pts: [(x * .8, y * .8) for x, y in pts]
    return [spline(k(s), True)] + [spline(k(p), False) for p in c]


def _dunes():
    return [spline([(130, 400), (220, 180), (430, 130), (640, 400), (850, 670), (1060, 640), (1150, 400), (1060, 170),
                    (850, 130), (640, 400), (430, 670), (220, 640)], True),
            spline([(430, 130), (640, 110), (850, 130)], False), spline([(430, 670), (640, 690), (850, 670)], False)]


def _frost():
    ring = spline([(640, 285), (800, 325), (835, 410), (790, 490), (640, 525), (490, 490), (445, 410), (480, 325)], True)
    return [spline([(130, 250), (330, 125), (640, 115), (940, 120), (1150, 240), (1160, 470), (1000, 660), (680, 690),
                    (330, 680), (130, 540)], True), ring,
            spline([(445, 410), (290, 390), (118, 395)], False), spline([(835, 410), (1000, 370), (1172, 350)], False),
            spline([(640, 525), (650, 610), (680, 690)], False), spline([(480, 325), (400, 230), (330, 125)], False)]


def _city():
    return [rect_loop(110, 115, 1170, 695, 70), poly((470, 115), (470, 695)), poly((820, 115), (820, 695)),
            poly((110, 405), (1170, 405))]


def _volcano():
    return [spline([(170, 190), (450, 120), (690, 220), (920, 120), (1140, 210), (1110, 430), (1160, 640), (890, 690),
                    (660, 570), (430, 690), (160, 640), (210, 410)], True),
            spline([(690, 220), (650, 400), (660, 570)], False), spline([(210, 410), (430, 420), (650, 400)], False),
            spline([(650, 400), (880, 380), (1110, 430)], False)]


def _yard():
    return [rect_loop(110, 115, 1170, 695, 90), poly((300, 115), (980, 695)), poly((980, 115), (300, 695))]


def _beach():
    return [spline([(140, 410), (205, 200), (400, 125), (620, 185), (840, 125), (1070, 185), (1145, 410), (1065, 640), (840, 690),
                    (620, 620), (400, 690), (205, 635)], True),
            spline([(620, 185), (575, 300), (620, 410), (665, 520), (620, 620)], False),
            spline([(140, 410), (380, 380), (620, 410), (860, 440), (1145, 410)], False)]


def _farm():
    return [rect_loop(110, 115, 1170, 695, 80), poly((640, 115), (940, 405), (640, 695), (340, 405), (640, 115)),
            poly((110, 405), (340, 405)), poly((940, 405), (1170, 405))]


def _flower():
    ang = [k * math.pi / 20 for k in range(41)]
    petal = [(640 + (415 + 85 * math.cos(6 * a)) * math.cos(a), 405 + (225 + 62 * math.cos(6 * a)) * math.sin(a)) for a in ang]
    ring = [(640 + 165 * math.cos(a), 405 + 95 * math.sin(a)) for a in ang]
    return [poly(*petal), poly(*ring), poly((1140, 405), (805, 405)), poly((140, 405), (475, 405)),
            poly(petal[10], (640, 500)), poly(petal[30], (640, 310))]


def _moon():
    big = [(640 + 520 * math.cos(k * math.pi / 20), 405 + 290 * math.sin(k * math.pi / 20)) for k in range(41)]
    return [poly(*big), spline([(640, 115), (430, 230), (640, 405), (850, 580), (640, 695)], False),
            spline([(120, 405), (330, 500), (640, 405), (950, 310), (1160, 405)], False)]


def _toys():
    return [rect_loop(110, 115, 810, 545, 70), rect_loop(470, 265, 1170, 695, 70)]


def _swamp():
    return [spline([(120, 640), (115, 400), (125, 180), (245, 120), (365, 180), (375, 400), (500, 500), (630, 400), (640, 180),
                    (770, 120), (895, 180), (905, 400), (1030, 480), (1150, 560), (1100, 685), (860, 695), (500, 690),
                    (210, 700)], True),
            spline([(770, 120), (1000, 115), (1150, 230), (1160, 420), (1150, 560)], False),
            spline([(500, 500), (510, 600), (500, 690)], False), poly((365, 180), (640, 180))]


# deco: what stands off the road.  grip: how well tyres hold the tarmac (1 = normal).  air: how much longer jumps last.
MAPS = [
    dict(name='Green Loop', roads=_loop, ramps=4, deco='tree', ndeco=42, grip=1.0, sky=None, pattern='mow',
         note='The classic. Trees and long straights.',
         ground=[(86, 156, 72), (70, 136, 62), (54, 114, 52), (40, 94, 44), (30, 76, 37)],
         road=[(72, 74, 80), (63, 65, 71), (55, 57, 63)], edge=(42, 44, 48), dash=(178, 180, 172),
         tuft=[(24, 60, 30), (96, 164, 76), (70, 136, 62)], dust=(120, 98, 60), rut=(66, 70, 36)),
    dict(name='Dust Eight', roads=_dunes, ramps=5, deco='cactus', ndeco=40, grip=.9, sky='dust', pattern='dune',
         note='A desert figure eight. Watch the crossing.',
         ground=[(230, 200, 136), (218, 184, 118), (202, 164, 100), (182, 142, 84), (160, 120, 72)],
         road=[(114, 102, 94), (102, 91, 84), (90, 80, 75)], edge=(74, 64, 58), dash=(238, 216, 152),
         tuft=[(120, 96, 50), (190, 176, 96), (160, 146, 78)], dust=(214, 184, 126), rut=(150, 112, 66)),
    dict(name='Frostbite', roads=_frost, ramps=4, deco='pine', ndeco=46, grip=.42, sky='snow', pattern='drift',
         note='Icy roads: long, slippery drifts.',
         ground=[(238, 244, 252), (222, 232, 244), (202, 216, 234), (180, 198, 222), (158, 178, 208)],
         road=[(122, 138, 160), (108, 124, 146), (95, 109, 131)], edge=(74, 88, 110), dash=(216, 234, 250),
         tuft=[(120, 146, 184), (250, 252, 255), (214, 226, 242)], dust=(244, 248, 255), rut=(150, 170, 200)),
    dict(name='Neon City', roads=_city, ramps=4, deco='building', ndeco=30, grip=1.0, sky='rain', pattern='tiles',
         note='Night streets with tight 90 degree corners.',
         ground=[(74, 76, 94), (66, 68, 85), (58, 60, 76), (52, 54, 69), (46, 48, 62)],
         road=[(42, 43, 55), (36, 37, 48), (31, 32, 42)], edge=(48, 196, 214), dash=(250, 206, 70),
         tuft=None, dust=(120, 122, 146), rut=(34, 34, 46), night=True),
    dict(name='Lava Run', roads=_volcano, ramps=5, deco='rock', ndeco=36, grip=.95, sky='ember', pattern='lava',
         note='Molten rock everywhere off the road.',
         ground=[(88, 70, 68), (74, 58, 58), (62, 48, 50), (50, 38, 42), (40, 30, 35)],
         road=[(62, 58, 64), (54, 50, 56), (46, 43, 49)], edge=(158, 66, 40), dash=(240, 152, 84),
         tuft=[(28, 20, 24), (110, 84, 78), (88, 66, 64)], dust=(96, 70, 64), rut=(30, 22, 26)),
    dict(name='Big Air Yard', roads=_yard, ramps=10, deco='container', ndeco=22, grip=1.0, sky=None, pattern='dirt',
         note='Ramps all over the place. Stay in the air.',
         ground=[(174, 138, 94), (160, 124, 84), (143, 109, 74), (125, 94, 63), (107, 80, 55)],
         road=[(140, 140, 142), (128, 128, 131), (116, 116, 120)], edge=(92, 90, 90), dash=(242, 202, 62),
         tuft=[(84, 62, 42), (190, 156, 110), (150, 118, 80)], dust=(176, 142, 100), rut=(98, 72, 48)),
    dict(name='Sunset Beach', roads=_beach, ramps=5, deco='palm', ndeco=34, grip=.95, sky=None, pattern='sea',
         note='Island roads. Straying means a swim.',
         ground=[(248, 220, 160), (240, 206, 144), (230, 190, 128), (216, 172, 112), (198, 152, 98)],
         road=[(120, 112, 116), (108, 100, 105), (96, 89, 95)], edge=(236, 228, 206), dash=(255, 236, 190),
         water=[(66, 190, 196), (40, 154, 182), (28, 120, 164), (228, 248, 244)],
         tuft=[(150, 112, 70), (255, 240, 204), (226, 150, 130)], dust=(244, 216, 160), rut=(178, 136, 88)),
    dict(name='Pumpkin Farm', roads=_farm, ramps=6, deco='autumn', ndeco=46, grip=.9, sky='leaf', pattern='mow',
         note='Muddy farm tracks around a diamond.',
         ground=[(196, 158, 72), (178, 138, 60), (150, 112, 50), (122, 88, 42), (98, 70, 36)],
         road=[(134, 100, 70), (122, 90, 62), (110, 80, 55)], edge=(84, 60, 40), dash=(168, 132, 94),
         tuft=[(96, 66, 30), (228, 190, 92), (188, 120, 48)], dust=(150, 112, 72), rut=(84, 58, 34)),
    dict(name='Candy Lane', roads=_flower, ramps=4, deco='lolly', ndeco=42, grip=1.0, sky=None, pattern='dirt',
         note='A sugar flower with a ring in the middle.',
         ground=[(255, 196, 222), (250, 178, 210), (240, 160, 198), (226, 140, 184), (208, 120, 168)],
         road=[(146, 98, 82), (134, 88, 74), (122, 79, 66)], edge=(255, 250, 244), dash=(255, 236, 244),
         tuft=[(120, 210, 220), (255, 240, 130), (255, 255, 255)], dust=(255, 224, 238), rut=(190, 100, 146)),
    dict(name='Moon Base', roads=_moon, ramps=6, deco='rock', ndeco=36, grip=.75, sky='star', pattern='crater', air=1.7,
         note='Low gravity: every jump goes on and on.',
         ground=[(150, 152, 164), (134, 136, 149), (117, 119, 133), (101, 103, 117), (86, 88, 102)],
         road=[(74, 78, 96), (66, 70, 87), (58, 62, 78)], edge=(120, 214, 236), dash=(236, 240, 250),
         tuft=[(70, 72, 86), (178, 180, 192), (140, 142, 156)], dust=(184, 186, 198), rut=(82, 84, 98), night=True),
    dict(name='Toy Box', roads=_toys, ramps=5, deco='block', ndeco=30, grip=1.0, sky=None, pattern='carpet',
         note='Two loops that cross on the playroom rug.',
         ground=[(96, 150, 206), (84, 136, 192), (74, 122, 178), (66, 110, 164), (58, 98, 150)],
         road=[(92, 90, 98), (82, 80, 88), (72, 70, 78)], edge=(250, 214, 92), dash=(255, 255, 255),
         tuft=None, dust=(196, 214, 236), rut=(56, 92, 140)),
    dict(name='Swamp Switchback', roads=_swamp, ramps=4, deco='mushroom', ndeco=40, grip=.7, sky='rain', pattern='sea',
         note='A slippery snake through the mud.',
         ground=[(112, 126, 72), (98, 112, 64), (84, 97, 56), (70, 82, 50), (58, 69, 44)],
         road=[(104, 92, 78), (94, 82, 70), (84, 73, 62)], edge=(62, 56, 44), dash=(150, 140, 110),
         water=[(66, 100, 78), (52, 84, 72), (40, 68, 62), (112, 146, 92)],
         tuft=[(44, 58, 34), (150, 166, 86), (96, 116, 56)], dust=(116, 106, 78), rut=(60, 56, 38)),
]


def rough(d):
    """0 right at the road edge (short verge) .. 1 out in the thick stuff."""
    if d <= HW:
        return 0.0
    x = min(1.0, (d - HW) / GRASS_DEEP)
    return x * x * (3 - 2 * x)


def grass_top(g):
    """Top-speed multiplier off the road: barely slower on the verge, under half in the thick stuff."""
    return .88 - .46 * g


def frame_at(L, i):
    (x0, y0), (x1, y1) = L[max(0, i - 1)], L[min(len(L) - 1, i + 1)]
    return L[i][0], L[i][1], math.atan2(y1 - y0, x1 - x0)


def road_field():
    """Distance from every cell to the nearest road centre line (exact near roads, 'far' beyond that)."""
    out = np.full((FH, FW), 400.0 ** 2)
    pad = HW + GRASS_DEEP + 60
    for a, b in zip(SEGA, SEGB):
        i0, i1 = max(0, int((min(a[0], b[0]) - pad) / FC)), min(FW, int((max(a[0], b[0]) + pad) / FC) + 1)
        j0, j1 = max(0, int((min(a[1], b[1]) - pad) / FC)), min(FH, int((max(a[1], b[1]) + pad) / FC) + 1)
        X, Y = _gx[j0:j1, i0:i1], _gy[j0:j1, i0:i1]
        dx, dy = b - a
        t = np.clip(((X - a[0]) * dx + (Y - a[1]) * dy) / (dx * dx + dy * dy or 1.0), 0, 1)
        q = (X - a[0] - t * dx) ** 2 + (Y - a[1] - t * dy) ** 2
        out[j0:j1, i0:i1] = np.minimum(out[j0:j1, i0:i1], q)
    return np.sqrt(out)


def df(x, y):
    i = int(x / FC)
    j = int(y / FC)
    i = 0 if i < 0 else FW - 1 if i >= FW else i
    j = 0 if j < 0 else FH - 1 if j >= FH else j
    return DFL[j][i]


def in_tree(x, y):
    i, j = int(x / FC), int(y / FC)
    return not (0 <= i < FW and 0 <= j < FH) or TML[j][i]


def place_deco(m, seed):
    """Solid things off the road: (x, y, hx, hy, r, kind, tall). A box of half size hx, hy with corners rounded by r."""
    rnd, out = random.Random(seed), []
    for _ in range(4000):
        if len(out) >= m['ndeco']:
            break
        x, y, k, tall = rnd.uniform(20, W - 20), rnd.uniform(20, H - 20), m['deco'], 0
        if (y < 74 and abs(x - 640) < 100) or y > H - 60:
            continue
        if k == 'building':
            hx, hy, r, tall = rnd.randrange(18, 48, 2), rnd.randrange(14, 34, 2), 3, rnd.randrange(8, 18)
        elif k == 'block':
            hx, hy = rnd.choice([(16, 14), (20, 16), (30, 14), (14, 24)])
            r, tall = 3, rnd.choice((8, 10, 16))
        elif k == 'container':
            hx, hy, r = rnd.choice([(28, 11), (28, 11), (12, 26)]) + (3,)
            tall = rnd.choice((7, 7, 13))
        else:
            hx = hy = 0
            r = rnd.uniform(12, 22) * (.8 if k == 'cactus' else 1)
            if k == 'cactus' and rnd.random() < .35 or k == 'rock' and rnd.random() < .4:
                k = 'rock' if k == 'cactus' else 'snag' if m['pattern'] == 'lava' else 'rock'
            elif k == 'autumn' and rnd.random() < .45:
                k, r = 'pumpkin', rnd.uniform(12, 17)
            elif k == 'lolly' and rnd.random() < .4:
                k, r = 'gumdrop', rnd.uniform(13, 19)
            elif k == 'mushroom' and rnd.random() < .3:
                k = 'snag'
        gap = HW + (14 if hx else 26)
        if hx:                                   # the whole footprint, and the roof drawn above it, must clear the road
            pts = [(x + sx * hx, y + sy) for sx in (-1, -.5, 0, .5, 1) for sy in (-hy - tall * 2, -hy, 0, hy)]
            if any(df(px, py) < gap for px, py in pts) or not (hx + 6 < x < W - hx - 6 and hy + 6 < y):
                continue
        elif df(x, y) < gap + r:
            continue
        if any(max(abs(x - o[0]) - hx - o[2], 0) ** 2 + max(abs(y - o[1]) - hy - o[3] - (o[6] + tall), 0) ** 2
               < (r + o[4] + 26) ** 2 for o in out):
            continue
        out.append((x, y, hx, hy, r if hx else r * .7, k, tall if hx else r))
    return out


def even(L, gap=20):
    """Points every `gap` px along a line, with headings: (x, y, a)."""
    out, s = [], 0.0
    for (x0, y0), (x1, y1) in zip(L, L[1:]):
        d = math.hypot(x1 - x0, y1 - y0)
        while d and s <= d:
            out.append((x0 + (x1 - x0) * s / d, y0 + (y1 - y0) * s / d, math.atan2(y1 - y0, x1 - x0)))
            s += gap
        s -= d
    return out


def place_ramps_items(m, seed):
    """Ramps on the straightest bits of road away from junctions, ? boxes spread out over what is left."""
    rnd = random.Random(seed)
    rows = [even(L) for L in LINES]
    flat = [(li, i, p) for li, row in enumerate(rows) for i, p in enumerate(row)]
    ok = []
    for li, i, (x, y, a) in flat:
        row = rows[li]
        if i < 5 or i > len(row) - 6 or any(
                (lj != li or abs(j - i) > 8) and (x - q[0]) ** 2 + (y - q[1]) ** 2 < 104 ** 2 for lj, j, q in flat):
            continue
        turn = max(abs(math.remainder(row[i + k][2] - a, 2 * math.pi)) for k in (-4, -2, 2, 4))
        ok.append((turn + rnd.uniform(0, .06), x, y, a))
    ramps = []
    for gap in (300, 240, 190, 150):
        for turn, x, y, a in sorted(ok):
            if len(ramps) < m['ramps'] and turn < .4 and all((x - r[0]) ** 2 + (y - r[1]) ** 2 > gap * gap for r in ramps):
                ramps.append((x, y, a))
    spots = []
    free = [p for _, _, p in flat if all((p[0] - r[0]) ** 2 + (p[1] - r[1]) ** 2 > 95 ** 2 for r in ramps)]
    while len(spots) < 8 and free:
        p = max(free, key=lambda q: min([(q[0] - s[0]) ** 2 + (q[1] - s[1]) ** 2 for s in spots] or [rnd.random()]))
        spots.append((p[0], p[1]))
    return ramps, spots


# nav grid for the CPU: going off the road is allowed but costs more
G = 32
GW, GH = W // G, H // G
NN = GW * GH
NCX = [(k % GW + .5) * G for k in range(NN)]
NCY = [(k // GW + .5) * G for k in range(NN)]
NXA, NYA = np.array(NCX), np.array(NCY)


def centre_point(x, y):
    d = SEGB - SEGA
    t = np.clip(((np.array([x, y]) - SEGA) * d).sum(1) / np.maximum((d * d).sum(1), 1e-9), 0, 1)
    q = SEGA + t[:, None] * d
    i = int(((q - (x, y)) ** 2).sum(1).argmin())
    return float(q[i, 0]), float(q[i, 1])


_MAPS = {}
MAP_VARS = ('MAP', 'MAPI', 'LINES', 'LS', 'SEGA', 'SEGB', 'DF', 'DFL', 'DECO', 'TM', 'TML', 'RAMPS', 'ITEM_SPOTS',
            'NOK', 'NROAD', 'NROADA', 'NAIM', 'ADJ', 'STARTS')


def load_map(i):
    """Make map i the current one (built once, then kept)."""
    v = globals()
    if i in _MAPS:
        v.update(_MAPS[i])
        return
    m = MAPS[i]
    v['MAP'], v['MAPI'] = m, i
    v['LINES'] = m['roads']()
    v['LS'] = LINES[0]
    v['SEGA'] = np.array([L[k] for L in LINES for k in range(len(L) - 1)], float)
    v['SEGB'] = np.array([L[k + 1] for L in LINES for k in range(len(L) - 1)], float)
    v['DF'] = road_field()
    v['DFL'] = DF.tolist()
    v['DECO'] = place_deco(m, 7 + i)
    tm = np.zeros((FH, FW), bool)
    for x, y, hx, hy, r, _, _ in DECO:
        tm |= np.maximum(np.abs(_gx - x) - hx, 0) ** 2 + np.maximum(np.abs(_gy - y) - hy, 0) ** 2 < (r + CR + 2) ** 2
    v['TM'], v['TML'] = tm, tm.tolist()
    v['RAMPS'], v['ITEM_SPOTS'] = place_ramps_items(m, 3 + i)
    if i == 0:                                        # the first map keeps its hand-placed ramps
        v['RAMPS'] = [frame_at(LS, 24), frame_at(LS, 103), frame_at(LS, 121), frame_at(LINES[2], 26)]
        v['ITEM_SPOTS'] = [LS[48], LS[86], LS[160], LINES[2][32], LINES[3][6], LINES[1][9], LS[2], LS[69]]
    v['STARTS'] = [p for L in LINES for p in even(L, 24)
                   if all((p[0] - r[0]) ** 2 + (p[1] - r[1]) ** 2 > 60 ** 2 for r in RAMPS)]
    v['NOK'] = [not in_tree(NCX[k], NCY[k]) for k in range(NN)]
    v['NROAD'] = [df(NCX[k], NCY[k]) < HW - 4 for k in range(NN)]
    v['NROADA'] = np.array(NROAD)
    aim = []                 # where the CPU aims for each cell: road cells are pulled onto the road's centre line
    for k in range(NN):
        if NROAD[k]:
            qx, qy = centre_point(NCX[k], NCY[k])
            aim.append((NCX[k] * .25 + qx * .75, NCY[k] * .25 + qy * .75))
        else:
            aim.append((NCX[k], NCY[k]))
    v['NAIM'] = aim
    adj = [[] for _ in range(NN)]
    for k in range(NN):
        if not NOK[k]:
            continue
        ci, cj = k % GW, k // GW
        for dj in (-1, 0, 1):
            for di in (-1, 0, 1):
                ii, jj = ci + di, cj + dj
                if (di or dj) and 0 <= ii < GW and 0 <= jj < GH and NOK[jj * GW + ii]:
                    n = jj * GW + ii
                    if in_tree((NCX[k] + NCX[n]) / 2, (NCY[k] + NCY[n]) / 2):
                        continue
                    adj[k].append((n, G * math.hypot(di, dj) * (1 if NROAD[k] and NROAD[n] else
                                                                1.5 + 4 * rough(df(NCX[n], NCY[n])))))
    v['ADJ'] = adj
    _MAPS[i] = {k: v[k] for k in MAP_VARS}


def start_grid(n):
    """n starting places spread as far apart as the roads allow."""
    out = [random.choice(STARTS)]
    while len(out) < n:
        out.append(max(STARTS, key=lambda p: min((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 for q in out)))
    random.shuffle(out)
    return out


def node_at(x, y):
    i, j = int(x // G), int(y // G)
    best, bd = -1, 1e18
    for r in range(4):
        for jj in range(j - r, j + r + 1):
            for ii in range(i - r, i + r + 1):
                if 0 <= ii < GW and 0 <= jj < GH and NOK[jj * GW + ii]:
                    m = jj * GW + ii
                    d = (NCX[m] - x) ** 2 + (NCY[m] - y) ** 2
                    if d < bd:
                        bd, best = d, m
        if best >= 0:
            return best
    return best


def dijk(s, pen=None):
    """Shortest driving cost from node s to everywhere; pen adds a cost for entering each node."""
    d, pv = [1e18] * NN, [-1] * NN
    if s < 0:
        return d, pv
    d[s] = 0.0
    h = [(0.0, s)]
    while h:
        du, u = heapq.heappop(h)
        if du > d[u]:
            continue
        for v, w in ADJ[u]:
            nd = du + w if pen is None else du + w + pen[v]
            if nd < d[v]:
                d[v] = nd
                pv[v] = u
                heapq.heappush(h, (nd, v))
    return d, pv


def los(x1, y1, x2, y2, road_only):
    n = int(math.hypot(x2 - x1, y2 - y1) / 8) + 1
    for i in range(1, n):
        t = i / n
        x, y = x1 + (x2 - x1) * t, y1 + (y2 - y1) * t
        if in_tree(x, y) or (road_only and df(x, y) > HW - 8):
            return False
    return True


load_map(0)

# ------------------------------------------------------------------ power-ups
# name: (label, colour, how often it turns up, what it does)
ITEM = {
    'nitro': ('Nitro', (255, 140, 50), 3, 'Full boost bar and a rocket start.'),
    'spring': ('Spring', (120, 235, 120), 2, 'Blast off the ground. Nobody can tag you in the air.'),
    'shock': ('Shock', (110, 180, 255), 2, 'Lightning zaps the enemy: half speed and jumpy steering.'),
    'oil': ('Oil slick', (150, 130, 200), 2, 'Drop a puddle behind you. Whoever hits it spins out.'),
    'ghost': ('Ghost', (225, 235, 255), 2, 'Drive through everyone. You cannot be tagged.'),
    'rocket': ('Rocket', (255, 80, 70), 2, 'A homing rocket that blows the enemy off the road.'),
    'blast': ('Shockwave', (255, 215, 90), 2, 'Throws every car near you away.'),
    'shield': ('Shield', (90, 230, 255), 2, 'A bubble that blocks the next tag or attack.'),
    'magnet': ('Magnet', (255, 90, 120), 2, 'IT pulls cars in. Everybody else pushes IT away.'),
    'swap': ('Swap', (200, 120, 255), 1.5, 'Trade places with another car.'),
    'freeze': ('Freeze', (160, 230, 255), 1.5, 'Ice blast: cars near you freeze solid for a moment.'),
    'giant': ('Giant', (255, 170, 70), 1.5, 'Grow huge. Shove cars around, nothing slows you off-road.'),
    'slow': ('Time warp', (180, 110, 255), 1.5, 'Everybody else drives in slow motion.'),
    'tornado': ('Tornado', (190, 205, 215), 1.5, 'Let a twister loose. It flings whoever it touches.'),
}
ITEMS = list(ITEM)
ITEM_W = [ITEM[k][2] for k in ITEMS]
NEAR = 280           # danger points: how close to IT you must be to earn any
PT_RATE = 10         # points per second when you are right on IT's bumper


# ------------------------------------------------------------------ actors
MAX_CARS = 10
COLORS = [(255, 90, 78), (46, 200, 255), (255, 214, 64), (120, 230, 90), (185, 125, 255),
          (255, 150, 40), (255, 115, 200), (235, 235, 235), (40, 215, 185), (95, 125, 255)]
K = pygame
KB = {   # keyboard layouts: drive, drift (handbrake), boost, item
    'WASD': dict(u=[K.K_w], d=[K.K_s], l=[K.K_a], r=[K.K_d], hb=[K.K_SPACE], b=[K.K_LSHIFT], use=[K.K_e, K.K_q]),
    'Arrows': dict(u=[K.K_UP], d=[K.K_DOWN], l=[K.K_LEFT], r=[K.K_RIGHT], hb=[K.K_RCTRL, K.K_SLASH, K.K_KP0],
                   b=[K.K_RSHIFT, K.K_PERIOD], use=[K.K_RETURN, K.K_KP_ENTER, K.K_COMMA]),
    'IJKL': dict(u=[K.K_i], d=[K.K_k], l=[K.K_j], r=[K.K_l], hb=[K.K_u], b=[K.K_o], use=[K.K_p]),
    'TFGH': dict(u=[K.K_t], d=[K.K_g], l=[K.K_f], r=[K.K_h], hb=[K.K_r], b=[K.K_y], use=[K.K_v]),
}
KB_HELP = [('WASD', 'Space drift   L-Shift boost   E item'),
           ('Arrows', 'R-Ctrl or /  drift   R-Shift or .  boost   Enter item'),
           ('IJKL', 'U drift   O boost   P item'),
           ('TFGH', 'R drift   Y boost   V item'),
           ('Xbox', 'RT gas   LT brake   stick steer   B/RB drift   X/LB boost   Y item   Menu pause')]


# online everybody has a keyboard to themselves, so everybody gets WASD (the arrow keys work too)
SOLO = dict(u=[K.K_w, K.K_UP], d=[K.K_s, K.K_DOWN], l=[K.K_a, K.K_LEFT], r=[K.K_d, K.K_RIGHT],
            hb=[K.K_SPACE, K.K_RCTRL, K.K_SLASH], b=[K.K_LSHIFT, K.K_RSHIFT, K.K_PERIOD],
            use=[K.K_e, K.K_q, K.K_RETURN, K.K_KP_ENTER])


class Inp:
    __slots__ = ('t', 's', 'hb', 'b')

    def __init__(self, t=0, s=0, hb=0, b=0):
        self.t, self.s, self.hb, self.b = t, s, hb, b


class AI:
    def __init__(self, k, re):
        self.k, self.re = k, re
        self.reset()

    def reset(self):
        self.t, self.path, self.st, self.rev, self.goal = random.uniform(0, self.re), [], 0.0, 0.0, -1
        self.mood, self.nerve, self.prey = 0.0, 200.0, None      # nerve: how close to IT this driver dares to go


SKILL = {'easy': (.84, .45), 'normal': (.94, .25), 'hard': (1.0, .12)}
SKILLS = ['easy', 'normal', 'hard']


class Car:
    def __init__(self, i, col, name, ctrl):
        self.i, self.col, self.name, self.ctrl = i, col, name, ctrl     # ctrl: ('kb', layout) ('pad', id) ('cpu', skill)
        self.ai, self.k = None, 1.0                  # k: top speed factor
        self.gone = False                            # an online friend who left: the CPU drives on
        if ctrl[0] == 'cpu':
            self.take_wheel(ctrl[1])
        self.wins = self.tags = 0
        self.pts = self.rpts = self.rtime = 0.0     # secret danger points: total, this round, seconds spent running
        self.alive = True
        self.reset(0, 0, 0)

    def take_wheel(self, skill):
        """Let the CPU drive this car."""
        self.ctrl, self.ai = ('cpu', skill), AI(*SKILL[skill])
        self.k = SKILL[skill][0]

    def reset(self, x, y, a):
        self.x, self.y, self.a = x, y, a
        self.vx = self.vy = 0.0
        self.frz = self.slip = 0.0
        self.boost, self.bst = .25, False
        self.air, self.airmax = 0.0, 1.0
        self.ghost = self.shock = self.spin = self.nitro = self.ramp_cd = 0.0
        self.ice = self.shield = self.mag = self.big = self.slow = self.clock = self.after = 0.0
        self.jet = False
        self.spin_dir = 1
        self.item, self.held = None, 0.0
        self.inp = Inp()
        self.rw = None
        self.on_road = True
        self.ox = self.oy = self.oa = 0.0            # online: how far off its true place the car is drawn
        if self.ai:
            self.ai.reset()

    @property
    def z(self):
        if self.air <= 0:
            return 0.0
        t = 1 - self.air / self.airmax
        return 4 * t * (1 - t) * min(1.0, self.airmax / .8)


# ------------------------------------------------------------------ controllers
try:
    from pygame._sdl2 import controller as sdlc
except Exception:
    sdlc = None


def dead(v, dz=.2):
    return 0.0 if abs(v) < dz else math.copysign((abs(v) - dz) / (1 - dz), v)


class Pads:
    """Xbox (and other SDL game-) controllers, keyed by joystick instance id."""

    def __init__(self):
        self.pads, self.order = {}, []
        global sdlc
        if sdlc:
            try:
                sdlc.init()
            except Exception:
                sdlc = None
        self.scan()

    def scan(self):
        if not sdlc:
            return
        seen = set()
        for i in range(pygame.joystick.get_count()):
            try:
                if not sdlc.is_controller(i):
                    continue
                c = sdlc.Controller(i)
                iid = c.as_joystick().get_instance_id()
            except Exception:
                continue
            seen.add(iid)
            if iid not in self.pads:
                self.pads[iid] = c
                self.order.append(iid)
        for iid in list(self.pads):
            if iid not in seen and not getattr(self.pads[iid], 'fake', False):
                del self.pads[iid]
                self.order.remove(iid)

    def add_fake(self, iid, pad):
        self.pads[iid] = pad
        self.order.append(iid)

    def label(self, iid):
        n = self.order.index(iid) + 1 if iid in self.order else '?'
        name = getattr(self.pads.get(iid), 'name', '') or 'controller'
        return f'Pad {n}', name

    def state(self, iid):
        c = self.pads.get(iid)
        if not c:
            return Inp()
        try:
            ax = lambda a: c.get_axis(a) / 32767
            bt = c.get_button
            s = dead(ax(K.CONTROLLER_AXIS_LEFTX))
            if bt(K.CONTROLLER_BUTTON_DPAD_LEFT):
                s = -1
            elif bt(K.CONTROLLER_BUTTON_DPAD_RIGHT):
                s = 1
            gas = max(dead(ax(K.CONTROLLER_AXIS_TRIGGERRIGHT), .05), 1 if bt(K.CONTROLLER_BUTTON_A) else 0)
            brk = max(dead(ax(K.CONTROLLER_AXIS_TRIGGERLEFT), .05), 1 if bt(K.CONTROLLER_BUTTON_DPAD_DOWN) else 0)
            hb = bt(K.CONTROLLER_BUTTON_B) or bt(K.CONTROLLER_BUTTON_RIGHTSHOULDER)
            b = bt(K.CONTROLLER_BUTTON_X) or bt(K.CONTROLLER_BUTTON_LEFTSHOULDER)
            return Inp(gas - brk, s, 1 if hb else 0, 1 if b else 0)
        except Exception:
            return Inp()

    def rumble(self, iid, lo, hi, ms):
        c = self.pads.get(iid)
        if c:
            try:
                c.rumble(lo, hi, ms)
            except Exception:
                pass


# ------------------------------------------------------------------ sound
class Sound:
    def __init__(self):
        self.ok, self.mute, self.s = False, False, {}
        try:
            pygame.mixer.init(22050, -16, 2, 512)
            self.sr = pygame.mixer.get_init()[0]
            self.ok = True
        except Exception:
            return
        T = self.tone
        self.s = {'beep': T(440, 440, .12), 'go': T(880, 880, .3), 'tag': T(990, 1480, .22),
                  'tick': T(660, 660, .05, .15), 'jump': T(220, 700, .3, .25, 'sine'),
                  'land': T(120, 60, .15, .5, 'noise'), 'pick': T(600, 1200, .18, .25, 'sine'),
                  'zap': T(1400, 300, .25, .25, 'saw'), 'oil': T(300, 80, .3, .35, 'noise'),
                  'bump': T(90, 50, .12, .5, 'sine'), 'win': T(330, 660, .6, .3, 'saw'),
                  'nitro': T(200, 500, .5, .2, 'saw'), 'out': T(500, 90, .7, .3, 'saw'),
                  'boom': T(150, 30, .55, .6, 'noise'), 'rocket': T(300, 900, .5, .3, 'noise'),
                  'shield': T(500, 1500, .3, .25, 'sine'), 'ghost': T(900, 300, .5, .22, 'sine'),
                  'magnet': T(120, 180, .6, .3, 'saw'), 'swap': T(1200, 200, .35, .25, 'sine'),
                  'freeze': T(2200, 900, .4, .2, 'sine'), 'grow': T(90, 380, .5, .3, 'saw'),
                  'slow': T(700, 60, .9, .3, 'sine'), 'wind': T(200, 420, .8, .3, 'noise'),
                  'crown': T(520, 1560, .7, .3, 'sq'), **{f'bar{k}': T(260 + k * 40, 260 + k * 40, .07, .14) for k in range(24)},
                  'join': T(500, 900, .15, .25, 'sine'), 'leave': T(700, 350, .15, .25, 'sine')}
        n = np.random.uniform(-1, 1, self.sr)
        n = np.convolve(n, np.ones(6) / 6, 'same')
        pygame.mixer.set_reserved(1)
        self.ch = pygame.mixer.Channel(0)
        self.ch.play(self.make(n * .35), loops=-1)
        self.ch.set_volume(0)

    def make(self, w):
        a = (np.clip(w, -1, 1) * 32000).astype(np.int16)
        if pygame.mixer.get_init()[2] == 2:
            a = np.repeat(a[:, None], 2, 1)
        return pygame.sndarray.make_sound(np.ascontiguousarray(a))

    def tone(self, f0, f1, dur, vol=.3, kind='sq'):
        n = int(self.sr * dur)
        f = np.linspace(f0, f1, n)
        ph = np.cumsum(f) / self.sr
        if kind == 'sine':
            w = np.sin(2 * np.pi * ph)
        elif kind == 'saw':
            w = 2 * (ph % 1) - 1
        elif kind == 'noise':
            w = np.random.uniform(-1, 1, n) * .7 + np.sin(2 * np.pi * ph) * .5
        else:
            w = np.sign(np.sin(2 * np.pi * ph))
        env = np.exp(-np.linspace(0, 5, n)) * np.minimum(1, np.arange(n) / 80)
        return self.make(w * env * vol)

    def play(self, name):
        if self.ok and not self.mute and name in self.s:
            self.s[name].play()

    def skid_vol(self, v):
        if self.ok:
            self.ch.set_volume(0 if self.mute else v)


# ------------------------------------------------------------------ game
PHASES = ['count', 'play', 'roundEnd', 'over']
NET_TIMERS = ('air', 'airmax', 'frz', 'ghost', 'shock', 'spin', 'nitro', 'ramp_cd', 'ice', 'shield', 'mag', 'big', 'slow', 'clock')
NET_HEAD = struct.Struct('>BBBHHHHB')
NET_CAR = struct.Struct('>HHHhhbbBBB14H')
NET_ROCKET, NET_TWIST, NET_OIL = struct.Struct('>HHHBBH'), struct.Struct('>HHHHB'), struct.Struct('>HHH')


def u16(v):
    return max(0, min(65535, int(v)))


def i16(v):
    return max(-32768, min(32767, int(v)))


def pos16(v):
    return u16((v + 100) * 40 + .5)


def un16(v):
    return v / 40 - 100


def ang16(a):
    return int(a / (2 * math.pi) * 65536) % 65536


class Fx:
    """One short-lived visual effect (drawn by App.draw_fx). t < 0 means it has not started yet."""
    __slots__ = ('kind', 'x', 'y', 't', 'dur', 'col', 'a', 'car', 'top')

    def __init__(self, kind, x, y, dur, col, a=None, car=None, top=True, delay=0.0):
        self.kind, self.x, self.y, self.t, self.dur = kind, x, y, -delay, dur
        self.col, self.a, self.car, self.top = col, a, car, top


FIRE = [(255, 240, 170), (255, 200, 80), (255, 140, 50), (220, 70, 40)]
WHITE = (255, 255, 255)


class Game:
    def __init__(self, snd):
        self.snd = snd
        self.skid = pygame.Surface((LW, LH), pygame.SRCALPHA)
        self.rumble = lambda car, lo, hi, ms: None
        self.stats = {'jumps': 0, 'tags': 0, 'used': {}, 'pickups': 0, 'grass': 0.0, 'spins': 0, 'rounds': 0, 'blocks': 0}
        self.shake = 0.0
        self.tell = None         # online host: called with every effect, so friends see it too
        self.quiet = False       # no effects at all (while replaying)
        self.replay = False
        self.own = None          # seat whose own game already shows this effect (jumps, landings, bumps)
        self.start_demo()

    # ---- flow
    def alive(self):
        return [c for c in self.cars if c.alive]

    def banner(self, t, sub, col, life):
        if not self.demo:
            self.ban = [t, sub, col, life, life]
            self.note('n', t, sub, col, life)

    def mine(self, c):
        """Is this car driven on this computer?"""
        return not c.ai if self.me is None else c.i == self.me

    def note(self, *ev, only=None):
        if self.tell and not self.demo and not self.quiet:
            self.tell([-1 if self.own is None else self.own, *ev], only)

    def play(self, name, only=None):
        if self.quiet:
            return
        if only is None or self.mine(only):
            self.snd.play(name)
        self.note('s', name, only=only)

    def buzz(self, c, lo, hi, ms):
        if self.quiet:
            return
        self.rumble(c, lo, hi, ms)
        self.note('z', lo, hi, ms, only=c)

    def fx(self, kind, x, y, dur, col, a=None, car=None, top=True, delay=0.0):
        if self.quiet:
            return
        self.fxs.append(Fx(kind, x, y, dur, col, a, car, top, delay))
        self.note('f', kind, round(x), round(y), dur, col, a, None if car is None else car.i, top, round(delay, 2))

    def start_demo(self):
        self.demo, self.duel, self.winner, self.why_it = True, False, None, ''
        self.remote, self.me = False, None
        self.cars = [Car(i, COLORS[i], 'CPU', ('cpu', 'normal')) for i in range(5)]
        self.round, self.next_it = 0, None
        self.next_round()

    def start_match(self, slots, skill, first_it=None, gift=None, names=None, me=None):
        """slots: ('kb', layout) / ('pad', instance id) / ('cpu', None), in seat order.
        first_it: seat that starts as IT.  gift: (seat, power-up) for the winner of the last game.
        Online: slots are ('net', player id), names maps them to names, me is the seat on this computer."""
        self.demo, self.winner = False, None
        self.remote, self.me = False, me
        ncpu = sum(1 for k, _ in slots if k == 'cpu')
        cars, hn, cn = [], 0, 0
        for i, (kind, key) in enumerate(slots):
            if kind == 'cpu':
                cn += 1
                cars.append(Car(i, COLORS[i], f'CPU{cn}' if ncpu > 1 else 'CPU', ('cpu', skill)))
            else:
                hn += 1
                cars.append(Car(i, COLORS[i], (names or {}).get((kind, key)) or f'P{hn}', (kind, key)))
        self.cars = cars
        self.duel = len(cars) == 2
        self.round = 0
        self.first_it = random.randrange(len(cars)) if first_it is None else first_it % len(cars)
        self.next_it = cars[self.first_it]
        self.why_it = '' if first_it is None else 'fewest points last game'
        self.next_round()
        if gift:
            cars[gift[0] % len(cars)].item = gift[1]

    def next_round(self):
        self.round += 1
        al = self.alive()
        for c, p in zip(al, start_grid(len(al))):
            c.reset(*p)
            c.rpts = c.rtime = 0.0
        if self.duel:
            self.it = self.cars[(self.first_it + self.round - 1) % 2]
        else:
            self.it = self.next_it if self.next_it in al else random.choice(al)
        self.parts, self.oils, self.bolts, self.fxs, self.rockets, self.twisters = [], [], [], [], [], []
        self.spots = [[x, y, 0.0] for x, y in ITEM_SPOTS]
        self.skid.fill((0, 0, 0, 0))
        self.time_left = 30 if self.demo else (ROUND_TIME if self.duel else 45)
        self.phase, self.phase_t, self.last_n = 'count', (.5 if self.demo else 3.0), 4
        self.tag_cd = self.flash = self.shake = 0.0
        self.ban = None
        self._itf, self._itf_t = None, 0.0

    def end_round(self):
        self.stats['rounds'] += 1
        if self.demo:
            self.next_round()
            return
        self.phase, self.phase_t = 'roundEnd', 3.0
        if self.duel:
            w = [c for c in self.cars if c is not self.it][0]
            w.wins += 1
            w.pts += w.rpts                      # whoever is IT at the buzzer keeps nothing from this round
            if w.wins >= WIN_ROUNDS:
                self.winner = max(self.cars, key=lambda c: (c.pts, c.wins))
            self.banner(f'{w.name} takes it', f'{self.it.name} was IT at the buzzer and loses this round\'s points', w.col, 2.8)
            self.play('win')
        else:
            out = self.it
            for c in self.alive():
                c.pts += c.rpts
            out.alive = False
            for c in self.alive():
                c.wins += 1
            self.boom(out.x, out.y, 60)
            self.burst(out.x, out.y, 26, [(90, 90, 90), (90, 90, 90), out.col], 40, 260, 6, 8, 1.0, 220)
            left = self.alive()
            if len(left) == 1:
                self.winner = max(self.cars, key=lambda c: (c.pts, c.wins))
                self.banner(f'{out.name} is OUT', f'{left[0].name} is the last car standing!', out.col, 2.8)
            else:
                shy = min(left, key=lambda c: c.rpts / c.rtime if c.rtime > 5 else 1e9)     # stayed furthest from IT
                self.next_it, self.why_it = shy, 'stayed furthest away'
                self.banner(f'{out.name} is OUT', f'{len(left)} left. {shy.name} kept the furthest from IT, so is IT next!',
                            out.col, 2.8)
            self.buzz(out, 1, 1, 600)
            self.play('out')

    def do_tag(self, n):
        o = self.it
        self.it = n
        n.frz, self.tag_cd, self.flash = 2.0, 2.3, .22
        self.note('w', .22)
        n.ghost = 0.0
        o.tags += 1
        self.stats['tags'] += 1
        self.banner('TAG!', f'{n.name} is IT', n.col, 1.1)
        x, y = (n.x + o.x) / 2, (n.y + o.y) / 2
        self.burst(x, y, 30, [n.col, WHITE], 50, 230, 4, -3, .7)
        self.ring(x, y, 6, 90, .45, n.col, 5)
        self.ring(x, y, 4, 60, .35, WHITE, 3, delay=.06)
        self.fx('star', x, y, .22, WHITE, 46)
        self.kick(5)
        self.play('tag')
        self.buzz(n, .9, .9, 350)
        self.buzz(o, .3, .5, 150)

    def open_to(self, c, o):
        return not (o.ghost > 0 or o.air > 0 or o.shield > 0)

    def prey(self, c):
        """The car IT is after (ghosts, flyers and shielded cars count as far away)."""
        t = c.ai.prey if c.ai else None
        if t is not None and t.alive and t is not c and self.open_to(c, t):
            return t
        best, bd = None, 1e18
        for o in self.cars:
            if o is c or not o.alive:
                continue
            d = (o.x - c.x) ** 2 + (o.y - c.y) ** 2 + (0 if self.open_to(c, o) else 4e5)
            if d < bd:
                bd, best = d, o
        return best

    def foe(self, c):
        return self.prey(c) if c is self.it else self.it

    def it_field(self):
        """(driving cost from IT to every node, the same but with the road ahead of IT counted as closer)."""
        it = self.it
        n = node_at(it.x, it.y)
        if self._itf is None or self._itf[0] != n or self._itf_t <= 0:
            B = np.array(dijk(n)[0])
            sp = math.hypot(it.vx, it.vy)
            E = B
            if sp > 60:
                dx, dy = NXA - it.x, NYA - it.y
                d = np.maximum(np.hypot(dx, dy), 1)
                E = B - np.clip((dx * it.vx + dy * it.vy) / (d * sp), 0, 1) * min(sp, 320) * .5 * np.exp(-d / 320)
            self._itf, self._itf_t = (n, B, E), .15
        return self._itf[1], self._itf[2]

    # ---- effects
    def kick(self, k):
        if not self.demo and not self.quiet:
            self.shake = min(9.0, max(self.shake, k))
            if self.own is None:
                self.note('k', k)

    def ring(self, x, y, r0, r1, dur, col, w=3, top=False, delay=0.0):
        self.fx('ring', x, y, dur, col, (r0, r1, w), None, top, delay)

    def burst(self, x, y, n, cols, s0, s1, r=4, dr=-4, life=.6, alpha=255, a0=0.0, spread=math.pi):
        """n particles flying from (x, y), in every direction or within spread of a0."""
        if self.quiet:
            return
        self.note('b', round(x), round(y), n, cols, s0, s1, r, dr, life, alpha, round(a0, 2), round(spread, 2))
        for _ in range(n):
            if len(self.parts) > 700:
                return
            a, s, l = a0 + random.uniform(-spread, spread), random.uniform(s0, s1), life * random.uniform(.6, 1.1)
            self.parts.append([x, y, math.cos(a) * s, math.sin(a) * s, r, dr, l, l, random.choice(cols), alpha])

    def boom(self, x, y, r):
        """Explosion: flash, fireball, smoke, two shock rings."""
        self.fx('star', x, y, .18, WHITE, r * 1.1)
        self.fx('ball', x, y, .4, FIRE[1], r * .8)
        self.ring(x, y, 8, r * 1.7, .45, FIRE[1], 5)
        self.ring(x, y, 4, r * 1.2, .4, WHITE, 3, delay=.07)
        self.burst(x, y, 26, FIRE, 60, 300, 6, -6, .7)
        self.burst(x, y, 12, [(70, 66, 66), (96, 92, 90)], 20, 90, 7, 12, 1.1, 170)
        self.kick(7)
        self.play('boom')

    def pop(self, c, kind):
        if not self.demo:
            self.fx('pop', c.x, c.y, 1.0, ITEM[kind][1], kind, c)

    def blocked(self, c):
        """True when c shrugs an attack off (ghost, or a shield that pops)."""
        if c.ghost > 0:
            return True
        if c.shield > 0:
            c.shield = 0.0
            self.stats['blocks'] += 1
            self.ring(c.x, c.y, 26, 80, .4, ITEM['shield'][1], 4, top=True)
            self.burst(c.x, c.y, 22, [ITEM['shield'][1], WHITE], 90, 240, 3, -3, .5)
            self.play('shield')
            return True
        return False

    # ---- items
    def launch(self, c, dur, jet=True):
        """Into the air, with a blast from underneath when jet is on."""
        dur *= MAP.get('air', 1)
        c.air = c.airmax = dur
        c.jet = jet
        c.ramp_cd = dur + .3
        self.stats['jumps'] += 1
        self.play('jump')
        self.buzz(c, .2, .4, 120)
        if jet:
            fx, fy = math.cos(c.a), math.sin(c.a)
            self.fx('star', c.x, c.y, .16, FIRE[0], 34, top=False)
            self.fx('ball', c.x, c.y, .28, FIRE[2], 24, top=False)
            self.ring(c.x, c.y, 8, 74, .4, FIRE[1], 5)
            self.ring(c.x, c.y, 4, 50, .35, WHITE, 3, delay=.05)
            self.burst(c.x - fx * 6, c.y - fy * 6, 18, FIRE, 60, 210, 4, -5, .45)
            self.burst(c.x, c.y, 16, [MAP['dust'], (226, 222, 212)], 70, 170, 5, 12, .6, 170)

    def knock(self, c, x, y, force, hop=.4):
        """Throw c away from (x, y)."""
        dx, dy = c.x - x, c.y - y
        d = math.hypot(dx, dy) or 1.0
        c.vx += dx / d * force
        c.vy += dy / d * force
        if c.air <= 0:
            self.launch(c, hop, False)
        self.buzz(c, 1, .7, 350)

    def use_item(self, c):
        it = c.item
        if not it or c.frz > 0 or c.ice > 0 or self.phase != 'play' or not c.alive:
            return
        if it == 'spring' and c.air > 0:
            return
        o = self.foe(c)
        others = [q for q in self.alive() if q is not c]
        c.item, c.held = None, 0.0
        self.stats['used'][it] = self.stats['used'].get(it, 0) + 1
        col = ITEM[it][1]
        fx, fy = math.cos(c.a), math.sin(c.a)
        self.pop(c, it)
        self.ring(c.x, c.y, 6, 44, .3, col, 3)
        self.burst(c.x, c.y, 10, [col, WHITE], 50, 150, 3, -3, .45)
        if it == 'nitro':
            c.boost, c.nitro = 1.0, 1.5
            bx, by = c.x - fx * 18, c.y - fy * 18
            self.fx('star', bx, by, .18, FIRE[0], 32)
            for k in range(3):
                self.ring(bx - fx * k * 16, by - fy * k * 16, 4, 34 - k * 7, .35, FIRE[min(3, k + 1)], 3, delay=k * .05)
            self.burst(bx, by, 22, FIRE, 120, 340, 5, -6, .55, 255, c.a + math.pi, .5)
            self.kick(3)
            self.play('nitro')
            self.buzz(c, .4, .2, 500)
        elif it == 'oil':
            x, y = c.x - fx * 28, c.y - fy * 28
            self.oils.append([x, y, 14.0, c.i, 1.0])
            self.burst(x, y, 16, [(20, 20, 28), (44, 42, 62), (96, 84, 140)], 40, 150, 4, -5, .5)
            self.play('oil')
        elif it == 'ghost':
            c.ghost = 3.0
            for k in range(3):
                self.ring(c.x, c.y, 50 - k * 12, 6, .4, col, 2, top=True, delay=k * .07)      # sucked inwards
            self.burst(c.x, c.y, 16, [(225, 235, 255), (180, 190, 240)], 20, 80, 5, 6, .9, 120)
            self.play('ghost')
        elif it == 'shock':
            if o:
                if not self.blocked(o):
                    o.shock = 2.2
                    self.buzz(o, .8, .8, 400)
                self.bolts.append([c, o, .7, .7])          # stays hooked to both cars
                self.note('l', c.i, o.i, .7)
                self.fx('tint', 0, 0, .18, (150, 200, 255), 70)
                self.fx('star', o.x, o.y, .2, WHITE, 40, o)
            self.kick(4)
            self.play('zap')
        elif it == 'spring':
            self.launch(c, .85)
            for k in range(3):
                self.ring(c.x, c.y, 6, 60 + k * 26, .45, col, 4, delay=k * .07)
            self.kick(3)
        elif it == 'rocket':
            self.rockets.append([c.x + fx * 16, c.y + fy * 16, c.a, c, o, 4.0])
            self.burst(c.x, c.y, 12, [(200, 196, 190)], 40, 160, 5, 8, .75, 170, c.a + math.pi, .7)
            self.play('rocket')
        elif it == 'blast':
            self.fx('star', c.x, c.y, .2, WHITE, 60, c)
            for k in range(4):
                self.ring(c.x, c.y, 10, 190 - k * 24, .5, col if k % 2 == 0 else WHITE, 6 - k, delay=k * .06)
            self.burst(c.x, c.y, 30, [col, WHITE, MAP['dust']], 120, 380, 4, -4, .6)
            for q in others:
                d = math.hypot(q.x - c.x, q.y - c.y)
                if d < 180 and not self.blocked(q):
                    self.knock(q, c.x, c.y, 460 - d * 1.2)
            self.kick(7)
            self.play('boom')
        elif it == 'shield':
            c.shield = 7.0
            self.ring(c.x, c.y, 60, 26, .3, col, 4, top=True)
            self.play('shield')
        elif it == 'magnet':
            c.mag = 2.2
            self.play('magnet')
        elif it == 'swap':
            if c is self.it:              # land where the most cars are
                q = max(others, key=lambda q: sum(math.hypot(q.x - r.x, q.y - r.y) < 260 for r in others) + random.random())
            else:                         # get as far from IT as you can
                q = max((q for q in others if q is not self.it), default=None,
                        key=lambda q: (q.x - self.it.x) ** 2 + (q.y - self.it.y) ** 2) or self.it
            if self.blocked(q):
                q = None
            if q:
                self.fx('trail', c.x, c.y, .5, col, (q.x, q.y))
                for a in ('x', 'y', 'a', 'vx', 'vy'):
                    va, vb = getattr(c, a), getattr(q, a)
                    setattr(c, a, vb)
                    setattr(q, a, va)
                for z in (c, q):
                    z.rw = None
                    if z.ai:
                        z.ai.reset()
                    self.fx('beam', z.x, z.y, .55, col, 30)
                    self.ring(z.x, z.y, 40, 6, .35, WHITE, 3, top=True)
                    self.burst(z.x, z.y, 14, [col, WHITE], 40, 170, 3, -3, .6)
                self.tag_cd = max(self.tag_cd, .6)
            self.play('swap')
        elif it == 'freeze':
            self.fx('spikes', c.x, c.y, .7, col, [(round(random.uniform(0, 6.3), 2), random.randrange(60, 165))
                                                  for _ in range(26)], top=False)
            self.ring(c.x, c.y, 10, 175, .45, col, 6)
            self.ring(c.x, c.y, 6, 150, .45, WHITE, 3, delay=.06)
            self.burst(c.x, c.y, 30, [col, WHITE], 60, 260, 3, -2, .9)
            for q in others:
                if math.hypot(q.x - c.x, q.y - c.y) < 170 and not self.blocked(q):
                    q.ice = 1.4
                    self.buzz(q, .6, .9, 500)
            self.kick(3)
            self.play('freeze')
        elif it == 'giant':
            c.big = 5.0
            for k in range(3):
                self.ring(c.x, c.y, 8, 90 - k * 18, .4, col, 5 - k, delay=k * .06)
            self.kick(4)
            self.play('grow')
        elif it == 'slow':
            for q in others:
                if q.ghost <= 0:
                    q.slow = 3.0
            c.clock = 3.0
            self.fx('tint', 0, 0, 3.0, (110, 50, 200), 62)
            for k in range(3):
                self.ring(c.x, c.y, 10, 900, .9, col, 5 - k, delay=k * .12)
            self.play('slow')
        elif it == 'tornado':
            self.twisters.append([c.x + fx * 40, c.y + fy * 40, c.a, 6.0, c])
            self.burst(c.x + fx * 40, c.y + fy * 40, 18, [col, MAP['dust']], 40, 170, 5, 6, .8, 150)
            self.play('wind')

    def step_items(self, dt):
        """Everything power-ups leave running: rockets, tornadoes, magnets."""
        al = self.alive()
        keep = []
        for r in self.rockets:
            r[5] -= dt
            o = r[4]
            if o is None or not o.alive:
                o = r[4] = self.foe(r[3])
            if o:
                e = math.remainder(math.atan2(o.y - r[1], o.x - r[0]) - r[2], 2 * math.pi)
                r[2] += max(-4.6 * dt, min(4.6 * dt, e))
            r[0] += math.cos(r[2]) * 470 * dt
            r[1] += math.sin(r[2]) * 470 * dt
            if random.random() < .55 and len(self.parts) < 600:
                hot = random.random() < .5
                self.parts.append([r[0] - math.cos(r[2]) * 9, r[1] - math.sin(r[2]) * 9, random.uniform(-14, 14),
                                   random.uniform(-14, 14), 4, -4 if hot else 9, .3 if hot else .7, .3 if hot else .7,
                                   random.choice(FIRE) if hot else (190, 186, 182), 255 if hot else 150])
            if self.remote:                       # the host decides what it hits
                keep.append(r)
                continue
            hit = next((q for q in al if q is not r[3] and (q.x - r[0]) ** 2 + (q.y - r[1]) ** 2 < 22 ** 2 and
                        (q is o or q.ghost <= 0)), None)
            if hit or r[5] <= 0 or not (-20 < r[0] < W + 20 and -20 < r[1] < H + 20):
                self.boom(r[0], r[1], 56)
                for q in al:
                    if q is not r[3] and math.hypot(q.x - r[0], q.y - r[1]) < 70 and not self.blocked(q):
                        self.knock(q, r[0] - math.cos(r[2]) * 8, r[1] - math.sin(r[2]) * 8, 260, .45)
                        q.spin, q.spin_dir = 1.0, random.choice((-1, 1))
            else:
                keep.append(r)
        self.rockets = keep
        for w in self.twisters:
            w[3] -= dt
            o = self.foe(w[4]) if w[4].alive else None
            if o:
                e = math.remainder(math.atan2(o.y - w[1], o.x - w[0]) - w[2], 2 * math.pi)
                w[2] += max(-1.8 * dt, min(1.8 * dt, e)) + math.sin(w[3] * 3) * .9 * dt
            w[0] = max(20, min(W - 20, w[0] + math.cos(w[2]) * 135 * dt))
            w[1] = max(20, min(H - 20, w[1] + math.sin(w[2]) * 135 * dt))
            if random.random() < .35 and len(self.parts) < 600:
                a = random.uniform(0, 6.3)
                self.parts.append([w[0] + math.cos(a) * 22, w[1] + math.sin(a) * 14, -math.sin(a) * 110, math.cos(a) * 70 - 20,
                                   3, 4, .5, .5, MAP['dust'], 170])
            for q in () if self.remote else al:
                if q is w[4] or q.air > 0 or q.ramp_cd > 0 or (q.x - w[0]) ** 2 + (q.y - w[1]) ** 2 > 30 ** 2:
                    continue
                if self.blocked(q):
                    q.ramp_cd = .6
                    continue
                a = random.uniform(0, 6.3)
                q.vx, q.vy = math.cos(a) * 280, math.sin(a) * 280
                self.launch(q, .8, False)
                q.spin, q.spin_dir = 1.3, random.choice((-1, 1))
                self.ring(q.x, q.y, 6, 60, .4, ITEM['tornado'][1], 4)
                self.buzz(q, .9, .6, 600)
        self.twisters = [w for w in self.twisters if w[3] > 0]
        for c in al:
            if (c.nitro > 0 or c.ghost > 0 or c.slow > 0 or c.air > 0 or c.bst) and not self.demo:
                c.after -= dt                                      # ghostly copies left behind
                if c.after <= 0 and c.vx * c.vx + c.vy * c.vy > 80 ** 2:
                    c.after = .05
                    col = (WHITE if c.ghost > 0 else ITEM['slow'][1] if c.slow > 0 else FIRE[2] if c.nitro > 0 else c.col)
                    self.fxs.append(Fx('after', c.x, c.y, .28, col, (c.a, c.z), top=False))

    def magnets(self, al, dt):
        for c in al:
            if c.mag > 0:
                c.mag -= dt
                pull = c is self.it
                for q in al:
                    if q is c or q.ghost > 0 or q.shield > 0 or (not pull and q is not self.it):
                        continue
                    dx, dy = c.x - q.x, c.y - q.y
                    d = math.hypot(dx, dy) or 1.0
                    if d < 300:
                        f = (620 if pull else -760) * (1 - d / 340) * dt
                        q.vx += dx / d * f
                        q.vy += dy / d * f

    # ---- CPU
    def think(self, c, o, dt):
        ai, p = c.ai, c.inp
        if o is None:
            c.inp = Inp()
            return
        ai.t -= dt
        it = c is self.it
        if ai.t <= 0:
            ai.t = ai.re
            sn = node_at(c.x, c.y)
            if it:
                A, pv = dijk(sn, (self.behind(c) * .5 + np.where(NROADA, 0, 14)).tolist())
                goal, o = self.pick_prey(c, A) or (node_at(o.x, o.y), o)
            else:
                pv, goal = self.runner_goal(c, sn)
            P, u = [], goal
            while u >= 0 and u != sn and len(P) < 300:
                P.append(u)
                u = pv[u]
            P.reverse()
            ai.path = [(NAIM[k][0], NAIM[k][1], NROAD[k]) for k in P]
        d_o = math.hypot(o.x - c.x, o.y - c.y)
        tx = None
        here_road = df(c.x, c.y) < HW
        if it and d_o < 260 and los(c.x, c.y, o.x, o.y, here_road and df(o.x, o.y) < HW):
            tx, ty = o.x + o.vx * .25, o.y + o.vy * .25
        else:
            for qx, qy, qr in ai.path:
                if math.hypot(qx - c.x, qy - c.y) > 220:
                    break
                if los(c.x, c.y, qx, qy, here_road and qr):
                    tx, ty = qx, qy
            if tx is None:
                if ai.path:
                    tx, ty = ai.path[0][0], ai.path[0][1]
                elif it:
                    tx, ty = o.x, o.y
                else:
                    tx, ty = c.x + math.cos(c.a) * 100, c.y + math.sin(c.a) * 100
        ang = math.remainder(math.atan2(ty - c.y, tx - c.x) - c.a, 2 * math.pi)
        sp, aa = math.hypot(c.vx, c.vy), abs(ang)
        icy = MAP['grip'] < .7
        p.s = max(-1.0, min(1.0, ang * 2.4))
        p.t = 1 if aa < 1.2 else (-1 if sp > 90 else .6)     # brake, then turn tight
        p.hb = 1 if aa > .8 and sp > 180 and not icy else 0
        far = next(((qx, qy) for qx, qy, _ in ai.path if math.hypot(qx - c.x, qy - c.y) > (190 if icy else 150)), None)
        if far and here_road:                      # slow down for the bend coming up
            fa = abs(math.remainder(math.atan2(far[1] - c.y, far[0] - c.x) - c.a, 2 * math.pi))
            want = 999 if fa < .35 else 260 if fa < .6 else 200 if fa < .9 else 150 if fa < 1.3 else 110
            if icy:
                want *= .8
            if sp > want + 25:
                p.t = -1
            elif sp > want:
                p.t = 0
        if here_road and sp > 130 and not (it and d_o < 170):      # about to run off the edge: lift, or brake
            k = .42 if icy else .3
            if df(c.x + c.vx * k, c.y + c.vy * k) > HW:
                p.t = -1 if sp > 190 else 0
        p.b = 1 if c.boost > .3 and aa < .25 and sp > 110 and (d_o > 120 if it else d_o < 170) else 0
        if sp < 25 and p.t > 0:
            ai.st += dt
        else:
            ai.st = 0
        if ai.st > .8:
            ai.rev, ai.st = .7, 0
        if ai.rev > 0:
            ai.rev -= dt
            p.t, p.s, p.hb, p.b = -1, -p.s, 0, 0
        if c.item and self.want_item(c, o, it, d_o, aa):
            self.use_item(c)

    def behind(self, c):
        """Extra cost for the nodes just behind a moving car, so routes flow on instead of doubling back."""
        sp = math.hypot(c.vx, c.vy)
        if sp < 70:
            return np.zeros(NN)
        dx, dy = NXA - c.x, NYA - c.y
        d = np.maximum(np.hypot(dx, dy), 1)
        return np.clip(-(dx * c.vx + dy * c.vy) / (d * sp) - .1, 0, 1) * np.clip(1 - d / 170, 0, 1) * min(sp, 320) * .9

    def pick_prey(self, c, A):
        """IT chases whoever is quickest to reach, and does not dither between targets."""
        best, bs = None, 1e18
        for o in self.alive():
            if o is c:
                continue
            n = node_at(o.x, o.y)
            s = A[n] + (0 if self.open_to(c, o) else 500) - (90 if o is c.ai.prey else 0) - (120 if o.ice > 0 or o.spin > 0 else 0)
            if s < bs:
                bs, best = s, (n, o)
        if best:
            c.ai.prey = best[1]
        return best

    def runner_goal(self, c, sn):
        """Where a runner drives. It wants to hang around IT to earn danger points, at a distance it dares,
        away from the other runners, and never somewhere IT gets to first. When IT gets too close it bolts."""
        ai = c.ai
        ai.mood -= ai.re
        if ai.mood <= 0:                              # every few seconds: how close do I dare to get?
            ai.mood, ai.nerve = random.uniform(3, 7), random.uniform(130, 300)
        it = self.it
        B, E = self.it_field()
        safe = c.ghost > 0 or c.shield > 0
        want = ai.nerve * (.6 if safe else 1)
        if it.frz > 0 or it.ice > 0:                  # no points off a frozen IT: use the time to spread out
            want = max(want, 230)
        avoid = want * .75
        pen = np.clip(avoid - E, 0, None) * (.4 if safe else 1.6)
        pen = pen + self.behind(c) + np.where(NROADA, 0, 45)      # stay on the tarmac, do not spin round for nothing
        A, pv = dijk(sn, pen.tolist())
        A = np.array(A)
        reach = NROADA & (A < 1e17)
        first = reach & (A < B - 40)
        crowd = np.zeros(NN)
        for q in self.alive():
            if q is c or q is it:
                continue
            gx, gy = (NCX[q.ai.goal], NCY[q.ai.goal]) if q.ai and q.ai.goal >= 0 else (q.x + q.vx * .5, q.y + q.vy * .5)
            crowd += np.clip(1 - np.hypot(NXA - gx, NYA - gy) / 230, 0, 1) * 230
            crowd += np.clip(1 - np.hypot(NXA - q.x, NYA - q.y) / 150, 0, 1) * 90
        scared = E[sn] < want * .55
        if scared:
            s = np.minimum(B, 650) - .35 * A - crowd * .7
        else:
            s = -np.abs(E - want) * 1.1 - .12 * A - np.clip(240 - A, 0, None) * .6 - crowd
            if c.item is None:                        # pick up a box if one is handy
                for x, y, cd in self.spots:
                    if cd <= 0:
                        s = s + np.clip(1 - np.hypot(NXA - x, NYA - y) / 40, 0, 1) * 170
        if ai.goal >= 0:                              # do not change your mind for nothing
            s = s + np.clip(1 - np.hypot(NXA - NCX[ai.goal], NYA - NCY[ai.goal]) / 110, 0, 1) * 80
        if first.any():
            goal = int(np.where(first, s, -1e18).argmax())
        else:
            goal = int(np.where(reach, B - .2 * A, -1e18).argmax())
        ai.goal = goal
        return pv, goal

    def want_item(self, c, o, it, d_o, aa):
        k = c.item
        if c.held > 14:
            return True
        if c.held < .6:
            return False
        fwd = (o.x - c.x) * math.cos(c.a) + (o.y - c.y) * math.sin(c.a)
        if k == 'nitro':
            return aa < .3 and (d_o > 150 if it else d_o < 200)
        if k == 'oil':
            return not it and fwd < 0 and d_o < 260
        if k in ('ghost', 'shield'):
            return not it and d_o < 110
        if k == 'shock':
            return d_o < (340 if it else 200)
        if k == 'spring':
            return not it and d_o < 80
        if k == 'rocket':
            return d_o < (380 if it else 260)
        if k == 'blast':
            return not it and d_o < 110
        if k == 'magnet':
            return d_o < (230 if it else 130)
        if k == 'swap':
            return d_o > 330 if it else d_o < 90
        if k == 'freeze':
            return d_o < 140
        if k == 'giant':
            return d_o < 260 if it else (not c.on_road or d_o < 130)
        if k == 'slow':
            return d_o < (300 if it else 150)
        if k == 'tornado':
            return d_o < 280 and (it or fwd > 0)
        return False

    # ---- physics
    def step(self, c, dt):
        p = c.inp
        for a in ('frz', 'ghost', 'shock', 'nitro', 'ramp_cd', 'ice', 'shield', 'big', 'clock'):
            v = getattr(c, a)
            if v > 0:
                setattr(c, a, v - dt)
        fr = c.frz > 0 or c.ice > 0
        if c.air > 0:                               # flying: no grip, a little air control
            c.air -= dt
            da = p.s * 1.6 * dt
            c.a += da
            cs, sn = math.cos(da), math.sin(da)
            c.vx, c.vy = c.vx * cs - c.vy * sn, c.vx * sn + c.vy * cs
            c.vx *= math.exp(-.2 * dt)
            c.vy *= math.exp(-.2 * dt)
            c.x += c.vx * dt
            c.y += c.vy * dt
            self.bounds(c)
            c.slip, c.bst, c.rw = 0, False, None
            if c.air <= 0:
                c.air = 0
                self.own = c.i
                if not self.demo:
                    self.play('land')
                self.buzz(c, .5, .2, 120)
                self.ring(c.x, c.y, 8, 56, .32, (232, 226, 210), 4)          # thump
                self.burst(c.x, c.y, 14, [MAP['dust'], (214, 208, 196)], 60, 170, 5, 10, .5, 160)
                if self.mine(c):
                    self.kick(3)
                self.own = None
            return
        d0 = df(c.x, c.y)
        road = d0 < HW
        gr = rough(d0) * (0 if c.big > 0 else 1)
        c.on_road = road
        if not road and self.phase == 'play':
            self.stats['grass'] += dt
        fx, fy = math.cos(c.a), math.sin(c.a)
        vf = c.vx * fx + c.vy * fy
        if c.spin > 0:
            c.spin -= dt
            c.a += c.spin_dir * 7 * dt
            p = Inp()
        else:
            c.a += p.s * 3.7 * (1.35 if p.hb else 1) * min(1.0, abs(vf) / 64) * (-1 if vf < 0 else 1) * dt
        if c.shock > 0:
            c.a += random.uniform(-1.5, 1.5) * dt
        fx, fy = math.cos(c.a), math.sin(c.a)
        vf = c.vx * fx + c.vy * fy
        vl = -c.vx * fy + c.vy * fx
        top = TOP * (1.05 if c is self.it and self.phase == 'play' else 1) * c.k
        top *= (1 if road or c.big > 0 else grass_top(gr)) * (.5 if c.shock > 0 else 1)
        if p.t > 0:
            if vf < top:
                vf += 450 * p.t * dt * (1 if road else .9 - .4 * gr)
        elif p.t < 0:
            if vf > 16:
                vf -= 720 * -p.t * dt
            elif vf > -136:
                vf -= 240 * -p.t * dt
        c.bst = False
        if c.nitro > 0:
            c.bst = True
            vf += 520 * dt
        elif p.b and c.boost > 0:
            c.bst = True
            vf += 480 * dt
            c.boost = max(0.0, c.boost - dt * .5)
        lim = top * (1.32 if c.bst else 1)
        if vf > lim:
            vf -= (vf - lim) * min(1.0, 2.5 * dt)
        drag = (.15 if p.t else .9) + (.7 if p.hb else 0) + (5 if fr else 0) + (0 if road else .2 + 1.4 * gr)
        vf *= math.exp(-drag * dt)
        if c.spin > 0:
            g = .4
        elif p.hb:
            g = .7
        elif not road:
            g = 5 - 2 * gr
        else:
            g = (2.4 if abs(vl) > 100 else 9) * MAP['grip']
        nv = vl * math.exp(-(g + (5 if fr else 0)) * dt)
        if vf > 0:
            vf += abs(vl - nv) * .4
        vl = nv
        c.slip = abs(vl)
        sp = math.hypot(vf, vl)
        if road and c.slip > 65 and sp > 110 and self.phase == 'play':
            c.boost = min(1.0, c.boost + dt * .45 * min(1.0, c.slip / 190))
        c.vx, c.vy = fx * vf - fy * vl, fy * vf + fx * vl
        c.x += c.vx * dt
        c.y += c.vy * dt
        self.bounds(c)
        for tx, ty, hx, hy, tr, _, _ in DECO:         # trees, buildings and so on are solid
            dx, dy = c.x - tx, c.y - ty
            rr = tr + CR
            if abs(dx) < rr + hx and abs(dy) < rr + hy:
                nx, ny = max(-hx, min(hx, dx)), max(-hy, min(hy, dy))      # nearest point of the core box
                ex, ey = dx - nx, dy - ny
                d = math.hypot(ex, ey)
                if d >= rr:
                    continue
                if d < .01:                               # dead centre: out through the nearest side
                    if hx - abs(dx) < hy - abs(dy):
                        ex, ey, nx = (1 if dx >= 0 else -1), 0, (hx if dx >= 0 else -hx)
                    else:
                        ex, ey, ny = 0, (1 if dy >= 0 else -1), (hy if dy >= 0 else -hy)
                    d = 1
                ux, uy = ex / d, ey / d
                c.x, c.y = tx + nx + ux * rr, ty + ny + uy * rr
                vn = c.vx * ux + c.vy * uy
                if vn < 0:
                    c.vx, c.vy = (c.vx - ux * vn * 1.4) * .85, (c.vy - uy * vn * 1.4) * .85
                    if vn < -130 and not self.demo:
                        self.own = c.i
                        self.play('bump')
                        self.buzz(c, .8, .4, 160)
                        self.burst(c.x - ux * 10, c.y - uy * 10, 8, [MAP['dust'], WHITE], 40, 130, 3, -3, .4)
                        self.own = None
        if c.ramp_cd <= 0 and sp > 110:
            for rx, ry, ra in RAMPS:
                dx, dy = c.x - rx, c.y - ry
                if abs(dx * math.cos(ra) + dy * math.sin(ra)) < 11 and abs(-dx * math.sin(ra) + dy * math.cos(ra)) < HW:
                    self.own = c.i
                    self.launch(c, max(.35, min(.62, .3 + sp / 900)))
                    self.own = None
                    c.boost = min(1.0, c.boost + .15)
                    break
        if c.spin <= 0 and not self.remote:
            for ol in self.oils:
                if (ol[3] != c.i or ol[4] <= 0) and (c.x - ol[0]) ** 2 + (c.y - ol[1]) ** 2 < 22 ** 2 and c.ghost <= 0:
                    if self.blocked(c):
                        ol[2] = 0
                        break
                    c.spin, c.spin_dir = 1.0, random.choice((-1, 1))
                    self.stats['spins'] += 1
                    self.play('oil')
                    self.buzz(c, .6, .6, 700)
                    break
        if self.phase == 'play' and c.item is None and not self.remote:
            for s in self.spots:
                if s[2] <= 0 and (c.x - s[0]) ** 2 + (c.y - s[1]) ** 2 < 24 ** 2:
                    c.item, c.held, s[2] = random.choices(ITEMS, ITEM_W)[0], 0.0, 7.0
                    self.stats['pickups'] += 1
                    col = ITEM[c.item][1]
                    self.pop(c, c.item)
                    self.ring(s[0], s[1], 6, 58, .4, col, 4)
                    self.ring(s[0], s[1], 4, 36, .3, WHITE, 2, delay=.05)
                    self.burst(s[0], s[1], 16, [(255, 214, 96), col, WHITE], 60, 190, 4, -4, .5)
                    if c.ctrl[0] != 'cpu':
                        self.play('pick', only=c)
                    break
        if c.item:
            c.held += dt
        if self.replay:
            return
        rx, ry = c.x - fx * 11, c.y - fy * 11
        w = ((rx - fy * 7, ry + fx * 7), (rx + fy * 7, ry - fx * 7))
        if road:
            mark, col = (c.slip > 60 or p.hb) and sp > 50, (26, 26, 30, 70)
        else:
            mark, col = sp > 40, (*MAP['rut'], 80)
        if mark and c.rw:
            for k in (0, 1):
                pygame.draw.line(self.skid, col, (c.rw[k][0] / PX, c.rw[k][1] / PX), (w[k][0] / PX, w[k][1] / PX), 1)
        c.rw = w
        if mark and random.random() < (.18 if road else .12 + .3 * gr) and len(self.parts) < 400:
            pc = (233, 236, 230) if road else MAP['dust']
            self.parts.append([rx + random.uniform(-5, 5), ry + random.uniform(-5, 5), -c.vx * .1, -c.vy * .1,
                               4, 14 if road else 6, .8, .8, pc, 90 if road else 150])

    def bounds(self, c):
        if c.x < CR:
            c.x, c.vx = CR, abs(c.vx) * .5
        elif c.x > W - CR:
            c.x, c.vx = W - CR, -abs(c.vx) * .5
        if c.y < CR:
            c.y, c.vy = CR, abs(c.vy) * .5
        elif c.y > H - CR:
            c.y, c.vy = H - CR, -abs(c.vy) * .5

    def update(self, dt, inputs):
        if self.phase == 'count':
            self.phase_t -= dt
            n = math.ceil(self.phase_t)
            if n != self.last_n and n > 0:
                self.last_n = n
                run = [c for c in self.alive() if c is not self.it]
                sub = f'run, {run[0].name}!' if len(run) == 1 else 'everybody run!'
                why = f' ({self.why_it})' if self.why_it and not self.demo and (self.round == 1 or not self.duel) else ''
                self.banner(str(n), f'{self.it.name} is IT{why} - {sub}', self.it.col, .9)
                if not self.demo:
                    self.play('beep')
            if self.phase_t <= 0:
                self.phase = 'play'
                self.it.frz = 1.5
                self.banner('GO!', '', YEL, .8)
                if not self.demo:
                    self.play('go')
        elif self.phase == 'play':
            was = math.ceil(self.time_left)
            self.time_left -= dt
            self.score(dt)
            if not self.demo and self.time_left <= 10 and math.ceil(self.time_left) != was and self.time_left > 0:
                self.play('tick')
            if self.time_left <= 0:
                self.time_left = 0
                self.end_round()
        elif self.phase == 'roundEnd':
            self.phase_t -= dt
            if self.phase_t <= 0:
                if self.winner:
                    self.phase = 'over'
                else:
                    self.next_round()
        self.tag_cd -= dt
        self.flash -= dt
        self._itf_t -= dt
        if self.ban:
            self.ban[3] -= dt
            if self.ban[3] <= 0:
                self.ban = None
        al = self.alive()
        self.drive(al, dt, inputs)
        if self.phase == 'play':
            self.step_items(dt)
            self.magnets(al, dt)
        self.collide(al)
        self.fade(al, dt)

    def drive(self, al, dt, inputs):
        for c in al:
            if c.slow > 0:
                c.slow -= dt
            if self.phase != 'play' or c.frz > 0 or c.ice > 0:
                c.inp = Inp()
            elif c.ai:
                self.think(c, self.foe(c), dt)
            else:
                c.inp = inputs(c)
            self.step(c, dt * (.45 if c.slow > 0 else 1))

    def collide(self, al):
        for i in range(len(al)):
            a = al[i]
            for j in range(i + 1, len(al)):
                b = al[j]
                dx, dy = b.x - a.x, b.y - a.y
                R = 26 + (9 if a.big > 0 else 0) + (9 if b.big > 0 else 0)
                if abs(dx) > R or abs(dy) > R or (a.air > 0) != (b.air > 0) or a.ghost > 0 or b.ghost > 0:
                    continue
                d = math.hypot(dx, dy)
                if not 0 < d < R:
                    continue
                ma, mb = (5 if a.big > 0 else 1), (5 if b.big > 0 else 1)      # giants barely move
                ka, kb = 2 * mb / (ma + mb), 2 * ma / (ma + mb)
                nx, ny, ov = dx / d, dy / d, (R - d) / 2
                a.x -= nx * ov * ka
                a.y -= ny * ov * ka
                b.x += nx * ov * kb
                b.y += ny * ov * kb
                rv = (b.vx - a.vx) * nx + (b.vy - a.vy) * ny
                if rv < 0:
                    jj = -1.4 * rv / 2
                    a.vx -= nx * jj * ka
                    a.vy -= ny * jj * ka
                    b.vx += nx * jj * kb
                    b.vy += ny * jj * kb
                    if rv < -90 and not self.demo:
                        self.burst((a.x + b.x) / 2, (a.y + b.y) / 2, 6, [WHITE, FIRE[1]], 60, 190, 2, -2, .3)
                if not self.remote and self.phase == 'play' and self.tag_cd <= 0 and self.it.frz <= 0 and self.it.ice <= 0 and self.it in (a, b):
                    n = b if self.it is a else a
                    if n.shield > 0:                      # the bubble takes the tag and throws IT back
                        self.blocked(n)
                        self.tag_cd = .5
                        self.knock(self.it, n.x, n.y, 300, .3)
                    else:
                        self.do_tag(n)

    def fade(self, al, dt):
        """Everything that only runs out or flies about."""
        for s in self.spots:
            s[2] -= dt
        for ol in self.oils:
            ol[2] -= dt
            ol[4] -= dt
        self.oils = [o for o in self.oils if o[2] > 0]
        for bo in self.bolts:
            bo[2] -= dt
        self.bolts = [b for b in self.bolts if b[2] > 0 and b[0].alive and b[1].alive]
        for f in self.fxs:
            f.t += dt
        self.fxs = [f for f in self.fxs if f.t < f.dur]
        self.shake = max(0.0, self.shake - self.shake * 7 * dt - 2 * dt)
        for c in al:                                # shocked cars spit sparks
            if c.shock > 0 and random.random() < .3 and len(self.parts) < 400:
                a, sp = random.uniform(0, 6.3), random.uniform(60, 180)
                self.parts.append([c.x + math.cos(a) * 12, c.y + math.sin(a) * 12, math.cos(a) * sp, math.sin(a) * sp,
                                   2, -4, .25, .25, (200, 230, 255), 255])
        for q in self.parts:
            q[0] += q[2] * dt
            q[1] += q[3] * dt
            q[2] *= .96
            q[3] *= .96
            q[4] = max(.5, q[4] + q[5] * dt)
            q[6] -= dt
        self.parts = [q for q in self.parts if q[6] > 0]

    def score(self, dt):
        """Secret danger points: the closer to IT you drive, the faster they come. A frozen IT is worth nothing."""
        it = self.it
        for c in self.alive():
            if c is it:
                continue
            c.rtime += dt
            d = math.hypot(c.x - it.x, c.y - it.y)
            if d < NEAR and it.frz <= 0 and it.ice <= 0:
                c.rpts += dt * PT_RATE * min(1.0, (1 - d / NEAR) * 1.12)

    # ---- online: what the host sends, and what a friend's game makes of it
    def pack_net(self):
        """The whole moving world in about 550 bytes. Danger points are left out: they stay secret until the end."""
        cs = self.cars
        out = [NET_HEAD.pack(self.round & 255, PHASES.index(self.phase), self.it.i, sum(1 << c.i for c in cs if c.alive),
                             u16(self.time_left * 100), u16(self.phase_t * 1000),
                             sum(1 << k for k, s in enumerate(self.spots) if s[2] <= 0) & 0xffff, len(cs))]
        for c in cs:
            p = c.inp
            out.append(NET_CAR.pack(
                pos16(c.x), pos16(c.y), ang16(c.a), i16(c.vx * 20), i16(c.vy * 20), round(p.t * 127), round(p.s * 127),
                (1 if p.hb else 0) | (2 if p.b else 0) | (4 if c.jet else 0) | (8 if c.bst else 0) | (16 if c.spin_dir > 0 else 0),
                int(max(0, min(1, c.boost)) * 255), 255 if c.item is None else ITEMS.index(c.item),
                *(u16(getattr(c, a) * 1000) for a in NET_TIMERS)))
        rk, tw, ol = self.rockets[:12], self.twisters[:12], self.oils[-24:]
        out.append(bytes((len(rk), len(tw), len(ol))))
        out += [NET_ROCKET.pack(pos16(r[0]), pos16(r[1]), ang16(r[2]), r[3].i, 255 if r[4] is None else r[4].i, u16(r[5] * 1000)) for r in rk]
        out += [NET_TWIST.pack(pos16(w[0]), pos16(w[1]), ang16(w[2]), u16(w[3] * 1000), w[4].i) for w in tw]
        out += [NET_OIL.pack(pos16(o[0]), pos16(o[1]), u16(o[2] * 1000)) for o in ol]
        return b''.join(out)

    def start_remote(self, rows, duel):
        """Get ready to show the host's match. rows: (name, ctrl, speed factor, wins)."""
        self.start_demo()
        self.demo, self.remote, self.duel, self.round = False, True, duel, -1
        self.cars = []
        for i, (name, ctrl, k, wins) in enumerate(rows):
            c = Car(i, COLORS[i], name, ctrl)
            c.ai, c.k, c.wins = None, k, wins
            c.rem = Inp()
            self.cars.append(c)
        self.it = self.cars[0]
        self.parts, self.oils, self.bolts, self.fxs, self.rockets, self.twisters = [], [], [], [], [], []
        self.ban = None

    def apply_net(self, blob, ahead):
        """Take over the host's state, then replay the last moments: `ahead` lists this computer's inputs the host has
        not used yet, one per tick. So our own car obeys at once and everybody is drawn at the same point in time."""
        rnd, ph, it, alive, tl, pt, spots, n = NET_HEAD.unpack_from(blob)
        p = NET_HEAD.size
        if n != len(self.cars) or it >= n or ph >= len(PHASES):
            raise ValueError('not our match')
        new = rnd != self.round
        rows = [NET_CAR.unpack_from(blob, p + k * NET_CAR.size) for k in range(n)]
        p += n * NET_CAR.size
        nr, nt, no = blob[p:p + 3]
        p += 3
        lists = []
        for st, m in ((NET_ROCKET, nr), (NET_TWIST, nt), (NET_OIL, no)):
            lists.append([st.unpack_from(blob, p + k * st.size) for k in range(m)])
            p += m * st.size
        if new:
            self.round, self.ban = rnd, None if self.round > 0 else self.ban
            self.parts, self.bolts, self.fxs, self.shake, self.flash = [], [], [], 0.0, 0.0
            self.skid.fill((0, 0, 0, 0))
        self.phase, self.it, self.time_left, self.phase_t = PHASES[ph], self.cars[it], tl / 100, pt / 1000
        self.spots = [[x, y, 0.0 if spots >> k & 1 else 9.0] for k, (x, y, *_) in enumerate(ITEM_SPOTS)]
        was = [(c.x + c.ox, c.y + c.oy, c.a + c.oa) for c in self.cars]
        for c, r in zip(self.cars, rows):
            c.alive = bool(alive >> c.i & 1)
            c.x, c.y, c.a, c.vx, c.vy = un16(r[0]), un16(r[1]), r[2] * 2 * math.pi / 65536, r[3] / 20, r[4] / 20
            f = r[7]
            c.rem = Inp(max(-1, r[5] / 127), max(-1, r[6] / 127), f & 1, f >> 1 & 1)
            c.jet, c.bst, c.spin_dir = bool(f & 4), bool(f & 8), 1 if f & 16 else -1
            c.boost = r[8] / 255
            c.item = ITEMS[r[9]] if r[9] < len(ITEMS) else None
            for a, v in zip(NET_TIMERS, r[10:]):
                setattr(c, a, v / 1000)
            c.airmax = max(c.airmax, .01)
        car = lambda i: self.cars[i] if i < n else None
        k = len(ahead) * DT
        self.rockets = [[un16(x) + math.cos(a * 2 * math.pi / 65536) * 470 * k, un16(y) + math.sin(a * 2 * math.pi / 65536) * 470 * k,
                         a * 2 * math.pi / 65536, car(o) or self.cars[0], car(t), l / 1000] for x, y, a, o, t, l in lists[0]]
        self.twisters = [[un16(x), un16(y), a * 2 * math.pi / 65536, l / 1000, car(o) or self.cars[0]] for x, y, a, l, o in lists[1]]
        self.oils = [[un16(x), un16(y), l / 1000, 0, 0.0] for x, y, l in lists[2]]
        al = self.alive()
        self.quiet = self.replay = True
        try:
            for inp in ahead:
                self.drive(al, DT, lambda c: inp if c.i == self.me else c.rem)
                if self.phase == 'play':
                    self.magnets(al, DT)
                self.collide(al)
        finally:
            self.quiet = self.replay = False
        for c, (x, y, a) in zip(self.cars, was):         # slide over to the right place instead of jumping
            c.ox, c.oy, c.oa = x - c.x, y - c.y, math.remainder(a - c.a, 2 * math.pi)
            if new or c.ox * c.ox + c.oy * c.oy > 90 ** 2:
                c.ox = c.oy = c.oa = 0.0
                c.rw = None

    def predict(self, dt, inp, frozen=False):
        """One tick of a friend's game: like update(), but tags, items and the clock belong to the host."""
        self.flash -= dt
        if self.ban:
            self.ban[3] -= dt
            if self.ban[3] <= 0:
                self.ban = None
        al = self.alive()
        if not frozen:                                   # frozen: the line is dead, so do not guess any further
            if self.phase == 'play':
                self.time_left = max(0.0, self.time_left - dt)
            for c in al:
                self.quiet = c.i != self.me
                self.drive([c], dt, lambda q: inp if q.i == self.me else q.rem)
            self.quiet = False
            if self.phase == 'play':
                self.step_items(dt)
                self.magnets(al, dt)
            self.quiet = True
            self.collide(al)
            self.quiet = False
        k = math.exp(-14 * dt)
        for c in self.cars:
            c.ox, c.oy, c.oa = c.ox * k, c.oy * k, c.oa * k
        self.fade(al, dt)

    def show(self, ev):
        """Play one effect the host told us about. Checked first: it came over the internet."""
        own, kind, *a = ev
        if own == self.me and self.me is not None and own >= 0:
            return
        num = lambda v, lo=-2000, hi=4000: max(lo, min(hi, float(v))) if float(v) == float(v) else 0.0
        col = lambda v: tuple(max(0, min(255, int(q))) for q in v[:3]) if len(v) >= 3 else WHITE
        if kind == 's':
            self.snd.play(str(a[0]))
        elif kind == 'n':
            life = num(a[3], .1, 5)
            self.ban = [str(a[0])[:40], str(a[1])[:110], col(a[2]), life, life]
        elif kind == 'z':
            if self.me is not None and self.me >= 0:
                self.rumble(self.cars[self.me], num(a[0], 0, 1), num(a[1], 0, 1), int(num(a[2], 0, 1500)))
        elif kind == 'w':
            self.flash = num(a[0], 0, .4)
        elif kind == 'k':
            self.shake = min(9.0, max(self.shake, num(a[0], 0, 9)))
        elif kind == 'l':
            s, d = self.cars[int(a[0])], self.cars[int(a[1])]
            life = num(a[2], .2, 2)
            self.bolts.append([s, d, life, life])
        elif kind == 'b':
            cols = [col(q) for q in a[3][:12]] or [WHITE]
            self.burst(num(a[0]), num(a[1]), int(num(a[2], 0, 40)), cols, num(a[4], 0, 600), num(a[5], 0, 600), num(a[6], 1, 14),
                       num(a[7], -20, 20), num(a[8], .1, 2), int(num(a[9], 0, 255)), num(a[10]), num(a[11], 0, 4))
        elif kind == 'f':
            what, x, y, dur, c, x_, car, top, delay = a
            dur = num(dur, .05, 4)
            if what == 'pop':
                x_ = str(x_)
                if x_ not in ITEM:
                    return
            elif what in ('ring', 'trail'):
                x_ = tuple(num(q) for q in x_)
                if len(x_) != (3 if what == 'ring' else 2):
                    return
                if what == 'ring':
                    x_ = (x_[0], x_[1], int(x_[2]))
            elif what == 'spikes':
                x_ = [(num(q[0]), num(q[1])) for q in x_[:40]]
            elif what in ('star', 'ball', 'beam', 'tint'):
                x_ = num(x_, 0, 255)
            else:
                return
            car = self.cars[int(car)] if car is not None else None
            if what == 'pop' and car is None:
                return
            if len(self.fxs) < 300:
                self.fxs.append(Fx(what, num(x), num(y), dur, col(c), x_, car, bool(top), num(delay, 0, 2)))


# ------------------------------------------------------------------ drawing: pixel art + sprite stacking
# The world is drawn on a 640x400 canvas (one art pixel = PX x PX screen pixels) and scaled up with
# nearest-neighbour. Cars, trees, item crates and ramps are sprite stacks: a pile of flat pixel-art
# slices, each rotated the same way and drawn one pixel higher than the one below it.
NANG = 64            # pre-rotated angles per stacked sprite
LIFT = 14            # art pixels a car rises at the top of a jump
OUTLINE = (16, 20, 18)
BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16.0


def shade(c, f):
    return tuple(max(0, min(255, int(v * f))) for v in c[:3])


def mix(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def font(size, bold=True, _c={}):
    k = (size, bold)
    if k not in _c:
        try:
            _c[k] = pygame.font.SysFont('bahnschrift,segoeuisemibold,arialblack,arial', size, bold=bold)
        except Exception:
            _c[k] = pygame.font.Font(None, size + 6)
    return _c[k]


_TXT = {}


def text(surf, s, size, col, pos, anchor='center', bold=True, shadow=True):
    """Pixel text: never anti-aliased; big sizes are drawn at half size and doubled so they sit on the art grid."""
    key = (s, size, col, bold, shadow)
    img = _TXT.get(key)
    if img is None:
        chunky = size >= 24
        f = font(size // PX if chunky else size, bold)
        fg = f.render(s, False, col)
        if chunky:
            fg = pygame.transform.scale(fg, (fg.get_width() * PX, fg.get_height() * PX))
        off = PX if chunky else 1
        img = pygame.Surface((fg.get_width() + off, fg.get_height() + off), pygame.SRCALPHA)
        if shadow:
            sh = f.render(s, False, (8, 14, 10))
            if chunky:
                sh = pygame.transform.scale(sh, fg.get_size())
            img.blit(sh, (off, off))
        img.blit(fg, (0, 0))
        if len(_TXT) > 600:
            _TXT.clear()
        _TXT[key] = img
    r = img.get_rect(**{anchor: pos})
    surf.blit(img, r)
    return r


_BOX = {}


def box(surf, rect, fill=(10, 24, 15), alpha=215, border=None, radius=6):
    """A chunky pixel panel (drawn on the art grid, then doubled)."""
    r = pygame.Rect(rect)
    key = (r.w, r.h, fill, alpha, border, radius)
    img = _BOX.get(key)
    if img is None:
        w, h = max(1, r.w // PX), max(1, r.h // PX)
        s = pygame.Surface((w, h), pygame.SRCALPHA)
        rad = max(0, min(radius // PX, w // 2, h // 2))
        pygame.draw.rect(s, (*fill, alpha), s.get_rect(), border_radius=rad)
        if border:
            pygame.draw.rect(s, (*border, 255), s.get_rect(), 1, border_radius=rad)
        elif h > 4:
            pygame.draw.line(s, (*mix(fill, (255, 255, 255), .14), alpha), (rad + 1, 0), (w - rad - 2, 0))
        img = pygame.transform.scale(s, (w * PX, h * PX))
        if len(_BOX) > 400:
            _BOX.clear()
        _BOX[key] = img
    surf.blit(img, r.topleft)


def pill(surf, rect, alpha=205, col=(10, 24, 15), radius=None):
    r = pygame.Rect(rect)
    box(surf, r, col, alpha, None, min(r.w, r.h) // 2 if radius is None else radius)


# ---- sprite stacking
def layer(w, h, ops):
    """One slice: ops are (colour, x0, y0, x1, y1[, round]) filled rects, inclusive; round trims the corners."""
    s = pygame.Surface((w, h), pygame.SRCALPHA)
    for op in ops:
        col, x0, y0, x1, y1 = op[:5]
        s.fill(col, (x0, y0, x1 - x0 + 1, y1 - y0 + 1))
        if len(op) > 5 and op[5]:
            for p in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
                s.set_at(p, (0, 0, 0, 0))
    return s


def outlined(s, col=OUTLINE):
    sil = pygame.mask.from_surface(s).to_surface(setcolor=(*col, 255), unsetcolor=(0, 0, 0, 0))
    out = pygame.Surface((s.get_width() + 2, s.get_height() + 2), pygame.SRCALPHA)
    for d in ((0, 1), (2, 1), (1, 0), (1, 2)):
        out.blit(sil, d)
    out.blit(s, (1, 1))
    return out


def stack(layers, deg, step=1, outline=True):
    """Rotate every slice by deg and pile them up step pixels apart.
    Returns (image, ax, ay): (ax, ay) is the ground centre of the bottom slice inside the image."""
    rots = [pygame.transform.rotate(l, deg) for l in layers]
    mw = max(r.get_width() for r in rots)
    mh = max(r.get_height() for r in rots)
    h = mh + step * (len(rots) - 1)
    out = pygame.Surface((mw, h), pygame.SRCALPHA)
    for i, r in enumerate(rots):
        out.blit(r, r.get_rect(center=(mw / 2, h - mh / 2 - i * step)))
    ax, ay = mw / 2, h - mh / 2
    if outline:
        out = outlined(out)
        ax, ay = ax + 1, ay + 1
    return out, ax, ay


def car_layers(col):
    """A little coupe, 22 x 13 art pixels, nose pointing +x, 7 slices tall."""
    B, D, L = col, shade(col, .62), mix(col, (255, 255, 255), .35)
    T, K, G, G2 = (22, 22, 26), (36, 38, 42), (60, 96, 150), (150, 205, 245)
    HL, TL, WT = (255, 244, 190), (205, 30, 40), (245, 245, 245)
    tyres = [(T, 4, 0, 7, 1), (T, 4, 11, 7, 12), (T, 14, 0, 17, 1), (T, 14, 11, 17, 12)]
    return [
        layer(22, 13, [(K, 2, 2, 19, 10)] + tyres),
        layer(22, 13, [(D, 1, 1, 20, 11, 1)] + tyres),
        layer(22, 13, [(B, 1, 1, 20, 11, 1), (HL, 20, 2, 20, 3), (HL, 20, 9, 20, 10), (TL, 1, 2, 1, 3), (TL, 1, 9, 1, 10)]),
        layer(22, 13, [(B, 1, 1, 20, 11, 1), (WT, 2, 5, 20, 5), (WT, 2, 7, 20, 7), (L, 15, 2, 19, 2), (L, 15, 10, 19, 10),
                       (HL, 20, 2, 20, 2), (HL, 20, 10, 20, 10)]),
        layer(22, 13, [(B, 6, 2, 15, 10, 1), (G, 14, 3, 15, 9), (G, 6, 3, 6, 9), (G, 8, 2, 12, 2), (G, 8, 10, 12, 10),
                       (K, 1, 3, 2, 3), (K, 1, 9, 2, 9)]),
        layer(22, 13, [(L, 7, 3, 13, 9, 1), (G2, 14, 4, 14, 8), (K, 0, 1, 2, 11)]),
        layer(22, 13, [(L, 8, 4, 12, 8, 1), (WT, 8, 5, 12, 5), (WT, 8, 7, 12, 7), (D, 0, 1, 0, 11)]),
    ]


class CarArt:
    def __init__(self, col):
        L = car_layers(col)
        sh = layer(22, 13, [((0, 0, 0, 85), 1, 1, 20, 11, 1)])
        self.frames, self.shadows = [], []
        for k in range(NANG):
            deg = k * 360 / NANG
            self.frames.append(stack(L, deg))
            r = pygame.transform.rotate(sh, deg)
            self.shadows.append((r, r.get_width() / 2, r.get_height() / 2))

    @staticmethod
    def frame(a):
        return round(-a / (2 * math.pi) * NANG) % NANG


def tree_art(r_world, seed, cols=((24, 62, 32), (44, 104, 46), (104, 170, 78))):
    rnd = random.Random(seed)
    R = max(5, int(r_world / PX) + 1)
    n = R + 5
    size = 2 * R + 3
    c0 = size // 2
    layers = [layer(size, size, [((92, 62, 38), c0 - 1, c0 - 1, c0, c0)]) for _ in range(3)]
    dark, mid, light = cols
    for i in range(n):
        t = i / (n - 1)
        rr = max(1.0, R * math.sin(math.pi * (.15 + .85 * t)) ** .6)
        col = mix(dark, mid, min(1.0, t * 1.7)) if t < .6 else mix(mid, light, (t - .6) / .4)
        s = pygame.Surface((size, size), pygame.SRCALPHA)
        pygame.draw.circle(s, col, (c0, c0), int(rr))
        if rr > 2:                                   # sunlit top-left, leafy speckles
            pygame.draw.circle(s, mix(col, light, .35), (c0 - int(rr * .35), c0 - int(rr * .35)), int(rr * .45))
        for _ in range(int(rr * rr * .6)):
            a, d = rnd.uniform(0, 6.3), rnd.uniform(0, rr)
            px, py = int(c0 + math.cos(a) * d), int(c0 + math.sin(a) * d)
            if 0 <= px < size and 0 <= py < size and s.get_at((px, py))[3]:
                s.set_at((px, py), shade(col, rnd.choice((.78, .85, 1.2))))
        layers.append(s)
    return stack(layers, 0)


def speckle(s, rnd, n, f=(.78, .85, 1.2)):
    w, h = s.get_size()
    for _ in range(n):
        p = rnd.randrange(w), rnd.randrange(h)
        q = s.get_at(p)
        if q[3]:
            s.set_at(p, shade(q, rnd.choice(f)))
    return s


def disc(size, r, col, hi=None):
    s = pygame.Surface((size, size), pygame.SRCALPHA)
    c = size // 2
    pygame.draw.circle(s, col, (c, c), max(1, int(r)))
    if hi and r > 2:
        pygame.draw.circle(s, hi, (c - int(r * .35), c - int(r * .35)), int(r * .45))
    return s


def pine_art(r_world, seed):
    """Snowy pine: three skirts of needles, each one wide at the bottom, snow on every rim."""
    rnd = random.Random(seed)
    R = max(5, int(r_world / PX) + 1)
    size = 2 * R + 3
    L = [layer(size, size, [((88, 62, 44), size // 2 - 1, size // 2 - 1, size // 2, size // 2)]) for _ in range(3)]
    n = 3 * 6
    for i in range(n):
        tier, k = divmod(i, 6)
        rr = max(1, (R - tier * R * .27) * (1 - k * .13))
        col = mix((22, 62, 58), (52, 110, 88), i / n)
        s = disc(size, rr, col, mix(col, (150, 200, 180), .25))
        speckle(s, rnd, int(rr * rr * .5))
        if k >= 4:
            s = disc(size, rr, (228, 238, 250), WHITE)
        L.append(s)
    L.append(disc(size, 1, WHITE))
    return stack(L, 0)


def cactus_art(r_world, seed):
    rnd = random.Random(seed)
    size, c, H_ = 19, 9, rnd.randrange(15, 21)
    base, hi = (62, 128, 70), (120, 184, 96)
    a1, a2 = rnd.randrange(5, 8), rnd.randrange(7, 11)
    L = []
    for z in range(H_):
        s = pygame.Surface((size, size), pygame.SRCALPHA)
        pygame.draw.circle(s, base if z < H_ - 1 else hi, (c, c), 3 if z < H_ - 2 else 2)
        s.fill(hi, (c - 2, c - 1, 1, 2))
        if z % 3 == 1:
            s.fill((228, 226, 170), (c + 1, c + 2, 1, 1))
        for side, z0, top in ((-1, a1, H_ - 4), (1, a2, H_ - 2)):
            if z == z0:
                s.fill(base, (c - 7 if side < 0 else c + 2, c - 1, 6, 3))
            elif z0 < z < top:
                s.fill(base if z < top - 1 else hi, (c - 7 if side < 0 else c + 5, c - 1, 3, 3))
        L.append(s)
    if rnd.random() < .4:
        L.append(layer(size, size, [((240, 110, 150), c - 1, c - 1, c + 1, c + 1)]))
    return stack(L, 0)


def rock_art(r_world, seed, col, glow=None):
    rnd = random.Random(seed)
    R = max(5, int(r_world / PX))
    size = 2 * R + 5
    c = size // 2
    pts = [(math.cos(a / 9 * 2 * math.pi) * rnd.uniform(.75, 1.05), math.sin(a / 9 * 2 * math.pi) * rnd.uniform(.7, 1)) for a in range(9)]
    n = max(5, int(R * .9))
    L = []
    for z in range(n):
        k = 1 - (z / n) ** 2 * .6
        s = pygame.Surface((size, size), pygame.SRCALPHA)
        cc = mix(shade(col, .6), shade(col, 1.25), z / (n - 1))
        pygame.draw.polygon(s, cc, [(c + x * R * k, c + y * R * k) for x, y in pts])
        speckle(s, rnd, R * 4, (.82, .9, 1.12))
        if glow and z in (1, 2):
            sil = pygame.mask.from_surface(s)
            for x, y in sil.outline()[::2]:
                s.set_at((x, y), glow)
        L.append(s)
    return stack(L, 0)


def snag_art(r_world, seed):
    """A burnt tree: bare trunk and branches."""
    rnd = random.Random(seed)
    size, c, n = 23, 11, 20
    arms = [(rnd.uniform(0, 6.3), rnd.randrange(6, 13)) for _ in range(5)]
    L = []
    for z in range(n):
        col = mix((34, 26, 28), (74, 58, 56), z / n)
        s = disc(size, 2 if z < 9 else 1, col)
        for a, z0 in arms:
            k = z - z0
            if 0 <= k < 7:
                x, y = c + math.cos(a) * (2 + k), c + math.sin(a) * (2 + k)
                s.fill(col, (int(x), int(y), 2, 1))
        if z == 1:
            s.fill((255, 130, 50), (c - 2, c + 1, 4, 1))
        L.append(s)
    return stack(L, 0)


NEON = [(255, 70, 170), (60, 220, 255), (255, 190, 60), (150, 110, 255), (90, 255, 170)]


def building_art(hx, hy, tall, seed):
    rnd = random.Random(seed)
    w, h = int(2 * hx / PX) + 3, int(2 * hy / PX) + 3
    wall = rnd.choice([(74, 70, 104), (92, 74, 98), (62, 82, 112), (104, 84, 88), (70, 88, 96)])
    neon = rnd.choice(NEON)
    lit = [(255, 226, 140), (255, 200, 110), (150, 220, 255)]
    L = []
    for z in range(tall):
        s = layer(w, h, [(shade(wall, .72 + .28 * z / tall), 0, 0, w - 1, h - 1)])
        if z % 4 in (1, 2) and 0 < z < tall - 2:              # rows of windows on the wall facing us
            wr = random.Random(seed * 31 + z // 4)
            for x in range(2, w - 2, 3):
                c = wr.choice(lit) if wr.random() < .62 else shade(wall, .45)
                s.fill(c, (x, h - 1, 2, 1))
        if z == tall - 2:
            pygame.draw.rect(s, neon, s.get_rect(), 1)
        L.append(s)
    roof = shade(wall, 1.12)
    L.append(layer(w, h, [(shade(wall, 1.4), 0, 0, w - 1, h - 1), (roof, 1, 1, w - 2, h - 2)]))
    ax, ay = rnd.randrange(2, max(3, w - 9)), rnd.randrange(2, max(3, h - 7))
    for z in range(4):                                        # air con box and an aerial
        L.append(layer(w, h, [(shade(roof, .8 if z < 3 else 1.25), ax, ay, min(w - 2, ax + 5), min(h - 2, ay + 3))]))
    for z in range(5):
        L.append(layer(w, h, [((150, 150, 170) if z < 4 else (255, 60, 60), w - 4, 2, w - 4, 2)]))
    return stack(L, 0)


def container_art(hx, hy, tall, seed):
    rnd = random.Random(seed)
    w, h = int(2 * hx / PX) + 3, int(2 * hy / PX) + 3
    cols = [(196, 74, 58), (58, 112, 176), (70, 146, 92), (222, 164, 58), (150, 150, 156)]
    L = []
    for box_ in range(2 if tall > 9 else 1):
        col = rnd.choice(cols)
        for z in range(7):
            s = layer(w, h, [(shade(col, .8), 0, 0, w - 1, h - 1)])
            for x in range(0, w, 2):
                s.fill(shade(col, .62), (x, h - 1, 1, 1))
            if z in (0, 6):
                s = layer(w, h, [(shade(col, .5 if z == 0 else 1.0), 0, 0, w - 1, h - 1)])
            if z == 6:
                if w > h:
                    for x in range(1, w - 1, 2):
                        s.fill(shade(col, 1.18), (x, 1, 1, h - 2))
                else:
                    for y in range(1, h - 1, 2):
                        s.fill(shade(col, 1.18), (1, y, w - 2, 1))
            L.append(s)
    return stack(L, 0)


def palm_art(r_world, seed):
    """A leaning trunk under a star of drooping leaves."""
    rnd = random.Random(seed)
    size, c, n = 35, 17, rnd.randrange(15, 21)
    lean, turn = rnd.uniform(-.28, .28), rnd.uniform(0, 1)
    L = []
    for z in range(n):
        s = pygame.Surface((size, size), pygame.SRCALPHA)
        x = c + round(lean * z)
        s.fill((150, 108, 66) if z % 3 else (112, 78, 48), (x - 1, c - 1, 3, 2))
        L.append(s)
    top = c + round(lean * n)
    for z in range(6):                                 # leaves: tips low, middle high
        s = pygame.Surface((size, size), pygame.SRCALPHA)
        for k in range(7):
            a = turn + k * 2 * math.pi / 7
            r0, r1 = (8 - z * 1.5, 13 - z * 1.7)
            p0 = (top + math.cos(a) * max(0, r0), c + math.sin(a) * max(0, r0))
            p1 = (top + math.cos(a) * r1, c + math.sin(a) * r1)
            pygame.draw.line(s, mix((30, 104, 62), (116, 196, 84), z / 5), p0, p1, 3 if z < 4 else 2)
        if z == 1:
            for k in range(3):
                s.fill((120, 74, 40), (top - 2 + k * 2, c - 1 + k % 2, 2, 2))
        L.append(s)
    return stack(L, 0)


def pumpkin_art(r_world, seed):
    rnd = random.Random(seed)
    R = max(5, int(r_world / PX))
    size, c = 2 * R + 3, R + 1
    n = max(6, int(R * 1.3))
    base = rnd.choice([(236, 128, 36), (224, 108, 30), (244, 150, 52)])
    L = []
    for z in range(n):
        u = (z + .5) / n
        rr = R * math.sin(math.pi * (.16 + .74 * u)) ** .5
        s = disc(size, rr, shade(base, .66 + .44 * u), shade(base, .8 + .5 * u))
        for k in range(8):                             # ribs
            a = k * math.pi / 4 + .2
            pygame.draw.line(s, shade(base, .52 + .3 * u), (c + math.cos(a) * rr * .45, c + math.sin(a) * rr * .45),
                             (c + math.cos(a) * (rr - 1), c + math.sin(a) * (rr - 1)))
        L.append(s)
    for z in range(3):
        L.append(layer(size, size, [((86, 128, 54) if z < 2 else (120, 160, 70), c - 1, c - 1, c, c)]))
    return stack(L, 0)


def lolly_art(r_world, seed):
    """A striped ball on a stick."""
    rnd = random.Random(seed)
    R = max(6, int(r_world / PX))
    size, c = 2 * R + 3, R + 1
    a, b = rnd.choice([((240, 70, 110), WHITE), ((80, 190, 235), WHITE), ((255, 190, 60), (255, 110, 90)), ((150, 220, 110), WHITE),
                       ((190, 120, 240), (255, 220, 250))])
    L = [layer(size, size, [((250, 246, 240) if z % 3 else (226, 200, 210), c - 1, c - 1, c, c)]) for z in range(9)]
    n = 2 * R - 2
    turn = rnd.uniform(0, 6)
    for z in range(n):
        u = (z + .5) / n
        rr = R * math.sqrt(max(.05, 1 - (2 * u - 1) ** 2))
        s = disc(size, rr, shade(a, .72 + .36 * u))
        for k in range(4):                             # stripes that twist on the way up
            q = turn + k * math.pi / 2 + z * .16
            pygame.draw.polygon(s, shade(b, .78 + .24 * u), [(c, c), (c + math.cos(q) * rr, c + math.sin(q) * rr),
                                                             (c + math.cos(q + .7) * rr, c + math.sin(q + .7) * rr)])
        L.append(s)
    L[-2].fill(WHITE, (c - 2, c - 2, 2, 1))
    return stack(L, 0)


def gumdrop_art(r_world, seed):
    rnd = random.Random(seed)
    R = max(5, int(r_world / PX))
    size, n = 2 * R + 3, int(R * 1.5)
    col = rnd.choice([(255, 96, 120), (110, 214, 120), (255, 176, 66), (120, 170, 255), (206, 120, 240)])
    L = []
    for z in range(n):
        u = z / (n - 1)
        s = disc(size, R * (1 - .62 * u * u), shade(col, .7 + .4 * u), shade(col, .85 + .4 * u))
        for _ in range(R * 2):                         # sugar
            p = rnd.randrange(size), rnd.randrange(size)
            if s.get_at(p)[3]:
                s.set_at(p, mix(col, WHITE, .75))
        L.append(s)
    return stack(L, 0)


def mushroom_art(r_world, seed):
    rnd = random.Random(seed)
    R = max(6, int(r_world / PX) + 1)
    size, c = 2 * R + 3, R + 1
    cap = rnd.choice([(196, 62, 58), (164, 92, 176), (206, 132, 62)])
    L = [disc(size, max(2, R * .3), shade((228, 216, 190), .74 + z * .03)) for z in range(9)]
    n = max(5, int(R * .62))
    dots = [(rnd.uniform(0, 6.3), rnd.uniform(.25, .8)) for _ in range(7)]
    for z in range(n):
        u = z / (n - 1)
        rr = R * math.sqrt(max(.04, 1 - u * u * .96))
        s = disc(size, rr, shade(cap, .66 + .5 * u), shade(cap, .8 + .5 * u))
        for a, q in dots:
            if z == round(math.sqrt(1 - q * q) * (n - 1)):
                s.fill((246, 238, 220), (int(c + math.cos(a) * R * q) - 1, int(c + math.sin(a) * R * q) - 1, 2, 2))
        L.append(s)
    return stack(L, 0)


def block_art(hx, hy, tall, seed):
    """Toy bricks, studs on top."""
    rnd = random.Random(seed)
    w, h = int(2 * hx / PX) + 3, int(2 * hy / PX) + 3
    cols = [(226, 62, 54), (250, 204, 60), (60, 176, 92), (244, 132, 44), (240, 240, 244), (178, 92, 206)]
    rnd.shuffle(cols)
    L = []
    for z in range(tall):
        col = cols[z // 8]
        L.append(layer(w, h, [(shade(col, .58 if z % 8 == 0 else .82), 0, 0, w - 1, h - 1)]))
    L.append(layer(w, h, [(shade(col, 1.12), 0, 0, w - 1, h - 1), (col, 1, 1, w - 2, h - 2)]))
    for z in range(2):
        s = pygame.Surface((w, h), pygame.SRCALPHA)
        for x in range(3, w - 3, 6):
            for y in range(3, h - 3, 6):
                s.fill(shade(col, .8 if z == 0 else 1.2), (x, y, 3, 3))
        L.append(s)
    return stack(L, 0)


AUTUMN = [((110, 44, 24), (196, 84, 34), (246, 160, 62)), ((112, 74, 22), (204, 148, 40), (250, 214, 96)),
          ((92, 30, 28), (168, 52, 40), (226, 108, 66))]


def deco_art(d, seed):
    x, y, hx, hy, r, kind, tall = d
    if kind == 'autumn':
        return tree_art(tall, seed, AUTUMN[seed % 3])
    art = {'palm': palm_art, 'pumpkin': pumpkin_art, 'lolly': lolly_art, 'gumdrop': gumdrop_art, 'mushroom': mushroom_art}.get(kind)
    if art:
        return art(tall, seed)
    if kind == 'block':
        return block_art(hx, hy, tall, seed)
    if kind == 'tree':
        return tree_art(tall, seed)
    if kind == 'pine':
        return pine_art(tall, seed)
    if kind == 'cactus':
        return cactus_art(tall, seed)
    if kind == 'rock':
        hot = MAP['pattern'] == 'lava'
        col = (92, 74, 76) if hot else (128, 130, 146) if MAP['pattern'] == 'crater' else (176, 138, 98)
        return rock_art(tall, seed, col, (255, 120, 40) if hot else None)
    if kind == 'snag':
        return snag_art(tall, seed)
    return (building_art if kind == 'building' else container_art)(hx, hy, tall, seed)


def rocket_frames():
    r, w, k = (225, 60, 50), (240, 240, 240), (70, 70, 80)
    L = [layer(11, 7, [(k, 0, 0, 2, 6), (r, 1, 2, 8, 4)]), layer(11, 7, [(w, 1, 1, 8, 5), (r, 8, 2, 10, 4), (k, 0, 2, 0, 4)]),
         layer(11, 7, [(w, 1, 2, 8, 4), (r, 9, 3, 9, 3), (r, 0, 3, 2, 3)]), layer(11, 7, [(r, 0, 3, 2, 3), (w, 3, 3, 7, 3)])]
    return [stack(L, k_ * 360 / 32) for k_ in range(32)]


QMARK = ['.........', '...###...', '..#...#..', '......#..', '.....#...', '....#....', '.........', '....#....', '.........']
CRATE_COLS = [(245, 176, 40), (240, 96, 80), (200, 100, 240), (70, 160, 250), (70, 210, 130)]


def crate_frames(gold):
    band, light, edge, ink = shade(gold, .78), mix(gold, WHITE, .5), shade(gold, .45), shade(gold, .3)
    Ls = []
    for i in range(10):
        if i in (0, 9):
            s = layer(11, 11, [(edge, 0, 0, 10, 10), (light if i == 9 else gold, 1, 1, 9, 9)])
            if i == 9:
                for y, row in enumerate(QMARK):
                    for x, ch in enumerate(row):
                        if ch == '#':
                            s.set_at((x + 1, y + 1), ink)
        else:
            s = layer(11, 11, [(WHITE if i in (4, 5) else band if i < 4 else gold, 0, 0, 10, 10)] +
                      [(edge, x, y, x, y) for x in (0, 10) for y in (0, 10)] +
                      [(light, x, y, x, y) for x, y in ((5, 0), (5, 10), (0, 5), (10, 5))])
        Ls.append(s)
    return [stack(Ls, k * 360 / 32) for k in range(32)]


def ramp_art(deg):
    """A two-way tabletop ramp: plank slopes up from both ends to a flat deck, steel side panels.
    x runs along the road (the way cars jump), y across it. Each slope is lit by which way it faces
    (light from the top-left of the screen), so the shape reads as 3D. Returns (image, ax, ay, shadow)."""
    S, D, N = 11, 8, 9                     # slope length, deck length, slices tall
    L, Wd = 2 * S + D, int(2 * HW / PX) - 2
    th = math.radians(deg)
    face = -math.cos(th) * -.707 + math.sin(th) * -.707      # how much the first slope faces the light
    wood = (170, 120, 68)
    slope_a = shade(wood, 1 + .42 * face)
    slope_b = shade(wood, 1 - .42 * face)
    deck = shade(wood, 1.18)
    steel, steel_hi = (62, 66, 74), (96, 102, 112)
    layers = []
    for i in range(N):
        x0 = round(i * S / (N - 1))
        x1 = L - 1 - x0
        top = i == N - 1
        s = pygame.Surface((L, Wd), pygame.SRCALPHA)
        for x in range(x0, x1 + 1):
            if top:
                col = deck
            else:
                col = slope_a if x < L / 2 else slope_b
                step = round(x * (N - 1) / S) if x < L / 2 else round((L - 1 - x) * (N - 1) / S)
                if step % 2:
                    col = shade(col, .9)    # each step up the slope is its own plank
            s.fill(col, (x, 2, 1, Wd - 4))
        if top:
            for x in range(x0, x1 + 1):
                if (x - x0) % 3 == 2:
                    s.fill(shade(deck, .82), (x, 2, 1, Wd - 4))       # deck plank seams
            for y in range(2, Wd - 2):                                # hazard paint on both lips
                stripe = YEL if (y // 2) % 2 == 0 else (34, 34, 36)
                s.set_at((x0, y), stripe)
                s.set_at((x1, y), stripe)
        rail = steel_hi if top else steel                             # steel side panels
        s.fill(rail, (x0, 0, x1 - x0 + 1, 2))
        s.fill(rail, (x0, Wd - 2, x1 - x0 + 1, 2))
        if i % 3 == 0:
            s.fill((140, 146, 156), (x0, 0, x1 - x0 + 1, 1))          # bolted bands on the panel
            s.fill((140, 146, 156), (x0, Wd - 1, x1 - x0 + 1, 1))
        layers.append(s)
    img, ax, ay = stack(layers, deg)
    sh = pygame.transform.rotate(layer(L + 4, Wd + 2, [((0, 0, 0, 80), 0, 0, L + 3, Wd + 1, 1)]), deg)
    return img, ax, ay, sh


def build_bg():
    """Pixel-art ground of the current map at 640x400: dithered, darker and rougher away from the road."""
    m = MAP
    ys = (np.arange(LH) + .5) * PX / FC - .5
    xs = (np.arange(LW) + .5) * PX / FC - .5
    y0 = np.clip(np.floor(ys).astype(int), 0, FH - 1)
    y1 = np.clip(y0 + 1, 0, FH - 1)
    x0 = np.clip(np.floor(xs).astype(int), 0, FW - 1)
    x1 = np.clip(x0 + 1, 0, FW - 1)
    fy = np.clip(ys - np.floor(ys), 0, 1)[:, None]
    fx = np.clip(xs - np.floor(xs), 0, 1)[None, :]
    D = (DF[y0][:, x0] * (1 - fx) + DF[y0][:, x1] * fx) * (1 - fy) + (DF[y1][:, x0] * (1 - fx) + DF[y1][:, x1] * fx) * fy
    x = np.clip((D - HW) / GRASS_DEEP, 0, 1)
    R = x * x * (3 - 2 * x)
    Y, X = np.mgrid[0:LH, 0:LW]
    th = BAYER[Y % 4, X % 4]
    rng = np.random.default_rng(3)
    noise = rng.random((LH, LW))
    gpal = np.array(m['ground'], float)
    pat = m['pattern']
    if pat == 'mow':
        stripe = ((X + Y // 2) // 12) % 2
    elif pat in ('dune', 'drift'):
        stripe = (np.sin((Y + 5 * np.sin(X / 19) + 3 * np.sin(X / 7 + Y / 23)) / (4.2 if pat == 'dune' else 6.5)) > .35) * 1.0
    elif pat == 'dirt':
        stripe = (np.sin(X / 31 + np.sin(Y / 17) * 2) + np.sin(Y / 23 + np.sin(X / 29) * 2) > .5) * 1.0
    else:
        stripe = np.zeros((LH, LW))
    k = 1 if pat in ('dune', 'drift') else 1 - R
    gv = R * 3.3 + stripe * .7 * k + (th - .5) * .9 + (noise - .5) * (.2 if pat in ('tiles', 'drift') else .5)
    ground = gpal[np.clip(np.floor(gv + .2).astype(int), 0, 4)]
    if pat == 'carpet':                                               # a rug of soft squares
        ground *= np.where((X // 16 + Y // 16) % 2 == 0, 1.12, .96)[..., None]
        ground[(X % 16 == 8) & (Y % 16 == 8)] = (232, 226, 180)
        ground[(np.abs(X % 32 - 16) + np.abs(Y % 32 - 16) == 7)] *= 1.18
    if pat == 'crater':
        cr = random.Random(21)
        for _ in range(90):
            cx, cy, r = cr.randrange(LW), cr.randrange(LH), cr.choice((3, 4, 5, 7, 10, 14))
            if DF[min(FH - 1, cy * PX // FC), min(FW - 1, cx * PX // FC)] < HW + r * PX:
                continue
            q = np.hypot(X - cx, (Y - cy) * 1.35)
            ground[q < r] *= .8
            ground[(q < r) & (Y - cy > r * .25)] *= 1.16
            ground[(q >= r) & (q < r + 1.3)] = np.array(gpal[0]) * np.where(Y < cy, .86, 1.12)[(q >= r) & (q < r + 1.3)][:, None]
    if pat == 'tiles':                                                # paving slabs, a few of them odd
        odd = np.random.default_rng(5).random((LH // 8 + 1, LW // 8 + 1))[Y // 8, X // 8]
        ground = ground * np.where(odd > .85, 1.14, np.where(odd < .1, .88, 1))[..., None]
        ground[(X % 8 == 0) | (Y % 8 == 0)] *= .84
    if pat == 'lava':
        n = np.sin(X / 13 + np.sin(Y / 19) * 1.5) + np.sin(Y / 11 + np.sin(X / 23) * 1.7) + np.sin((X + Y) / 17)
        heat = n * .5 + (R - .75) * 2.2 + (th - .5) * .12
        hot = R > .4
        for lim, c in ((.55, (120, 44, 34)), (.72, (206, 66, 30)), (.9, (250, 132, 40)), (1.3, (255, 206, 84))):
            ground[hot & (heat > lim)] = c
        lava = hot & (heat > .72)
    elif pat == 'sea':                                                # water away from the road, little islands under the props
        far = D - HW - 40 + 9 * np.sin(X / 15 + np.sin(Y / 21) * 1.6) + 7 * np.sin(Y / 12 + np.sin(X / 18))
        for x, y, hx, hy, r, _, tall in DECO:
            far = np.minimum(far, (np.hypot(X * PX - x, (Y * PX - y) * 1.2) - tall - 16) * 1.3)
        far += (th - .5) * 5
        shallow, mid, deep, foam = m['water']
        lava = far > 0
        ground[lava] = shallow
        ground[far > 20] = mid
        ground[far > 48] = deep
        wave = np.sin((Y + 3 * np.sin(X / 9)) / 2.6) > .93
        ground[(far > 26) & wave & (noise > .45)] = mix(mid, foam, .45)
        ground[(far > -1) & (far < 5)] = foam
    else:
        lava = np.zeros((LH, LW), bool)
    apal = np.array(m['road'], float)
    av = 1 + (th - .5) * .8 + (noise - .5) * 1.1 + np.clip((D - (HW - 8)) / 8, 0, 1) * .8
    if pat == 'drift':                                                # shiny streaks of ice
        av -= (np.sin((X + Y * 2) / 9 + np.sin(X / 13) * 2) > .86) * 1.6
    road = apal[np.clip(np.floor(av).astype(int), 0, 2)]
    img = np.where((D < HW)[..., None], road, ground)
    img[(D < HW) & (D > HW - 2.6)] = m['edge']                        # 1-pixel road edge
    if pat == 'tiles':
        img[(D >= HW) & (D < HW + 2.4)] = (112, 114, 136)              # kerb stones
    if pat == 'lava':
        img[(D < HW - 2.6) & (D > HW - 5) & ((X + Y) % 3 == 0)] = (120, 56, 44)
    if m['tuft']:
        dark, hi, lo = m['tuft']
        tr = random.Random(11)                                        # tufts, pebbles, cracks in the thick stuff
        for _ in range(5000 if pat == 'mow' else 2200):
            tx, ty = tr.randrange(1, LW - 2), tr.randrange(2, LH - 1)
            g = R[ty, tx]
            if g < .3 or lava[ty, tx] or tr.random() > g ** 1.4:
                continue
            img[ty, tx] = dark
            img[ty - 1, tx - 1] = img[ty - 1, tx + 1] = hi if tr.random() < .6 else lo
    bg = pygame.surfarray.make_surface(np.clip(img, 0, 255).astype(np.uint8).transpose(1, 0, 2))
    if pat == 'drift':                                                # the frozen pond in the middle
        pygame.draw.ellipse(bg, (120, 150, 190), (280, 184, 80, 40))
        pygame.draw.ellipse(bg, (168, 206, 236), (282, 185, 76, 36))
        pygame.draw.ellipse(bg, (196, 226, 246), (288, 188, 50, 20))
        for a, b in (((296, 206), (316, 198)), ((316, 198), (330, 210)), ((330, 210), (346, 204)), ((318, 214), (330, 210))):
            pygame.draw.line(bg, (232, 246, 255), a, b)
    for L in LINES:                                                   # dashed centre lines
        s = 0.0
        for (ax, ay), (bx, by) in zip(L, L[1:]):
            seg = math.hypot(bx - ax, by - ay)
            if seg and s % 40 < 18:
                pygame.draw.line(bg, m['dash'], (ax / PX, ay / PX), (bx / PX, by / PX), 1)
            s += seg
    for rx, ry, ra in RAMPS:
        img_, ax, ay, sh = ramp_art(-math.degrees(ra))
        bg.blit(sh, sh.get_rect(center=(rx / PX + 3, ry / PX + 3)))
        bg.blit(img_, (round(rx / PX - ax), round(ry / PX - ay)))
    shadows = pygame.Surface((LW, LH), pygame.SRCALPHA)
    deco = []
    for i, d in enumerate(DECO):
        x, y, hx, hy, r, kind, tall = d
        art, ax, ay = deco_art(d, i)
        if hx:
            k = tall // 2
            pygame.draw.polygon(shadows, (0, 0, 0, 80), [((x - hx) / PX, (y + hy) / PX + 2), ((x + hx) / PX + 2, (y + hy) / PX + 2),
                                                         ((x + hx) / PX + 2 + k, (y + hy) / PX + 2 - k // 2), ((x + hx) / PX + 2 + k, (y - hy) / PX)])
        else:
            R_ = tall / PX * (.6 if kind in ('cactus', 'snag', 'palm', 'lolly') else 1)
            pygame.draw.ellipse(shadows, (0, 0, 0, 70), (x / PX - R_ * .7 + 3, y / PX - R_ * .45 + 2, R_ * 2, R_ * 1.1))
        deco.append((art, ax, ay, x / PX, y / PX, y + hy))
    bg.blit(shadows, (0, 0))
    return bg, deco


def map_thumb(i, w=160, h=100):
    """A tiny picture of a map for the pick screen."""
    m = MAPS[i]
    s = pygame.Surface((w, h))
    g = m['ground']
    for y in range(h):
        for x in range(w):
            s.set_at((x, y), g[1] if BAYER[y % 4, x % 4] < .5 else g[2])
    rnd = random.Random(i)
    k = w / W
    lines = m['roads']()
    if m['pattern'] == 'lava':
        for _ in range(26):
            p = (rnd.randrange(w), rnd.randrange(h))
            pygame.draw.circle(s, (206, 66, 30), p, 5)
            pygame.draw.circle(s, (255, 160, 60), p, 3)
    col = dict(tree=(40, 104, 48), cactus=(62, 128, 70), pine=(40, 96, 84), building=(104, 92, 140), rock=(58, 44, 48),
               container=(196, 84, 62), palm=(60, 150, 76), autumn=(214, 110, 40), lolly=(240, 80, 120), block=(226, 62, 54),
               mushroom=(190, 70, 64))[m['deco']]
    if m['pattern'] == 'sea':
        for r, c in ((9, m['water'][0]), (7, m['water'][1])):
            wr = random.Random(i)
            for _ in range(60):
                pygame.draw.circle(s, c, (wr.randrange(w), wr.randrange(h)), r)
    for _ in range(60):
        x, y = rnd.randrange(w), rnd.randrange(h)
        if m['deco'] in ('building', 'container', 'block'):
            s.fill(shade(col, .6), (x, y, 9, 7))
            s.fill(col if rnd.random() < .6 else shade(col, 1.3), (x, y - 2, 9, 6))
        else:
            pygame.draw.circle(s, shade(col, .7), (x, y + 1), 3)
            pygame.draw.circle(s, col, (x, y), 2)
    for c, r in ((m['edge'], 6.4), (m['road'][1], 5.2)):
        for L in lines:
            for p in even(L, 12):
                pygame.draw.circle(s, c, (p[0] * k, p[1] * k), r)
    for L in lines:
        for n, p in enumerate(even(L, 16)):
            if n % 3 == 0:
                s.set_at((int(p[0] * k), int(p[1] * k)), m['dash'])
    return s


def jag(p0, p1, rough, depth=5):
    """A lightning path from p0 to p1 (midpoint displacement, new shape every call)."""
    pts = [p0, p1]
    for _ in range(depth):
        out = [pts[0]]
        for a, b in zip(pts, pts[1:]):
            dx, dy = b[0] - a[0], b[1] - a[1]
            L = math.hypot(dx, dy) or 1.0
            off = random.uniform(-1, 1) * L * rough
            out += [((a[0] + b[0]) / 2 - dy / L * off, (a[1] + b[1]) / 2 + dx / L * off), b]
        pts = out
    return pts


ZAP_GLOW, ZAP_MID, ZAP_CORE = (70, 150, 255), (170, 215, 255), (255, 255, 255)


def draw_icon(kind):
    """One 16x16 pixel-art item icon with an outline."""
    s = pygame.Surface((16, 16), pygame.SRCALPHA)
    P, C, E, L, F = pygame.draw.polygon, pygame.draw.circle, pygame.draw.ellipse, pygame.draw.line, s.fill
    col = ITEM[kind][1]
    if kind == 'nitro':
        P(s, (225, 70, 40), [(2, 10), (4, 5), (6, 7), (8, 0), (11, 6), (13, 4), (13, 11), (10, 14), (5, 14)])
        P(s, (255, 150, 50), [(4, 11), (6, 8), (8, 4), (10, 8), (12, 8), (11, 12), (9, 14), (6, 14)])
        P(s, (255, 236, 150), [(6, 12), (8, 8), (10, 12), (8, 14)])
    elif kind == 'spring':
        F((90, 96, 110), (2, 13, 12, 2))
        F((200, 206, 216), (2, 1, 12, 2))
        for y in range(4, 13, 3):
            L(s, (70, 190, 90), (3, y + 1), (12, y - 1), 2)
            L(s, (160, 250, 150), (4, y), (11, y - 1))
    elif kind == 'shock':
        P(s, (70, 140, 255), [(9, 0), (3, 8), (7, 8), (5, 15), (13, 6), (9, 6), (12, 0)])
        P(s, (190, 226, 255), [(9, 1), (5, 7), (8, 7), (7, 12), (11, 7), (8, 7), (10, 1)])
    elif kind == 'oil':
        E(s, (34, 32, 46), (1, 9, 14, 6))
        P(s, (34, 32, 46), [(8, 0), (3, 7), (4, 11), (12, 11), (13, 7)])
        C(s, (34, 32, 46), (8, 8), 5)
        F((150, 130, 200), (5, 7, 2, 3))
        F((96, 88, 140), (4, 12, 6, 1))
    elif kind == 'ghost':
        C(s, (236, 240, 255), (8, 7), 6)
        F((236, 240, 255), (2, 7, 13, 6))
        for x in (2, 6, 10):
            F((236, 240, 255), (x, 13, 3, 2))
        F((186, 194, 230), (12, 6, 2, 7))
        F((40, 40, 70), (5, 5, 2, 3))
        F((40, 40, 70), (9, 5, 2, 3))
    elif kind == 'rocket':
        P(s, (235, 235, 240), [(12, 2), (14, 1), (13, 4), (7, 11), (4, 8)])
        P(s, (225, 60, 50), [(14, 0), (10, 2), (13, 5), (15, 1)])
        P(s, (225, 60, 50), [(6, 6), (2, 7), (4, 9)])
        P(s, (225, 60, 50), [(9, 10), (8, 13), (6, 11)])
        P(s, (255, 170, 60), [(4, 9), (0, 15), (6, 12)])
        F((90, 180, 240), (9, 4, 2, 2))
    elif kind == 'blast':
        C(s, (200, 130, 40), (8, 8), 7, 1)
        C(s, (255, 215, 90), (8, 8), 5, 2)
        C(s, WHITE, (8, 8), 2)
        for a in range(4):
            F((255, 240, 180), [(7, 0, 2, 2), (7, 14, 2, 2), (0, 7, 2, 2), (14, 7, 2, 2)][a])
    elif kind == 'shield':
        P(s, (40, 130, 190), [(8, 0), (14, 2), (13, 9), (8, 15), (2, 9), (1, 2)])
        P(s, (90, 220, 255), [(8, 2), (12, 4), (11, 9), (8, 12), (4, 9), (3, 4)])
        P(s, (210, 250, 255), [(8, 2), (8, 12), (4, 9), (3, 4)])
    elif kind == 'magnet':
        for x in (2, 10):
            F((230, 60, 70), (x, 4, 4, 8))
            F((235, 240, 245), (x, 11, 4, 4))
        C(s, (230, 60, 70), (8, 6), 6, 4, draw_top_left=True, draw_top_right=True)
        F((255, 140, 140), (3, 4, 1, 6))
    elif kind == 'swap':
        P(s, (200, 120, 255), [(1, 5), (9, 5), (9, 2), (15, 6), (9, 9), (9, 7), (1, 7)])
        P(s, (255, 190, 90), [(15, 11), (7, 11), (7, 14), (1, 11), (1, 10), (7, 7), (7, 9), (15, 9)])
    elif kind == 'freeze':
        for a in range(3):
            dx, dy = math.cos(a * math.pi / 3 + math.pi / 2) * 7, math.sin(a * math.pi / 3 + math.pi / 2) * 7
            L(s, (110, 200, 250), (8 - dx, 8 - dy), (8 + dx, 8 + dy), 2)
            L(s, (226, 248, 255), (8 - dx * .7, 8 - dy * .7), (8 + dx * .7, 8 + dy * .7))
        C(s, WHITE, (8, 8), 2)
    elif kind == 'giant':
        P(s, (255, 170, 70), [(8, 0), (14, 7), (10, 7), (10, 15), (5, 15), (5, 7), (1, 7)])
        P(s, (255, 224, 150), [(8, 2), (8, 14), (6, 14), (6, 6), (4, 6)])
    elif kind == 'slow':
        C(s, (120, 70, 190), (8, 8), 7)
        C(s, (236, 226, 255), (8, 8), 5)
        L(s, (60, 40, 100), (8, 8), (8, 4))
        L(s, (60, 40, 100), (8, 8), (11, 9))
        F((180, 110, 255), (7, 0, 3, 2))
    elif kind == 'tornado':
        for y, (x0, w) in enumerate([(1, 14), (1, 14), (3, 11), (3, 10), (5, 8), (6, 6), (6, 5), (8, 3)]):
            F((214, 224, 232) if y % 2 == 0 else (136, 150, 164), (x0, y * 2, w, 2))
    return outlined(s, (176, 158, 228) if kind == 'oil' else shade(col, .28))


_ICON = {}


def icon(surf, kind, cx, cy, k=PX):
    """Item icon, k screen pixels per art pixel."""
    key = (kind, k)
    if key not in _ICON:
        s = draw_icon(kind)
        _ICON[key] = pygame.transform.scale(s, (s.get_width() * k, s.get_height() * k))
    img = _ICON[key]
    surf.blit(img, img.get_rect(center=(cx, cy)))


# ------------------------------------------------------------------ app
B = pygame
RES_TIME = 5.0       # how long the bars take to climb


SETTINGS = os.path.join(os.environ.get('APPDATA') or os.path.expanduser('~'), 'CC Games', 'drift_tag.json')
MENUS = ('title', 'online', 'joining', 'loading', 'paused', 'over', 'pick')
PICK_TIME = 45       # online: seconds a friend gets to pick before the game picks what is under the cursor


def load_name():
    if HEADLESS:
        return 'Player'
    try:
        with open(SETTINGS, encoding='utf-8') as f:
            return net.clean_name(json.load(f)['name'])
    except (OSError, ValueError, KeyError, TypeError):
        return 'Player'


def save_name(name):
    if HEADLESS:
        return
    try:
        os.makedirs(os.path.dirname(SETTINGS), exist_ok=True)
        with open(SETTINGS, 'w', encoding='utf-8') as f:
            json.dump({'name': name}, f)
    except OSError:
        pass


def clipboard(put=None):
    """Read or set the clipboard text through the SDL library pygame already has open."""
    try:
        if os.name == 'nt':                          # the very copy pygame uses: loading it by name can open a second one
            find = ctypes.WinDLL('kernel32').GetModuleHandleW
            find.argtypes, find.restype = [ctypes.c_wchar_p], ctypes.c_void_p
            at = find('SDL2.dll')
            if not at:
                raise OSError('SDL2 is not loaded')
            sdl = ctypes.CDLL('SDL2.dll', handle=at)
        else:
            sdl = ctypes.CDLL('libSDL2-2.0.so.0')
        if put is not None:
            sdl.SDL_SetClipboardText.argtypes = [ctypes.c_char_p]
            return sdl.SDL_SetClipboardText(put.encode()) == 0
        sdl.SDL_GetClipboardText.restype = ctypes.c_void_p
        sdl.SDL_free.argtypes = [ctypes.c_void_p]
        p = sdl.SDL_GetClipboardText()
        s = ctypes.string_at(p).decode('utf-8', 'replace') if p else ''
        sdl.SDL_free(p)
        return s
    except (OSError, AttributeError):
        return False if put is not None else ''


class App:
    def __init__(self):
        pygame.init()
        flags = 0 if HEADLESS else pygame.SCALED | pygame.RESIZABLE
        self.screen = pygame.display.set_mode((W, H), flags)
        pygame.display.set_caption('Drift Tag')
        self.promo = cc_promo.Promo(corner='topright')
        self.snd = Sound()
        self.pads = Pads()
        self.arts, self.cache, self.bgs = {}, {}, {}
        self.crates = [crate_frames(c) for c in CRATE_COLS]
        self.rocket = rocket_frames()
        self.set_map(0)
        self.low = pygame.Surface((LW, LH))
        self.fx = pygame.Surface((LW, LH), pygame.SRCALPHA)
        self.g = Game(self.snd)
        self.g.rumble = self.rumble_car
        self.state, self.sel, self.opt_rects, self.btns = 'title', 0, [], []
        self.slots, self.skill = [], 'normal'
        self.res_t, self.pick = 0.0, None
        self.stick = {}
        self.running = True
        self.net = self.finder = self.door = None    # net: None (offline), net.Host or net.Client
        self.me = 0                                  # my player id online; the host is always 0
        self.names, self.pings = {}, {}
        self.name, self.code, self.msg, self.toasts = load_name(), '', '', []
        self.seek = None                             # (four-character code, when to give up)
        self.match, self.ntick, self.last_status, self.t_status = 0, 0, '', -9.0
        self.hist, self.use_q, self.t_snap, self.by_pad = {}, False, 0.0, False
        self.bind = '127.0.0.1' if HEADLESS else ''

    def rumble_car(self, c, lo, hi, ms):
        if c.ctrl[0] == 'pad':
            self.pads.rumble(c.ctrl[1], lo, hi, ms)
        elif self.net and c.ctrl == ('net', self.me) and self.by_pad:
            for iid in self.pads.order:
                self.pads.rumble(iid, lo, hi, ms)

    # ---- online
    @property
    def host(self):
        return isinstance(self.net, net.Host)

    @property
    def guest(self):
        return isinstance(self.net, net.Client)

    def toast(self, s):
        self.toasts = self.toasts[-3:] + [[s, 5.0]]

    def to_online(self):
        self.leave_net()
        if not self.g.demo:
            self.g.start_demo()
        self.state, self.sel, self.seek = 'online', 1, None
        self.finder = self.finder or net.Finder(['127.0.0.1'] if HEADLESS else None,
                                                [('127.0.0.1', net.PORT + k) for k in range(net.PORTS)] if HEADLESS else None)

    def leave_net(self):
        if self.net:
            self.net.close()
        if self.door:
            self.door.close()
        if self.finder:
            self.finder.close()
        self.net = self.door = self.finder = None
        self.names, self.pings, self.me = {}, {}, 0
        self.g.tell = None
        self.slots = [s for s in self.slots if s[0] != 'net']

    def host_game(self, link=None):
        self.name = net.clean_name(self.name)
        save_name(self.name)
        try:
            link = link or net.Link(net.PORT, self.bind)
        except OSError:
            self.msg = 'Could not open the network. Is another game being hosted here?'
            return
        self.leave_net()
        gid = os.urandom(6).hex()
        self.net = net.Host(link, VERSION, self.name, info=lambda: dict(n=self.humans(), busy=self.state != 'lobby', id=gid))
        self.net.vpn = None if HEADLESS else net.vpn_ip()
        if not HEADLESS:
            self.door = net.Door(link.port)
        self.g.tell = self.tell_friends
        self.slots, self.me, self.names = [('net', 0)], 0, {0: self.name}
        self.msg, self.last_status = '', ''
        self.state = 'lobby'

    def join_code(self):
        if not self.code.strip():
            self.msg = 'Type or paste the code your friend gave you first'
            return
        short = net.read_short(self.code)
        if short:
            self.seek, self.msg = (short, None), f'Looking for {short}...'
            return
        try:
            self.join_game(*net.read_code(self.code))
        except ValueError:
            self.msg = 'That does not look like a join code. It has four letters or numbers.'

    def join_game(self, addrs, secret, link=None):
        self.name = net.clean_name(self.name)
        save_name(self.name)
        try:
            link = link or net.Link(None, self.bind)
        except OSError:
            self.msg = 'Could not open the network'
            return
        self.leave_net()
        self.net = net.Client(link, VERSION, self.name, addrs, secret)
        self.match, self.ntick, self.hist, self.msg = -1, 0, {}, ''
        self.state = 'joining'

    def join_text(self):
        d = self.door
        ip = d.ip if d else None
        return net.make_code(ip, self.net.link.port, self.net.secret, self.net.vpn)

    def tell_friends(self, ev, only):
        if only is None:
            self.net.event(ev)
        elif only.ctrl[0] == 'net' and only.ctrl[1] != self.me:
            self.net.event(ev, only.ctrl[1])

    def my_seat(self):
        return next((c.i for c in self.g.cars if c.ctrl == ('net', self.me)), -1)

    def status(self):
        """Host: everything a friend needs to know except the driving. Points only once the match is over."""
        g = self.g
        st = 'game' if self.state == 'paused' else self.state
        o = dict(st=st, map=MAPI, skill=self.skill, m=self.match,
                 slots=[[k, v if k == 'net' else 0] for k, v in self.slots],
                 names=[[p, n, self.pings.get(p, 0)] for p, n in self.names.items()])
        if st in ('game', 'over', 'pick'):
            o['duel'] = g.duel
            o['cars'] = [[c.name, c.ctrl[0], c.ctrl[1] if c.ctrl[0] == 'net' else 0, c.k, c.wins] for c in g.cars]
        if st in ('over', 'pick'):
            o['pts'] = [round(c.pts, 2) for c in g.cars]
            o['win'] = (g.winner or g.cars[0]).i
        if st == 'pick':
            o['pick'] = [self.pick['stage'], self.pick['sel'], self.pick['map'], self.pick['who'].i]
        return o

    def net_poll(self, now):
        """Once per frame: read and answer the network."""
        if self.finder and self.state == 'online':
            self.finder.poll(now)
            if self.seek:
                code, end = self.seek
                at = self.finder.by_code(code)
                if at:
                    self.seek = None
                    self.join_game(at, None)
                elif end is None:
                    self.seek = code, now + 6
                elif now > end:
                    self.seek, self.msg = None, f'Nobody here is hosting {code}. Are you both on the same Radmin VPN network or Wi-Fi?'
        if self.host:
            self.poll_host(now)
        elif self.guest:
            self.poll_guest(now)

    def poll_host(self, now):
        n, g = self.net, self.g
        n.poll(now)
        news, n.news = n.news, []
        for kind, pid, name, *why in news:
            if kind == 'join':
                self.names[pid] = name
                self.join(('net', pid))
                self.toast(f'{name} joined' + ('' if self.state == 'lobby' else ' and plays from the next game'))
            else:
                self.names.pop(pid, None)
                self.pings.pop(pid, None)
                self.leave(('net', pid))
                self.toast(f'{name} left' if why[0] == 'left' else f'{name}: {why[0]}')
                for c in g.cars:
                    if c.ctrl == ('net', pid):                # the CPU drives on for them
                        c.take_wheel(self.skill)
                        c.gone = True
        for f in n.friends.values():
            self.pings[f.pid] = f.ping
        cmds, n.cmds = n.cmds, []
        for pid, cmd in cmds:
            try:
                self.on_cmd(pid, cmd)
            except (TypeError, ValueError, IndexError, KeyError):
                pass
        st = self.status()
        key = json.dumps({k: v for k, v in st.items() if k != 'names'}) + str(sorted(self.names.items()))
        if key != self.last_status or now - self.t_status > .25:
            self.last_status, self.t_status = key, now
            n.send_status(st)

    def on_cmd(self, pid, cmd):
        """A friend pressed something in a menu. Only the winner may choose."""
        what, *a = cmd
        if what == 'next' and self.state == 'over' and self.g.winner and self.g.winner.ctrl == ('net', pid):
            self.to_pick()
        elif what in ('cur', 'pick') and self.state == 'pick' and self.pick['who'].ctrl == ('net', pid):
            stage, sel = a
            if stage == self.pick['stage'] and type(sel) is int and 0 <= sel < len(MAPS if stage == 'map' else ITEMS):
                self.pick['sel'] = sel
                if what == 'pick':
                    self.pick_ok()

    def poll_guest(self, now):
        n = self.net
        n.poll(now)
        if n.state == 'lost':
            why = n.why
            self.to_online()
            self.msg = why
            return
        if n.state != 'in':
            return
        self.me = n.pid
        if n.new_status:
            n.new_status = False
            try:
                self.take_status(n.status)
            except (TypeError, ValueError, IndexError, KeyError):
                pass
        if n.snap:
            match, ack, blob = n.snap
            if match == self.match & 255 and self.state in ('game', 'paused', 'loading'):
                n.snap = None
                ahead = [self.hist[k] for k in range(max(ack + 1, self.ntick - 40), self.ntick + 1) if k in self.hist] if ack else []
                try:
                    self.g.apply_net(blob, ahead)
                    self.t_snap = now
                    if self.state == 'loading':
                        self.state = 'game'
                except (ValueError, IndexError, struct.error):
                    pass
        evs, n.evs = n.evs, []
        for match, ev in evs:
            if match == self.match & 255 and self.g.remote:
                try:
                    self.g.show(ev)
                except (TypeError, ValueError, IndexError, KeyError):
                    pass

    def take_status(self, s):
        g, st = self.g, s['st']
        self.names = {int(p): net.clean_name(n) for p, n, _ in s['names'][:10]}
        self.pings = {int(p): int(q) for p, _, q in s['names'][:10]}
        self.slots = [('net', int(v)) if k == 'net' else ('cpu', None) for k, v in s['slots'][:MAX_CARS]]
        if s['skill'] in SKILLS:
            self.skill = s['skill']
        m = int(s['map'])
        if not 0 <= m < len(MAPS):
            return
        if st == 'lobby':
            if self.state != 'lobby' or m != MAPI:
                if m != MAPI:
                    self.set_map(m)
                g.start_demo()
                self.state, self.pick, self.match = 'lobby', None, -1
            return
        rows = [(net.clean_name(nm), ('net', int(v)) if k == 'net' else ('cpu', self.skill), max(.5, min(1.0, float(sp))), int(w))
                for nm, k, v, sp, w in s['cars'][:MAX_CARS]]
        if len(rows) < 2:
            return
        if s['m'] != self.match:
            self.set_map(m)
            g.start_remote(rows, bool(s['duel']))
            g.me = next((i for i, r in enumerate(rows) if r[1] == ('net', self.me)), -1)
            self.match, self.state, self.pick, self.sel = int(s['m']), 'loading', None, 0
        for c, (nm, ctrl, sp, w) in zip(g.cars, rows):
            c.ctrl, c.k, c.wins = ctrl, sp, w
        if st in ('over', 'pick'):
            for c, p in zip(g.cars, s['pts']):
                c.pts = max(0.0, min(1e6, float(p)))
            g.winner = g.cars[int(s['win'])]
            g.phase = 'over'
            if st == 'over' and self.state != 'over':
                self.res_t = RES_TIME if self.state in ('pick', 'loading') else 0.0
                self.state, self.sel, self.pick = 'over', 0, None
            if st == 'pick':
                stage, sel, pm, who = s['pick']
                new = self.pick is None or self.pick['stage'] != stage
                if stage not in ('map', 'item') or not 0 <= int(sel) < len(MAPS if stage == 'map' else ITEMS) or not 0 <= int(pm) < len(MAPS):
                    return
                if new:
                    self.pick = {'stage': stage, 'sel': int(sel), 't': 0.0, 'hop': 0.0}
                self.pick.update(map=int(pm), who=g.cars[int(who)])
                if not self.can_pick():                       # my own cursor is quicker here than by way of the host
                    self.pick['sel'] = int(sel)
                self.state = 'pick'

    def my_input(self):
        """The one player at this computer: WASD, arrow keys or any controller. Rounded the way it travels."""
        if self.state != 'game':
            return Inp()
        k = pygame.key.get_pressed()
        on = lambda n: any(k[x] for x in SOLO[n])
        t, s = (1 if on('u') else 0) - (1 if on('d') else 0), (1 if on('r') else 0) - (1 if on('l') else 0)
        hb, b = 1 if on('hb') else 0, 1 if on('b') else 0
        if t or s or hb or b:
            self.by_pad = False
        for iid in self.pads.order:
            p = self.pads.state(iid)
            if p.t or p.s or p.hb or p.b:
                self.by_pad = True
                t, s, hb, b = t or p.t, s or p.s, hb or p.hb, b or p.b
        return Inp(round(max(-1, min(1, t)) * 127) / 127, round(max(-1, min(1, s)) * 127) / 127, hb, b)

    def tick_guest(self, dt):
        """A friend's computer: steer our own car right away, guess the others, let the host correct us."""
        g = self.g
        if self.state not in ('game', 'paused'):
            if self.state == 'over':
                g.predict(dt, Inp(), True)
            elif g.demo:
                g.update(dt, self.inputs)
            return
        frozen = self.net.now - self.t_snap > .5
        inp = self.my_input()
        if not frozen:
            self.ntick += 1
            self.hist[self.ntick] = inp
            self.hist.pop(self.ntick - 80, None)
            self.net.input(self.ntick, (round(inp.t * 127), round(inp.s * 127),
                                        (1 if inp.hb else 0) | (2 if inp.b else 0) | (4 if self.use_q else 0)))
            self.use_q = False
        g.predict(dt, inp, frozen)

    def can_pick(self):
        """Is the winner sitting at this computer?"""
        c = self.pick['who']
        return c.ctrl == ('net', self.me) if self.net else not c.ai

    def seat_of(self, c):
        """Where a car of the last match sits in the lobby now (friends may have joined or left), or None."""
        if c.gone:
            return None
        if c.ctrl[0] != 'cpu':
            return self.slots.index(c.ctrl) if c.ctrl in self.slots else None
        nth = sum(1 for q in self.g.cars[:c.i] if q.ctrl[0] == 'cpu' and not q.gone)
        seats = [i for i, s in enumerate(self.slots) if s[0] == 'cpu']
        return seats[nth] if nth < len(seats) else None

    def set_map(self, i):
        load_map(i)
        if i not in self.bgs:
            self.bgs[i] = build_bg()
        self.bg, self.deco = self.bgs[i]

    # ---- screens
    def options(self):
        if self.state == 'title':
            return [('Play on this computer', self.to_lobby), ('Play online', self.to_online), ('Quit', self.quit)]
        if self.state == 'online':
            return [(f'Your name:  {self.name}', lambda: None), ('Host a game', self.host_game),
                    (f'Join code:  {self.code}', self.join_code), ('Join', self.join_code)] + [
                (f"Join {d['name']}   ({d['n']} player{'s' if d['n'] != 1 else ''}{', playing now' if d['busy'] else ''})",
                 lambda a=a: self.join_game([a], None)) for a, d in (self.finder.found() if self.finder else [])] + [
                ('Back', self.to_title)]
        if self.state in ('joining', 'loading'):
            return [('Cancel', self.to_online)]
        if self.state == 'paused' and self.guest:
            return [('Resume', self.resume), ('Leave the game', self.to_online)]
        if self.state == 'paused' and self.host:
            return [('Resume', self.resume), ('Restart match', self.start), ('Back to lobby', self.to_lobby),
                    ('Close the online game', self.to_online)]
        if self.state == 'over' and self.guest:
            w = self.g.winner
            return ([('Next game', lambda: self.net.cmd(['next']))] if w and w.ctrl == ('net', self.me) else []) + [
                ('Leave the game', self.to_online)]
        if self.state == 'paused':
            return [('Resume', self.resume), ('Restart match', self.start), ('Back to lobby', self.to_lobby),
                    ('Main menu', self.to_title)]
        if self.state == 'over':
            return [('Next game', self.to_pick), ('Back to lobby', self.to_lobby), ('Main menu', self.to_title)]
        return []

    def start(self):
        self.prune()
        if len(self.slots) >= 2:
            self.new_match()

    def new_match(self, first_it=None, gift=None):
        self.match += 1
        if self.host:
            self.net.fresh()
            self.g.start_match(self.slots, self.skill, first_it, gift, {('net', p): n for p, n in self.names.items()},
                               self.slots.index(('net', 0)))
        else:
            self.g.start_match(self.slots, self.skill, first_it, gift)
        self.state, self.sel, self.pick, self.ntick = 'game', 0, None, 0

    def resume(self):
        self.state = 'game'

    def lowest(self):
        """Whoever stayed out of trouble the most: IT at the start of the next game."""
        return min(self.g.cars, key=lambda c: (c.pts, -c.i))

    def to_pick(self):
        """The winner chooses the next map, then a power-up to start with. CPU winners choose for themselves."""
        self.state = 'pick'
        self.pick = {'stage': 'map', 'sel': MAPI, 't': 0.0, 'hop': .5, 'who': self.g.winner or self.g.cars[0], 'map': MAPI}

    def pick_move(self, dx, dy):
        p = self.pick
        n, cols = (len(MAPS), 4) if p['stage'] == 'map' else (len(ITEMS), 7)
        row, col = divmod(p['sel'], cols)
        p['sel'] = min(n - 1, (row + dy) % math.ceil(n / cols) * cols + (col + dx) % cols)
        self.snd.play('tick')
        if self.guest:
            self.net.cmd(['cur', p['stage'], p['sel']])

    def pick_ok(self):
        p = self.pick
        self.snd.play('join')
        if self.guest:
            self.net.cmd(['pick', p['stage'], p['sel']])
            return
        if p['stage'] == 'map':
            p.update(stage='item', map=p['sel'], sel=0, t=0.0, hop=.4)
            return
        self.prune()
        low_, win, gift = self.seat_of(self.lowest()), self.seat_of(p['who']), ITEMS[p['sel']]
        self.set_map(p['map'])
        if len(self.slots) < 2:
            self.to_lobby()
            return
        self.new_match(low_, None if win is None else (win, gift))

    def pick_owner(self, kind, key=None):
        """May this device choose? Only the winner's, unless the winner's controller is gone."""
        c = self.pick['who']
        if self.net:
            return self.can_pick()
        if c.ai:
            return False
        if c.ctrl[0] == 'pad' and c.ctrl[1] not in self.pads.pads:
            return True
        return c.ctrl[0] == kind and (key is None or c.ctrl[1] == key)

    def to_lobby(self):
        if not self.g.demo:
            self.g.start_demo()
        self.prune()
        self.state, self.pick = 'lobby', None

    def to_title(self):
        self.leave_net()
        self.msg = ''
        if not self.g.demo:
            self.g.start_demo()
        self.state, self.sel = 'title', 0

    def quit(self):
        self.running = False

    # ---- lobby
    def humans(self):
        return sum(1 for k, _ in self.slots if k != 'cpu')

    def join(self, slot):
        if slot in self.slots:
            return
        if len(self.slots) >= MAX_CARS and not self.remove_cpu():
            return
        self.slots.insert(self.humans(), slot)
        self.snd.play('join')
        if slot[0] == 'pad':
            self.pads.rumble(slot[1], .4, .4, 150)

    def leave(self, slot):
        if slot in self.slots:
            self.slots.remove(slot)
            self.snd.play('leave')

    def add_cpu(self):
        if len(self.slots) < MAX_CARS:
            self.slots.append(('cpu', None))
            self.snd.play('join')

    def remove_cpu(self):
        for i in range(len(self.slots) - 1, -1, -1):
            if self.slots[i][0] == 'cpu':
                del self.slots[i]
                self.snd.play('leave')
                return True
        return False

    def cycle_map(self):
        self.set_map((MAPI + 1) % len(MAPS))
        self.g.start_demo()
        self.snd.play('tick')

    def cycle_skill(self):
        self.skill = SKILLS[(SKILLS.index(self.skill) + 1) % len(SKILLS)]

    def prune(self):
        self.slots = [s for s in self.slots if s[0] != 'pad' or s[1] in self.pads.pads]

    def slot_label(self, slot):
        kind, key = slot
        if kind == 'kb':
            return f'{key} keys', ''
        if kind == 'pad':
            return self.pads.label(key)
        if kind == 'net':
            return ('you' if key == self.me else 'host' if key == 0 else f'{self.pings.get(key, 0)} ms'), ''
        return f'CPU - {self.skill}', ''

    # ---- input
    def inputs(self, c):
        kind, key = c.ctrl
        if kind == 'kb':
            k = pygame.key.get_pressed()
            m = KB[key]
            on = lambda n: any(k[x] for x in m[n])
            return Inp((1 if on('u') else 0) - (1 if on('d') else 0), (1 if on('r') else 0) - (1 if on('l') else 0),
                       1 if on('hb') else 0, 1 if on('b') else 0)
        if kind == 'pad':
            return self.pads.state(key)
        if kind == 'net' and self.host:
            if key == self.me:
                return self.my_input()
            t, s, f = self.net.inp(key)
            return Inp(max(-1, t / 127), max(-1, s / 127), f & 1, f >> 1 & 1)
        return Inp()

    def menu_act(self, act, from_pad=False):
        if self.state == 'lobby':
            if act == 'back':
                self.to_online() if self.net else self.to_title()
            elif act == 'ok' and not self.guest:
                self.start()
            return
        if self.state == 'pick':
            if act == 'back' and not self.guest:
                self.state = 'over'
            return
        if self.state == 'over' and self.res_t < RES_TIME:
            self.res_t = RES_TIME                      # skip the show
            return
        opts = self.options()
        if not opts:
            return
        if act == 'up':
            self.sel = (self.sel - 1) % len(opts)
        elif act == 'down':
            self.sel = (self.sel + 1) % len(opts)
        elif act == 'ok':
            opts[min(self.sel, len(opts) - 1)][1]()
        elif act == 'back':
            if self.state == 'paused':
                self.resume()
            elif self.state == 'over' and not self.guest:
                self.to_lobby()
            elif self.state == 'online':
                self.to_title()
            elif self.state in ('joining', 'loading'):
                self.to_online()
            elif self.state == 'title' and not from_pad:
                self.quit()

    def type_key(self, k, ch, mod):
        """The online screen: arrows move, letters go into the name or the code."""
        n, self.seek = len(self.options()), None
        if k in (B.K_UP, B.K_DOWN, B.K_TAB):
            self.sel = (self.sel + (-1 if k == B.K_UP or k == B.K_TAB and mod & B.KMOD_SHIFT else 1)) % n
        elif k == B.K_ESCAPE:
            self.to_title()
        elif k in (B.K_RETURN, B.K_KP_ENTER):
            if self.sel == 0:
                self.sel = 1
            else:
                self.menu_act('ok')
        elif k == B.K_BACKSPACE:
            if self.sel == 0:
                self.name = self.name[:-1]
            else:
                self.sel, self.code = 2, self.code[:-1]
        elif k == B.K_v and mod & (B.KMOD_CTRL | B.KMOD_META):
            self.sel, self.code, self.msg = 2, ''.join(q for q in clipboard().strip() if ' ' < q <= '~')[:30], ''
        elif ch and ' ' <= ch <= '~':
            if self.sel == 0:
                self.name = (self.name + ch)[:12]
            elif ch != ' ':
                self.sel, self.code, self.msg = 2, (self.code + ch.upper())[:30], ''

    def key(self, k, ch='', mod=0):
        if self.state == 'online' and k != B.K_F11:
            self.type_key(k, ch, mod)
            return
        if k == B.K_m:
            self.snd.mute = not self.snd.mute
            return
        if k == B.K_F11:
            try:
                pygame.display.toggle_fullscreen()
            except Exception:
                pass
            return
        st = self.state
        if st == 'game':
            if k == B.K_ESCAPE:
                self.state, self.sel = 'paused', 0
            elif self.net:
                if k in SOLO['use']:
                    self.use_mine()
            elif self.g.phase == 'play':
                for c in self.g.cars:
                    if c.ctrl[0] == 'kb' and k in KB[c.ctrl[1]]['use']:
                        self.g.use_item(c)
        elif st == 'lobby' and self.guest:
            if k == B.K_ESCAPE:
                self.to_online()
        elif st == 'lobby':
            for name, m in () if self.net else KB.items():
                if k in m['u']:
                    self.join(('kb', name))
                    return
                if k in m['d']:
                    self.leave(('kb', name))
                    return
            if k in (B.K_EQUALS, B.K_PLUS, B.K_KP_PLUS):
                self.add_cpu()
            elif k in (B.K_MINUS, B.K_KP_MINUS):
                self.remove_cpu()
            elif k == B.K_TAB:
                self.cycle_skill()
            elif k == B.K_n:
                self.cycle_map()
            elif k == B.K_SPACE:
                self.start()
            elif k == B.K_c and self.host:
                self.copy_code()
            elif k == B.K_l and self.host:
                self.copy_code(True)
            elif k == B.K_ESCAPE:
                self.menu_act('back')
        elif st == 'pick':
            if k == B.K_ESCAPE:
                self.menu_act('back')
                return
            c = self.pick['who']
            m = SOLO if self.net else KB[c.ctrl[1] if c.ctrl[0] == 'kb' else 'Arrows']
            if not self.pick_owner('kb'):
                return
            for n, d in (('l', (-1, 0)), ('r', (1, 0)), ('u', (0, -1)), ('d', (0, 1))):
                if k in m[n]:
                    self.pick_move(*d)
                    return
            if k in m['use'] or k in (B.K_RETURN, B.K_KP_ENTER, B.K_SPACE):
                self.pick_ok()
        else:
            if k in (B.K_UP, B.K_w, B.K_i, B.K_t) or st == 'over' and k in (B.K_LEFT, B.K_a, B.K_j, B.K_f):
                self.menu_act('up')
            elif k in (B.K_DOWN, B.K_s, B.K_k, B.K_g) or st == 'over' and k in (B.K_RIGHT, B.K_d, B.K_l, B.K_h):
                self.menu_act('down')
            elif k in (B.K_RETURN, B.K_KP_ENTER, B.K_SPACE):
                self.menu_act('ok')
            elif k == B.K_ESCAPE:
                self.menu_act('back')

    def use_mine(self):
        if self.guest:
            self.use_q = True
        elif self.g.phase == 'play' and self.g.me is not None and self.g.me >= 0:
            self.g.use_item(self.g.cars[self.g.me])

    def copy_code(self, far=False):
        ok = clipboard(self.join_text() if far else self.net.short)
        self.toast(('Long code copied' if far else 'Code copied') + '. Paste it to your friends.' if ok else 'Could not reach the clipboard')

    def pad_button(self, iid, b):
        if iid not in self.pads.pads:
            self.pads.scan()
        st = self.state
        if st == 'game':
            if b == B.CONTROLLER_BUTTON_START:
                self.state, self.sel = 'paused', 0
            elif b == B.CONTROLLER_BUTTON_Y and self.net:
                self.use_mine()
            elif b == B.CONTROLLER_BUTTON_Y and self.g.phase == 'play':
                for c in self.g.cars:
                    if c.ctrl == ('pad', iid):
                        self.g.use_item(c)
        elif st == 'lobby' and self.guest:
            if b == B.CONTROLLER_BUTTON_BACK:
                self.to_online()
        elif st == 'lobby':
            if b == B.CONTROLLER_BUTTON_A and not self.net:
                self.join(('pad', iid))
            elif b == B.CONTROLLER_BUTTON_B and not self.net:
                self.leave(('pad', iid))
            elif b == B.CONTROLLER_BUTTON_X:
                self.cycle_map()
            elif b == B.CONTROLLER_BUTTON_START:
                self.start()
            elif b == B.CONTROLLER_BUTTON_BACK:
                self.menu_act('back')
        elif st == 'pick':
            if not self.pick_owner('pad', iid):
                return
            d = {B.CONTROLLER_BUTTON_DPAD_LEFT: (-1, 0), B.CONTROLLER_BUTTON_DPAD_RIGHT: (1, 0),
                 B.CONTROLLER_BUTTON_DPAD_UP: (0, -1), B.CONTROLLER_BUTTON_DPAD_DOWN: (0, 1)}.get(b)
            if d:
                self.pick_move(*d)
            elif b in (B.CONTROLLER_BUTTON_A, B.CONTROLLER_BUTTON_START):
                self.pick_ok()
            elif b == B.CONTROLLER_BUTTON_B:
                self.menu_act('back')
        else:
            if b in (B.CONTROLLER_BUTTON_DPAD_UP, B.CONTROLLER_BUTTON_DPAD_LEFT):
                self.menu_act('up', True)
            elif b in (B.CONTROLLER_BUTTON_DPAD_DOWN, B.CONTROLLER_BUTTON_DPAD_RIGHT):
                self.menu_act('down', True)
            elif b == B.CONTROLLER_BUTTON_A:
                self.menu_act('ok', True)
            elif b == B.CONTROLLER_BUTTON_START:
                self.resume() if st == 'paused' else self.menu_act('ok', True)
            elif b == B.CONTROLLER_BUTTON_B:
                self.menu_act('back', True)

    def event(self, e):
        t = e.type
        if self.state == 'title' and self.promo.handle(e):
            return
        if t == pygame.QUIT:
            self.running = False
        elif t in (pygame.JOYDEVICEADDED, pygame.JOYDEVICEREMOVED, getattr(pygame, 'CONTROLLERDEVICEADDED', -1),
                   getattr(pygame, 'CONTROLLERDEVICEREMOVED', -1)):
            self.pads.scan()
            if self.state == 'lobby':
                self.prune()
        elif t == pygame.KEYDOWN:
            self.key(e.key, getattr(e, 'unicode', ''), getattr(e, 'mod', 0))
        elif t == getattr(pygame, 'CONTROLLERBUTTONDOWN', -1):
            self.pad_button(e.instance_id, e.button)
        elif t == getattr(pygame, 'CONTROLLERAXISMOTION', -1) and self.state in MENUS:
            if e.axis in (pygame.CONTROLLER_AXIS_LEFTX, pygame.CONTROLLER_AXIS_LEFTY):
                v, k = e.value / 32767, (e.instance_id, e.axis)
                d = -1 if v < -.6 else 1 if v > .6 else 0
                side = e.axis == pygame.CONTROLLER_AXIS_LEFTX
                if d and self.stick.get(k, 0) != d:
                    self.stick[k] = d
                    if self.state == 'pick':
                        if self.pick_owner('pad', e.instance_id):
                            self.pick_move(*((d, 0) if side else (0, d)))
                    elif not side or self.state == 'over':
                        self.menu_act('up' if d < 0 else 'down', True)
                elif abs(v) < .3:
                    self.stick[k] = 0
        elif t == pygame.MOUSEMOTION and self.state in MENUS:
            for i, r in enumerate(self.opt_rects):
                if r.collidepoint(e.pos):
                    if self.state != 'pick':
                        self.sel = i
                    elif self.can_pick():
                        self.pick['sel'] = i
        elif t == pygame.MOUSEBUTTONDOWN and e.button == 1:
            if self.state == 'over' and self.res_t < RES_TIME:
                self.res_t = RES_TIME
            elif self.state in MENUS:
                for i, r in enumerate(self.opt_rects):
                    if r.collidepoint(e.pos):
                        if self.state != 'pick':
                            self.sel = i
                            if i < len(self.options()) and not (self.state == 'online' and i in (0, 2)):
                                self.options()[i][1]()
                        elif self.can_pick():
                            self.pick['sel'] = i
                            self.pick_ok()
                        return
            elif self.state == 'lobby':
                for r, fn in self.btns:
                    if r.collidepoint(e.pos):
                        fn()
                        return

    def tick(self, dt):
        for q in self.toasts:
            q[1] -= dt
        self.toasts = [q for q in self.toasts if q[1] > 0]
        if self.state == 'pick':
            self.think_pick(dt)
        elif self.state != 'paused' or self.net:
            playing = self.state in ('game', 'paused')
            if self.guest:
                self.tick_guest(dt)
            else:
                if self.host and playing:
                    self.net.pull()
                    for c in self.g.cars:
                        if c.ctrl[0] == 'net' and c.ctrl[1] != self.me and self.net.inp(c.ctrl[1])[2] & 4:
                            self.g.use_item(c)
                self.g.update(dt, self.inputs)
                if playing and self.g.phase == 'over':
                    self.state, self.sel, self.res_t = 'over', 0, 0.0
                    return
                if self.host and playing:
                    self.ntick += 1
                    if self.ntick % 4 == 0:
                        self.net.send_snap(self.match, self.g.pack_net())
            if self.state == 'over':
                was, self.res_t = self.res_t, self.res_t + dt
                if was < RES_TIME:                     # a note that climbs with the bars
                    k = int(24 * (1 - (1 - min(1, self.res_t / RES_TIME)) ** 1.7))
                    if k != int(24 * (1 - (1 - was / RES_TIME) ** 1.7)):
                        self.snd.play(f'bar{min(23, k)}')
                    if self.res_t >= RES_TIME:
                        self.snd.play('crown')

    def think_pick(self, dt):
        p = self.pick
        p['t'] += dt
        if self.guest:
            return
        if not p['who'].ai:
            if self.net and p['t'] > PICK_TIME:
                self.pick_ok()
            return
        p['hop'] -= dt                                 # a CPU looks around a bit, then takes one
        if p['hop'] <= 0:
            if p['t'] > 1.9:
                self.pick_ok()
                return
            p['hop'] = .3
            if p['stage'] == 'map':
                p['sel'] = random.choice([i for i in range(len(MAPS)) if i != p['sel']])
            else:
                p['sel'] = random.randrange(len(ITEMS))
            self.snd.play('tick')

    # ---- render
    def car_art(self, col):
        if col not in self.arts:
            self.arts[col] = CarArt(col)
        return self.arts[col]

    def draw_car(self, c, t):
        """Draw one stacked car onto the art canvas."""
        g, low = self.g, self.low
        art = self.car_art(c.col)
        img, ax, ay = art.frames[art.frame(c.a)]
        x, y = c.x / PX, c.y / PX
        lift = c.z * LIFT
        k = 1.0
        if c.big > 0:                                # swells up, wobbles, shrinks back
            k = 1 + .75 * min(1, c.big / .3, (5 - c.big) / .25 + .1) + .04 * math.sin(t * 14)
        if c is g.it and g.phase != 'count':
            p = math.sin(t * 8)
            pygame.draw.circle(low, c.col, (round(x), round(y)), round((12 + 1.5 * p) * k + c.z * 4), 1)
        fx, fy = math.cos(c.a), math.sin(c.a)
        if c.air > 0 and c.jet:                      # thruster under the car while it climbs
            up = 1 - c.air / c.airmax
            if up < .5:
                h = max(2, lift)
                for w, col in ((5, FIRE[2]), (3, FIRE[1]), (1, FIRE[0])):
                    pygame.draw.polygon(low, col, [(x - w, y - lift + 1), (x + w, y - lift + 1),
                                                   (x + random.randint(-1, 1), y - lift + h * (1.1 - up) + w + random.randint(0, 3))])
        if c.bst and c.air <= 0:
            L = (13 + random.randint(0, 6)) * k + (8 if c.nitro > 0 else 0)
            bx, by = x - fx * 9 * k, y - fy * 9 * k - 2
            w = 4 if c.nitro > 0 else 3
            pygame.draw.polygon(low, (255, 150, 40), [(bx - fy * w, by + fx * w), (x - fx * L, y - fy * L - 2), (bx + fy * w, by - fx * w)])
            pygame.draw.polygon(low, (255, 230, 120), [(bx - fy * 1.5, by + fx * 1.5), (x - fx * (L - 5), y - fy * (L - 5) - 2),
                                                        (bx + fy * 1.5, by - fx * 1.5)])
        jx = jy = 0
        if k != 1:
            img = pygame.transform.scale(img, (int(img.get_width() * k), int(img.get_height() * k)))
            ax, ay = ax * k, ay * k
        elif c.ghost > 0 or c.shock > 0 or c.ice > 0 or c.slow > 0:
            img = img.copy()
        if c.ghost > 0:
            img.set_alpha(90 + int(40 * math.sin(t * 20)))
            lift += 2 + math.sin(t * 6) * 1.5
        if c.shock > 0:                              # buzzing: shake and flash blue
            jx, jy = random.randint(-1, 1), random.randint(-1, 1)
            if int(t * 24) % 3 == 0:
                img.fill((70, 90, 160), special_flags=pygame.BLEND_RGB_ADD)
        if c.slow > 0:
            img.fill((60, 20, 100), special_flags=pygame.BLEND_RGB_ADD)
        if c.ice > 0:
            img.fill((60, 100, 130), special_flags=pygame.BLEND_RGB_ADD)
        px, py = round(x - ax + jx), round(y - ay - lift + jy)
        low.blit(img, (px, py))
        cx, cy = round(x), round(y - lift - 3)
        if c.ice > 0:                                # frozen into a block
            w, h = 30, 26
            b = self.ice_block(w, h)
            low.blit(b, (cx - w // 2, cy - h // 2))
        if c.shield > 0 and (c.shield > 1.5 or int(t * 12) % 2):
            r = round(16 * k + math.sin(t * 5))
            low.blit(self.bubble(r), (cx - r - 1, cy - r - 1))
            for q in range(3):
                a = t * 3 + q * 2.1
                low.fill(WHITE, (round(cx + math.cos(a) * r), round(cy + math.sin(a) * r * .5), 1, 1))
        if c.mag > 0:
            pull = c is g.it
            for q in range(4):
                u = (t * 1.6 + q / 4) % 1
                r = int((1 - u if pull else u) * 90) + 6
                pygame.draw.circle(low, (240, 70, 90) if q % 2 else (90, 140, 255), (cx, cy), r, 1)
        if c.clock > 0:                              # a little clock spinning over whoever warped time
            pygame.draw.circle(low, (236, 226, 255), (cx, cy - 20), 5)
            pygame.draw.circle(low, (120, 70, 190), (cx, cy - 20), 5, 1)
            pygame.draw.line(low, (60, 40, 100), (cx, cy - 20), (cx + math.cos(t * 9) * 3, cy - 20 + math.sin(t * 9) * 3))

    def ice_block(self, w, h):
        if 'ice' not in self.cache:
            s = pygame.Surface((w, h), pygame.SRCALPHA)
            pygame.draw.rect(s, (150, 215, 255, 120), (0, 0, w, h), border_radius=3)
            pygame.draw.rect(s, (226, 248, 255, 255), (0, 0, w, h), 1, border_radius=3)
            pygame.draw.line(s, (240, 252, 255, 220), (4, 9), (10, 3), 2)
            pygame.draw.line(s, (240, 252, 255, 160), (w - 9, h - 4), (w - 4, h - 9))
            self.cache['ice'] = s
        return self.cache['ice']

    def bubble(self, r):
        if ('bub', r) not in self.cache:
            s = pygame.Surface((2 * r + 3, 2 * r + 3), pygame.SRCALPHA)
            c = (r + 1, r + 1)
            pygame.draw.circle(s, (90, 210, 255, 58), c, r)
            pygame.draw.circle(s, (120, 230, 255, 235), c, r, 1)
            pygame.draw.circle(s, (225, 250, 255, 210), (r + 1 - r // 2, r + 1 - r // 2), max(2, r // 5))
            self.cache[('bub', r)] = s
        return self.cache[('bub', r)]

    def car_labels(self, c):
        g, scr = self.g, self.screen
        ly = c.y - 40 - c.z * LIFT * PX - (22 if c.big > 0 else 0)
        if c is g.it:
            pill(scr, (c.x - 18, ly - 12, 36, 24))
            text(scr, 'IT', 17, c.col, (c.x, ly))
        elif not g.demo:
            text(scr, c.name, 14, YEL if self.net and c.i == g.me else INK, (c.x, ly))
        if self.net and not g.demo and c.i == g.me:              # an arrow over my own car
            y = ly - 20 + round(math.sin(time.perf_counter() * 5) * 3)
            pygame.draw.polygon(scr, (20, 20, 14), [(c.x - 10, y - 10), (c.x + 10, y - 10), (c.x, y + 4)])
            pygame.draw.polygon(scr, YEL, [(c.x - 7, y - 8), (c.x + 7, y - 8), (c.x, y + 1)])
        if c.frz > 0 and g.phase == 'play':
            pill(scr, (c.x - 16, c.y + 20, 32, 24))
            text(scr, str(math.ceil(c.frz)), 17, YEL, (c.x, c.y + 32))

    def draw_fx(self, lay, top):
        """Rings, flashes, beams and so on. Ground effects go under the cars, the rest over them."""
        for f in self.g.fxs:
            if f.top != top or f.t < 0 or f.kind == 'pop':
                continue
            u = f.t / f.dur
            x, y = (f.car.x, f.car.y) if f.car else (f.x, f.y)
            x, y, inv = x / PX, y / PX, 1 - u
            if f.kind == 'ring':
                r0, r1, w = f.a
                r = (r0 + (r1 - r0) * (1 - inv * inv)) / PX
                a = int(255 * min(1, inv * 1.6))
                box_ = (x - r, y - r * .8, 2 * r, 1.6 * r)           # squashed a bit: it lies on the ground
                if r > 1:
                    pygame.draw.ellipse(lay, (*f.col, a // 3), box_, max(1, int(w * inv) + 2))
                    pygame.draw.ellipse(lay, (*f.col, a), box_, max(1, round(w * inv / PX)))
            elif f.kind == 'star':                                   # comic-book flash
                r = f.a / PX * (.55 + .45 * inv)
                rot = f.x * 7
                pts = [(x + math.cos(rot + k * math.pi / 8) * r * (1 if k % 2 else .42),
                        y + math.sin(rot + k * math.pi / 8) * r * (1 if k % 2 else .42)) for k in range(16)]
                pygame.draw.polygon(lay, (*f.col, int(235 * inv)), pts)
            elif f.kind == 'ball':                                   # fireball that burns out from the middle
                r = f.a / PX * (.4 + .6 * math.sqrt(u))
                for q, col in enumerate((FIRE[3], FIRE[2], FIRE[1], FIRE[0])):
                    rr = r * (1 - q * .22) - u * q * 3
                    if rr >= 1:
                        pygame.draw.circle(lay, (*col, int(230 * inv)), (int(x), int(y - u * 5)), int(rr))
            elif f.kind == 'beam':
                w = f.a / PX * inv
                for ww, a in ((w, 90), (w * .6, 150), (w * .25, 235)):
                    lay.fill((*mix(f.col, WHITE, 1 - ww / (w + .01)), int(a * inv)), (int(x - ww / 2), int(y - 110), max(1, int(ww)), 112))
                pygame.draw.ellipse(lay, (*f.col, int(150 * inv)), (x - w, y - w * .4, 2 * w, w * .8))
            elif f.kind == 'trail':
                x1, y1 = f.a[0] / PX, f.a[1] / PX
                n = max(2, int(math.hypot(x1 - x, y1 - y) / 5))
                for k in range(n):
                    v = k / n
                    s = math.sin(v * math.pi) * 9
                    for sg in (1, -1):
                        px = x + (x1 - x) * v + sg * s * (y1 - y) / (5 * n)
                        py = y + (y1 - y) * v - sg * s * (x1 - x) / (5 * n)
                        lay.fill((*(f.col if sg > 0 else (255, 190, 90)), int(230 * inv)), (int(px), int(py), 2, 2))
            elif f.kind == 'spikes':                                 # ice crystals shooting out of the ground
                g0 = min(1, u * 5)
                for a, d in f.a:
                    sx, sy = x + math.cos(a) * d / PX * g0, y + math.sin(a) * d * .8 / PX * g0
                    h = (5 + d % 5) * min(1, inv * 2.5)
                    pygame.draw.polygon(lay, (120, 200, 245, int(230 * min(1, inv * 2))), [(sx - 2, sy), (sx + 2, sy), (sx + math.cos(a) * 3, sy - h)])
                    pygame.draw.line(lay, (236, 250, 255, int(255 * min(1, inv * 2))), (sx, sy), (sx + math.cos(a) * 3, sy - h))
            elif f.kind == 'after':
                a, z = f.a
                art = self.car_art(self.g.it.col)
                k = art.frame(a)
                key = ('sil', f.col, k)
                if key not in self.cache:
                    img = art.frames[k][0]
                    s = pygame.mask.from_surface(img).to_surface(setcolor=(*f.col, 255), unsetcolor=(0, 0, 0, 0))
                    self.cache[key] = (s, art.frames[k][1], art.frames[k][2])
                s, ax, ay = self.cache[key]
                s.set_alpha(int(120 * inv))
                lay.blit(s, (round(x - ax), round(y - ay - z * LIFT)))
            elif f.kind == 'tint':
                lay.fill((*f.col, int(f.a * min(1, inv * 3))))

    def draw_sky(self, lay, t):
        """Weather, straight from the clock: every flake is a formula, nothing to keep track of."""
        sky = MAP['sky']
        if not sky:
            return
        for i in range({'snow': 90, 'rain': 80, 'ember': 46, 'dust': 40, 'leaf': 34, 'star': 40}[sky]):
            a, b = (i * 97.31) % 1, (i * 57.77) % 1
            if sky == 'snow':
                v = 16 + 22 * b
                x, y = (a * LW + math.sin(t * .8 + i) * 9 + t * 7) % LW, (b * LH + t * v) % LH
                lay.fill((255, 255, 255, 190), (int(x), int(y), 1 + (i % 4 == 0), 1 + (i % 4 == 0)))
            elif sky == 'rain':
                y = (b * LH + t * (260 + 90 * a)) % LH
                x = (a * LW - t * 60 + y * -.2) % LW
                lay.fill((150, 180, 230, 95), (int(x), int(y), 1, 5))
                if i % 4 == 0:
                    q = (t * 2 + a) % 1
                    X, Y = int((a * 7919 + int(t * 2 + a) * 131) % LW), int((b * 6151 + int(t * 2 + a) * 77) % LH)
                    pygame.draw.ellipse(lay, (150, 190, 240, int(110 * (1 - q))), (X - 3 * q, Y - 2 * q, 6 * q + 1, 4 * q + 1), 1)
            elif sky == 'leaf':                                      # autumn leaves on the wind
                x = (a * LW + t * (22 + 14 * b) + math.sin(t * 1.7 + i) * 10) % LW
                y = (b * LH + t * (12 + 10 * a)) % LH
                lay.fill((*((226, 120, 40), (240, 180, 60), (190, 70, 40))[i % 3], 210), (int(x), int(y), 2, 1 + int(t * 5 + i) % 2))
            elif sky == 'star':                                      # drifting moon dust that twinkles
                x, y = (a * LW + t * 3 * (1 + b)) % LW, (b * LH - t * 4 * a) % LH
                lay.fill((230, 238, 255, int(90 + 90 * math.sin(t * 2.4 + i * 1.9))), (int(x), int(y), 1, 1))
            elif sky == 'ember':
                y = (b * LH - t * (12 + 20 * a)) % LH
                x = (a * LW + math.sin(t * 1.3 + i) * 12) % LW
                lay.fill((255, 150 + i % 60, 60, int(130 + 100 * math.sin(t * 5 + i))), (int(x), int(y), 1, 1))
            else:
                x, y = (a * LW + t * (70 + 60 * b)) % LW, (b * LH + math.sin(t + i) * 4) % LH
                lay.fill((250, 226, 170, 80), (int(x), int(y), 7, 1))

    def draw_twister(self, w, t):
        low = self.low
        k = min(1, w[3] / .5, (6 - w[3]) / .3)
        x, y = w[0] / PX, w[1] / PX
        pygame.draw.ellipse(low, shade(MAP['ground'][3], .7), (x - 9 * k, y - 3 * k, 18 * k, 7 * k))
        for i in range(17):
            r = (2.5 + i * .85) * k
            ox = math.sin(t * 7 + i * .42) * i * .24
            z = i * 1.9
            col = ((206, 218, 226), (150, 164, 178), (178, 192, 204))[(i + int(t * 16)) % 3]
            pygame.draw.ellipse(low, col, (x + ox - r, y - z - r * .35, 2 * r, r * .7), 1 if i % 2 else 0)
            a = t * 13 + i * 1.3
            low.fill(MAP['dust'], (round(x + ox + math.cos(a) * r), round(y - z + math.sin(a) * r * .35), 2, 1))

    def draw_zaps(self, t):
        g, low = self.g, self.low
        shocked = [c for c in g.alive() if c.shock > 0]
        if not g.bolts and not shocked:
            return
        lay = self.fx
        lay.fill((0, 0, 0, 0))
        cores = []

        def bolt(pts, k):
            pygame.draw.lines(lay, (*ZAP_GLOW, int(70 * k)), False, pts, int(3 + 4 * k))
            pygame.draw.lines(lay, (*ZAP_MID, int(180 * k)), False, pts, int(1 + 2 * k))
            cores.append((pts, k))

        for src, dst, life, mx in g.bolts:
            age = mx - life
            strike = age < .12
            k = 1.0 if strike else max(.15, life / (mx - .12))
            if not strike and random.random() < .12:            # flicker
                continue
            p0 = (src.x / PX, src.y / PX - 4 - src.z * LIFT)
            p1 = (dst.x / PX, dst.y / PX - 4 - dst.z * LIFT)
            main = jag(p0, p1, .16 if strike else .2, 4)
            bolt(main, k)
            ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
            for _ in range(3 if strike else 2):                 # side forks
                a = main[random.randrange(3, len(main) - 3)]
                fa, fl = ang + random.uniform(-1.1, 1.1), random.uniform(9, 22) * k
                bolt(jag(a, (a[0] + math.cos(fa) * fl, a[1] + math.sin(fa) * fl), .3, 2), k * .55)
            for (x, y), r in ((p1, 8 + 7 * k), (p0, 4 + 3 * k)):
                pygame.draw.circle(lay, (*ZAP_GLOW, int(80 * k)), (int(x), int(y)), int(r))
                pygame.draw.circle(lay, (*ZAP_MID, int(130 * k)), (int(x), int(y)), max(1, int(r * .45)))
            if strike:                                          # shock ring on impact
                pygame.draw.circle(lay, (*ZAP_MID, int(220 * (1 - age / .12))), (int(p1[0]), int(p1[1])), int(6 + 80 * age), 1)
        for c in shocked:                                       # crackle that rides along with the car
            k = min(1.0, c.shock / .4)
            cx, cy = c.x / PX, c.y / PX - 3 - c.z * LIFT
            pygame.draw.circle(lay, (*ZAP_GLOW, int(50 * k)), (int(cx), int(cy)), 12)
            for _ in range(3):
                a0 = random.uniform(0, 6.3)
                a1 = a0 + random.uniform(.7, 1.8)
                r0, r1 = random.uniform(6, 9), random.uniform(6, 9)
                bolt(jag((cx + math.cos(a0) * r0, cy + math.sin(a0) * r0),
                         (cx + math.cos(a1) * r1, cy + math.sin(a1) * r1), .45, 2), .6 * k)
        low.blit(lay, (0, 0))
        for pts, k in cores:
            pygame.draw.lines(low, ZAP_CORE, False, pts, 1)

    def hud(self, t):
        g, scr = self.g, self.screen
        tl = math.ceil(g.time_left)
        low = tl <= 10 and g.phase == 'play'
        box(scr, (570, 6, 140, 50), radius=10)
        text(scr, f'{tl // 60}:{tl % 60:02d}', 32, (255, 90, 78) if low and t % 1 < .5 else (255, 255, 255), (640, 26))
        sub = f'Round {g.round}' if g.duel else f'Round {g.round} - {len(g.alive())} left'
        text(scr, sub, 12, MUT, (640, 47), bold=False)
        n = len(g.cars)
        gap = 6
        w = min(250, (W - 24 - (n - 1) * gap) // n) // 2 * 2
        x = (W - (n * w + (n - 1) * gap)) // 4 * 2
        y = H - 46
        for c in g.cars:
            box(scr, (x, y, w, 40), radius=8)
            scr.fill(c.col if c.alive else (80, 80, 80), (x, y + 4, 6, 32))
            if c.alive:
                nr = text(scr, c.name, 15, c.col, (x + 13, y + 13), 'midleft')
                if c is g.it:
                    text(scr, 'IT', 13, YEL, (nr.right + 6, y + 13), 'midleft')
                if g.duel:
                    for k in range(WIN_ROUNDS):
                        scr.fill(YEL if k < c.wins else (60, 74, 64), (x + w - 48 - k * 12, y + 10, 8, 8))
                bw = (w - 13 - 40) // 2 * 2
                scr.fill((40, 52, 44), (x + 12, y + 26, bw + 2, 8))
                if c.boost > .01:
                    scr.fill((255, 255, 255) if c.bst else c.col, (x + 12, y + 26, max(4, int(bw * c.boost) // 2 * 2), 8))
                hot = ITEM[c.item][1] if c.item else None
                box(scr, (x + w - 38, y + 2, 36, 36), shade(hot, .3) if hot else (30, 48, 36), 255, hot or (70, 96, 78), 6)
                if c.item:
                    icon(scr, c.item, x + w - 20, y + 20)
            else:
                text(scr, c.name, 15, (110, 110, 110), (x + 13, y + 13), 'midleft')
                text(scr, 'OUT', 13, (150, 150, 150), (x + 13, y + 29), 'midleft')
            x += w + gap

    def render(self):
        if self.state == 'pick':
            self.draw_pick(time.perf_counter())
            self.draw_net()
            self.snd.skid_vol(0)
            return
        if self.guest and self.g.remote:                         # draw cars where they glide, not where they jumped to
            for c in self.g.cars:
                c.x, c.y, c.a = c.x + c.ox, c.y + c.oy, c.a + c.oa
            try:
                self.render_world()
            finally:
                for c in self.g.cars:
                    c.x, c.y, c.a = c.x - c.ox, c.y - c.oy, c.a - c.oa
        else:
            self.render_world()
        self.draw_net()

    def draw_net(self):
        """Who came and went, and how good the line is."""
        scr = self.screen
        for i, (s, left) in enumerate(self.toasts):
            text(scr, s, 16, YEL if left > .5 else MUT, (16, 70 + i * 22), 'midleft')
        if self.guest and self.state in ('game', 'paused'):
            late = self.net.now - self.t_snap
            if late > 1:
                box(scr, (440, 300, 400, 50), radius=12)
                text(scr, 'Waiting for the host...', 22, YEL, (640, 325))
            ms = int(self.net.ping)
            text(scr, f'{ms} ms', 14, MUT if ms < 120 else YEL if ms < 220 else (255, 90, 78), (W - 14, 16), 'midright', bold=False)

    def render_world(self):
        g, scr, low, t = self.g, self.screen, self.low, time.perf_counter()
        low.blit(self.bg, (0, 0))
        low.blit(g.skid, (0, 0))
        al = g.alive()
        fx = self.fx
        fx.fill((0, 0, 0, 0))
        if MAP.get('night'):                                     # headlights
            for c in al:
                x, y, z = c.x / PX, c.y / PX - 2, c.z * LIFT
                for d, w, a in ((52, .34, 26), (38, .26, 34)):
                    pygame.draw.polygon(fx, (255, 240, 180, a), [
                        (x + math.cos(c.a) * 9, y + math.sin(c.a) * 9 - z), (x + math.cos(c.a - w) * d, y + math.sin(c.a - w) * d),
                        (x + math.cos(c.a) * d * 1.07, y + math.sin(c.a) * d * 1.07), (x + math.cos(c.a + w) * d, y + math.sin(c.a + w) * d)])
        for ox, oy, life, _, _ in g.oils:
            a = int(235 * min(1, life / 2))
            x, y = ox / PX, oy / PX
            pygame.draw.ellipse(fx, (16, 16, 22, a), (x - 11, y - 7, 22, 14))
            pygame.draw.ellipse(fx, (16, 16, 22, a), (x - 5, y - 10, 13, 11))
            pygame.draw.ellipse(fx, (38, 38, 56, a), (x - 7, y - 4, 9, 5))
            k = int(t * 2 + ox) % 3                                  # rainbow shimmer
            for q, col in enumerate(((150, 110, 210), (90, 150, 210), (110, 190, 150))):
                fx.fill((*col, a), (int(x - 6 + ((q + k) % 3) * 4), int(y - 3 + q), 3, 1))
        for x, y, cd in g.spots:                                     # glow under every ? box
            if cd <= 0:
                col = CRATE_COLS[int(t * 1.2 + x) % 5]
                r = 11 + 2 * math.sin(t * 4 + x)
                pygame.draw.ellipse(fx, (*col, 60), (x / PX - r, y / PX - r * .7, 2 * r, 1.4 * r))
                pygame.draw.ellipse(fx, (*col, 200), (x / PX - r, y / PX - r * .7, 2 * r, 1.4 * r), 1)
        self.draw_parts(fx, False)
        self.draw_fx(fx, False)
        low.blit(fx, (0, 0))
        for c in al:                                             # shadows sit on the ground
            art = self.car_art(c.col)
            s, sx, sy = art.shadows[art.frame(c.a)]
            if c.big > 0:
                s = pygame.transform.scale(s, (int(s.get_width() * 1.7), int(s.get_height() * 1.7)))
                sx, sy = sx * 1.7, sy * 1.7
            o = 1 + c.z * 7
            low.blit(s, (round(c.x / PX - sx + o), round(c.y / PX - sy + o)))
        objs = [(d[5], 0, d) for d in self.deco]
        objs += [(s[1], 1, s) for s in g.spots if s[2] <= 0]
        objs += [(c.y + (1e5 if c.air > 0 else 0), 2, c) for c in al]
        objs += [(w[1], 3, w) for w in g.twisters]
        objs.sort(key=lambda o: (o[0], o[1]))                    # painter's order: further up the screen first
        for _, kind, o in objs:
            if kind == 0:
                img, ax, ay, x, y, _ = o
                low.blit(img, (round(x - ax), round(y - ay)))
            elif kind == 1:
                sx, sy = o[0] / PX, o[1] / PX
                img, ax, ay = self.crates[int(t * 1.2 + o[0]) % 5][int(t * 9 + sx) % 32]
                bob = round(math.sin(t * 3 + sx) * 1.5) - 4
                low.blit(img, (round(sx - ax), round(sy - ay + bob)))
                q = (t * .9 + sx) % 1                            # a sparkle now and then
                if q < .35:
                    px, py = int(sx - 6 + (sx * 7 + int(t * .9 + sx) * 5) % 13), int(sy - 8 - q * 26)
                    low.fill(WHITE, (px - 1, py, 3, 1))
                    low.fill(WHITE, (px, py - 1, 1, 3))
            elif kind == 2:
                self.draw_car(o, t)
            else:
                self.draw_twister(o, t)
        for r in g.rockets:
            img, ax, ay = self.rocket[round(-r[2] / (2 * math.pi) * 32) % 32]
            pygame.draw.ellipse(low, (20, 24, 22), (r[0] / PX - 4, r[1] / PX - 1, 8, 3))
            low.blit(img, (round(r[0] / PX - ax), round(r[1] / PX - ay - 7)))
        self.draw_zaps(t)
        fx.fill((0, 0, 0, 0))
        self.draw_sky(fx, t)
        self.draw_fx(fx, True)
        self.draw_parts(fx, True)
        low.blit(fx, (0, 0))
        pygame.transform.scale(low, (W, H), scr)
        if g.shake > .5 and self.state == 'game':
            k = int(g.shake)
            scr.scroll(random.randint(-k, k), random.randint(-k, k))
        for c in al:
            self.car_labels(c)
        for f in g.fxs:                                          # the name of the power-up floats up
            if f.kind == 'pop' and f.t >= 0 and f.car.alive:
                u = f.t / f.dur
                y = f.car.y - 66 - 34 * (1 - (1 - u) ** 3)
                if u < .75 or int(t * 20) % 2:
                    icon(scr, f.a, f.car.x, y)
                    text(scr, ITEM[f.a][0], 15, f.col, (f.car.x, y - 26))
        if not g.demo and self.state != 'over':
            self.hud(t)
        if g.flash > 0:
            fl = pygame.Surface((W, H))
            fl.fill((255, 255, 255))
            fl.set_alpha(int(g.flash * 255))
            scr.blit(fl, (0, 0))
        if g.ban and self.state == 'game':
            txt, sub, col, life, mx = g.ban
            a = min(1, life * 4, (mx - life) * 8)
            big = font(38).render(txt, False, col)
            big = pygame.transform.scale(big, (big.get_width() * PX, big.get_height() * PX))
            small = font(22).render(sub, False, INK) if sub else None
            w = (max(big.get_width(), small.get_width() if small else 0) + 70) // 2 * 2
            hgt = 140 if sub else 110
            layer_ = pygame.Surface((w, hgt), pygame.SRCALPHA)
            box(layer_, (0, 0, w, hgt), radius=16)
            layer_.blit(big, big.get_rect(center=(w / 2, 56 if sub else hgt / 2)))
            if small:
                layer_.blit(small, small.get_rect(center=(w / 2, 110)))
            layer_.set_alpha(int(255 * max(0, a)))
            scr.blit(layer_, layer_.get_rect(center=(640, 400)))
        slip = max([c.slip for c in al if g.mine(c)] or [0])
        self.snd.skid_vol(0 if (g.demo or self.state != 'game') else min(.35, max(0, slip - 60) / 500))
        if self.state == 'lobby':
            self.draw_lobby(t)
        elif self.state == 'over':
            self.draw_results(t)
        elif self.state == 'online':
            self.draw_online(t)
        elif self.state != 'game':
            self.draw_menu()

    def draw_parts(self, lay, bright):
        """Particles: smoke and dust stay on the ground, anything glowing goes over the cars."""
        for q in self.g.parts:
            if (q[9] >= 250) != bright:
                continue
            a = int(max(0, min(1, q[6] / q[7])) * q[9])
            r = q[4] / PX
            if r < 1.3:
                lay.fill((*q[8], a), (int(q[0] / PX), int(q[1] / PX), 1 + (r > .8), 1 + (r > .8)))
            else:
                pygame.draw.circle(lay, (*q[8], a), (int(q[0] / PX), int(q[1] / PX)), int(r))

    def dim(self, a=120):
        d = pygame.Surface((W, H), pygame.SRCALPHA)
        d.fill((6, 18, 10, a))
        self.screen.blit(d, (0, 0))

    def button(self, r, label, sel, size=22):
        box(self.screen, r, YEL if sel else (30, 60, 40), 255, (255, 246, 190) if sel else (58, 96, 68), 10)
        text(self.screen, label, size, (26, 26, 18) if sel else INK, r.center, shadow=not sel)

    def draw_menu(self):
        scr = self.screen
        self.dim()
        opts = self.options()
        if self.state == 'title':
            r = text(scr, 'DRIFT', 96, COLORS[0], (630, 170), 'midright')
            text(scr, 'TAG', 96, COLORS[1], (r.right + 24, 170), 'midleft')
            sub = 'Stay as close to IT as you dare. Closest for longest wins. Just do not get tagged.'
        elif self.state in ('joining', 'loading'):
            text(scr, 'Joining', 72, INK, (640, 170))
            sub = 'Looking for the game' + '.' * (int(time.perf_counter() * 3) % 4) if self.state == 'joining' else 'Getting on the track'
        else:
            text(scr, 'Menu' if self.net else 'Paused', 72, INK, (640, 170))
            sub = 'Esc or Menu button to resume.' + ('  The others keep driving!' if self.net else '')
        text(scr, sub, 20, INK, (640, 240), bold=False)
        self.opt_rects = []
        for i, (label, _) in enumerate(opts):
            r = pygame.Rect(0, 0, 300, 46)
            r.center = (640, 300 + i * 56)
            self.button(r, label, i == self.sel, 24)
            self.opt_rects.append(r)
        if self.state == 'title':
            n = len(self.pads.pads)
            box(scr, (240, 640, 800, 84), radius=16)
            text(scr, f'Up to 10 cars, {len(MAPS)} maps, {len(ITEMS)} power-ups. Friends online, keyboards, Xbox controllers and CPUs.',
                 18, INK, (640, 666), bold=False)
            text(scr, f'Controllers connected: {n}   |   M mute   |   F11 fullscreen', 16, MUT, (640, 698), bold=False)
            self.promo.draw(scr)

    # ---- the reveal: bars race up, the tallest one wins
    def draw_results(self, t):
        g, scr = self.g, self.screen
        self.dim(190)
        done = self.res_t >= RES_TIME
        u = min(1, self.res_t / RES_TIME)
        top = max(1.0, max(c.pts for c in g.cars))
        level = (1 - (1 - u) ** 1.7) * top                       # every bar climbs together until it runs out of points
        w = g.winner or g.cars[0]
        low_ = self.lowest()
        if done:
            text(scr, f'{w.name} wins!', 72, w.col, (640, 62))
        else:
            text(scr, 'Danger points', 56, YEL, (640, 62))
        text(scr, 'How long, and how close, everybody stayed near IT', 18, MUT, (640, 112), bold=False)
        n = len(g.cars)
        bw = min(96, (W - 160) // n - 18) // 2 * 2
        step = bw + 22
        x = 640 - (n * step - 22) // 2
        base, full = 620, 390
        rank = sorted(g.cars, key=lambda c: -c.pts)
        for y in range(0, 5):
            scr.fill((38, 58, 46), (x - 30, base - y * full // 4, n * step + 38, 2))
        for c in g.cars:
            p = min(c.pts, level)
            h = int(full * p / top) // 2 * 2 + 6
            still = p < c.pts or not done
            dimmed = done and c is not w
            col = shade(c.col, .62) if dimmed else c.col
            scr.fill(shade(col, .4), (x - 2, base - h - 2, bw + 4, h + 4))
            scr.fill(col, (x, base - h, bw, h))
            scr.fill(mix(col, WHITE, .45), (x, base - h, 4, h))
            scr.fill(shade(col, .7), (x + bw - 6, base - h, 6, h))
            for yy in range(base - h + 14, base, 16):            # blocks, like it is being stacked up
                scr.fill(shade(col, .84), (x + 4, yy, bw - 10, 2))
            scr.fill(mix(col, WHITE, .6), (x, base - h, bw, 4))
            art = self.car_art(c.col)
            spin = int(t * 14) if (still and p < c.pts) or (done and c is w) else 4
            img, ax, ay = art.frames[spin % NANG]
            img = pygame.transform.scale(img, (img.get_width() * PX, img.get_height() * PX))
            hop = abs(math.sin(t * 6)) * 12 if done and c is w else 0
            scr.blit(img, (x + bw // 2 - ax * PX, base - h - 12 - ay * PX - hop))
            if done and c is w:                                  # crown
                cx, cy = x + bw // 2, base - h - 50 - hop
                pygame.draw.polygon(scr, (120, 80, 10), [(cx - 20, cy + 12), (cx - 20, cy - 12), (cx - 9, cy), (cx, cy - 16), (cx + 9, cy), (cx + 20, cy - 12), (cx + 20, cy + 12)])
                pygame.draw.polygon(scr, YEL, [(cx - 18, cy + 10), (cx - 18, cy - 7), (cx - 9, cy + 3), (cx, cy - 11), (cx + 9, cy + 3), (cx + 18, cy - 7), (cx + 18, cy + 10)])
                scr.fill((255, 90, 78), (cx - 2, cy + 3, 4, 4))
            text(scr, c.name, 16, c.col, (x + bw // 2, base + 16))
            if p >= c.pts - 1e-6:
                text(scr, str(round(c.pts)), 24, WHITE, (x + bw // 2, base + 40))
                text(scr, f'#{rank.index(c) + 1}', 14, YEL if c is w else MUT, (x + bw // 2, base + 62))
            x += step
        self.opt_rects = []
        if not done:
            text(scr, 'Any button to skip', 15, MUT, (640, 770), bold=False)
            return
        for i in range(110):                                     # confetti
            a, b = (i * 97.31) % 1, (i * 57.77) % 1
            y = (b * 900 + (self.res_t - RES_TIME) * (120 + 120 * a)) % 900 - 60
            xx = (a * W + math.sin(t * 2 + i) * 24) % W
            scr.fill(COLORS[i % 10], (int(xx) // 2 * 2, int(y) // 2 * 2, 6, 6 if math.sin(t * 7 + i) > 0 else 2))
        text(scr, f'{w.name} picks the next map and a power-up.   {low_.name} has the fewest points and starts as IT.',
             18, INK, (640, 712), bold=False)
        opts = self.options()
        for i, (label, _) in enumerate(opts):
            r = pygame.Rect(0, 0, 230, 44)
            r.center = (640 + round((i - (len(opts) - 1) / 2) * 250), 758)
            self.button(r, label, i == self.sel, 20)
            self.opt_rects.append(r)

    def draw_pick(self, t):
        scr, p = self.screen, self.pick
        who = p['who']
        scr.fill((10, 24, 16))
        for y in range(-1, 14):                                  # slow diagonal stripes
            for x in range(-1, 11):
                if (x + y) % 2 == 0:
                    scr.fill((13, 30, 20), (x * 128 + int(t * 20) % 128 // 2 * 2 - 64, y * 64, 128, 64))
        stage = p['stage']
        text(scr, f'{who.name}: pick {"the map" if stage == "map" else "your starting power-up"}', 48, who.col, (640, 56))
        if who.ctrl[0] == 'cpu' or not self.can_pick():
            tip = f'{who.name} is thinking...'
        elif self.net:
            tip = f'WASD or stick to choose, Space, Enter or A to take it (or click).   {max(0, math.ceil(PICK_TIME - p["t"]))} s left'
        elif who.ctrl[0] == 'pad':
            tip = 'Stick or D-pad to choose, A to take it'
        else:
            tip = f'{who.ctrl[1]} to choose, Space or Enter to take it (or click)'
        text(scr, tip, 18, MUT, (640, 104), bold=False)
        self.opt_rects = []
        if stage == 'map':
            for i, m in enumerate(MAPS):
                r = pygame.Rect(34 + (i % 4) * 306, 128 + (i // 4) * 220, 294, 208)
                sel = i == p['sel']
                box(scr, r, (30, 62, 42) if sel else (16, 40, 26), 255, YEL if sel else (52, 84, 62), 12)
                scr.blit(self.thumb(i), (r.x + 31, r.y + 6))
                text(scr, m['name'], 24, YEL if sel else INK, (r.centerx, r.y + 168))
                text(scr, 'just played' if i == MAPI else m['note'], 13, who.col if i == MAPI else MUT, (r.centerx, r.y + 192), bold=False)
                self.opt_rects.append(r)
        else:
            for i, k in enumerate(ITEMS):
                r = pygame.Rect(80 + (i % 7) * 162, 170 + (i // 7) * 200, 148, 180)
                name, col = ITEM[k][0], ITEM[k][1]
                sel = i == p['sel']
                box(scr, r, shade(col, .38) if sel else (16, 40, 26), 255, YEL if sel else shade(col, .6), 12)
                icon(scr, k, r.centerx, r.y + 76 - (abs(math.sin(t * 6)) * 8 if sel else 0), 6)
                text(scr, name, 18, WHITE if sel else col, (r.centerx, r.y + 156))
                self.opt_rects.append(r)
            box(scr, (240, 590, 800, 90), radius=14)
            k = ITEMS[p['sel']]
            text(scr, ITEM[k][0], 28, ITEM[k][1], (640, 618))
            text(scr, ITEM[k][3], 18, INK, (640, 652), bold=False)
            text(scr, f'Next map: {MAPS[p["map"]]["name"]}', 16, MUT, (640, 712), bold=False)

    def thumb(self, i):
        if ('thumb', i) not in self.cache:
            self.cache[('thumb', i)] = pygame.transform.smoothscale(pygame.transform.scale(map_thumb(i), (464, 290)), (232, 145))
        return self.cache[('thumb', i)]

    def draw_lobby(self, t):
        scr = self.screen
        self.dim(165)
        text(scr, 'Online lobby' if self.net else 'Lobby', 56, INK, (640, 50))
        if self.net:
            text(scr, 'Everybody drives with WASD (or arrow keys, or a controller) on their own computer.', 17, INK, (640, 92), bold=False)
        else:
            text(scr, 'Keyboard: press W, Up, I or T to join (S, Down, K or G to leave).   Controller: A to join, B to leave.',
                 17, INK, (640, 92), bold=False)
        cw, ch, gap = 224, 132, 16
        x0 = (W - (5 * cw + 4 * gap)) // 2
        self.btns = []
        for i in range(MAX_CARS):
            r = pygame.Rect(x0 + (i % 5) * (cw + gap), 122 + (i // 5) * (ch + gap), cw, ch)
            if i < len(self.slots):
                slot = self.slots[i]
                col = COLORS[i]
                box(scr, r, (16, 40, 26), 230, col, 14)
                art = self.car_art(col)
                img, ax, ay = art.frames[int(t * 12 + i * 6) % NANG]   # stacked car spinning on a turntable
                img = pygame.transform.scale(img, (img.get_width() * PX, img.get_height() * PX))
                scr.blit(img, (r.centerx - ax * PX, r.y + 36 - ay * PX))
                hn = sum(1 for k, _ in self.slots[:i + 1] if k != 'cpu')
                nm = self.names.get(slot[1], '...') if slot[0] == 'net' else f'P{hn}' if slot[0] != 'cpu' else 'CPU'
                if self.host and slot[0] == 'net' and slot[1] != 0:          # throw somebody out
                    q = pygame.Rect(r.right - 34, r.y + 8, 26, 26)
                    self.button(q, 'x', False, 16)
                    self.btns.append((q, lambda pid=slot[1]: self.net.kick(pid)))
                text(scr, nm, 24, col, (r.centerx, r.y + 80))
                a, b = self.slot_label(slot)
                text(scr, a, 15, INK, (r.centerx, r.y + 104), bold=False)
                if b:
                    text(scr, b[:26], 12, MUT, (r.centerx, r.y + 120), bold=False)
            else:
                box(scr, r, (16, 40, 26), 120, None, 14)
                text(scr, 'Open', 24, (90, 120, 100), r.center)
        n = len(self.slots)
        if n < 2:
            msg, mc = 'Need at least 2 cars. Join, or add CPUs.', MUT
        elif n == 2:
            msg, mc = '2 cars: first to 3 rounds. IT at the buzzer loses the round and the points from it.', INK
        else:
            msg, mc = f'{n} cars - knockout: whoever is IT at the buzzer is out. Most secret danger points wins.', INK
        text(scr, msg, 18, mc, (640, 418), bold=False)
        if self.guest:
            text(scr, f'{self.names.get(0, "The host")} is setting up the game:  {MAP["name"]},  CPUs on {self.skill}', 22, YEL, (640, 468))
            r = pygame.Rect(540, 700, 200, 44)
            self.button(r, 'Leave  (Esc)', False, 18)
            self.btns.append((r, self.to_online))
            self.draw_online_help(512, 170)
            return
        labels = [('+ CPU  (+)', self.add_cpu), ('- CPU  (-)', self.remove_cpu),
                  (f'CPU: {self.skill}  (Tab)', self.cycle_skill),
                  (f'Map: {MAP["name"]}  (N / X)', self.cycle_map), ('Start  (Space / Menu)', self.start),
                  ('Back  (Esc)', lambda: self.menu_act('back'))]
        widths = [130, 130, 190, 240, 230, 130]
        x = (W - (sum(widths) + 12 * 5)) // 2
        for (lab, fn), bw in zip(labels, widths):
            r = pygame.Rect(x, 446, bw, 44)
            self.button(r, lab, lab.startswith('Start') and n >= 2, 18)
            self.btns.append((r, fn))
            x += bw + 12
        if self.host:
            self.draw_code()
            return
        box(scr, (150, 512, 980, 270), radius=16)
        for i, (lay, help_) in enumerate(KB_HELP):
            y = 540 + i * 34
            text(scr, lay, 19, YEL, (180, y), 'midleft')
            text(scr, ('Drive with ' + lay + '   ' if lay != 'Xbox' else '') + help_, 17, INK, (290, y), 'midleft', bold=False)
        text(scr, f'Controllers connected: {len(self.pads.pads)}.  Several players on one keyboard: some keyboards miss key combos.',
             15, MUT, (640, 718), bold=False)
        text(scr, 'The closer you stay to IT, the more secret danger points you earn. They are only shown at the end. The winner picks the next',
             15, INK, (640, 742), bold=False)
        text(scr, 'map and a starting power-up. The fewest points starts as IT. Ramps launch you, ? boxes hold power-ups, off-road is slow.',
             15, INK, (640, 762), bold=False)

    def draw_online_help(self, y, h):
        scr = self.screen
        box(scr, (150, y, 980, h), radius=16)
        for i, (a, b) in enumerate((('Drive', 'WASD or arrow keys       Space drift       Shift boost       E or Enter use the item'),
                                    ('Xbox', KB_HELP[-1][1]),
                                    ('Points', 'The closer you stay to IT, the more secret danger points. They are shown at the end.'),
                                    ('Winner', f'Most points picks the next of {len(MAPS)} maps and a power-up. Fewest points starts as IT.'))):
            text(scr, a, 19, YEL, (180, y + 30 + i * 36), 'midleft')
            text(scr, b, 16, INK, (290, y + 30 + i * 36), 'midleft', bold=False)

    def draw_code(self):
        """Host's lobby: how friends get in."""
        scr, d = self.screen, self.door
        box(scr, (150, 504, 980, 124), radius=16)
        text(scr, 'Join code', 19, YEL, (180, 532), 'midleft')
        text(scr, ' '.join(self.net.short), 44, INK, (290, 534), 'midleft')
        text(scr, 'Friends type this under Play online.', 16, INK, (480, 534), 'midleft', bold=False)
        r = pygame.Rect(930, 512, 180, 40)
        self.button(r, 'Copy  (C)', True, 18)
        self.btns.append((r, self.copy_code))
        r = pygame.Rect(930, 578, 180, 36)
        self.button(r, 'Long code  (L)', False, 16)
        self.btns.append((r, lambda: self.copy_code(True)))
        state = d.state if d else 'shut'
        far = {'working': ('Asking your router to let friends in...', MUT),
               'open': ('Friends anywhere else: send them the long code. Your router is letting them in.', (120, 230, 90)),
               'shut': (f'Friends anywhere else: long code, after you forward UDP port {self.net.link.port} on your router.',
                        (255, 190, 90))}[state]
        text(scr, 'It works for everybody on your Wi-Fi' + (' or your Radmin VPN network.' if self.net.vpn else '. Radmin VPN (free) makes it work from anywhere.'),
             16, INK, (180, 570), 'midleft', bold=False)
        text(scr, far[0], 16, far[1], (180, 600), 'midleft', bold=False)
        self.draw_online_help(638, 150)

    def draw_online(self, t):
        scr = self.screen
        self.dim(195)
        text(scr, 'Play online', 64, INK, (640, 90))
        text(scr, 'Host a game and your friends join you, or join a friend. Everybody needs the same version of Drift Tag.', 18, MUT, (640, 142), bold=False)
        opts = self.options()
        self.sel = min(self.sel, len(opts) - 1)
        self.opt_rects = []
        y = 186
        for i, (label, _) in enumerate(opts):
            field, last = i in (0, 2), i == len(opts) - 1
            r = pygame.Rect(0, 0, 620 if field or 3 < i < len(opts) - 1 else 300, 44)
            r.center = (640, y + 22)
            if i == 4 and not last:
                text(scr, 'Games near you', 18, YEL, (640, y + 4))
                r.y = y + 20
                y += 20
            if i == 2:
                r.y = y = y + 18
            if field:
                box(scr, r, (12, 30, 20), 255, YEL if i == self.sel else (58, 96, 68), 10)
                blink = '_' if i == self.sel and t % 1 < .5 else ''
                text(scr, label + blink, 22, INK, (r.x + 20, r.centery), 'midleft')
                if i == 2 and not self.code:
                    text(scr, '4 characters, or Ctrl+V to paste', 16, (110, 140, 120), (r.x + 190, r.centery), 'midleft', bold=False)
            else:
                self.button(r, label, i == self.sel, 20)
            self.opt_rects.append(r)
            y += 54 if i != 3 else 66
        if len(opts) == 5:
            text(scr, 'Looking for games on your network and Radmin VPN' + '.' * (int(t * 2) % 4), 16, MUT, (640, y + 22), bold=False)
        if self.msg:
            box(scr, (240, 716, 800, 44), radius=12)
            text(scr, self.msg, 18, (255, 170, 90), (640, 738), bold=False)

    def run(self):
        clock = pygame.time.Clock()
        acc = 0.0
        cc_update.start()
        while self.running:
            news = cc_update.poll()
            if news:
                pygame.display.set_caption('Drift Tag - ' + news)
            dt = min(.05, clock.tick(120) / 1000)
            for e in pygame.event.get():
                self.event(e)
            self.net_poll(time.perf_counter())
            acc += dt
            while acc >= DT:
                self.tick(DT)
                acc -= DT
            self.render()
            pygame.display.flip()
        self.leave_net()
        pygame.quit()


# ------------------------------------------------------------------ self-test
class FakeWire:
    """A pretend internet for the tests: delay, jitter and lost packets, on a clock of its own."""

    def __init__(self):
        self.now, self.box, self.rnd, self.size, self.n = 100.0, [], random.Random(5), 0, 0

    def link(self, name, delay=0.0, jitter=0.0, loss=0.0):
        w = self

        class L:
            port = 27115
            addr = (name, 27115)
            line = [delay, jitter, loss]

            def send(self, to, data):
                w.size, w.n = max(w.size, len(data)), w.n + 1
                d, j, l = [max(p, q) for p, q in zip(self.line, w.lines.get(to, (0, 0, 0)))]
                if w.rnd.random() >= l:
                    w.box.append((w.now + d + w.rnd.random() * j, to, self.addr, data))

            def recv(self):
                due = sorted((m for m in w.box if m[1] == self.addr and m[0] <= w.now), key=lambda m: m[0])
                w.box = [m for m in w.box if not (m[1] == self.addr and m[0] <= w.now)]
                return [(m[2], m[3][4:5], m[3][5:]) for m in due if m[3][:4] == net.MAGIC]

            def close(self):
                pass
        l = L()
        self.lines[l.addr] = l.line
        return l

    lines = {}


class FakePad:
    fake = True
    name = 'Test pad'

    def __init__(self):
        self.ax, self.bt = {}, set()

    def get_axis(self, a):
        return self.ax.get(a, 0)

    def get_button(self, b):
        return b in self.bt

    def rumble(self, *a):
        return True


PARTS = ('core', 'items', 'duel', 'ten', 'online')


def selftest(out, parts=PARTS):
    """All parts by default; name some (core items duel ten online) to run them side by side in separate processes."""
    os.makedirs(out, exist_ok=True)
    app = App()
    g = app.g
    fails = []

    def check(ok, msg):
        print(('PASS ' if ok else 'FAIL ') + msg)
        if not ok:
            fails.append(msg)

    def shot(name):
        app.render()
        pygame.image.save(app.screen, os.path.join(out, name + '.png'))

    def key(k):
        app.event(pygame.event.Event(pygame.KEYDOWN, key=k))

    def padbtn(iid, b):
        app.event(pygame.event.Event(pygame.CONTROLLERBUTTONDOWN, instance_id=iid, button=b))

    for i, m in enumerate(MAPS if 'core' in parts else []):
        t0 = time.perf_counter()
        app.set_map(i)
        took = time.perf_counter() - t0
        g.start_demo()
        d, _ = dijk(node_at(*LS[0][:2]))
        ok = all(d[node_at(x, y)] < 1e17 for x, y in ITEM_SPOTS + [p[:2] for p in STARTS])
        clear = all(not in_tree(p[0], p[1]) for p in STARTS)
        check(ok and clear and len(RAMPS) == m['ramps'] and len(ITEM_SPOTS) == 8,
              f"map {m['name']}: all roads and boxes reachable, {len(RAMPS)} ramps, {len(DECO)} props, loads in {took:.2f}s")
        shot(f'map_{i}')
    app.set_map(0)
    g.start_demo()
    def core():
        print('real controllers seen:', [app.pads.label(i) for i in app.pads.order])
        for _ in range(240):
            app.tick(DT)
        shot('01_title')
        # ---- lobby: four keyboard layouts + a pad + CPUs
        app.menu_act('ok')
        check(app.state == 'lobby', 'Play opens the lobby')
        app.slots = []
        for k in (B.K_w, B.K_UP, B.K_i, B.K_t):
            key(k)
        check([s[1] for s in app.slots] == ['WASD', 'Arrows', 'IJKL', 'TFGH'], f'4 keyboard layouts join ({app.slots})')
        key(B.K_k)
        check(('kb', 'IJKL') not in app.slots and len(app.slots) == 3, 'K leaves the IJKL seat')
        fp = FakePad()
        app.pads.add_fake(900, fp)
        padbtn(900, B.CONTROLLER_BUTTON_A)
        check(('pad', 900) in app.slots, 'controller A joins')
        for _ in range(9):
            key(B.K_EQUALS)
        check(len(app.slots) == MAX_CARS, f'CPUs fill up to {MAX_CARS} ({len(app.slots)})')
        key(B.K_i)
        check(len(app.slots) == MAX_CARS and ('kb', 'IJKL') in app.slots, 'joining a full lobby replaces a CPU')
        key(B.K_TAB)
        check(app.skill == 'hard', 'Tab cycles CPU skill')
        key(B.K_TAB)
        key(B.K_TAB)
        shot('02_lobby')
        fp.ax = {B.CONTROLLER_AXIS_TRIGGERRIGHT: 32767, B.CONTROLLER_AXIS_LEFTX: -32767}
        fp.bt = {B.CONTROLLER_BUTTON_B}
        pi = app.pads.state(900)
        check(pi.t > .95 and pi.s < -.95 and pi.hb == 1, f'pad maps RT gas, stick steer, B drift ({pi.t:.2f},{pi.s:.2f},{pi.hb})')
        fp.ax = {B.CONTROLLER_AXIS_TRIGGERLEFT: 32767}
        fp.bt = set()
        check(app.pads.state(900).t < -.95, 'pad LT brakes')
        padbtn(900, B.CONTROLLER_BUTTON_START)
        check(app.state == 'game' and len(g.cars) == MAX_CARS, '10-car match starts from the pad Menu button')
        pc = next(c for c in g.cars if c.ctrl == ('pad', 900))
        fp.ax = {B.CONTROLLER_AXIS_TRIGGERRIGHT: 32767}
        top_sp = 0.0
        for _ in range(int(5.5 * 120)):
            app.tick(DT)
            top_sp = max(top_sp, math.hypot(pc.vx, pc.vy))
        check(top_sp > 120, f'pad car drives (top speed {top_sp:.0f})')
        fp.ax = {}
        padbtn(900, B.CONTROLLER_BUTTON_START)
        check(app.state == 'paused', 'Menu button pauses')
        padbtn(900, B.CONTROLLER_BUTTON_START)
        check(app.state == 'game', 'Menu button resumes')
        # ---- physics unit checks
        g.start_match([('cpu', None), ('cpu', None)], 'normal')
        c, o = g.cars
        g.phase, g.it = 'play', o

        def drive(x, y, a, secs, inp):
            c.reset(x, y, a)
            o.reset(5, 5, 0)
            for _ in range(int(secs * 120)):
                c.inp = inp
                g.step(c, DT)
            return math.hypot(c.vx, c.vy)

        def strip(lo, hi, length):
            return next(((xx, yy) for yy in range(14, H - 14, 6) for xx in range(14, W - length - 14, 6)
                         if all(lo <= df(xx + k, yy) - HW <= hi and not in_tree(xx + k, yy) for k in range(0, length, 6))), None)

        def coast(at, secs=.6, v0=260):
            c.reset(at[0], at[1], 0)
            o.reset(5, 5, 0)
            c.vx = v0
            for _ in range(int(secs * 120)):
                c.inp = Inp(1)
                g.step(c, DT)
            return math.hypot(c.vx, c.vy)

        deep, near = strip(GRASS_DEEP, 999, 110), strip(4, 24, 110)
        check(deep is not None and near is not None, f'found strips of thick grass {deep} and verge {near}')
        c.reset(*frame_at(LS, 112))
        c.vx, c.vy = math.cos(c.a) * TOP, math.sin(c.a) * TOP
        for _ in range(30):
            c.inp = Inp(1)
            g.step(c, DT)
        sp_road = math.hypot(c.vx, c.vy)
        if deep and near:
            sp_deep, sp_near = coast(deep), coast(near)
            check(sp_road > TOP * .9 and sp_near > sp_deep * 1.3 and sp_deep < TOP * .6,
                  f'road {sp_road:.0f} > verge grass {sp_near:.0f} > thick grass {sp_deep:.0f}')
        check(grass_top(rough(HW + 8)) > .85 and grass_top(rough(HW + GRASS_DEEP)) < .45 and
              all(rough(HW + d) <= rough(HW + d + 5) for d in range(0, 150, 5)), 'verge is fast, thick grass is slow')
        rx, ry, ra = RAMPS[0]
        c.reset(rx - math.cos(ra) * 60, ry - math.sin(ra) * 60, ra)
        c.vx, c.vy = math.cos(ra) * 300, math.sin(ra) * 300
        flew = False
        for i in range(60):
            c.inp = Inp(1)
            g.step(c, DT)
            flew |= c.air > 0
        check(flew, 'ramp launches a fast car')
        c.reset(400, 400, 0)
        g.oils = [[400, 400, 5, 1, 0]]
        g.step(c, DT)
        check(c.spin > 0, 'oil slick spins you out')
        g.oils = []
        o.reset(*frame_at(LS, 40))
        c.reset(*frame_at(LS, 30))
        c.item = 'shock'
        g.use_item(c)
        check(o.shock > 0, 'shock hits the other car')
        check(g.bolts and g.bolts[-1][0] is c and g.bolts[-1][1] is o, 'shock bolt is hooked to both cars')
        g.phase = 'play'
        app.state = 'game'
        o.vx = 200
        for _ in range(8):
            g.update(DT, lambda car: Inp())
        shot('05_shock')
        c.item = 'spring'
        g.use_item(c)
        check(c.air > 0, 'spring makes you jump')

    if 'core' in parts:
        core()

    def play_out(cap, tag):
        took, sim, frames = {}, 0.0, 0
        app.state = 'game'
        while app.state == 'game' and sim < cap:
            for _ in range(2):
                app.tick(DT)
                sim += DT
            frames += 1
            if frames % 3 == 0:
                app.render()
            if 'play' not in took and g.phase == 'play' and sim > 8:
                took['play'] = 1
                shot(tag + '_play')
            if 'out' not in took and g.ban and 'OUT' in g.ban[0]:
                took['out'] = 1
                shot(tag + '_out')
            if any(v != v for cc in g.cars for v in (cc.x, cc.y, cc.vx, cc.vy)):
                fails.append('NaN in car state')
                break
        shot(tag + '_over')
        return sim

    def items():
        """Every power-up does its job, and leaves a picture of its effect."""
        def scene(kind, gap, i_am_it=False):
            g.start_match([('cpu', None)] * 4, 'normal')
            cs = g.cars
            g.phase, g.time_left = 'play', 40
            me, foe_ = cs[0], cs[1]
            g.it = me if i_am_it else foe_
            g.spots = []
            me.reset(600, 372, 0)
            foe_.reset(600 + gap, 372, math.pi)
            cs[2].reset(600, 372 - 90, 0)
            cs[3].reset(1000, 110, 0)
            for q in cs:
                q.ai = None
            me.item = kind
            g.use_item(me)
            check(me.item is None, f'{kind} is used up')
            return me, foe_, cs[2]

        def run(n, snap=None, at=()):
            for k in range(n):
                g.update(DT, lambda car: Inp())
                if k in at:
                    app.state = 'game'
                    shot(f'fx_{snap}_{at.index(k)}')

        me, o, q = scene('rocket', 220)
        run(110, 'rocket', (20, 58, 66))
        check(o.spin > 0 or o.air > 0, 'rocket hits the car it is after')
        me, o, q = scene('blast', 100)
        run(30, 'blast', (6, 20))
        check(o.vx > 60 and q.vy < -60, f'shockwave throws cars away ({o.vx:.0f}, {q.vy:.0f})')
        me, o, q = scene('shield', 60)
        run(20, 'shield', (12,))
        o.x = me.x + 20
        g.tag_cd = 0
        run(2)
        check(g.it is o and me.shield <= 0, 'shield blocks one tag and pops')
        run(60)
        o.x, o.y, o.air, o.vx, g.tag_cd = me.x + 20, me.y, 0, 0, 0
        me.air = 0
        run(2)
        check(g.it is me, 'the next tag counts')
        me, o, q = scene('magnet', 200, True)
        run(60, 'magnet', (30,))
        check(o.x < 790, f'magnet drags cars towards IT ({o.x:.0f})')
        me, o, q = scene('magnet', 120)
        run(60)
        check(o.x > 740, f'magnet pushes IT away from a runner ({o.x:.0f})')
        me, o, q = scene('swap', 80)
        run(12, 'swap', (8,))
        check(math.hypot(me.x - 1000, me.y - 110) < 30 or math.hypot(me.x - 600, me.y - 282) < 30, f'swap trades places ({me.x:.0f},{me.y:.0f})')
        me, o, q = scene('freeze', 120)
        run(50, 'freeze', (10, 40))
        check(o.ice > 0 and q.ice > 0 and g.cars[3].ice <= 0, 'freeze hits near cars only')
        p0 = me.rpts
        run(10)
        check(me.rpts == p0, 'no points for sitting next to a frozen IT')
        me, o, q = scene('giant', 200)
        run(40, 'giant', (30,))
        check(me.big > 0, 'giant grows')
        me, o, q = scene('slow', 200)
        o.vx = q.vx = 0
        run(30, 'slow', (24,))
        check(o.slow > 0 and me.slow <= 0, 'time warp slows everybody else')
        me, o, q = scene('tornado', 110)
        flew = False
        for k in range(3):
            run(60, f'tornado{k}', (30,))
            flew |= o.air > 0
        check(flew, 'tornado flings a car')
        for kind in ('nitro', 'spring', 'ghost', 'oil', 'shock'):
            scene(kind, 150)
            g.cars[0].vx = 200
            run(30, kind, (10, 26))
        # ---- secret points
        me, o, q = scene('spring', 60)
        me.reset(600, 372, 0)
        q.reset(600, 372 - 200, 0)
        g.tag_cd = 9
        run(120)
        check(me.rpts > q.rpts > 0 == g.cars[3].rpts and o.rpts == 0,
              f'closer to IT earns more: {me.rpts:.1f} > {q.rpts:.1f} > far {g.cars[3].rpts:.1f}, IT {o.rpts:.1f}')
        # ---- the end of a game: bars, winner picks map and power-up, fewest points is IT
        fp = FakePad()
        app.pads.add_fake(901, fp)
        app.slots = [('pad', 901), ('kb', 'WASD')] + [('cpu', None)] * 4
        app.start()
        for q, pts in zip(g.cars, (40, 120, 88, 12, 61, 97)):
            q.pts = pts
        g.winner = g.cars[1]
        g.phase = 'over'
        app.tick(DT)
        check(app.state == 'over', 'the match ends on the points reveal')
        for k in range(int(2.4 * 120)):
            app.tick(DT)
        shot('10_reveal')
        for k in range(int(4 * 120)):
            app.tick(DT)
        shot('11_winner')
        key(B.K_RETURN)
        check(app.state == 'pick' and app.pick['who'] is g.cars[1], 'most points gets to pick')
        padbtn(901, B.CONTROLLER_BUTTON_DPAD_RIGHT)
        check(app.pick['sel'] == MAPI, 'other players cannot pick for the winner')
        key(B.K_d)
        key(B.K_s)
        want = app.pick['sel']
        shot('12_pick_map')
        key(B.K_SPACE)
        key(B.K_d)
        key(B.K_d)
        gift = ITEMS[app.pick['sel']]
        shot('13_pick_item')
        key(B.K_SPACE)
        check(app.state == 'game' and MAPI == want == 5, f'the next game is on the picked map ({MAP["name"]})')
        check(g.cars[1].item == gift and g.it is g.cars[3], f'winner starts with {gift}, fewest points starts as IT')
        g.winner, g.phase = g.cars[4], 'over'
        app.tick(DT)
        app.res_t = RES_TIME
        app.menu_act('ok')
        for k in range(6 * 120):
            app.tick(DT)
        check(app.state == 'game' and g.cars[4].item is not None, f'a CPU winner picks by itself ({MAP["name"]})')
        app.set_map(0)
        app.to_lobby()
        padbtn(901, B.CONTROLLER_BUTTON_X)
        key(B.K_n)
        check(MAPI == 2, 'N and pad X change the map in the lobby')
        shot('14_lobby_map')
        app.set_map(0)

    if 'items' in parts:
        items()

    # ---- full duel (CPU vs CPU)
    if 'duel' in parts:
        app.set_map(1)
        g.start_match([('cpu', None), ('cpu', None)], 'normal')
        sim = play_out(600, '03_duel')
        check(app.state == 'over' and g.winner is not None, f'duel reaches a winner ({sim:.0f}s)')
    def ten():
        # ---- 10-car knockout
        t0 = dict(g.stats)
        g.start_match([('cpu', None)] * 10, 'normal')
        app.state = 'game'
        gaps, near = [], []
        for k in range(24 * 120):
            app.tick(DT)
            if k > 8 * 120 and k % 60 == 0 and g.phase == 'play':
                run = [q for q in g.alive() if q is not g.it]
                gaps += [min(math.hypot(q.x - r.x, q.y - r.y) for r in run if r is not q) for q in run]
                near += [math.hypot(q.x - g.it.x, q.y - g.it.y) < NEAR for q in run]
        gap, share = sum(gaps) / len(gaps), sum(near) / len(near)
        check(gap > 100 and share > .3, f'bots keep apart ({gap:.0f}px to the next one) and go for points ({share:.0%} of the time near IT)')
        t1 = time.perf_counter()
        for _ in range(240):
            app.tick(DT)
            app.tick(DT)
            app.render()
        ms = (time.perf_counter() - t1) / 240 * 1000
        check(ms < 8.3, f'10-car frame cost {ms:.2f} ms (needs < 8.3 for 120 fps)')
        sim = play_out(9 * 50 + 60, '04_ten')
        outs = sum(1 for cc in g.cars if not cc.alive)
        check(app.state == 'over' and g.winner is not None and outs == 9, f'10-car knockout ends with one winner ({sim:.0f}s, {outs} out)')
        st = g.stats
        print(f"stats {st}")
        check(st['tags'] - t0['tags'] >= 5, f"tags happen in the 10-car game ({st['tags'] - t0['tags']})")
        check(sum(st['used'].values()) >= 5, f"items get used ({st['used']})")
        pts = sorted((q.pts for q in g.cars), reverse=True)
        check(g.winner.pts == pts[0] and pts[0] > pts[-1] >= 0, f'most danger points wins ({pts[0]:.0f} .. {pts[-1]:.0f})')

    if 'ten' in parts:
        ten()

    def online():
        """A host and two friends over a bad line, then real sockets on this computer."""
        for ip, vpn in (('84.12.200.7', None), ('84.12.200.7', '26.1.2.3')):
            code = net.make_code(ip, 27116, 54321, vpn)
            ok = net.read_code(code.lower().replace('-', ' ')) == ([(q, 27116) for q in (ip, vpn) if q], 54321)
            check(ok, f'join code {code} survives the trip')
        bad = 0
        for s in ('', 'hello', '1.2.3', '999.1.1.1', 'ZZZZZ-ZZZZZ-ZZZ', '26.1.2.3:0', 'U' * 13):
            try:
                net.read_code(s)
            except ValueError:
                bad += 1
        check(bad == 7 and net.read_code('26.1.2.3')[0][0] == ('26.1.2.3', net.PORT), 'bad codes are refused, plain addresses work')

        random.seed(11)
        wire = FakeWire()
        host, near_, far = app, App(), App()
        everyone = (host, near_, far)
        host.name, near_.name, far.name = 'Hosty', 'Nia', 'Nia'
        drive = {}
        for q in everyone:
            q.my_input = lambda q=q: drive.get(q, Inp()) if q.state == 'game' else Inp()

        def run(secs, each=None):
            for _ in range(int(secs * 60)):
                wire.now += 1 / 60
                for q in everyone:
                    q.net_poll(wire.now)
                    q.tick(DT)
                    q.tick(DT)
                if each:
                    each()

        def press(q, k):
            q.event(pygame.event.Event(pygame.KEYDOWN, key=k, unicode='', mod=0))

        def snap(q, name):
            q.render()
            pygame.image.save(q.screen, os.path.join(out, name + '.png'))

        host.set_map(0)
        host.to_title()
        host.to_online()
        host.host_game(wire.link('host'))
        host.net.vpn = '26.1.2.3'
        far.join_game([('host', 27115)], host.net.secret ^ 1, wire.link('10.0.0.9'))
        run(1)
        check(far.state == 'online' and 'code' in far.msg, f'a wrong code is turned away ({far.msg})')
        real = net.Client(wire.link('10.0.0.8'), '0.0.1', 'Old', [('host', 27115)], host.net.secret)
        real.poll(wire.now)
        run(.3)
        real.poll(wire.now)
        check(real.state == 'lost' and 'version' in real.why, f'an old version is turned away ({real.why})')
        near_.join_game([('host', 27115)], host.net.secret, wire.link('10.0.0.1', .01, .005))
        run(.5)
        far.join_game([('host', 27115)], host.net.secret, wire.link('10.0.0.2', .06, .03, .06))
        run(2)
        check(near_.state == far.state == 'lobby' and host.humans() == 3, f'two friends join the lobby ({host.names})')
        check(len(set(host.names.values())) == 3, 'two friends with the same name get different names')
        for _ in range(3):
            press(host, B.K_EQUALS)
        press(near_, B.K_EQUALS)
        run(.5)
        check(len(host.slots) == 6 and far.slots == host.slots, 'the host adds CPUs and friends see them')
        snap(host, '20_host_lobby')
        snap(far, '21_friend_lobby')
        press(host, B.K_SPACE)
        run(.6)
        hg, ng, fg = host.g, near_.g, far.g
        check(near_.state == far.state == 'game' and [c.name for c in fg.cars] == [c.name for c in hg.cars],
              f'the match starts for everybody ({[c.name for c in hg.cars]})')
        check(hg.me == 0 and ng.me == 1 and fg.me == 2 and all(c.ctrl[0] == ('net' if c.i < 3 else 'cpu') for c in fg.cars), 'everybody has a car of their own')
        run(3)
        check(hg.phase == fg.phase == 'play', 'and starts at the same time')
        # ---- driving: each friend steers their own car
        for q, c in zip(everyone, hg.cars):
            q.at = (c.x, c.y)
        hg.it, hg.time_left = hg.cars[3], 40
        hg.cars[3].frz = 9
        hg.tag_cd = 99                                           # no tags while we measure
        for c in hg.cars[:3]:                                    # a bot may have caught or hit somebody already
            c.frz = c.ice = c.spin = c.air = 0.0
            c.reset(*frame_at(LS, 30 + 40 * c.i))
        for q, c in zip(everyone, hg.cars):
            q.at = (c.x, c.y)
        run(.4)
        drive[near_], drive[far] = Inp(1, .3), Inp(1, -.4)
        before = (fg.cars[2].vx, fg.cars[2].vy)
        run(1 / 60)
        check((fg.cars[2].vx, fg.cars[2].vy) != before, 'my own car obeys at once, whatever the ping')
        err, jump, last, worst = [], [], [None], []

        lag, real_apply = [], fg.apply_net

        def spy(blob, ahead):
            c = fg.cars[2]
            x, y = c.x, c.y
            real_apply(blob, ahead)
            if math.hypot(c.vx, c.vy) > 100:                     # only while really moving
                lag.append(len(ahead))
                jump.append(math.hypot(c.x - x, c.y - y))
        fg.apply_net = spy

        def watch():
            c = fg.cars[2]
            s = (c.x + c.ox, c.y + c.oy)
            if last[0]:
                worst.append(math.hypot(s[0] - last[0][0], s[1] - last[0][1]) - math.hypot(c.vx, c.vy) / 60)
            last[0] = s
            err.append(math.hypot(ng.cars[1].x - hg.cars[1].x, ng.cars[1].y - hg.cars[1].y))
        for k in range(12):                                      # weave about; keep bots and items out of it
            drive[far] = Inp(1, .7 if k % 4 in (1, 2) else -.7, 1 if k % 3 == 0 else 0)
            if k % 4 == 0:                                       # back to a straight bit of road
                fg.apply_net = real_apply
                c = hg.cars[2]
                c.reset(*frame_at(LS, 40 + 8 * k))
                c.vx, c.vy = math.cos(c.a) * 200, math.sin(c.a) * 200
                run(.35)
                fg.apply_net, last[0] = spy, None
            for c in hg.cars:
                c.item = None if c.i < 3 else c.item
            run(.35, watch)
        fg.apply_net = real_apply
        jump.sort()
        worst.sort()
        moved = [math.hypot(c.x - q.at[0], c.y - q.at[1]) for q, c in zip(everyone, hg.cars)]
        check(moved[1] > 60 and moved[2] > 60, f'the host sees the friends drive ({moved[1]:.0f}, {moved[2]:.0f} px)')
        check(len(lag) > 40 and sum(lag) / len(lag) > 12 and jump[len(jump) // 2] < 6 and worst[int(len(worst) * .95)] < 8,
              f'at {far.net.ping:.0f} ms ping with 6% loss: {len(lag)} updates, each replays {sum(lag) / len(lag):.0f} ticks and moves my car {jump[len(jump) // 2]:.2f} px (95%: {jump[int(len(jump) * .95)]:.2f}), '
              f'extra step per frame 95%: {worst[int(len(worst) * .95)]:.1f} px')
        hg.cars[2].reset(*frame_at(LS, 60))
        drive[far] = Inp(1)
        run(.7)
        gap = math.hypot(fg.cars[2].x - hg.cars[2].x, fg.cars[2].y - hg.cars[2].y)
        sp = math.hypot(hg.cars[2].vx, hg.cars[2].vy)
        check(sp > 60 and 0 < gap < sp * .3 + 10, f'when the host moves a car, friends follow ({gap:.0f} px ahead of the host at {sp:.0f} px/s)')
        lead = [math.hypot(a.vx, a.vy) * (far.net.ping / 1000 + .1) + 30 for a in hg.cars]
        off = [math.hypot(a.x - b.x, a.y - b.y) for a, b in zip(fg.cars, hg.cars)]
        check(all(o < l for o, l in zip(off, lead)), f'all cars are where they should be ({max(off):.0f} px apart at most)')
        snap(far, '22_friend_game')
        # ---- power-ups, effects, tags
        c = hg.cars[2]
        c.reset(*frame_at(LS, 60))
        c.item, hg.phase, hg.time_left, hg.oils, hg.rockets, hg.twisters = 'blast', 'play', 40, [], [], []
        for q in hg.cars[3:]:
            q.item = None
        for q in hg.spots:                                       # nothing to pick up on the way
            q[2] = 9.0
        used = hg.stats['used'].get('blast', 0)
        run(.4)
        check(fg.cars[2].item == 'blast', 'friends see their own power-up')
        n0 = len(fg.fxs)
        press(far, B.K_e)
        run(.35)
        check(hg.stats['used'].get('blast', 0) == used + 1 and fg.cars[2].item is None and len(fg.fxs) > n0,
              f"E uses it, once, and the effects reach every screen (used {hg.stats['used'].get('blast', 0) - used}, "
              f"now {fg.cars[2].item}, effects {n0} -> {len(fg.fxs)}, {hg.phase}, frozen {hg.cars[2].frz:.1f} {hg.cars[2].ice:.1f})")
        hg.do_tag(hg.cars[1])
        run(.4)
        check(ng.it is ng.cars[1] and fg.it is fg.cars[1] and fg.ban and fg.ban[0] == 'TAG!', 'a tag shows up everywhere')
        for kind in ITEMS:                                       # every effect must survive the trip
            c = hg.cars[2]
            c.item, c.air, c.frz, c.ice, c.spin, hg.phase, hg.time_left = kind, 0, 0, 0, 0, 'play', 30
            hg.use_item(c)
            run(.12)
            far.render()
        check(far.state == 'game' and far.net.state == 'in', 'all power-ups draw on a friend\'s screen')
        st = json.dumps(host.status())
        check('pts' not in st and not any(c.pts or c.rpts for c in fg.cars), 'danger points stay secret during the match')
        # ---- esc does not stop the others
        press(far, B.K_ESCAPE)
        t0 = hg.time_left
        run(.3)
        check(far.state == 'paused' and hg.time_left < t0 or hg.phase != 'play', 'the menu does not pause the others')
        press(far, B.K_ESCAPE)
        # ---- rubbish on the line
        rnd = random.Random(3)
        f = next(f for f in host.net.friends.values() if f.pid == far.me)
        for k in range(600):
            junk = bytes(rnd.randrange(256) for _ in range(rnd.randrange(0, 90)))
            for kind in (b'C', b'H', b'F', b'B'):
                wire.box.append((wire.now, ('host', 27115), ('10.0.0.2', 27115), net.MAGIC + kind + (f.tok if k % 2 and kind != b'B' else b'') + junk))
            for kind in (b'S', b'G', b'W', b'B' if k % 2 == 0 else b'D'):
                wire.box.append((wire.now, ('10.0.0.2', 27115), ('host', 27115), net.MAGIC + kind + (host.net.sess if k % 2 and kind != b'B' else b'') + junk))
        for _ in range(600):
            try:
                fg.show([-1, rnd.choice('snzwklbf'), *[rnd.choice([None, 'x', 1e9, -5, [], [1, 2, 3], float('nan'), {}]) for _ in range(rnd.randrange(12))]])
            except (TypeError, ValueError, IndexError, KeyError):
                pass
        near_.render()
        run(.3)
        far.net.snap_seq, f.seen = host.net.snap_seq, far.ntick      # signed junk may upset the counters, as only a real player could
        run(.5)
        if far.net and far.net.state == 'in':
            far.render()
        check(near_.net.state == 'in' and host.net.by_pid(near_.me) is not None, 'junk packets do no harm')
        check(wire.size <= net.MAX_PACKET, f'largest packet {wire.size} bytes')
        # ---- the end: the friend with the most points picks
        if far.state not in ('game', 'paused') or hg.phase == 'over':
            check(False, f'far friend is still in the match ({far.state}, {far.msg})')
            return
        for c, p in zip(hg.cars, (10, 50, 90, 5, 30, 20)):
            c.pts = p
        hg.winner, hg.phase = hg.cars[2], 'over'
        run(.5)
        check(near_.state == far.state == 'over' and [round(c.pts) for c in fg.cars] == [10, 50, 90, 5, 30, 20],
              f'the bars show up on every screen ({host.state}, {near_.state}, {far.state}, {far.msg}, {[round(c.pts) for c in fg.cars]})')
        run(RES_TIME + .5)
        snap(far, '23_friend_results')
        check([l for l, _ in far.options()][0] == 'Next game' and len(near_.options()) == 1, 'the winner may go on, others wait')
        press(far, B.K_RETURN)
        run(.6)
        check(host.state == near_.state == far.state == 'pick' and far.can_pick() and not host.can_pick(), 'the friend with the most points picks')
        press(near_, B.K_d)
        press(host, B.K_d)
        for k in (B.K_s, B.K_s, B.K_d, B.K_d, B.K_a):
            press(far, k)
        run(.5)
        check(host.pick['sel'] == near_.pick['sel'] == far.pick['sel'] == 9, 'everybody watches the winner choose')
        snap(far, '24_friend_pick')
        press(far, B.K_SPACE)
        run(.5)
        check(far.pick['stage'] == 'item', 'then a power-up')
        press(far, B.K_d)
        press(far, B.K_SPACE)
        run(1)
        check(MAPI == 9 and host.state == far.state == near_.state == 'game' and hg.cars[2].item == ITEMS[1] and hg.it is hg.cars[3],
              f'next game: {MAP["name"]}, winner has {hg.cars[2].item}, fewest points is IT')
        run(3)
        # ---- leaving
        near_.to_online()
        run(.5)
        c = hg.cars[1]
        check(c.ai is not None and ('net', 1) not in host.slots and hg.phase == 'play', 'somebody leaves: the CPU drives their car on')
        host.net.kick(far.me)
        run(.5)
        check(far.state == 'online' and 'removed' in far.msg and far.g.demo, f'the host can remove somebody ({far.msg})')
        host.to_lobby()
        near_.join_game([('host', 27115)], host.net.secret, wire.link('10.0.0.1', .01, .005))
        run(1)
        check(near_.state == 'lobby' and host.humans() == 2, 'and friends can come back')
        host.to_online()
        run(.5)
        check(near_.state == 'online' and 'closed' in near_.msg, f'closing the game tells everybody ({near_.msg})')
        near_.sel = 1
        near_.code = ''
        for ch in 'abc-12':
            near_.event(pygame.event.Event(pygame.KEYDOWN, key=ord(ch), unicode=ch, mod=0))
        check(near_.code == 'ABC-12', 'letters go into the code field')
        ok = clipboard('AB-CD')
        near_.event(pygame.event.Event(pygame.KEYDOWN, key=B.K_v, unicode='', mod=B.KMOD_CTRL))
        check(ok and near_.code == 'AB-CD', 'copy and paste work')
        near_.finder.games[('26.1.2.3', 27115)] = dict(name='Sam', n=3, busy=False, ver=VERSION, id='x', t=time.perf_counter())
        snap(near_, '25_online_menu')
        # ---- four-character codes
        near_.finder.games.clear()
        near_.code = 'zz9z'
        press(near_, B.K_RETURN) if near_.sel == 2 else near_.join_code()
        run(7)
        check(near_.state == 'online' and 'ZZ9Z' in near_.msg, f'an unknown short code says so ({near_.msg})')
        for q in everyone:
            q.leave_net()
            del q.my_input
        # ---- real sockets, this computer only
        host.host_game(net.Link(None, '127.0.0.1'))
        port = host.net.link.port
        fnd = net.Finder(['127.0.0.1'], [('127.0.0.1', port)])
        near_.join_game([('127.0.0.1', port)], host.net.secret)
        t1 = time.perf_counter()
        while time.perf_counter() - t1 < 4 and not (near_.state == 'lobby' and fnd.found()):
            for q in (host, near_):
                q.net_poll(time.perf_counter())
            fnd.poll(time.perf_counter())
            time.sleep(.005)
        check(near_.state == 'lobby' and host.humans() == 2, f'joins over a real socket in {time.perf_counter() - t1:.2f}s')
        check(bool(fnd.found()) and fnd.found()[0][1]['name'] == 'Hosty', 'the game is found on the network without a code')
        near_.to_online()
        near_.finder.close()
        near_.finder, near_.sel = net.Finder(['127.0.0.1'], [('127.0.0.1', port)]), 2
        code = host.net.short
        near_.code = ''
        for ch in code.lower():
            near_.event(pygame.event.Event(pygame.KEYDOWN, key=ord(ch), unicode=ch, mod=0))
        near_.event(pygame.event.Event(pygame.KEYDOWN, key=B.K_RETURN, unicode='', mod=0))
        t1 = time.perf_counter()
        while time.perf_counter() - t1 < 4 and near_.state != 'lobby':
            for q in (host, near_):
                q.net_poll(time.perf_counter())
            time.sleep(.005)
        check(len(code) == 4 and near_.state == 'lobby', f'typing the four-character code {code} joins the game')
        codes = {net.short_code() for _ in range(300)}
        check(all(net.read_short(q) == q for q in codes) and len(codes) > 290 and not net.read_short('ABCD'), 'short codes are always readable')
        fnd.close()
        host.leave_net()
        near_.leave_net()
        door()

    def door():
        """Opening the router, against a pretend router on this computer."""
        import http.server
        import threading
        log = []

        class Router(http.server.BaseHTTPRequestHandler):
            def reply(self, s):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(s.encode())

            def do_GET(self):
                self.reply('<root xmlns="urn:schemas-upnp-org:device-1-0"><device><serviceList><service><serviceType>'
                           'urn:schemas-upnp-org:service:WANIPConnection:1</serviceType><controlURL>/ctl</controlURL>'
                           '</service></serviceList></device></root>')

            def do_POST(self):
                body = self.rfile.read(int(self.headers['Content-Length'])).decode()
                log.append((self.headers['SOAPAction'].split('#')[1].strip('"'), body))
                self.reply('<NewExternalIPAddress>84.12.200.7</NewExternalIPAddress>')

            def log_message(self, *a):
                pass
        srv = http.server.HTTPServer(('127.0.0.1', 0), Router)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        at = [f'http://127.0.0.1:{srv.server_port}/d.xml']
        d = net.Door(27115, at, lambda: '84.12.200.7')
        d.th.join(5)
        d.close()
        names = [n for n, _ in log]
        check(d.state == 'open' and names == ['AddPortMapping', 'GetExternalIPAddress', 'DeletePortMapping']
              and '<NewInternalPort>27115<' in log[0][1] and '<NewProtocol>UDP<' in log[0][1], f'the router is opened and closed again ({names})')
        d = net.Door(27115, at, lambda: '91.1.1.1')
        d.th.join(5)
        check(d.state == 'shut' and d.ip == '91.1.1.1', 'a second router in the way is noticed')
        d.close()
        srv.shutdown()

    if 'online' in parts:
        online()
    print('SELFTEST', 'OK' if not fails else f'FAILED: {fails}')
    pygame.quit()
    return 0 if not fails else 1


if __name__ == '__main__':
    if HEADLESS:
        i = sys.argv.index('--selftest')
        sys.exit(selftest(sys.argv[i + 1] if len(sys.argv) > i + 1 else 'selftest_out', sys.argv[i + 2:] or PARTS))
    cc_crash.run(lambda: App().run(), NAME, VERSION)
