#!/usr/bin/env python3
"""DRIFT TAG - top-down drift tag for up to 10 cars: 4 keyboard layouts, Xbox controllers and CPUs.

Run:       py -3.9 drifttag.py
Self-test: py -3.9 drifttag.py --selftest OUTDIR   (headless, no window)
"""
import os
import sys

HEADLESS = '--selftest' in sys.argv
if HEADLESS:
    os.environ['SDL_VIDEODRIVER'] = 'dummy'
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')

import heapq
import math
import random
import time
import warnings

warnings.filterwarnings('ignore')
import numpy as np
import pygame

import cc_promo
import cc_update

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

# ------------------------------------------------------------------ track
SC = 0.8
_LOOP = [(220, 170), (700, 120), (1000, 210), (1400, 150), (1490, 450), (1400, 830),
         (1000, 880), (800, 760), (600, 880), (200, 850), (110, 500)]
_CONN = [[(1000, 210), (960, 465), (800, 760)],
         [(110, 500), (500, 520), (960, 465), (1490, 450)],
         [(220, 170), (400, 330), (500, 520)]]
ROADS = [([(x * SC, y * SC) for x, y in _LOOP], True)] + \
        [([(x * SC, y * SC) for x, y in c], False) for c in _CONN]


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


LINES = [spline(p, c) for p, c in ROADS]
LS = LINES[0]
SEGA = np.array([L[i] for L in LINES for i in range(len(L) - 1)], float)
SEGB = np.array([L[i + 1] for L in LINES for i in range(len(L) - 1)], float)


def dist_to_road(P):
    best = np.full(len(P), 1e18)
    for a, b in zip(SEGA, SEGB):
        d = b - a
        dd = float(d @ d) or 1.0
        t = np.clip(((P - a) @ d) / dd, 0, 1)
        q = a + t[:, None] * d
        best = np.minimum(best, ((P - q) ** 2).sum(1))
    return np.sqrt(best)


FC = 4
FW, FH = W // FC, H // FC
_gx, _gy = np.meshgrid((np.arange(FW) + .5) * FC, (np.arange(FH) + .5) * FC)
DF = dist_to_road(np.stack([_gx.ravel(), _gy.ravel()], 1)).reshape(FH, FW)
DFL = DF.tolist()


def df(x, y):
    i = int(x / FC)
    j = int(y / FC)
    i = 0 if i < 0 else FW - 1 if i >= FW else i
    j = 0 if j < 0 else FH - 1 if j >= FH else j
    return DFL[j][i]


GRASS_DEEP = 90     # px past the road edge where the grass is at its thickest


def rough(d):
    """0 right at the road edge (short verge) .. 1 out in the thick clumps."""
    if d <= HW:
        return 0.0
    x = min(1.0, (d - HW) / GRASS_DEEP)
    return x * x * (3 - 2 * x)


def grass_top(g):
    """Top-speed multiplier on grass: barely slower on the verge, under half in the clumps."""
    return .88 - .46 * g


def frame_at(L, i):
    (x0, y0), (x1, y1) = L[max(0, i - 1)], L[min(len(L) - 1, i + 1)]
    return L[i][0], L[i][1], math.atan2(y1 - y0, x1 - x0)


# trees: solid, out on the grass
TREES = []
_r = random.Random(7)
for _ in range(900):
    if len(TREES) >= 42:
        break
    x, y, r = _r.uniform(20, W - 20), _r.uniform(20, H - 20), _r.uniform(12, 22)
    if df(x, y) < HW + r + 26 or (y < 70 and (x < 290 or x > 990 or abs(x - 640) < 90)):
        continue
    if any((x - a) ** 2 + (y - b) ** 2 < (r + c + 26) ** 2 for a, b, c in TREES):
        continue
    TREES.append((x, y, r))
TREE_HIT = [(x, y, r * .7) for x, y, r in TREES]
TM = np.zeros((FH, FW), bool)
for x, y, r in TREE_HIT:
    TM |= (_gx - x) ** 2 + (_gy - y) ** 2 < (r + CR + 2) ** 2
TML = TM.tolist()


def in_tree(x, y):
    i, j = int(x / FC), int(y / FC)
    return not (0 <= i < FW and 0 <= j < FH) or TML[j][i]


RAMPS = [frame_at(LS, 24), frame_at(LS, 103), frame_at(LS, 121), frame_at(LINES[2], 26)]   # all on straights
ITEM_SPOTS = [LS[48][:2], LS[86][:2], LS[160][:2], LINES[2][32][:2], LINES[3][6][:2], LINES[1][9][:2]]
ITEMS = ['nitro', 'oil', 'ghost', 'shock', 'spring']
ITEM_W = [3, 2, 2, 2, 2]
ITEM_NAME = {'nitro': 'Nitro', 'oil': 'Oil slick', 'ghost': 'Ghost', 'shock': 'Shock', 'spring': 'Spring'}

# nav grid for the CPU: grass is allowed but costs more
G = 32
GW, GH = W // G, H // G
NN = GW * GH
NCX = [(k % GW + .5) * G for k in range(NN)]
NCY = [(k // GW + .5) * G for k in range(NN)]
NOK = [not in_tree(NCX[k], NCY[k]) for k in range(NN)]
NROAD = [df(NCX[k], NCY[k]) < HW - 4 for k in range(NN)]


def centre_point(x, y):
    d = SEGB - SEGA
    t = np.clip(((np.array([x, y]) - SEGA) * d).sum(1) / np.maximum((d * d).sum(1), 1e-9), 0, 1)
    q = SEGA + t[:, None] * d
    i = int(((q - (x, y)) ** 2).sum(1).argmin())
    return float(q[i, 0]), float(q[i, 1])


# where the CPU aims for each nav cell: road cells are pulled onto the road's centre line
NAIM = []
for k in range(NN):
    if NROAD[k]:
        qx, qy = centre_point(NCX[k], NCY[k])
        NAIM.append((NCX[k] * .25 + qx * .75, NCY[k] * .25 + qy * .75))
    else:
        NAIM.append((NCX[k], NCY[k]))
ADJ = [[] for _ in range(NN)]
for k in range(NN):
    if not NOK[k]:
        continue
    i, j = k % GW, k // GW
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            ii, jj = i + di, j + dj
            if (di or dj) and 0 <= ii < GW and 0 <= jj < GH and NOK[jj * GW + ii]:
                m = jj * GW + ii
                if in_tree((NCX[k] + NCX[m]) / 2, (NCY[k] + NCY[m]) / 2):
                    continue
                ADJ[k].append((m, G * math.hypot(di, dj) * (1 if NROAD[k] and NROAD[m] else
                                                                1.5 + 4 * rough(df(NCX[m], NCY[m])))))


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


def dijk(s):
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
            nd = du + w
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


SKILL = {'easy': (.84, .45), 'normal': (.94, .25), 'hard': (1.0, .12)}
SKILLS = ['easy', 'normal', 'hard']


class Car:
    def __init__(self, i, col, name, ctrl):
        self.i, self.col, self.name, self.ctrl = i, col, name, ctrl     # ctrl: ('kb', layout) ('pad', id) ('cpu', skill)
        self.ai = AI(*SKILL[ctrl[1]]) if ctrl[0] == 'cpu' else None
        self.wins = self.tags = 0
        self.alive = True
        self.reset(0, 0, 0)

    def reset(self, x, y, a):
        self.x, self.y, self.a = x, y, a
        self.vx = self.vy = 0.0
        self.frz = self.slip = 0.0
        self.boost, self.bst = .25, False
        self.air, self.airmax = 0.0, 1.0
        self.ghost = self.shock = self.spin = self.nitro = self.ramp_cd = 0.0
        self.spin_dir = 1
        self.item, self.held = None, 0.0
        self.inp = Inp()
        self.rw = None
        self.on_road = True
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
class Game:
    def __init__(self, snd):
        self.snd = snd
        self.skid = pygame.Surface((LW, LH), pygame.SRCALPHA)
        self.rumble = lambda car, lo, hi, ms: None
        self.stats = {'jumps': 0, 'tags': 0, 'used': {}, 'pickups': 0, 'grass': 0.0, 'spins': 0, 'rounds': 0}
        self.start_demo()

    # ---- flow
    def alive(self):
        return [c for c in self.cars if c.alive]

    def banner(self, t, sub, col, life):
        if not self.demo:
            self.ban = [t, sub, col, life, life]

    def start_demo(self):
        self.demo, self.duel, self.winner = True, False, None
        self.cars = [Car(i, COLORS[i], 'CPU', ('cpu', 'normal')) for i in range(4)]
        self.round = 0
        self.next_round()

    def start_match(self, slots, skill):
        """slots: ('kb', layout) / ('pad', instance id) / ('cpu', None), in seat order."""
        self.demo, self.winner = False, None
        ncpu = sum(1 for k, _ in slots if k == 'cpu')
        cars, hn, cn = [], 0, 0
        for i, (kind, key) in enumerate(slots):
            if kind == 'cpu':
                cn += 1
                cars.append(Car(i, COLORS[i], f'CPU{cn}' if ncpu > 1 else 'CPU', ('cpu', skill)))
            else:
                hn += 1
                cars.append(Car(i, COLORS[i], f'P{hn}', (kind, key)))
        self.cars = cars
        self.duel = len(cars) == 2
        self.round, self.first_it = 0, random.randrange(len(cars))
        self.next_round()

    def next_round(self):
        self.round += 1
        al = self.alive()
        L = len(LS) - 1
        off = 0 if self.duel else random.randrange(L)
        for k, c in enumerate(al):
            c.reset(*frame_at(LS, int(off + k * L / len(al)) % L))
        self.it = self.cars[(self.first_it + self.round - 1) % 2] if self.duel else random.choice(al)
        self.parts, self.oils, self.bolts = [], [], []
        self.spots = [[x, y, 0.0] for x, y in ITEM_SPOTS]
        self.skid.fill((0, 0, 0, 0))
        self.time_left = 30 if self.demo else (ROUND_TIME if self.duel else 45)
        self.phase, self.phase_t, self.last_n = 'count', (.5 if self.demo else 3.0), 4
        self.tag_cd = self.flash = 0.0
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
            if w.wins >= WIN_ROUNDS:
                self.winner = w
            self.banner(f'{w.name} takes it', f'{self.it.name} was IT at the buzzer', w.col, 2.8)
            self.snd.play('win')
        else:
            out = self.it
            out.alive = False
            for c in self.alive():
                c.wins += 1
            for k in range(40):
                a, s = random.uniform(0, 6.3), random.uniform(40, 260)
                self.parts.append([out.x, out.y, math.cos(a) * s, math.sin(a) * s, 6, 8, 1.0, 1.0,
                                   (90, 90, 90) if k % 3 else out.col, 220])
            left = self.alive()
            if len(left) == 1:
                self.winner = left[0]
                self.banner(f'{out.name} is OUT', f'{left[0].name} is the last car standing!', out.col, 2.8)
            else:
                self.banner(f'{out.name} is OUT', f'{len(left)} cars left', out.col, 2.8)
            self.rumble(out, 1, 1, 600)
            self.snd.play('out')

    def do_tag(self, n):
        o = self.it
        self.it = n
        n.frz, self.tag_cd, self.flash = 2.0, 2.3, .22
        o.tags += 1
        self.stats['tags'] += 1
        self.banner('TAG!', f'{n.name} is IT', n.col, 1.1)
        for k in range(26):
            a, s = random.uniform(0, 6.3), random.uniform(50, 200)
            self.parts.append([(n.x + o.x) / 2, (n.y + o.y) / 2, math.cos(a) * s, math.sin(a) * s, 4, -3, .7, .7,
                               n.col if k % 2 else (255, 255, 255), 255])
        self.snd.play('tag')
        self.rumble(n, .9, .9, 350)
        self.rumble(o, .3, .5, 150)

    def prey(self, c):
        """Nearest car for the IT car to chase (ghosts and flyers count as far away)."""
        best, bd = None, 1e18
        for o in self.cars:
            if o is c or not o.alive:
                continue
            d = (o.x - c.x) ** 2 + (o.y - c.y) ** 2 + (4e5 if o.ghost > 0 or o.air > 0 else 0)
            if d < bd:
                bd, best = d, o
        return best

    def foe(self, c):
        return self.prey(c) if c is self.it else self.it

    def it_field(self):
        n = node_at(self.it.x, self.it.y)
        if self._itf is None or self._itf[0] != n or self._itf_t <= 0:
            self._itf, self._itf_t = (n, dijk(n)[0]), .2
        return self._itf[1]

    # ---- items
    def launch(self, c, dur):
        c.air = c.airmax = dur
        c.ramp_cd = dur + .3
        self.stats['jumps'] += 1
        self.snd.play('jump')
        self.rumble(c, .2, .4, 120)

    def use_item(self, c):
        it = c.item
        if not it or c.frz > 0 or self.phase != 'play' or not c.alive:
            return
        o = self.foe(c)
        if it == 'spring' and c.air > 0:
            return
        c.item, c.held = None, 0.0
        self.stats['used'][it] = self.stats['used'].get(it, 0) + 1
        if it == 'nitro':
            c.boost, c.nitro = 1.0, 1.5
            self.snd.play('nitro')
            self.rumble(c, .4, .2, 500)
        elif it == 'oil':
            self.oils.append([c.x - math.cos(c.a) * 28, c.y - math.sin(c.a) * 28, 14.0, c.i, 1.0])
            self.snd.play('oil')
        elif it == 'ghost':
            c.ghost = 3.0
            self.snd.play('pick')
        elif it == 'shock':
            if o:
                if o.ghost <= 0:
                    o.shock = 2.2
                    self.rumble(o, .8, .8, 400)
                self.bolts.append([c, o, .7, .7])          # stays hooked to both cars
            self.snd.play('zap')
        elif it == 'spring':
            self.launch(c, .85)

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
            sn, on = node_at(c.x, c.y), node_at(o.x, o.y)
            A, pv = dijk(sn)
            goal = on
            if not it:
                B = self.it_field()
                bs, bf, bfi, goal = -1e18, -1, on, -1
                for k in range(NN):
                    if A[k] > 1e17 or not NROAD[k]:
                        continue
                    if B[k] > bf:
                        bf, bfi = B[k], k
                    if A[k] < B[k] - 90:
                        s = B[k] + min(A[k], 450) * .5
                        if s > bs:
                            bs, goal = s, k
                g0 = ai.goal                       # stick with the old escape route unless it is lost
                if 0 <= g0 < NN and A[g0] < B[g0] - 60 and B[g0] + min(A[g0], 450) * .5 > bs * .85:
                    goal = g0
                if goal < 0:
                    goal = bfi
                ai.goal = goal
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
        ang = math.atan2(ty - c.y, tx - c.x) - c.a
        ang = math.atan2(math.sin(ang), math.cos(ang))
        sp, aa = math.hypot(c.vx, c.vy), abs(ang)
        p.s = max(-1.0, min(1.0, ang * 2.4))
        p.t = 1 if aa < 1.2 else (-1 if sp > 90 else .6)     # brake, then turn tight
        p.hb = 1 if aa > .8 and sp > 180 else 0
        far = next(((qx, qy) for qx, qy, _ in ai.path if math.hypot(qx - c.x, qy - c.y) > 150), None)
        if far and here_road:                      # slow down for the bend coming up
            fa = math.atan2(far[1] - c.y, far[0] - c.x) - c.a
            fa = abs(math.atan2(math.sin(fa), math.cos(fa)))
            want = 999 if fa < .35 else 260 if fa < .6 else 200 if fa < .9 else 150 if fa < 1.3 else 110
            if sp > want + 25:
                p.t = -1
            elif sp > want:
                p.t = 0
        p.b = 1 if c.boost > .3 and aa < .25 and sp > 110 and (d_o > 120 if it else d_o < 300) else 0
        if sp < 25 and p.t > 0:
            ai.st += dt
        else:
            ai.st = 0
        if ai.st > .8:
            ai.rev, ai.st = .7, 0
        if ai.rev > 0:
            ai.rev -= dt
            p.t, p.s, p.hb, p.b = -1, -p.s, 0, 0
        if c.item:
            behind = (o.x - c.x) * math.cos(c.a) + (o.y - c.y) * math.sin(c.a) < 0
            k = c.item
            use = c.held > 12
            if k == 'nitro':
                use |= aa < .3 and (d_o > 150 if it else d_o < 300)
            elif k == 'oil':
                use |= (not it) and behind and d_o < 260
            elif k == 'ghost':
                use |= (not it) and d_o < 110
            elif k == 'shock':
                use |= d_o < (340 if it else 200)
            elif k == 'spring':
                use |= (not it) and d_o < 80
            if use:
                self.use_item(c)

    # ---- physics
    def step(self, c, dt):
        p = c.inp
        for a in ('frz', 'ghost', 'shock', 'nitro', 'ramp_cd'):
            v = getattr(c, a)
            if v > 0:
                setattr(c, a, v - dt)
        fr = c.frz > 0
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
                if not self.demo:
                    self.snd.play('land')
                self.rumble(c, .5, .2, 120)
                for _ in range(10):
                    a = random.uniform(0, 6.3)
                    self.parts.append([c.x, c.y, math.cos(a) * 60, math.sin(a) * 60, 5, 10, .5, .5, (200, 190, 160), 140])
            return
        d0 = df(c.x, c.y)
        road = d0 < HW
        gr = rough(d0)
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
        top = TOP * (1.05 if c is self.it and self.phase == 'play' else 1) * (c.ai.k if c.ai else 1)
        top *= (1 if road else grass_top(gr)) * (.5 if c.shock > 0 else 1)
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
            g = 2.4 if abs(vl) > 100 else 9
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
        for tx, ty, tr in TREE_HIT:                 # trees are solid
            dx, dy = c.x - tx, c.y - ty
            rr = tr + CR
            if abs(dx) < rr and abs(dy) < rr and dx * dx + dy * dy < rr * rr:
                d = math.hypot(dx, dy) or .01
                ux, uy = dx / d, dy / d
                c.x, c.y = tx + ux * rr, ty + uy * rr
                vn = c.vx * ux + c.vy * uy
                if vn < 0:
                    c.vx, c.vy = (c.vx - ux * vn * 1.4) * .85, (c.vy - uy * vn * 1.4) * .85
                    if vn < -130 and not self.demo:
                        self.snd.play('bump')
                        self.rumble(c, .8, .4, 160)
        if c.ramp_cd <= 0 and sp > 110:
            for rx, ry, ra in RAMPS:
                dx, dy = c.x - rx, c.y - ry
                if abs(dx * math.cos(ra) + dy * math.sin(ra)) < 11 and abs(-dx * math.sin(ra) + dy * math.cos(ra)) < HW:
                    self.launch(c, max(.35, min(.62, .3 + sp / 900)))
                    c.boost = min(1.0, c.boost + .15)
                    break
        if c.spin <= 0:
            for ol in self.oils:
                if (ol[3] != c.i or ol[4] <= 0) and (c.x - ol[0]) ** 2 + (c.y - ol[1]) ** 2 < 22 ** 2 and c.ghost <= 0:
                    c.spin, c.spin_dir = 1.0, random.choice((-1, 1))
                    self.stats['spins'] += 1
                    self.snd.play('oil')
                    self.rumble(c, .6, .6, 700)
                    break
        if self.phase == 'play' and c.item is None:
            for s in self.spots:
                if s[2] <= 0 and (c.x - s[0]) ** 2 + (c.y - s[1]) ** 2 < 24 ** 2:
                    c.item, c.held, s[2] = random.choices(ITEMS, ITEM_W)[0], 0.0, 7.0
                    self.stats['pickups'] += 1
                    if not c.ai:
                        self.snd.play('pick')
                    break
        if c.item:
            c.held += dt
        rx, ry = c.x - fx * 11, c.y - fy * 11
        w = ((rx - fy * 7, ry + fx * 7), (rx + fy * 7, ry - fx * 7))
        if road:
            mark, col = (c.slip > 60 or p.hb) and sp > 50, (26, 26, 30, 70)
        else:
            mark, col = sp > 40, (66, 70, 36, 80)
        if mark and c.rw:
            for k in (0, 1):
                pygame.draw.line(self.skid, col, (c.rw[k][0] / PX, c.rw[k][1] / PX), (w[k][0] / PX, w[k][1] / PX), 1)
        c.rw = w
        if mark and random.random() < (.18 if road else .12 + .3 * gr) and len(self.parts) < 400:
            pc = (233, 236, 230) if road else (120, 98, 60)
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
                self.banner(str(n), f'{self.it.name} is IT - {sub}', self.it.col, .9)
                if not self.demo:
                    self.snd.play('beep')
            if self.phase_t <= 0:
                self.phase = 'play'
                self.it.frz = 1.5
                self.banner('GO!', '', YEL, .8)
                if not self.demo:
                    self.snd.play('go')
        elif self.phase == 'play':
            was = math.ceil(self.time_left)
            self.time_left -= dt
            if not self.demo and self.time_left <= 10 and math.ceil(self.time_left) != was and self.time_left > 0:
                self.snd.play('tick')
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
        for c in al:
            if self.phase != 'play' or c.frz > 0:
                c.inp = Inp()
            elif c.ai:
                self.think(c, self.foe(c), dt)
            else:
                c.inp = inputs(c)
            self.step(c, dt)
        for i in range(len(al)):
            a = al[i]
            for j in range(i + 1, len(al)):
                b = al[j]
                dx, dy = b.x - a.x, b.y - a.y
                if abs(dx) > 26 or abs(dy) > 26 or (a.air > 0) != (b.air > 0) or a.ghost > 0 or b.ghost > 0:
                    continue
                d = math.hypot(dx, dy)
                if not 0 < d < 26:
                    continue
                nx, ny, ov = dx / d, dy / d, (26 - d) / 2
                a.x -= nx * ov
                a.y -= ny * ov
                b.x += nx * ov
                b.y += ny * ov
                rv = (b.vx - a.vx) * nx + (b.vy - a.vy) * ny
                if rv < 0:
                    jj = -1.4 * rv / 2
                    a.vx -= nx * jj
                    a.vy -= ny * jj
                    b.vx += nx * jj
                    b.vy += ny * jj
                if self.phase == 'play' and self.tag_cd <= 0 and self.it.frz <= 0 and self.it in (a, b):
                    self.do_tag(b if self.it is a else a)
        for s in self.spots:
            s[2] -= dt
        for ol in self.oils:
            ol[2] -= dt
            ol[4] -= dt
        self.oils = [o for o in self.oils if o[2] > 0]
        for bo in self.bolts:
            bo[2] -= dt
        self.bolts = [b for b in self.bolts if b[2] > 0 and b[0].alive and b[1].alive]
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


def tree_art(r_world, seed):
    rnd = random.Random(seed)
    R = max(5, int(r_world / PX) + 1)
    n = R + 5
    size = 2 * R + 3
    c0 = size // 2
    layers = [layer(size, size, [((92, 62, 38), c0 - 1, c0 - 1, c0, c0)]) for _ in range(3)]
    dark, mid, light = (24, 62, 32), (44, 104, 46), (104, 170, 78)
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


QMARK = ['.........', '...###...', '..#...#..', '......#..', '.....#...', '....#....', '.........', '....#....', '.........']


def crate_frames():
    gold, band, light, edge = (232, 170, 40), (196, 132, 26), (255, 214, 96), (112, 64, 12)
    Ls = []
    for i in range(8):
        if i in (0, 7):
            s = layer(9, 9, [(edge, 0, 0, 8, 8), (light if i == 7 else gold, 1, 1, 7, 7)])
            if i == 7:
                for y, row in enumerate(QMARK):
                    for x, ch in enumerate(row):
                        if ch == '#':
                            s.set_at((x, y), (96, 52, 0))
        else:
            c = band if i in (3, 4) else gold
            s = layer(9, 9, [(c, 0, 0, 8, 8), (edge, 0, 0, 0, 0), (edge, 8, 0, 8, 0), (edge, 0, 8, 0, 8), (edge, 8, 8, 8, 8)])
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
    """Pixel-art ground at 640x400: dithered grass that gets darker and clumpier away from the road."""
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
    gpal = np.array([(86, 156, 72), (70, 136, 62), (54, 114, 52), (40, 94, 44), (30, 76, 37)], float)
    stripe = ((X + Y // 2) // 12) % 2
    gv = R * 3.3 + stripe * .7 * (1 - R) + (th - .5) * .9 + (noise - .5) * .5
    grass = gpal[np.clip(np.floor(gv + .2).astype(int), 0, 4)]
    apal = np.array([(72, 74, 80), (63, 65, 71), (55, 57, 63)], float)
    av = 1 + (th - .5) * .8 + (noise - .5) * 1.1 + np.clip((D - (HW - 8)) / 8, 0, 1) * .8
    road = apal[np.clip(np.floor(av).astype(int), 0, 2)]
    img = np.where((D < HW)[..., None], road, grass)
    img[(D < HW) & (D > HW - 2.6)] = (42, 44, 48)                    # 1-pixel road edge
    tr = random.Random(11)                                            # grass tufts in the thick stuff
    for _ in range(5000):
        tx, ty = tr.randrange(1, LW - 2), tr.randrange(2, LH - 1)
        g = R[ty, tx]
        if g < .3 or tr.random() > g ** 1.4:
            continue
        img[ty, tx] = (24, 60, 30)
        img[ty - 1, tx - 1] = img[ty - 1, tx + 1] = (96, 164, 76) if tr.random() < .6 else (70, 136, 62)
    bg = pygame.surfarray.make_surface(img.astype(np.uint8).transpose(1, 0, 2))
    for L in LINES:                                                   # dashed centre lines
        s = 0.0
        for (ax, ay), (bx, by) in zip(L, L[1:]):
            seg = math.hypot(bx - ax, by - ay)
            if seg and s % 40 < 18:
                pygame.draw.line(bg, (178, 180, 172), (ax / PX, ay / PX), (bx / PX, by / PX), 1)
            s += seg
    for rx, ry, ra in RAMPS:
        img_, ax, ay, sh = ramp_art(-math.degrees(ra))
        bg.blit(sh, sh.get_rect(center=(rx / PX + 3, ry / PX + 3)))
        bg.blit(img_, (round(rx / PX - ax), round(ry / PX - ay)))
    shadows = pygame.Surface((LW, LH), pygame.SRCALPHA)
    trees = []
    for i, (x, y, r) in enumerate(TREES):
        art, ax, ay = tree_art(r, i)
        R_ = r / PX
        pygame.draw.ellipse(shadows, (0, 0, 0, 70), (x / PX - R_ * .7 + 3, y / PX - R_ * .45 + 2, R_ * 2, R_ * 1.1))
        trees.append((art, ax, ay, x / PX, y / PX, y))
    bg.blit(shadows, (0, 0))
    return bg, trees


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


def draw_icon(surf, kind, cx, cy, s=1.0):
    if kind == 'nitro':
        pygame.draw.polygon(surf, (255, 122, 46), [(cx - 9 * s, cy + 8 * s), (cx, cy - 11 * s), (cx + 9 * s, cy + 8 * s)])
        pygame.draw.polygon(surf, YEL, [(cx - 4 * s, cy + 8 * s), (cx, cy - 3 * s), (cx + 4 * s, cy + 8 * s)])
    elif kind == 'oil':
        pygame.draw.circle(surf, (20, 20, 24), (cx, cy + 3 * s), 8 * s)
        pygame.draw.polygon(surf, (20, 20, 24), [(cx - 6 * s, cy), (cx, cy - 11 * s), (cx + 6 * s, cy)])
        pygame.draw.circle(surf, (120, 120, 160), (cx - 3 * s, cy + 1 * s), 2 * s)
    elif kind == 'ghost':
        pygame.draw.circle(surf, (240, 244, 255), (cx, cy - 2 * s), 8 * s)
        pygame.draw.rect(surf, (240, 244, 255), (cx - 8 * s, cy - 2 * s, 16 * s, 11 * s))
        for e in (-3, 3):
            pygame.draw.circle(surf, (30, 30, 40), (cx + e * s, cy - 3 * s), 2 * s)
    elif kind == 'shock':
        pygame.draw.polygon(surf, YEL, [(cx + 2 * s, cy - 11 * s), (cx - 6 * s, cy + 1 * s), (cx, cy + 1 * s),
                                        (cx - 2 * s, cy + 11 * s), (cx + 6 * s, cy - 2 * s), (cx, cy - 2 * s)])
    elif kind == 'spring':
        pts = [(cx + (7 if k % 2 else -7) * s, cy + (9 - k * 3) * s) for k in range(7)]
        pygame.draw.lines(surf, (120, 230, 120), False, pts, max(2, int(3 * s)))


_ICON = {}


def icon(surf, kind, cx, cy, s=1.0):
    """Item icon snapped to the art grid."""
    key = (kind, s)
    if key not in _ICON:
        big = pygame.Surface((32, 32), pygame.SRCALPHA)
        draw_icon(big, kind, 16, 16, s * 1.1)
        _ICON[key] = pygame.transform.scale(pygame.transform.scale(big, (16, 16)), (32, 32))
    img = _ICON[key]
    surf.blit(img, img.get_rect(center=(cx, cy)))


# ------------------------------------------------------------------ app
B = pygame


class App:
    def __init__(self):
        pygame.init()
        flags = 0 if HEADLESS else pygame.SCALED | pygame.RESIZABLE
        self.screen = pygame.display.set_mode((W, H), flags)
        pygame.display.set_caption('Drift Tag')
        self.promo = cc_promo.Promo(corner='topright')
        self.snd = Sound()
        self.pads = Pads()
        self.bg, self.trees = build_bg()
        self.arts = {}
        self.crates = crate_frames()
        self.low = pygame.Surface((LW, LH))
        self.fx = pygame.Surface((LW, LH), pygame.SRCALPHA)
        self.g = Game(self.snd)
        self.g.rumble = self.rumble_car
        self.state, self.sel, self.opt_rects, self.btns = 'title', 0, [], []
        self.slots, self.skill = [], 'normal'
        self.stick = {}
        self.running = True

    def rumble_car(self, c, lo, hi, ms):
        if c.ctrl[0] == 'pad':
            self.pads.rumble(c.ctrl[1], lo, hi, ms)

    # ---- screens
    def options(self):
        if self.state == 'title':
            return [('Play', self.to_lobby), ('Quit', self.quit)]
        if self.state == 'paused':
            return [('Resume', self.resume), ('Restart match', self.start), ('Back to lobby', self.to_lobby),
                    ('Main menu', self.to_title)]
        if self.state == 'over':
            return [('Rematch', self.start), ('Back to lobby', self.to_lobby), ('Main menu', self.to_title)]
        return []

    def start(self):
        self.prune()
        if len(self.slots) >= 2:
            self.g.start_match(self.slots, self.skill)
            self.state, self.sel = 'game', 0

    def resume(self):
        self.state = 'game'

    def to_lobby(self):
        if not self.g.demo:
            self.g.start_demo()
        self.prune()
        self.state = 'lobby'

    def to_title(self):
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
        return Inp()

    def menu_act(self, act, from_pad=False):
        if self.state == 'lobby':
            if act == 'back':
                self.to_title()
            elif act == 'ok':
                self.start()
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
            elif self.state == 'over':
                self.to_lobby()
            elif self.state == 'title' and not from_pad:
                self.quit()

    def key(self, k):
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
            elif self.g.phase == 'play':
                for c in self.g.cars:
                    if c.ctrl[0] == 'kb' and k in KB[c.ctrl[1]]['use']:
                        self.g.use_item(c)
        elif st == 'lobby':
            for name, m in KB.items():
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
            elif k == B.K_SPACE:
                self.start()
            elif k == B.K_ESCAPE:
                self.to_title()
        else:
            if k in (B.K_UP, B.K_w, B.K_i, B.K_t):
                self.menu_act('up')
            elif k in (B.K_DOWN, B.K_s, B.K_k, B.K_g):
                self.menu_act('down')
            elif k in (B.K_RETURN, B.K_KP_ENTER, B.K_SPACE):
                self.menu_act('ok')
            elif k == B.K_ESCAPE:
                self.menu_act('back')

    def pad_button(self, iid, b):
        if iid not in self.pads.pads:
            self.pads.scan()
        st = self.state
        if st == 'game':
            if b == B.CONTROLLER_BUTTON_START:
                self.state, self.sel = 'paused', 0
            elif b == B.CONTROLLER_BUTTON_Y and self.g.phase == 'play':
                for c in self.g.cars:
                    if c.ctrl == ('pad', iid):
                        self.g.use_item(c)
        elif st == 'lobby':
            if b == B.CONTROLLER_BUTTON_A:
                self.join(('pad', iid))
            elif b == B.CONTROLLER_BUTTON_B:
                self.leave(('pad', iid))
            elif b == B.CONTROLLER_BUTTON_START:
                self.start()
            elif b == B.CONTROLLER_BUTTON_BACK:
                self.to_title()
        else:
            if b == B.CONTROLLER_BUTTON_DPAD_UP:
                self.menu_act('up', True)
            elif b == B.CONTROLLER_BUTTON_DPAD_DOWN:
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
            self.key(e.key)
        elif t == getattr(pygame, 'CONTROLLERBUTTONDOWN', -1):
            self.pad_button(e.instance_id, e.button)
        elif t == getattr(pygame, 'CONTROLLERAXISMOTION', -1) and self.state in ('title', 'paused', 'over'):
            if e.axis == pygame.CONTROLLER_AXIS_LEFTY:
                v = e.value / 32767
                d = -1 if v < -.6 else 1 if v > .6 else 0
                if d and self.stick.get(e.instance_id, 0) != d:
                    self.stick[e.instance_id] = d
                    self.menu_act('up' if d < 0 else 'down', True)
                elif abs(v) < .3:
                    self.stick[e.instance_id] = 0
        elif t == pygame.MOUSEMOTION and self.state in ('title', 'paused', 'over'):
            for i, r in enumerate(self.opt_rects):
                if r.collidepoint(e.pos):
                    self.sel = i
        elif t == pygame.MOUSEBUTTONDOWN and e.button == 1:
            if self.state in ('title', 'paused', 'over'):
                for i, r in enumerate(self.opt_rects):
                    if r.collidepoint(e.pos):
                        self.options()[i][1]()
                        return
            elif self.state == 'lobby':
                for r, fn in self.btns:
                    if r.collidepoint(e.pos):
                        fn()
                        return

    def tick(self, dt):
        if self.state != 'paused':
            self.g.update(dt, self.inputs)
            if self.state == 'game' and self.g.phase == 'over':
                self.state, self.sel = 'over', 0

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
        if c is g.it and g.phase != 'count':
            p = math.sin(t * 8)
            pygame.draw.circle(low, c.col, (round(x), round(y)), round(12 + 1.5 * p + c.z * 4), 1)
        if c.bst and c.air <= 0:
            fx, fy = math.cos(c.a), math.sin(c.a)
            L = 13 + random.randint(0, 6)
            bx, by = x - fx * 9, y - fy * 9 - 2
            pygame.draw.polygon(low, (255, 150, 40), [(bx - fy * 3, by + fx * 3), (x - fx * L, y - fy * L - 2), (bx + fy * 3, by - fx * 3)])
            pygame.draw.polygon(low, (255, 230, 120), [(bx - fy * 1.5, by + fx * 1.5), (x - fx * (L - 5), y - fy * (L - 5) - 2),
                                                        (bx + fy * 1.5, by - fx * 1.5)])
        jx = jy = 0
        if c.ghost > 0 or c.shock > 0:
            img = img.copy()
        if c.ghost > 0:
            img.set_alpha(90 + int(40 * math.sin(t * 20)))
        if c.shock > 0:                              # buzzing: shake and flash blue
            jx, jy = random.randint(-1, 1), random.randint(-1, 1)
            if int(t * 24) % 3 == 0:
                img.fill((70, 90, 160), special_flags=pygame.BLEND_RGB_ADD)
        low.blit(img, (round(x - ax + jx), round(y - ay - lift + jy)))

    def car_labels(self, c):
        g, scr = self.g, self.screen
        ly = c.y - 40 - c.z * LIFT * PX
        if c is g.it:
            pill(scr, (c.x - 18, ly - 12, 36, 24))
            text(scr, 'IT', 17, c.col, (c.x, ly))
        elif not g.demo:
            text(scr, c.name, 14, INK, (c.x, ly))
        if c.frz > 0 and g.phase == 'play':
            pill(scr, (c.x - 16, c.y + 20, 32, 24))
            text(scr, str(math.ceil(c.frz)), 17, YEL, (c.x, c.y + 32))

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
                box(scr, (x + w - 36, y + 4, 32, 32), (30, 48, 36), 255, (70, 96, 78), 6)
                if c.item:
                    icon(scr, c.item, x + w - 20, y + 20, .8)
            else:
                text(scr, c.name, 15, (110, 110, 110), (x + 13, y + 13), 'midleft')
                text(scr, 'OUT', 13, (150, 150, 150), (x + 13, y + 29), 'midleft')
            x += w + gap

    def render(self):
        g, scr, low, t = self.g, self.screen, self.low, time.perf_counter()
        low.blit(self.bg, (0, 0))
        low.blit(g.skid, (0, 0))
        fx = self.fx
        fx.fill((0, 0, 0, 0))
        for ox, oy, life, _, _ in g.oils:
            a = int(235 * min(1, life / 2))
            x, y = ox / PX, oy / PX
            pygame.draw.ellipse(fx, (16, 16, 22, a), (x - 11, y - 7, 22, 14))
            pygame.draw.ellipse(fx, (16, 16, 22, a), (x - 5, y - 10, 13, 11))
            pygame.draw.ellipse(fx, (38, 38, 56, a), (x - 7, y - 4, 9, 5))
            fx.fill((130, 120, 180, a), (int(x - 5), int(y - 3), 3, 1))
        for q in g.parts:
            a = int(max(0, q[6] / q[7]) * q[9])
            r = q[4] / PX
            if r < 1.3:
                fx.fill((*q[8], a), (int(q[0] / PX), int(q[1] / PX), 1, 1))
            else:
                pygame.draw.circle(fx, (*q[8], a), (int(q[0] / PX), int(q[1] / PX)), int(r))
        low.blit(fx, (0, 0))
        al = g.alive()
        for c in al:                                             # shadows sit on the ground
            art = self.car_art(c.col)
            s, sx, sy = art.shadows[art.frame(c.a)]
            o = 1 + c.z * 7
            low.blit(s, (round(c.x / PX - sx + o), round(c.y / PX - sy + o)))
        objs = [(tr[5], 0, tr) for tr in self.trees]
        objs += [(s[1], 1, s) for s in g.spots if s[2] <= 0]
        objs += [(c.y + (1e5 if c.air > 0 else 0), 2, c) for c in al]
        objs.sort(key=lambda o: (o[0], o[1]))                    # painter's order: further up the screen first
        for _, kind, o in objs:
            if kind == 0:
                img, ax, ay, x, y, _ = o
                low.blit(img, (round(x - ax), round(y - ay)))
            elif kind == 1:
                sx, sy = o[0] / PX, o[1] / PX
                img, ax, ay = self.crates[int(t * 6 + sx) % len(self.crates)]
                bob = round(math.sin(t * 3 + sx) * 1.5) - 3
                pygame.draw.ellipse(low, (24, 44, 28), (sx - 5, sy - 2, 10, 4))
                low.blit(img, (round(sx - ax), round(sy - ay + bob)))
            else:
                self.draw_car(o, t)
        self.draw_zaps(t)
        pygame.transform.scale(low, (W, H), scr)
        for c in al:
            self.car_labels(c)
        if not g.demo:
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
        slip = max([c.slip for c in al if not c.ai] or [0])
        self.snd.skid_vol(0 if (g.demo or self.state != 'game') else min(.35, max(0, slip - 60) / 500))
        if self.state == 'lobby':
            self.draw_lobby(t)
        elif self.state != 'game':
            self.draw_menu()

    def dim(self, a=120):
        d = pygame.Surface((W, H), pygame.SRCALPHA)
        d.fill((6, 18, 10, a))
        self.screen.blit(d, (0, 0))

    def button(self, r, label, sel, size=22):
        box(self.screen, r, YEL if sel else (30, 60, 40), 255, (255, 246, 190) if sel else (58, 96, 68), 10)
        text(self.screen, label, size, (26, 26, 18) if sel else INK, r.center, shadow=not sel)

    def draw_menu(self):
        scr, g = self.screen, self.g
        self.dim()
        opts = self.options()
        if self.state == 'title':
            r = text(scr, 'DRIFT', 96, COLORS[0], (630, 170), 'midright')
            text(scr, 'TAG', 96, COLORS[1], (r.right + 24, 170), 'midleft')
            sub = 'Tag another car, or be the one still IT when the clock runs out.'
        elif self.state == 'paused':
            text(scr, 'Paused', 72, INK, (640, 170))
            sub = 'Esc or Menu button to resume'
        else:
            w = g.winner or g.cars[0]
            text(scr, f'{w.name} wins!', 72, w.col, (640, 160))
            if g.duel:
                sub = f'Rounds {g.cars[0].wins}-{g.cars[1].wins}'
            else:
                top = max(g.cars, key=lambda c: c.tags)
                sub = f'Last car standing   |   most tags: {top.name} ({top.tags})'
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
            text(scr, 'Up to 10 cars: 4 keyboard layouts, Xbox controllers and CPUs.', 18, INK, (640, 666), bold=False)
            text(scr, f'Controllers connected: {n}   |   M mute   |   F11 fullscreen', 16, MUT, (640, 698), bold=False)
            self.promo.draw(scr)

    def draw_lobby(self, t):
        scr = self.screen
        self.dim(165)
        text(scr, 'Lobby', 56, INK, (640, 50))
        text(scr, 'Keyboard: press W, Up, I or T to join (S, Down, K or G to leave).   Controller: A to join, B to leave.',
             17, INK, (640, 92), bold=False)
        cw, ch, gap = 224, 132, 16
        x0 = (W - (5 * cw + 4 * gap)) // 2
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
                nm = f'P{hn}' if slot[0] != 'cpu' else 'CPU'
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
            msg, mc = '2 cars: first to 3 rounds. Whoever is IT at the buzzer loses the round.', INK
        else:
            msg, mc = f'{n} cars - knockout: whoever is IT at the buzzer is out. Last car left wins.', INK
        text(scr, msg, 18, mc, (640, 418), bold=False)
        labels = [('+ CPU  (+)', self.add_cpu), ('- CPU  (-)', self.remove_cpu),
                  (f'CPU: {self.skill}  (Tab)', self.cycle_skill), ('Start  (Space / Menu)', self.start),
                  ('Back  (Esc)', self.to_title)]
        widths = [150, 150, 200, 240, 150]
        x = (W - (sum(widths) + 12 * 4)) // 2
        self.btns = []
        for (lab, fn), bw in zip(labels, widths):
            r = pygame.Rect(x, 446, bw, 44)
            self.button(r, lab, lab.startswith('Start') and n >= 2, 18)
            self.btns.append((r, fn))
            x += bw + 12
        box(scr, (150, 512, 980, 270), radius=16)
        for i, (lay, help_) in enumerate(KB_HELP):
            y = 540 + i * 34
            text(scr, lay, 19, YEL, (180, y), 'midleft')
            text(scr, ('Drive with ' + lay + '   ' if lay != 'Xbox' else '') + help_, 17, INK, (290, y), 'midleft', bold=False)
        text(scr, f'Controllers connected: {len(self.pads.pads)}.  Several players on one keyboard: some keyboards miss key combos.',
             15, MUT, (640, 718), bold=False)
        text(scr, 'Ramps launch you (no tags mid-air).  ? boxes: Nitro, Oil, Ghost, Shock, Spring.  Grass is slow.',
             15, MUT, (640, 746), bold=False)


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
            acc += dt
            while acc >= DT:
                self.tick(DT)
                acc -= DT
            self.render()
            pygame.display.flip()
        pygame.quit()


# ------------------------------------------------------------------ self-test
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


def selftest(out):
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

    d, _ = dijk(node_at(*LS[0][:2]))
    check(all(d[node_at(x, y)] < 1e17 for x, y in ITEM_SPOTS), 'every item box reachable by the CPU')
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

    # ---- full duel (CPU vs CPU)
    g.start_match([('cpu', None), ('cpu', None)], 'normal')
    sim = play_out(600, '03_duel')
    check(app.state == 'over' and g.winner is not None, f'duel reaches a winner ({sim:.0f}s)')
    # ---- 10-car knockout
    t0 = dict(g.stats)
    g.start_match([('cpu', None)] * 10, 'normal')
    app.state = 'game'
    for _ in range(8 * 120):
        app.tick(DT)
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
    print('SELFTEST', 'OK' if not fails else f'FAILED: {fails}')
    pygame.quit()
    return 0 if not fails else 1


if __name__ == '__main__':
    if HEADLESS:
        i = sys.argv.index('--selftest')
        sys.exit(selftest(sys.argv[i + 1] if len(sys.argv) > i + 1 else 'selftest_out'))
    App().run()
