"""Online play for Drift Tag: one player hosts, up to nine friends join over UDP. No server or account needed.

The host's game is the real one. Friends send their steering 60 times a second and get the cars back 30 times a
second; each friend's game drives their own car straight away and is put right by what the host says
(see Game.apply_net in drifttag.py). This file only moves packets, it knows nothing about cars.

How friends find the host:
  - same home network, or a VPN such as Radmin: the game shows up in the list by itself, or by its four-character
    code: the friend's computer asks the whole network who has that code
  - anywhere else: a long code (address, port and a small secret; four characters cannot hold an address). The host's router has to let UDP port 27115 in;
    Door asks it to (UPnP), and if it refuses the host can forward the port by hand.

Everything that arrives is treated as untrusted: sizes and types are checked and bad packets are dropped.
"""
import http.client
import ipaddress
import json
import os
import re
import socket
import struct
import threading
import time
import xml.etree.ElementTree as ET
import zlib
from collections import deque
from urllib.parse import urljoin, urlsplit

PORT, PORTS = 27115, 4            # the host takes the first free one of these
PROTO = 1
MAGIC = b'DrTg'
TIMEOUT = 8.0                     # seconds of silence before somebody counts as gone
JOIN_TIME = 9.0
MAX_PACKET = 1400
KEEP = 20                         # how many past inputs every packet repeats, against packet loss
ALPHA = '0123456789ABCDEFGHJKMNPQRSTVWXYZ'
SHORT = 'BCDFGHJKMNPQRSTVWXZ23456789'       # no vowels (no rude words), nothing that looks like something else
HDR = struct.Struct('>8sIHIIB')   # client packet: token, clock ms, ping ms, last event, first tick, number of inputs


# ------------------------------------------------------------------ small helpers
def clean_name(s, fallback='Player'):
    s = ''.join(ch for ch in str(s) if ' ' <= ch <= '~')[:12].strip()
    return s or fallback


def pack(obj):
    return zlib.compress(json.dumps(obj, separators=(',', ':')).encode(), 6)


def unpack(data, limit=60000):
    d = zlib.decompressobj()
    raw = d.decompress(data, limit)
    if d.unconsumed_tail:
        raise ValueError('too big')
    return json.loads(raw)


def is_near(ip):
    """Home network or VPN addresses: these people do not need the code."""
    a = ipaddress.ip_address(ip)
    return a.is_private or a.is_loopback or a in ipaddress.ip_network('26.0.0.0/8') or a in ipaddress.ip_network('100.64.0.0/10')


def my_ips():
    try:
        ips = socket.gethostbyname_ex(socket.gethostname())[2]
    except OSError:
        ips = []
    return [ip for ip in ips if not ip.startswith(('127.', '169.254.'))]


def vpn_ip():
    return next((ip for ip in my_ips() if ip.startswith('26.')), None)


def short_code():
    return ''.join(SHORT[b % len(SHORT)] for b in os.urandom(4))


def read_short(s):
    """The four-character code in s, or None."""
    t = re.sub(r'[\s-]', '', s.upper())
    return t if len(t) == 4 and all(ch in SHORT for ch in t) else None


def make_code(ip, port, secret, vpn=None):
    """13 letters and digits, or 20 when the host is also on Radmin VPN."""
    raw = socket.inet_aton(ip or '0.0.0.0') + struct.pack('>HH', port, secret) + (socket.inet_aton(vpn) if vpn else b'')
    n = (len(raw) * 8 + 4) // 5
    v = int.from_bytes(raw, 'big')
    s = ''.join(ALPHA[v >> 5 * k & 31] for k in range(n - 1, -1, -1))
    return '-'.join(s[i:i + 5] for i in range(0, n, 5))


def read_code(s):
    """A join code, or a plain address like 26.1.2.3 or 26.1.2.3:27115 -> ([(ip, port)], secret or None)."""
    s = s.strip()
    m = re.fullmatch(r'(\d{1,3}(?:\.\d{1,3}){3})(?::(\d{1,5}))?', s)
    if m:
        ip = str(ipaddress.IPv4Address(m.group(1)))
        if m.group(2):
            if not 0 < int(m.group(2)) < 65536:
                raise ValueError('bad port')
            return [(ip, int(m.group(2)))], None
        return [(ip, PORT + k) for k in range(PORTS)], None
    t = re.sub(r'[\s-]', '', s.upper()).replace('O', '0').replace('I', '1').replace('L', '1')
    if len(t) not in (13, 20) or any(ch not in ALPHA for ch in t):
        raise ValueError('not a join code')
    v, size = 0, 8 if len(t) == 13 else 12
    for ch in t:
        v = v << 5 | ALPHA.index(ch)
    raw = v.to_bytes(13, 'big')
    if any(raw[:13 - size]):
        raise ValueError('not a join code')
    raw = raw[13 - size:]
    port, secret = struct.unpack('>HH', raw[4:8])
    ips = [socket.inet_ntoa(raw[:4])] + ([socket.inet_ntoa(raw[8:])] if size == 12 else [])
    addrs = [(ip, port) for ip in ips if ip != '0.0.0.0']
    if not port or not addrs:
        raise ValueError('not a join code')
    return addrs, secret


# ------------------------------------------------------------------ sockets
class Link:
    """A UDP socket that never blocks and never raises."""

    def __init__(self, port=None, bind=''):
        self.s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.s.setblocking(False)
        if os.name == 'nt':                       # otherwise one closed friend makes recvfrom fail for everybody
            try:
                self.s.ioctl(0x9800000C, False)
            except (OSError, ValueError):
                pass
        self.s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        for k in range(PORTS if port else 1):
            try:
                self.s.bind((bind, port + k if port else 0))
                break
            except OSError:
                if not port or k == PORTS - 1:
                    self.s.close()
                    raise
        self.port = self.s.getsockname()[1]

    def send(self, addr, data):
        try:
            self.s.sendto(data, addr)
        except OSError:
            pass

    def recv(self):
        out = []
        for _ in range(400):
            try:
                data, addr = self.s.recvfrom(4096)
            except OSError:
                break
            if 5 <= len(data) <= MAX_PACKET and data[:4] == MAGIC:
                out.append((addr, data[4:5], data[5:]))
        return out

    def close(self):
        self.s.close()


# ------------------------------------------------------------------ host
class Friend:
    """One joined player, as the host sees them."""

    def __init__(self, pid, tok, addr, name, now):
        self.pid, self.tok, self.addr, self.name, self.last = pid, tok, addr, name, now
        self.buf, self.seen, self.ack = deque(), 0, 0
        self.cur = (0, 0, 0)
        self.run = False
        self.low, self.count, self.extra = 99, 0, 0
        self.ms, self.ping = 0, 0
        self.evs, self.cmd_ack = deque(maxlen=400), 0

    def fresh(self):
        self.buf.clear()
        self.evs.clear()
        self.cur, self.run, self.low, self.count, self.extra = (0, 0, 0), False, 99, 0, 0

    def pull(self):
        """The input for this tick. A small queue hides uneven arrival; it is kept as short as the line allows."""
        b = self.buf
        self.cur = (self.cur[0], self.cur[1], self.cur[2] & ~4)        # a repeated input must not use an item twice
        if not self.run:
            if len(b) < 3:
                return
            self.run = True
        n = 1
        if len(b) > 16:
            n = len(b) - 5
        elif self.extra > 0 and len(b) > 2:
            n, self.extra = 2, self.extra - 1
        use = 0
        for _ in range(min(n, len(b))):
            self.ack, self.cur = b.popleft()
            use |= self.cur[2] & 4
        self.cur = (self.cur[0], self.cur[1], self.cur[2] | use)
        self.low, self.count = min(self.low, len(b)), self.count + 1
        if self.count >= 240:                                          # two seconds with inputs to spare: use them up
            self.extra = max(0, self.low - 2)
            self.low, self.count = 99, 0


class Host:
    def __init__(self, link, version, name, secret=None, info=None):
        self.link, self.version, self.name = link, version, name
        self.secret = int.from_bytes(os.urandom(2), 'big') if secret is None else secret
        self.sess, self.short = os.urandom(4), short_code()
        self.info = info or (lambda: {})
        self.friends, self.news, self.cmds = {}, [], []
        self.banned, self.fails = set(), {}
        self.next_pid, self.ev_id, self.st_seq, self.snap_seq = 1, 0, 0, 0
        self.max_friends = 9
        self.now = 0.0

    def by_pid(self, pid):
        return next((f for f in self.friends.values() if f.pid == pid), None)

    def send(self, f, kind, body):
        self.link.send(f.addr, MAGIC + kind + self.sess + body)

    def poll(self, now):
        self.now = now
        for addr, kind, body in self.link.recv():
            try:
                if kind == b'C':
                    self.on_input(addr, body, now)
                elif kind == b'H':
                    self.on_hello(addr, body, now)
                elif kind == b'F' and is_near(addr[0]) and len(body) >= 100:
                    self.link.send(addr, MAGIC + b'f' + pack(dict(self.info(), name=self.name, ver=self.version, code=self.short)))
                elif kind == b'B':
                    f = self.friends.get(body[:8])
                    if f and f.addr == addr:
                        self.drop(f, 'left')
            except (ValueError, TypeError, KeyError, struct.error, zlib.error, RecursionError):
                pass
        for f in list(self.friends.values()):
            if now - f.last > TIMEOUT:
                self.drop(f, 'lost connection')

    def deny(self, addr, tok, why):
        self.link.send(addr, MAGIC + b'D' + tok + why.encode()[:80])

    def on_hello(self, addr, body, now):
        if len(body) < 200:                    # never answer with more than we were sent
            return
        tok = body[:8]
        f = self.friends.get(tok)
        if f is None:
            t, n = self.fails.get(addr[0], (now, 0))
            if now - t > 60:
                n = 0
            if n >= 30:
                return
            d = json.loads(body[8:].rstrip(b' '))
            if d['proto'] != PROTO or d['ver'] != self.version:
                return self.deny(addr, tok, f'The host has version {self.version}, you have {str(d["ver"])[:12]}')
            if d.get('secret') != self.secret and not (d.get('secret') is None and is_near(addr[0])):
                if len(self.fails) > 2000:
                    self.fails.clear()
                self.fails[addr[0]] = (now, n + 1)
                return self.deny(addr, tok, 'That join code is not right')
            if addr[0] in self.banned:
                return self.deny(addr, tok, 'The host removed you from this game')
            if len(self.friends) >= self.max_friends:
                return self.deny(addr, tok, 'That game is full')
            f = self.friends[tok] = Friend(self.next_pid, tok, addr, self.free_name(clean_name(d['name'])), now)
            self.next_pid += 1
            self.news.append(('join', f.pid, f.name))
        if f.addr == addr:
            self.link.send(addr, MAGIC + b'W' + tok + self.sess + struct.pack('>H', f.pid))

    def free_name(self, name):
        used, base, k = {f.name for f in self.friends.values()} | {self.name}, name, 2
        while name in used:
            name, k = f'{base[:10]}{k}', k + 1
        return name

    def on_input(self, addr, body, now):
        tok, ms, ping, ev, first, n = HDR.unpack_from(body)
        f = self.friends.get(tok)
        if f is None or f.addr != addr or n > KEEP:
            return
        p = HDR.size
        rows = [struct.unpack_from('>bbB', body, p + 3 * k) for k in range(n)]
        tail = body[p + 3 * n:]
        f.last, f.ms, f.ping = now, ms, min(ping, 9999)
        for k, row in enumerate(rows):
            if first + k > f.seen:
                f.seen = first + k
                f.buf.append((first + k, row))
        while len(f.buf) > 240:
            f.buf.popleft()
        while f.evs and f.evs[0][0] <= ev:
            f.evs.popleft()
        if tail:
            for seq, cmd in json.loads(tail)[:16]:
                if seq == f.cmd_ack + 1:
                    f.cmd_ack = seq
                    self.cmds.append((f.pid, cmd))

    def pull(self):
        for f in self.friends.values():
            f.pull()

    def inp(self, pid):
        f = self.by_pid(pid)
        return f.cur if f else (0, 0, 0)

    def fresh(self):
        for f in self.friends.values():
            f.fresh()

    def event(self, ev, only=None):
        """Something to show or play once. Repeated in every packet until the friend has it."""
        self.ev_id += 1
        for f in self.friends.values():
            if only is None or f.pid == only:
                f.evs.append((self.ev_id, ev))

    def send_status(self, obj):
        """The lobby, who is who, the results: complete every time, so a lost one does not matter."""
        self.st_seq += 1
        for f in self.friends.values():
            self.send(f, b'S', struct.pack('>IIH', self.st_seq, f.ms, f.cmd_ack) + pack(dict(obj, you=f.pid)))

    def send_snap(self, match, blob):
        self.snap_seq += 1
        for f in self.friends.values():
            head = struct.pack('>IIIHBH', self.snap_seq, f.ms, f.ack, f.cmd_ack, match & 255, len(blob))
            evs = list(f.evs)[:30]
            tail = pack(evs) if evs else b''
            while len(head) + len(blob) + len(tail) > MAX_PACKET - 200 and len(evs) > 1:
                evs = evs[:len(evs) // 2]
                tail = pack(evs)
            self.send(f, b'G', head + blob + tail)

    def drop(self, f, why, tell=False):
        if tell:
            for _ in range(3):
                self.send(f, b'B', why.encode()[:80])
        self.friends.pop(f.tok, None)
        self.news.append(('leave', f.pid, f.name, why))

    def kick(self, pid):
        f = self.by_pid(pid)
        if f:
            self.banned.add(f.addr[0])
            self.drop(f, 'The host removed you from this game', True)

    def close(self):
        for f in self.friends.values():
            for _ in range(3):
                self.send(f, b'B', b'The host closed the game')
        self.link.close()


# ------------------------------------------------------------------ friend
class Client:
    def __init__(self, link, version, name, addrs, secret):
        self.link, self.name = link, name
        self.tok = os.urandom(8)
        self.addrs = list(addrs)
        self.hello = MAGIC + b'H' + self.tok + json.dumps(
            dict(proto=PROTO, ver=version, name=clean_name(name), secret=secret)).encode().ljust(220)
        self.state, self.why = 'joining', ''
        self.addr = self.sess = None
        self.pid = 0
        self.t0 = self.t_hello = self.t_send = None
        self.last = 0.0
        self.ping, self.now = 0, 0.0
        self.status, self.st_seq, self.new_status = None, 0, False
        self.snap, self.snap_seq = None, 0
        self.evs, self.ev_seen = [], 0
        self.hist = deque(maxlen=KEEP)
        self.cmds, self.cmd_seq = deque(), 0
        self.dirty = False

    def poll(self, now):
        self.now = now
        if self.t0 is None:
            self.t0, self.t_hello = now, now - 9
        for addr, kind, body in self.link.recv():
            try:
                self.take(addr, kind, body, now)
            except (ValueError, TypeError, KeyError, struct.error, zlib.error, RecursionError):
                pass
        if self.state == 'joining':
            if now - self.t0 > JOIN_TIME:
                self.state, self.why = 'lost', 'No answer. Is the game still open, and the code right?'
            elif now - self.t_hello > .3:
                self.t_hello = now
                for a in self.addrs:
                    self.link.send(a, self.hello)
        elif self.state == 'in':
            if now - self.last > TIMEOUT:
                self.state, self.why = 'lost', 'Lost the connection to the host'
            elif self.t_send is None or now - self.t_send > (1 / 65 if self.dirty else .1):
                self.flush(now)

    def take(self, addr, kind, body, now):
        if self.state == 'joining':
            if body[:8] != self.tok or addr not in self.addrs:
                return
            if kind == b'D':
                self.state, self.why = 'lost', clean_text(body[8:88].decode('ascii', 'replace'))
            elif kind == b'W':
                self.sess = body[8:12]
                self.pid, = struct.unpack('>H', body[12:14])
                self.state, self.addr, self.last = 'in', addr, now
            return
        if self.state != 'in' or addr != self.addr or body[:4] != self.sess:
            return
        body = body[4:]
        self.last = now
        if kind == b'S':
            seq, ms, ca = struct.unpack_from('>IIH', body)
            self.pong(ms, now)
            self.acked(ca)
            if seq > self.st_seq:
                st = unpack(body[10:])
                if isinstance(st, dict):
                    self.st_seq, self.status, self.new_status = seq, st, True
        elif kind == b'G':
            seq, ms, ack, ca, match, n = struct.unpack_from('>IIIHBH', body)
            self.pong(ms, now)
            self.acked(ca)
            if seq > self.snap_seq:
                self.snap_seq, self.snap = seq, (match, ack, body[17:17 + n])
            if len(body) > 17 + n:
                for i, ev in unpack(body[17 + n:]):
                    if i > self.ev_seen:
                        self.ev_seen = i
                        self.evs.append((match, ev))
        elif kind == b'B':
            self.state, self.why = 'lost', clean_text(body[:80].decode('ascii', 'replace')) or 'The host closed the game'

    def pong(self, ms, now):
        if ms:
            rtt = (int(now * 1000) - ms) & 0xffffffff
            if rtt < 5000:
                self.ping += (rtt - self.ping) * (.1 if self.ping else 1)

    def acked(self, ca):
        while self.cmds and self.cmds[0][0] <= ca:
            self.cmds.popleft()

    def input(self, tick, row):
        self.hist.append((tick, row))
        self.dirty = True

    def cmd(self, obj):
        self.cmd_seq += 1
        self.cmds.append((self.cmd_seq, obj))
        self.t_send = None

    def flush(self, now):
        self.t_send = now
        rows = list(self.hist) if self.dirty else []
        self.dirty = False
        out = HDR.pack(self.tok, int(now * 1000) & 0xffffffff, min(9999, int(self.ping)), self.ev_seen,
                       rows[0][0] if rows else 0, len(rows))
        out += b''.join(struct.pack('>bbB', *r) for _, r in rows)
        if self.cmds:
            out += json.dumps(list(self.cmds)[:8]).encode()
        self.link.send(self.addr, MAGIC + b'C' + out)

    def close(self):
        if self.state == 'in':
            for _ in range(3):
                self.link.send(self.addr, MAGIC + b'B' + self.tok)
        self.link.close()


def clean_text(s):
    return ''.join(ch for ch in s if ' ' <= ch <= '~')[:90]


class Finder:
    """Shouts on every network card (Radmin VPN has its own) and collects the games that answer."""

    def __init__(self, ips=None, targets=None):
        self.links = []
        for ip in my_ips() if ips is None else ips:
            try:
                l = Link(None, ip)
                # Radmin VPN is one big 26.x.x.x network with a broadcast address of its own
                l.extra = [('26.255.255.255', PORT + k) for k in range(PORTS)] if ip.startswith('26.') else []
                self.links.append(l)
            except OSError:
                pass
        self.targets = targets or [('255.255.255.255', PORT + k) for k in range(PORTS)]
        self.games, self.t = {}, -9.0

    def poll(self, now):
        if now - self.t > 1.5:
            self.t = now
            for l in self.links:
                for a in self.targets + l.extra:
                    l.send(a, MAGIC + b'F' + b' ' * 260)
        for l in self.links:
            for addr, kind, body in l.recv():
                if kind != b'f':
                    continue
                try:
                    d = unpack(body, 2000)
                    self.games[addr] = dict(name=clean_name(d['name']), n=int(d.get('n', 1)), busy=bool(d.get('busy')),
                                            ver=clean_text(str(d['ver']))[:12], id=str(d.get('id', ''))[:16],
                                            code=read_short(str(d.get('code', ''))), t=now)
                except (ValueError, TypeError, KeyError, zlib.error, RecursionError):
                    pass
        for a in [a for a, g in self.games.items() if now - g['t'] > 5]:
            del self.games[a]

    def found(self):
        """One line per game, even when it answers on several networks."""
        out = {}
        for addr, g in sorted(self.games.items()):
            out.setdefault(g['id'] or addr, (addr, g))
        return list(out.values())[:4]

    def by_code(self, code):
        """Every address the game with this code answers on (home network and VPN, say)."""
        return [a for a, g in self.games.items() if g['code'] == code]

    def close(self):
        for l in self.links:
            l.close()


# ------------------------------------------------------------------ getting through the host's router
def outside_ip():
    """This home's address on the internet, asked from public STUN servers."""
    for host, port in (('stun.l.google.com', 19302), ('stun.cloudflare.com', 3478), ('stun1.l.google.com', 19302)):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(1.2)
        try:
            tid = os.urandom(12)
            s.connect((socket.gethostbyname(host), port))
            s.send(struct.pack('>HHI', 1, 0, 0x2112A442) + tid)
            ip = stun_ip(s.recv(2000), tid)
            if ip:
                return ip
        except (OSError, struct.error):
            pass
        finally:
            s.close()
    return None


def stun_ip(d, tid):
    if len(d) < 20 or d[8:20] != tid:
        return None
    i = 20
    while i + 4 <= len(d):
        kind, n = struct.unpack_from('>HH', d, i)
        v = d[i + 4:i + 4 + n]
        if kind in (0x20, 1) and len(v) >= 8 and v[1] == 1:
            key = b'\x21\x12\xa4\x42' if kind == 0x20 else b'\0\0\0\0'
            return socket.inet_ntoa(bytes(a ^ b for a, b in zip(v[4:8], key)))
        i += 4 + n + (-n % 4)
    return None


class Door:
    """Asks the router to let the game's port in while hosting, and closes it again afterwards."""

    def __init__(self, port, gateways=None, outside=outside_ip):
        self.port, self.state, self.ip = port, 'working', None      # state: working | open | shut
        self.gateways, self.outside = gateways, outside
        self.ctl = None
        self.gone = False
        self.lock = threading.Lock()
        self.th = threading.Thread(target=self.run, daemon=True)
        self.th.start()

    def run(self):
        try:
            self.ip = self.outside()
            for loc in self.gateways if self.gateways is not None else find_gateways():
                try:
                    if self.knock(loc):
                        self.state = 'open'
                        return
                except (OSError, ValueError, ET.ParseError, http.client.HTTPException):
                    pass
        finally:
            if self.state != 'open':
                self.state = 'shut'

    def knock(self, loc):
        u = urlsplit(loc)
        text = fetch(u, 'GET', u.path or '/')
        if '<!DOCTYPE' in text[:500].upper():
            return False
        for sv in ET.fromstring(text).iter():
            if not sv.tag.endswith('}service'):
                continue
            d = {el.tag.split('}')[-1]: (el.text or '').strip() for el in sv}
            if not re.search(r':WAN(IP|PPP)Connection:\d$', d.get('serviceType', '')):
                continue
            path = urlsplit(urljoin(loc, d.get('controlURL', '')))
            me = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                me.connect((u.hostname, u.port or 80))
                mine = me.getsockname()[0]
            finally:
                me.close()
            ctl = (u, path.path + ('?' + path.query if path.query else ''), d['serviceType'])
            for lease in (14400, 0):                      # some old routers only know "for ever"
                with self.lock:
                    if self.gone:
                        return False
                    if soap(ctl, 'AddPortMapping', NewRemoteHost='', NewExternalPort=self.port, NewProtocol='UDP',
                            NewInternalPort=self.port, NewInternalClient=mine, NewEnabled=1,
                            NewPortMappingDescription='Drift Tag', NewLeaseDuration=lease) is None:
                        continue
                    self.ctl = ctl
                r = soap(ctl, 'GetExternalIPAddress') or ''
                m = re.search(r'<NewExternalIPAddress>\s*([\d.]+)', r)
                ip = m and m.group(1)
                if self.ip and ip and ip != self.ip:      # a second router (or the provider) is in the way
                    return False
                self.ip = self.ip or ip
                return bool(self.ip) and not is_near(self.ip)
        return False

    def close(self):
        def shut():
            with self.lock:
                self.gone = True
                if self.ctl:
                    try:
                        soap(self.ctl, 'DeletePortMapping', NewRemoteHost='', NewExternalPort=self.port, NewProtocol='UDP')
                    except (OSError, http.client.HTTPException):
                        pass
                    self.ctl = None
        t = threading.Thread(target=shut, daemon=True)
        t.start()
        t.join(2.5)


def fetch(u, method, path, body=None, headers=None):
    c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=3)
    try:
        c.request(method, path, body, headers or {})
        r = c.getresponse()
        data = r.read(200000).decode('utf-8', 'replace')
        if r.status != 200:
            raise ValueError(f'the router said {r.status}')
        return data
    finally:
        c.close()


def soap(ctl, action, **args):
    u, path, service = ctl
    body = ('<?xml version="1.0"?><s:Envelope xmlns:s="http://schemas.xmlsoap.org/soap/envelope/" '
            's:encodingStyle="http://schemas.xmlsoap.org/soap/encoding/"><s:Body>'
            f'<u:{action} xmlns:u="{service}">' + ''.join(f'<{k}>{v}</{k}>' for k, v in args.items())
            + f'</u:{action}></s:Body></s:Envelope>')
    try:
        return fetch(u, 'POST', path, body, {'Content-Type': 'text/xml; charset="utf-8"',
                                             'SOAPAction': f'"{service}#{action}"'})
    except ValueError:
        return None


def find_gateways():
    """Addresses of UPnP routers on this network (SSDP). Only ones that describe themselves from their own address."""
    out = []
    socks = []
    for ip in [''] + [ip for ip in my_ips() if not ip.startswith('26.')]:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            socks.append(s)
            s.setblocking(False)
            if ip:
                s.bind((ip, 0))
                s.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, socket.inet_aton(ip))
            for v in ('device:InternetGatewayDevice:1', 'device:InternetGatewayDevice:2', 'service:WANIPConnection:1'):
                s.sendto(('M-SEARCH * HTTP/1.1\r\nHOST: 239.255.255.250:1900\r\nMAN: "ssdp:discover"\r\nMX: 1\r\n'
                          f'ST: urn:schemas-upnp-org:{v}\r\n\r\n').encode(), ('239.255.255.250', 1900))
        except OSError:
            pass
    end = time.monotonic() + 2.2
    while time.monotonic() < end:
        time.sleep(.05)
        for s in socks:
            try:
                data, addr = s.recvfrom(4096)
            except OSError:
                continue
            m = re.search(rb'(?im)^location:\s*(http://\S+)', data)
            if m:
                loc = m.group(1).decode('ascii', 'replace')
                try:
                    ok = urlsplit(loc).hostname == addr[0] and is_near(addr[0])
                except ValueError:
                    ok = False
                if ok and loc not in out:
                    out.append(loc)
    for s in socks:
        s.close()
    return out[:4]
