# DRIFT TAG

Top-down drift tag for up to 10 cars. Whoever is IT when the clock runs out is knocked out, but the winner is
whoever dared to stay closest to IT for longest: everybody earns secret danger points, and the bars at the end
show who got the most. The winner picks the next map and a power-up to start with. The fewest points starts as IT.

- **Online:** play with up to 9 friends, everybody on WASD (or arrow keys, or a controller) on their own computer,
  and fill up with CPU drivers
- 12 maps: Green Loop, Dust Eight, Frostbite (icy), Neon City, Lava Run, Big Air Yard (10 ramps), Sunset Beach,
  Pumpkin Farm, Candy Lane, Moon Base (low gravity), Toy Box, Swamp Switchback
- 14 power-ups: nitro, spring, shock, oil slick, ghost, rocket, shockwave, shield, magnet, swap, freeze, giant,
  time warp, tornado
- On one computer: 4 keyboard layouts (WASD, Arrows, IJKL, TFGH), Xbox controllers and CPU drivers (Easy, Normal, Hard)

## Playing online

Everybody needs the same version of the game. One player picks **Play online > Host a game**.

- **Same home network, or the same Radmin VPN network:** type the host's four-character code under **Play online**, or
  just click the game when it shows up there.
- **Anywhere else:** the host presses L to copy the long code and sends it; friends paste it with Ctrl+V. The host's
  router has to let the game in. The game asks the router to (UPnP) and says whether that worked; if not, forward
  UDP port 27115 to the host's computer, or use a VPN such as Radmin.
- The first time you host, Windows may ask whether Drift Tag may use the network: allow it.
- The long code contains the host's internet address, so only give it to people you know.

The host adds CPUs and starts the game. Whoever has the most danger points picks the next map, wherever they sit.
If somebody drops out, the CPU drives their car on.

**Play:** download `DriftTag.exe` from the [latest release](../../releases/latest), or get it with the
[CC Game Launcher](https://github.com/chaz434343434/cc-game-launcher). It updates itself.

If the game ever crashes, the reason is written to `CC Games\logs\Drift Tag.log` in your user folder. It is never sent anywhere.

From source: make a `.venv` with Python 3.9, `pip install -r requirements.txt`, then `.venv\Scripts\python drifttag.py`.
Self-test, no window: `drifttag.py --selftest out`. Release: `release.py 1.0.1 "What changed"`.
