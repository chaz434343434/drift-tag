"""A small, skippable "Get the CC Game Launcher" note for a game's title screen. Same file in every CC game.

It only shows when the launcher isn't on this PC (the launcher keeps its folder in %APPDATA%\\CCGameLauncher),
and "Not now" hides it for good, in every CC game. The game never needs the launcher.

    promo = cc_promo.Promo()
    ... in the title screen's event loop:   if promo.handle(event): continue
    ... after drawing the title screen:     promo.draw(screen)
"""
import os
import webbrowser

import pygame

APPDATA = os.environ.get("APPDATA") or os.path.expanduser("~")
LAUNCHER_HOME = os.path.join(APPDATA, "CCGameLauncher")
DISMISSED = os.path.join(APPDATA, "CC Games", "launcher_note_closed")
PAGE = "https://github.com/chaz434343434/cc-game-launcher/releases/latest"
INK, MUTED, GOLD, PANEL = (236, 238, 245), (170, 176, 196), (255, 206, 84), (30, 32, 44)


def wanted():
    return not os.path.isdir(LAUNCHER_HOME) and not os.path.exists(DISMISSED)


class Promo:
    def __init__(self, corner="bottomright", margin=14, scale=1.0):
        self.visible = wanted()
        self.corner, self.margin, self.k = corner, margin, scale
        self.get_rect = self.close_rect = pygame.Rect(0, 0, 0, 0)
        self._fonts = None

    def _f(self):
        if self._fonts is None:
            k = self.k
            self._fonts = (pygame.font.SysFont("segoeuisemibold,segoeui,arial", int(17 * k), bold=True),
                           pygame.font.SysFont("segoeui,arial", int(14 * k)))
        return self._fonts

    def draw(self, surf):
        if not self.visible:
            return
        k = self.k
        big, small = self._f()
        w, h = int(340 * k), int(104 * k)
        box = pygame.Rect(0, 0, w, h)
        setattr(box, self.corner, getattr(surf.get_rect().inflate(-2 * self.margin, -2 * self.margin), self.corner))
        panel = pygame.Surface(box.size, pygame.SRCALPHA)
        pygame.draw.rect(panel, PANEL + (235,), panel.get_rect(), border_radius=int(10 * k))
        pygame.draw.rect(panel, GOLD, panel.get_rect(), max(1, int(2 * k)), border_radius=int(10 * k))
        surf.blit(panel, box)
        pad = int(12 * k)
        surf.blit(big.render("Get the CC Game Launcher", True, GOLD), (box.x + pad, box.y + int(8 * k)))
        for n, line in enumerate(("All the CC games in one place, without finding",
                                  "and downloading each one yourself. Optional!")):
            surf.blit(small.render(line, True, MUTED), (box.x + pad, box.y + int(32 * k) + n * int(17 * k)))
        bh = int(24 * k)
        self.get_rect = pygame.Rect(box.x + pad, box.bottom - bh - int(8 * k), int(90 * k), bh)
        self.close_rect = pygame.Rect(self.get_rect.right + int(8 * k), self.get_rect.y, int(90 * k), bh)
        mouse = pygame.mouse.get_pos()
        for rect, label, col in ((self.get_rect, "Get it", (64, 132, 236)), (self.close_rect, "Not now", (78, 82, 100))):
            if rect.collidepoint(mouse):
                col = tuple(min(255, c + 25) for c in col)
            pygame.draw.rect(surf, col, rect, border_radius=int(6 * k))
            img = small.render(label, True, INK)
            surf.blit(img, img.get_rect(center=rect.center))

    def handle(self, event):
        """True when the click was for this note (so the game ignores it)."""
        if not self.visible or event.type not in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP) \
                or getattr(event, "button", 1) != 1:
            return False
        if self.get_rect.collidepoint(event.pos):
            if event.type == pygame.MOUSEBUTTONUP:
                webbrowser.open(PAGE)
            return True
        if self.close_rect.collidepoint(event.pos):
            if event.type == pygame.MOUSEBUTTONUP:
                self.visible = False
                try:
                    os.makedirs(os.path.dirname(DISMISSED), exist_ok=True)
                    open(DISMISSED, "w").close()
                except OSError:
                    pass
            return True
        return False
