"""Five cover concepts, written to assets/cover_options/. Run: python cover_options.py"""

import math
import random
import subprocess
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).parent
OUT = ROOT / "assets" / "cover_options"
W, H = 1600, 2560
SUB = "From Bellman Equations to LLM Post-Training"
SANS, SERIF, MONO = "Avenir Next, Avenir, Helvetica", "Georgia", "Menlo, Courier"


def text(x, y, s, size, fill, font=SANS, weight="bold", anchor="start", spacing=0, extra=""):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{font}" font-size="{size}" font-weight="{weight}" '
            f'fill="{fill}" text-anchor="{anchor}" letter-spacing="{spacing}" {extra}>{s}</text>')


def rect(x, y, w, h, fill, extra=""):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{fill}" {extra}/>'


def mix(a: str, b: str, t: float) -> str:
    pa, pb = ([int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in (a, b))
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(pa, pb))


def convergence() -> list[str]:
    """Random letters that settle, row by row, into the title: learning, made visible."""
    rng = random.Random(11)
    word, paper, ink, red = "REINFORCEMENT", "#f3ede0", "#1b1a18", "#c8321f"
    rows, x0, dx, y0, dy = 15, 164, 106, 270, 108
    lock = [rng.uniform(0.12, 0.97) * (rows - 1) for _ in word]
    out = [rect(0, 0, W, H, paper)]
    for r in range(rows):
        for c, ch in enumerate(word):
            ok = r >= lock[c] or r == rows - 1
            glyph = ch if ok else rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ".replace(ch, ""))
            col = red if r == rows - 1 else ink if ok else mix(paper, ink, 0.3)
            out.append(text(x0 + c * dx, y0 + r * dy, glyph, 104, col, MONO, "bold" if ok else "normal", "middle"))
    y = y0 + rows * dy
    out += [text(118, y + 75, "LEARNING,", 168, ink, spacing=2), text(118, y + 245, "REVISITED", 168, ink, spacing=2),
            rect(122, y + 305, 1356, 5, ink), text(122, y + 385, SUB, 53, ink, weight="500")]
    return out


def orbit() -> list[str]:
    """The self-play trajectory from Chapter 9, never reaching its equilibrium."""
    P = np.load(ROOT / "experiments/data/games.npz")["rps_p"][:4600]
    x, y = P[:, 1] + P[:, 2] / 2, P[:, 2] * math.sqrt(3) / 2
    s = 1880
    X, Y = 800 + (x - 0.5) * s, 1010 - (y - math.sqrt(3) / 6) * s
    bg, cream, dark = "#e4572e", "#fff4e0", "#2a1410"
    out = [rect(0, 0, W, H, bg)]
    n = 46
    for i in range(n):
        a, b = i * len(X) // n, (i + 1) * len(X) // n + 1
        pts = " ".join(f"{u:.1f},{v:.1f}" for u, v in zip(X[a:b], Y[a:b]))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{cream}" stroke-width="{3 + 9 * i / n:.1f}" stroke-linejoin="round"/>')
    out += [f'<circle cx="800" cy="1010" r="34" fill="{dark}"/>', f'<circle cx="{X[-1]:.0f}" cy="{Y[-1]:.0f}" r="30" fill="{cream}"/>']
    out += [rect(0, 1850, W, 710, dark), text(110, 2040, "Reinforcement", 170, cream, weight="800"),
            text(110, 2205, "Learning, Revisited", 134, cream, weight="800"), text(114, 2360, SUB, 54, bg, weight="600")]
    return out


def value_field() -> list[str]:
    """Distance-to-goal tiles flowing around the title, which acts as a wall."""
    c, cols, rows = 100, 16, 26
    wall = {(r, k) for r in range(10, 17) for k in range(1, 13)}
    wall |= {(4, k) for k in range(5, 16)} | {(r, 5) for r in range(4, 8)} | {(21, k) for k in range(0, 10)} | {(r, 14) for r in range(18, 23)}
    goal = (1, 13)
    dist, q = {goal: 0}, deque([goal])
    while q:
        r, k = q.popleft()
        for n in ((r + 1, k), (r - 1, k), (r, k + 1), (r, k - 1)):
            if 0 <= n[0] < rows and 0 <= n[1] < cols and n not in wall and n not in dist:
                dist[n] = dist[(r, k)] + 1
                q.append(n)
    stops = ["#fff3b8", "#ffc857", "#f58549", "#c8385a", "#6a2c70", "#22223b"]
    top, dark = max(dist.values()), "#14142b"
    out = [rect(0, 0, W, H, dark)]
    for (r, k), d in dist.items():
        t = d / top * (len(stops) - 1)
        i = min(int(t), len(stops) - 2)
        out.append(rect(k * c + 3, r * c + 3, c - 6, c - 6, mix(stops[i], stops[i + 1], t - i), 'rx="8"'))
    cur, path = (24, 2), []
    while cur != goal:
        path.append(cur)
        cur = min(((cur[0] + a, cur[1] + b) for a, b in ((-1, 0), (0, 1), (0, -1), (1, 0))), key=lambda n: dist.get(n, 999))
    out += [f'<circle cx="{k * c + 50}" cy="{r * c + 50}" r="{24 if i == 0 else 10}" fill="#ffffff"/>' for i, (r, k) in enumerate(path)]
    out.append(f'<circle cx="{goal[1] * c + 50}" cy="{goal[0] * c + 50}" r="28" fill="{dark}"/>')
    out += [text(140, 1190, "Reinforcement", 138, "#ffffff", weight="800"), text(140, 1345, "Learning,", 138, "#ffffff", weight="800"),
            text(140, 1500, "Revisited", 138, "#ffffff", weight="800"), text(144, 1625, SUB, 47, "#ffc857", weight="600")]
    return out


FONT = {"A": "01110 10001 10001 11111 10001 10001 10001", "C": "01111 10000 10000 10000 10000 10000 01111",
        "D": "11110 10001 10001 10001 10001 10001 11110", "E": "11111 10000 10000 11110 10000 10000 11111",
        "F": "11111 10000 10000 11110 10000 10000 10000", "G": "01111 10000 10000 10011 10001 10001 01111",
        "I": "11111 00100 00100 00100 00100 00100 11111", "L": "10000 10000 10000 10000 10000 10000 11111",
        "M": "10001 11011 10101 10101 10001 10001 10001", "N": "10001 11001 10101 10011 10001 10001 10001",
        "O": "01110 10001 10001 10001 10001 10001 01110", "R": "11110 10001 10001 11110 10100 10010 10001",
        "S": "01111 10000 10000 01110 00001 00001 11110", "T": "11111 00100 00100 00100 00100 00100 00100",
        "V": "10001 10001 10001 10001 10001 01010 00100", "W": "10001 10001 10001 10101 10101 11011 10001",
        "P": "11110 10001 10001 11110 10000 10000 10000", "0": "01110 10001 10011 10101 11001 10001 01110",
        "1": "00100 01100 00100 00100 00100 00100 01110", "+": "00000 00100 00100 11111 00100 00100 00000",
        "X": "10001 10001 01010 00100 01010 10001 10001", "2": "01110 10001 00001 00110 01000 10000 11111",
        "6": "01110 10000 10000 11110 10001 10001 01110", " ": "00000 " * 7, "9": "01110 10001 10001 01111 00001 00001 01110",
        ".": "00000 00000 00000 00000 00000 01100 01100"}
BOT = ["......r.....", "......w.....", "..wwwwwwww..", "..wkkwwkkw..", "..wkcwwkcw..", "..wwwwwwww..", "..wwrrrrww..",
       "....wwww....", ".wwwwwwwwww.", "w.wwyyyyww.w", "w.wwyyyyww.w", "g.wwwwwwww.g", "...ww..ww...", "...ww..ww...", "..ggg..ggg.."]


def arcade() -> list[str]:
    """A title screen for the bot competition."""
    bg, pal = "#0d0b1e", dict(w="#e9e6f5", k="#0d0b1e", c="#4de3ff", r="#ff4d6d", y="#ffd23f", g="#8d86b5")
    out = [rect(0, 0, W, H, bg)]

    def pix(s, y, px, col, x=None):
        x = (W - (6 * len(s) - 1) * px) / 2 if x is None else x
        for i, ch in enumerate(s):
            for r, row in enumerate(FONT[ch].split()):
                out.extend(rect(x + (6 * i + k) * px, y + r * px, px + 0.5, px + 0.5, col) for k, v in enumerate(row) if v == "1")

    pix("REWARD", 150, 10, pal["r"], 120), pix("001000", 245, 10, pal["w"], 120)
    pix("GAMMA", 150, 10, pal["r"], 1190), pix("0.99", 245, 10, pal["w"], 1190)
    pix("REINFORCEMENT", 470, 18, pal["y"]), pix("LEARNING", 660, 28, pal["w"]), pix("REVISITED", 920, 18, pal["c"])
    s, x0, y0 = 46, 250, 1290
    for r, row in enumerate(BOT):
        out += [rect(x0 + k * s, y0 + r * s, s + 0.5, s + 0.5, pal[v]) for k, v in enumerate(row) if v != "."]
    ground = y0 + len(BOT) * s
    out += [rect(i * 80, ground, 80.5, 23, "#2f9e5b" if i % 2 else "#3fc373") for i in range(20)] + [rect(0, ground + 23, W, 60, "#1d5c3a")]
    ball = ["..ww..", ".wkww.", "wwwwkw", "wkwwww", ".wwkw.", "..ww.."]
    for r, row in enumerate(ball):
        out += [rect(1140 + k * 30, 1500 + r * 30, 30.5, 30.5, pal[v]) for k, v in enumerate(row) if v != "."]
    out += [rect(880 + 58 * i, ground - 70 - 62 * i, 24, 24, pal["g"]) for i in range(5)]
    pix("+1", 1370, 16, pal["y"], 1160)
    pix("INSERT REWARD", 2180, 13, pal["w"])
    out.append(text(800, 2420, SUB, 52, pal["g"], MONO, "normal", "middle"))
    return out


def bandit() -> list[str]:
    """The one-armed bandit: the oldest problem in the book."""
    bg, red, dark, cream, gold, teal = "#f2c14e", "#d1383d", "#2b2024", "#fff6e3", "#e09f1f", "#1f6f78"
    out = [rect(0, 0, W, H, bg)]
    for i in range(24):
        a, b = math.radians(i * 15), math.radians(i * 15 + 7.5)
        out.append(f'<path d="M760 800 L{760 + 2600 * math.cos(a):.0f} {800 + 2600 * math.sin(a):.0f} L{760 + 2600 * math.cos(b):.0f} {800 + 2600 * math.sin(b):.0f} Z" fill="#f7d070"/>')
    out += [rect(1240, 700, 110, 60, dark, 'rx="14"'), rect(1310, 400, 40, 350, dark, 'rx="20"'), f'<circle cx="1330" cy="380" r="82" fill="{red}"/>',
            f'<circle cx="1304" cy="352" r="22" fill="{cream}" opacity="0.7"/>',
            f'<path d="M260 480 Q260 180 760 180 Q1260 180 1260 480 L1260 1440 L260 1440 Z" fill="{red}"/>',
            rect(200, 1400, 1120, 130, dark, 'rx="24"'), rect(330, 560, 860, 440, dark, 'rx="36"'),
            text(760, 440, "EXPLORE", 128, cream, weight="900", anchor="middle", spacing=14)]
    for i, (g, col) in enumerate((("π", teal), ("Q", red), ("π", teal))):
        x = 365 + i * 270
        out += [rect(x, 595, 250, 370, cream, 'rx="18"'), text(x + 125, 860, g, 270, col, SERIF, "bold", "middle"),
                rect(x, 595, 250, 40, "#d9ccb0", 'rx="18"'), rect(x, 925, 250, 40, "#d9ccb0", 'rx="18"')]
    out += [rect(330, 772, 860, 8, gold), rect(530, 1130, 460, 170, dark, 'rx="30"'), text(760, 1090, "OR EXPLOIT", 62, cream, weight="800", anchor="middle", spacing=8)]
    for i, (x, y) in enumerate(((610, 1262), (700, 1240), (790, 1264), (880, 1246), (655, 1360), (850, 1375))):
        out += [f'<circle cx="{x}" cy="{y}" r="50" fill="{gold}"/>', f'<circle cx="{x}" cy="{y}" r="36" fill="{bg}"/>', text(x, y + 19, "r", 56, dark, SERIF, "bold", "middle")]
    out += [rect(0, 1720, W, 840, dark), text(800, 1935, "Reinforcement", 176, cream, weight="900", anchor="middle"),
            text(800, 2110, "Learning, Revisited", 136, cream, weight="900", anchor="middle"), text(800, 2280, SUB, 54, bg, weight="600", anchor="middle")]
    return out


OPTIONS = {"1_convergence": convergence, "2_orbit": orbit, "3_value_field": value_field, "4_arcade": arcade, "5_bandit": bandit}


def write(name: str, png: Path) -> None:
    svg = png.with_suffix(".svg")
    svg.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">' + "\n".join(OPTIONS[name]()) + "</svg>")
    subprocess.run(["rsvg-convert", "-w", str(W), "-h", str(H), str(svg), "-o", str(png)], check=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    w, h, g = 400, 640, 30
    sheet = Image.new("RGB", (len(OPTIONS) * (w + g) + g, 2 * (h + g) + g), "#8a8a8a")
    for i, name in enumerate(OPTIONS):
        write(name, OUT / f"{name}.png")
        with Image.open(OUT / f"{name}.png") as im:
            small = im.convert("RGB").resize((w, h), Image.LANCZOS)
        sheet.paste(small, (g + i * (w + g), g))
        sheet.paste(small.convert("L").convert("RGB"), (g + i * (w + g), 2 * g + h))  # as on e-ink
    sheet.save(OUT / "overview.png")


if __name__ == "__main__":
    main()
