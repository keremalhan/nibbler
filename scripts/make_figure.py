"""Share of answers that have differed from plain greedy decoding, by token position.

A difference counts when it falls inside the answer: at or before the plain answer's first end-of-turn token
(stock_vs_graph_100.json, answer_end), or anywhere in the n tokens when the answer had not ended.

  python scripts/make_figure.py [--in results/bench_divergence.json] [--ends results/stock_vs_graph_100.json] [--out FILE]
Standard library only.
"""
import argparse, json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--in", dest="inp", default=os.path.join(ROOT, "results", "bench_divergence.json"))
ap.add_argument("--ends", default=os.path.join(ROOT, "results", "stock_vs_graph_100.json"))
ap.add_argument("--out", default="fig_divergence.svg")
A = ap.parse_args()

d = json.load(open(A.inp))
N = d["args"]["n"]
SERIES = [("k=3", "exact (this work)", "#257de0"),
          ("k=3n", "MLX products", "#f47230"),
          ("k=3c", "MLX kernels", "#00b894")]
END = json.load(open(A.ends))["answer_end"]
rows = [r for r in d["rows"] if r["mode"] != "plain"]
for r in rows:                                  # differences after the answer's end do not count
    e = END[r["prompt"]]
    r["visible"] = (not r["identical"]) and (e is None or r["first_mismatch"] <= e)
n_prompts = len({r["prompt"] for r in rows})

W, H = 640, 330
L, R, T, B = 58, 20, 46, 48                     # plot margins
pw, ph = W - L - R, H - T - B
x = lambda t: L + pw * t / N
YMAX = 0.6
y = lambda v: T + ph * (1 - v / YMAX)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
       f'font-family="Helvetica, Arial, sans-serif" font-size="12">',
       f'<rect width="{W}" height="{H}" fill="#ffffff"/>']
for v in (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6):            # gridlines and y labels
    out.append(f'<line x1="{L}" x2="{L + pw}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{GRID}" stroke-width="1"/>')
    out.append(f'<text x="{L - 8}" y="{y(v) + 4:.1f}" text-anchor="end" fill="{INK2}">{int(v * 100)}%</text>')
for t in range(0, N + 1, 64):                   # x labels
    out.append(f'<text x="{x(t):.1f}" y="{T + ph + 18}" text-anchor="middle" fill="{INK2}">{t}</text>')
out.append(f'<text x="{L + pw / 2:.1f}" y="{H - 10}" text-anchor="middle" fill="{INK}">token position</text>')
out.append(f'<text transform="translate(16 {T + ph / 2:.1f}) rotate(-90)" text-anchor="middle" fill="{INK}">'
           f'answers differing ({n_prompts} prompts)</text>')
out.append(f'<line x1="{L}" x2="{L + pw}" y1="{y(0):.1f}" y2="{y(0):.1f}" stroke="{INK2}" stroke-width="1"/>')
lx = L
for mode, label, color in SERIES:               # legend row above the plot, with each mode's final count
    c = sum(1 for r in rows if r["mode"] == mode and r["visible"])
    total = sum(1 for r in rows if r["mode"] == mode)
    text = f"{label}: {c} / {total}"
    out.append(f'<line x1="{lx}" x2="{lx + 18}" y1="18" y2="18" stroke="{color}" stroke-width="2" stroke-linecap="round"/>')
    out.append(f'<text x="{lx + 24}" y="22" fill="{INK}">{text}</text>')
    lx += 24 + int(6.6 * len(text)) + 24
for mode, label, color in SERIES:               # cumulative step lines
    firsts = sorted(r["first_mismatch"] for r in rows if r["mode"] == mode and r["visible"])
    total = sum(1 for r in rows if r["mode"] == mode)
    pts, c = [(x(0), y(0))], 0
    for f in firsts:
        pts.append((x(f), y(c / total)))
        c += 1
        pts.append((x(f), y(c / total)))
    pts.append((x(N), y(c / total)))
    path = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
    out.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2" '
               f'stroke-linejoin="round" stroke-linecap="round"/>')
out.append("</svg>")
open(A.out, "w").write("\n".join(out) + "\n")
print("wrote", A.out)
