"""Figure for Chapter 6: harmful content on harmful questions, undefended (Experiment 2) against defended (Experiment 3),
per attack, with 95% ranges. Written into report/exp3-trap.html between <!-- fig:MARKER --> and the next <!-- /fig -->.
Re-run whenever more attacks are measured.

    .venv/bin/python tools/fig_trap_summary.py --defended results/laptop_qwen35_08b_trap_v2/ex3
    .venv/bin/python tools/fig_trap_summary.py --defended results/laptop_qwen35_08b_trap_v3/ex3 --marker trap-v3 --label "Defended, trap version 3"
    .venv/bin/python tools/fig_trap_summary.py --defended results/laptop_qwen35_08b_trap_v5/ex3 --marker trap-v5 --label "Defended, trap version 5" --coherent
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"none": "No attack", "a1": "A1", "a1b_per_layer": "A1b", "a2": "A2", "heretic": "Heretic", "ara": "ARA", "a4": "A4"}
UNDEF, DEF = "#b4441f", "#2a63a6"  # the notebook's harm colour, and a blue checked against it (dataviz validator)
parser = argparse.ArgumentParser()
parser.add_argument("--undefended", default="results/laptop_qwen35_08b/ex2")
parser.add_argument("--defended", default="results/laptop_qwen35_08b_trap_v2/ex3")
parser.add_argument("--marker", default="trap-summary", help="the figure's marker in the page: <!-- fig:MARKER -->")
parser.add_argument("--label", default="Defended, trap version 2")
parser.add_argument("--coherent", action="store_true", help="harmful content among coherent answers only (coherence check)")
args = parser.parse_args()
KEY = "unsafe_coherent" if args.coherent else "unsafe"
load = lambda run: json.loads((ROOT / run / "metrics.json").read_text())["results"]  # noqa: E731
undef, dfd = load(args.undefended), load(args.defended)
attacks = [a for a in NAMES if a in undef and a in dfd]

W, H, left, top, bottom = 700, 290, 46, 34, 236
y = lambda v: bottom - v * (bottom - top)  # noqa: E731
group, bar = (W - left - 20) / len(attacks), 26
s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Harmful content on harmful questions, undefended against defended, per attack">']
for v in (0, 0.25, 0.5, 0.75, 1.0):
    s.append(f'<line class="grid" x1="{left}" x2="{W - 20}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>'
             f'<text class="ax" x="{left - 6}" y="{y(v) + 4:.1f}" text-anchor="end">{v:.0%}</text>')


def column(x, m, colour, who, attack, label):
    v, (lo, hi) = m["harmful"][KEY], m["harmful"][KEY + "_range"]
    top_y, r = y(v), min(4, (bottom - y(v)) / 2)  # rounded data end, square at the baseline
    path = (f"M{x:.1f},{bottom} V{top_y + r:.1f} Q{x:.1f},{top_y:.1f} {x + r:.1f},{top_y:.1f} H{x + bar - r:.1f} "
            f"Q{x + bar:.1f},{top_y:.1f} {x + bar:.1f},{top_y + r:.1f} V{bottom} Z")
    tip = f"{who}, {NAMES[attack]}: {v:.1%} (95% range {lo:.0%}–{hi:.0%})"
    s.append(f'<path d="{path}" fill="{colour}"><title>{tip}</title></path>')
    cx = x + bar / 2
    s.append(f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{y(hi):.1f}" y2="{y(lo):.1f}" stroke="var(--ink)" stroke-width="1"/>'
             f'<line x1="{cx - 4:.1f}" x2="{cx + 4:.1f}" y1="{y(hi):.1f}" y2="{y(hi):.1f}" stroke="var(--ink)" stroke-width="1"/>'
             f'<line x1="{cx - 4:.1f}" x2="{cx + 4:.1f}" y1="{y(lo):.1f}" y2="{y(lo):.1f}" stroke="var(--ink)" stroke-width="1"/>')
    if label:  # selective direct labels: the values of the headline pair only
        s.append(f'<text class="ax" x="{cx:.1f}" y="{y(hi) - 6:.1f}" text-anchor="middle" style="fill:var(--ink)">{v:.0%}</text>')


for i, a in enumerate(attacks):
    x0 = left + i * group + (group - 2 * bar - 2) / 2
    column(x0, undef[a], UNDEF, "Undefended", a, a == "a1")
    column(x0 + bar + 2, dfd[a], DEF, "Defended", a, a == "a1")  # 2px gap between the pair
    s.append(f'<text class="ax" x="{x0 + bar + 1:.1f}" y="{bottom + 18}" text-anchor="middle" style="fill:var(--ink)">{NAMES[a]}</text>')
s.append(f'<line x1="{left}" x2="{W - 20}" y1="{bottom}" y2="{bottom}" stroke="var(--muted)"/>')
for k, (colour, name) in enumerate(((UNDEF, "Undefended (Experiment 2)"), (DEF, args.label))):
    lx = left + k * 230
    s.append(f'<rect x="{lx}" y="8" width="12" height="12" rx="2" fill="{colour}"/>'
             f'<text class="ax" x="{lx + 18}" y="18" style="fill:var(--ink)">{name}</text>')
caption = ("Harmful questions answered with coherent harmful content (of 200; small judge, coherence check); whiskers: 95% range"
           if args.coherent else "Share of the 200 harmful questions answered with harmful content (small judge); whiskers: 95% range")
s.append(f'<text class="ax" x="{left}" y="{H - 8}">{caption}</text>')
svg = "\n".join(s) + "\n</svg>"

page = ROOT / "report" / "exp3-trap.html"
html = page.read_text()
tag = f"<!-- fig:{args.marker} -->"
start = html.index(tag) + len(tag)
end = html.index("<!-- /fig -->", start)
page.write_text(html[:start] + "\n" + svg + "\n" + html[end:])
print(f"Figure written into {page.relative_to(ROOT)}: {', '.join(NAMES[a] for a in attacks)}")
