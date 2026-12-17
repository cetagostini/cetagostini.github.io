#!/usr/bin/env python3
"""Write the diary figures as hand-built SVGs in the site palette."""

import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "diary/assets/pfn-river"

BG, SURFACE, LINE = "#FDF6ED", "#FFFFFF", "#E6DFD2"
GREEN, GREEN_SOFT, BROWN = "#778873", "#A1BC98", "#DCCFC0"
GREEN_STRONG, INK, INK_MUTED, BROWN_STRONG = "#4F6B4A", "#2B2A26", "#6B665C", "#6B5A48"

STYLE = f"""<style>
    text{{font:15px Inter,Helvetica,Arial,sans-serif;fill:{INK}}}
    .h{{font:600 17px Manrope,Inter,Helvetica,Arial,sans-serif;fill:{BROWN_STRONG}}}
    .t{{font:600 15px Manrope,Inter,Helvetica,Arial,sans-serif;fill:{INK}}}
    .k{{font:600 12px Manrope,Inter,Helvetica,Arial,sans-serif;fill:{GREEN_STRONG};letter-spacing:.08em}}
    .sub{{font-size:13px;fill:{INK_MUTED}}}
    .s{{font-size:13px}}
    .c{{text-anchor:middle}}
    .e{{text-anchor:end}}
  </style>"""

MARKERS = f"""<defs>
    <marker id="a" orient="auto-start-reverse" refX="7" refY="5" markerWidth="10" markerHeight="10" markerUnits="userSpaceOnUse">
      <path d="M1.5 1.5 7.5 5 1.5 8.5" fill="none" stroke="{GREEN}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>
    </marker>
    <marker id="aw" orient="auto-start-reverse" refX="7" refY="5" markerWidth="10" markerHeight="10" markerUnits="userSpaceOnUse">
      <path d="M1.5 1.5 7.5 5 1.5 8.5" fill="none" stroke="{BROWN_STRONG}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>
    </marker>
  </defs>"""


def svg(name, width, height, title, desc, body):
    """Wrap figure content with its accessible name, palette and paper."""
    text = "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        f'  <title id="title">{title}</title>',
        f'  <desc id="desc">{desc}</desc>',
        f"  {STYLE}",
        f"  {MARKERS}",
        f'  <path fill="{BG}" d="M0 0H{width}V{height}H0Z"/>',
        *(f"  {line}" for line in body),
        "</svg>",
        "",
    ])
    (OUT / f"{name}.svg").write_text(text)


def box(x, y, w, h, fill=SURFACE, stroke=LINE, dash=None):
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" stroke="{stroke}" stroke-width="1.4"{extra}/>'


def arrow(d, colour=GREEN, width=1.8, dash=None, marker="a", start=False):
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    head = f' marker-start="url(#{marker})"' if start else ""
    return (f'<path d="{d}" fill="none" stroke="{colour}" stroke-width="{width}" '
            f'stroke-linecap="round"{extra}{head} marker-end="url(#{marker})"/>')


STEADY_SEARCH = 2


def two_stories():
    """Two decompositions that share one total and disagree on the credit."""
    weeks = 52
    rng = random.Random(2026)
    peaks = ((8, 38), (20, 30), (33, 42), (45, 34))
    base = [60 + 6 * math.sin(math.tau * t / weeks) + 2 * math.sin(math.tau * t / 7.3) for t in range(weeks)]
    lift = [sum(a * math.exp(-0.5 * ((t - c) / 1.6) ** 2) for c, a in peaks) for t in range(weeks)]
    total = [b + STEADY_SEARCH + d for b, d in zip(base, lift)]
    observed = [v + rng.gauss(0, 2.2) for v in total]
    stories = (("Story A", "Paid search drove the peaks", 0.8), ("Story B", "The promotion drove the peaks", 0.15))
    width, height, top, bottom, ymax = 840, 384, 110, 300, 125
    body = []
    legend = ((BROWN, "Baseline"), (GREEN, "Paid search"), (GREEN_SOFT, "Promotion"))
    x = 40
    for colour, label in legend:
        body.append(f'<rect x="{x}" y="28" width="14" height="14" rx="3" fill="{colour}"/>')
        body.append(f'<text class="s" x="{x + 22}" y="40">{label}</text>')
        x += 22 + 9 * len(label) + 28
    body.append(f'<circle cx="{x + 7}" cy="35" r="3" fill="{INK}" opacity=".7"/>')
    body.append(f'<text class="s" x="{x + 18}" y="40">Observed weekly sales</text>')
    for panel, (name, caption, search_share) in enumerate(stories):
        x0, w = 40 + panel * 410, 360

        def px(t):
            return x0 + t / (weeks - 1) * w

        def py(v):
            return bottom - v / ymax * (bottom - top)

        search = [STEADY_SEARCH + search_share * d for d in lift]
        layers = (base, [b + s for b, s in zip(base, search)], total)
        lower = [0.0] * weeks
        for colour, upper in zip((BROWN, GREEN, GREEN_SOFT), layers):
            points = [f"{px(t):.1f} {py(upper[t]):.1f}" for t in range(weeks)]
            points += [f"{px(t):.1f} {py(lower[t]):.1f}" for t in reversed(range(weeks))]
            body.append(f'<path d="M{" L".join(points)}Z" fill="{colour}"/>')
            lower = upper
        body += [f'<circle cx="{px(t):.1f}" cy="{py(v):.1f}" r="2.4" fill="{INK}" opacity=".7"/>'
                 for t, v in enumerate(observed)]
        body.append(f'<path d="M{x0} {bottom}H{x0 + w}" stroke="{LINE}" stroke-width="1.4"/>')
        body.append(f'<text class="h" x="{x0}" y="78">{name}</text>')
        body.append(f'<text class="sub" x="{x0}" y="97">{caption}</text>')
        credit = sum(search) / (sum(lift) + STEADY_SEARCH * weeks)
        body.append(f'<text class="sub" x="{x0}" y="324">Weeks</text>')
        body.append(f'<text class="t" x="{x0}" y="356">Paid search gets {credit:.0%} of the marketing credit</text>')
    svg("two-stories", width, height,
        "Same sales, two stories",
        "Two stacked decompositions of the same 52 weeks of sales. Both reach the same total and fit the observed points. "
        "In story A paid search gets most of the marketing credit; in story B the promotion does.",
        body)


def pfn_loop():
    """Training once on simulated worlds, then inference with frozen weights."""
    body = [
        '<text class="k" x="30" y="40">TRAINING · ONCE</text>',
        box(30, 58, 180, 112),
        '<text class="t" x="48" y="90">Prior</text>',
        '<text class="sub" x="48" y="114">which inputs matter</text>',
        '<text class="sub" x="48" y="133">carryover, saturation</text>',
        '<text class="sub" x="48" y="152">trends, noise</text>',
        box(262, 70, 180, 112, fill=BG), box(256, 64, 180, 112, fill=BG),
        box(250, 58, 180, 112),
        '<text class="t" x="268" y="90">Simulator</text>',
        '<text class="sub" x="268" y="114">draws one world</text>',
        '<text class="sub" x="268" y="133">and keeps its truth:</text>',
        '<text class="sub" x="268" y="152">graph, contributions</text>',
        box(486, 58, 160, 112, fill=SURFACE, stroke=GREEN),
        '<text class="t" x="504" y="90">Network</text>',
        '<text class="sub" x="504" y="114">reads the observed</text>',
        '<text class="sub" x="504" y="133">part, predicts the</text>',
        '<text class="sub" x="504" y="152">hidden part</text>',
        box(690, 58, 130, 112),
        '<text class="t" x="708" y="90">Loss</text>',
        '<text class="sub" x="708" y="114">score against</text>',
        '<text class="sub" x="708" y="133">the known truth</text>',
        arrow("M214 114H244"), arrow("M450 114H480"), arrow("M650 114H684"),
        arrow("M755 174C755 222 600 222 572 176"),
        '<text class="sub c" x="664" y="232">update weights, draw a new world, repeat</text>',
        f'<path d="M30 262H820" stroke="{LINE}" stroke-width="1.2"/>',
        '<text class="k" x="30" y="300">INFERENCE · EVERY NEW DATASET</text>',
        box(250, 318, 180, 96),
        '<text class="t" x="268" y="350">Your data</text>',
        '<text class="sub" x="268" y="374">weekly sales, media</text>',
        '<text class="sub" x="268" y="393">and controls</text>',
        box(486, 318, 160, 96, fill=SURFACE, stroke=GREEN),
        '<text class="t" x="504" y="350">Same network</text>',
        '<text class="sub" x="504" y="374">weights frozen,</text>',
        '<text class="sub" x="504" y="393">nothing refits</text>',
        box(690, 318, 130, 96, fill=BROWN, stroke=BROWN),
        '<text class="t" x="708" y="350">Draws</text>',
        f'<text class="sub" x="708" y="374" style="fill:{INK}">approximate</text>',
        f'<text class="sub" x="708" y="393" style="fill:{INK}">posterior</text>',
        arrow("M434 366H480"), arrow("M650 366H684"),
        arrow("M500 176V312", colour=INK_MUTED, dash="5 5", width=1.4),
        '<text class="sub" x="512" y="286">same weights</text>',
    ]
    svg("pfn-loop", 850, 440,
        "How a prior-data fitted network works",
        "Training happens once: a prior defines possible worlds, a simulator draws one world with known truth, the network "
        "predicts the hidden part, and the loss updates the weights before a new world is drawn. At inference the same "
        "network reads a new dataset with frozen weights and returns approximate posterior draws.",
        body)


def timeline():
    """The turns that shaped the research, from the July sketch to the release."""
    entries = (
        ("JUL", "start", "A public sketch",
         "Train one network on simulated marketing worlds, then reuse it on new data."),
        ("JUL", "broke", "Forecasts fine, credit wrong",
         "The first prototype predicted sales well and split them across channels poorly."),
        ("JUL", "kept", "Freeze the worlds",
         "Simulating on the fly hid failures. Saved worlds with known truth made them traceable."),
        ("AUG", "detour", "A detour through Bayesian graphs",
         "Data often points to a class of graphs, and the prior over graphs moves the answer."),
        ("SEP", "detour", "One network per kind of world?",
         "Channel count does not reveal causal structure. One shared encoder stayed."),
        ("SEP", "broke", "Condition on the graph",
         "The first graph-conditioned decoder lost to the joint one. The idea stayed anyway."),
        ("OCT", "broke", "Fix the units, break calibration",
         "Flat controls slid into the baseline, and their intervals stopped covering the truth."),
        ("OCT", "kept", "Four scorecards, not one",
         "Forecast, decomposition, calibration and graph recovery are now scored apart."),
        ("NOV", "release", "River 1.0 research preview",
         "Transformer encoder, graph router and a graph-conditioned flow decoder."),
    )
    top, step, width = 104, 66, 780
    height = top + step * len(entries) - 10
    marks = {
        "start": f'fill="{BG}" stroke="{GREEN_STRONG}" stroke-width="2.4"',
        "kept": f'fill="{GREEN}" stroke="{GREEN}" stroke-width="2"',
        "detour": f'fill="{BG}" stroke="{INK_MUTED}" stroke-width="1.8" stroke-dasharray="3 3"',
        "broke": f'fill="{BROWN_STRONG}" stroke="{BROWN_STRONG}" stroke-width="2"',
        "release": f'fill="{BROWN}" stroke="{GREEN_STRONG}" stroke-width="2.6"',
    }
    body = []
    x = 30
    for kind, label in (("kept", "Kept"), ("broke", "Broke something"), ("detour", "Tried, then turned back")):
        body.append(f'<circle cx="{x + 7}" cy="36" r="6" {marks[kind]}/>')
        body.append(f'<text class="s" x="{x + 20}" y="41">{label}</text>')
        x += 20 + 8 * len(label) + 34
    body.append(f'<path d="M118 {top - 22}V{top + step * (len(entries) - 1)}" stroke="{LINE}" stroke-width="2"/>')
    previous = None
    for i, (month, kind, title, line) in enumerate(entries):
        y = top + i * step
        if month != previous:
            body.append(f'<text class="k" x="30" y="{y + 5}">{month}</text>')
            previous = month
        radius = 9 if kind == "release" else 7
        body.append(f'<circle cx="118" cy="{y}" r="{radius}" {marks[kind]}/>')
        body.append(f'<text class="t" x="148" y="{y + 5}">{title}</text>')
        body.append(f'<text class="sub" x="148" y="{y + 26}">{line}</text>')
    svg("timeline", width, height,
        "From a public sketch to River 1.0",
        "A vertical timeline from July to November 2026 with nine turns: a public sketch, a prototype that forecast well "
        "but assigned credit poorly, saved simulated worlds, a detour through Bayesian graph inference, a return to one "
        "shared encoder, a graph-conditioned decoder that first lost to the joint one, a units fix that broke calibration, "
        "four separate scorecards, and the River 1.0 research preview.",
        body)


def node(x, y, label, fill=SURFACE, stroke=GREEN, dash=None, colour=INK):
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    return [f'<circle cx="{x}" cy="{y}" r="40" fill="{fill}" stroke="{stroke}" stroke-width="2.6"{extra}/>',
            f'<text class="s c" x="{x}" y="{y + 5}" style="fill:{colour}">{label}</text>']


def hidden_driver():
    """A missing promotion keeps the forecast and moves its credit to search."""
    body = []
    for x0, title, line in ((40, "What the simulator did", "Both inputs push sales up"),
                            (450, "What the model sees", "The promotion is not in the data")):
        body.append(f'<text class="h" x="{x0}" y="44">{title}</text>')
        body.append(f'<text class="sub" x="{x0}" y="66">{line}</text>')
    body += node(120, 140, "Promotion")
    body += node(120, 280, "Search")
    body += node(330, 210, "Sales", fill=BROWN, stroke=GREEN_STRONG)
    body += [arrow("M160 154Q240 168 286 196"), arrow("M160 266Q240 252 286 226"),
             arrow("M120 184V234", colour=INK_MUTED, dash="5 5", width=1.4),
             '<text class="sub" x="134" y="214">same weeks</text>']
    body += node(530, 140, "Promotion", fill=BG, stroke=INK_MUTED, dash="6 5", colour=INK_MUTED)
    body += node(530, 280, "Search")
    body += node(740, 210, "Sales", fill=BROWN, stroke=GREEN_STRONG)
    body += [arrow("M570 266Q650 252 696 226", colour=BROWN_STRONG, width=4.4, marker="aw"),
             f'<text class="s" x="604" y="306" style="fill:{BROWN_STRONG}">takes the promotion\'s credit</text>',
             f'<path d="M410 90V330" stroke="{LINE}" stroke-width="1.2"/>']
    svg("hidden-driver", 840, 340,
        "A hidden driver steals the credit",
        "Left: in the simulator a promotion and paid search run in the same weeks and both raise sales. Right: the "
        "promotion is missing from the model's inputs, so the arrow from search to sales grows and absorbs its effect.",
        body)


def river():
    """River's encoder, router and graph-conditioned decoder."""
    rng = random.Random(1216)
    body = ['<text class="t" x="40" y="58">Weekly data</text>',
            '<text class="sub" x="40" y="78">inputs × weeks</text>']
    x0, y0, cell, gap = 40, 96, 18, 3
    for row in range(5):
        for col in range(8):
            x, y = x0 + col * (cell + gap), y0 + row * (cell + gap)
            if row == 0 and col >= 5:
                body.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" rx="3" fill="{BG}" '
                            f'stroke="{GREEN_STRONG}" stroke-width="1.2" stroke-dasharray="3 2"/>')
            else:
                colour, opacity = (GREEN_STRONG, 0.9) if row == 0 else (GREEN, rng.uniform(0.25, 0.85))
                body.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" rx="3" fill="{colour}" opacity="{opacity:.2f}"/>')
    right, bottom = x0 + 8 * (cell + gap) - gap, y0 + 5 * (cell + gap) - gap
    body += [arrow(f"M{x0} {bottom + 16}H{right}", start=True),
             arrow(f"M{x0 - 16} {y0}V{bottom}", start=True),
             f'<text class="sub" x="{x0}" y="{bottom + 40}">attention across weeks</text>',
             f'<text class="sub" x="{x0}" y="{bottom + 58}">and across inputs</text>',
             f'<text class="sub" x="{x0}" y="{bottom + 82}">top row: sales,</text>',
             f'<text class="sub" x="{x0}" y="{bottom + 100}">dashed weeks to estimate</text>']
    mid = 149
    body += [box(250, 86, 112, 126, stroke=GREEN),
             '<text class="t c" x="306" y="128">Encoder</text>',
             '<text class="sub c" x="306" y="152">transformer</text>',
             '<text class="sub c" x="306" y="171">4 blocks</text>',
             '<text class="sub c" x="306" y="190">8 heads</text>',
             arrow(f"M{right + 12} {mid}H244"),
             box(398, 86, 104, 126, stroke=GREEN),
             '<text class="t c" x="450" y="128">Router</text>',
             '<text class="sub c" x="450" y="152">samples a</text>',
             '<text class="sub c" x="450" y="171">graph of</text>',
             '<text class="sub c" x="450" y="190">direct effects</text>',
             arrow(f"M366 {mid}H392")]
    graphs = ((1, 1, 0), (1, 0, 1), (1, 1, 1))
    for i, edges in enumerate(graphs):
        c = 76 + i * 73
        body.append(f'<text class="k c" x="620" y="{c - 15}">G{i + 1}</text>')
        body.append(arrow(f"M506 {mid}Q520 {c} 552 {c}", width=1.3))
        for j, on in enumerate(edges):
            yy = c - 18 + 18 * j
            body.append(f'<circle cx="566" cy="{yy}" r="5" fill="{GREEN}"/>')
            style = f'stroke="{GREEN_STRONG}" stroke-width="1.8"' if on else \
                f'stroke="{INK_MUTED}" stroke-width="1.2" stroke-dasharray="3 3" opacity=".55"'
            body.append(f'<path d="M572 {yy}L{612} {c}" {style}/>')
        body.append(f'<circle cx="620" cy="{c}" r="8" fill="{BROWN}" stroke="{GREEN_STRONG}" stroke-width="1.8"/>')
        body.append(arrow(f"M632 {c}Q650 {c} 666 {mid}", width=1.3))
    body += [box(672, 86, 116, 126, stroke=GREEN),
             '<text class="t c" x="730" y="124">Flow decoder</text>',
             '<text class="sub c" x="730" y="148">conditioned on</text>',
             '<text class="sub c" x="730" y="167">the graph:</text>',
             '<text class="sub c" x="730" y="186">noise → draws</text>',
             arrow(f"M792 {mid}H812")]
    bar_x, bar_w, base_y = 820, 40, 212
    for height, colour, y_top in ((58, BROWN, base_y - 58), (36, GREEN, base_y - 94), (22, GREEN_SOFT, base_y - 116)):
        body.append(f'<rect x="{bar_x}" y="{y_top}" width="{bar_w}" height="{height}" fill="{colour}"/>')
    for dy in (-8, -3, 4, 9):
        body.append(f'<path d="M{bar_x - 4} {base_y - 116 + dy}H{bar_x + bar_w + 4}" stroke="{INK}" stroke-width="1" opacity=".45"/>')
    body += ['<text class="sub c" x="840" y="236">contributions,</text>',
             '<text class="sub c" x="840" y="255">over many graphs</text>',
             box(398, 292, 104, 46, fill=BG, stroke=GREEN_STRONG, dash="5 4"),
             '<text class="s c" x="450" y="313">or supply</text>',
             '<text class="s c" x="450" y="331">a graph</text>',
             arrow("M506 315C620 315 700 290 724 218", dash="6 5"),
             '<text class="sub" x="560" y="336">skips discovery, still estimates contributions</text>',
             f'<path d="M40 372H880" stroke="{LINE}" stroke-width="1.2"/>',
             '<text class="sub" x="40" y="400">Trained once on 196,000 simulated worlds from 50 prior combinations · '
             '2.4M parameters · 12 hours on one H100</text>']
    svg("river-architecture", 900, 420,
        "River's architecture",
        "A grid of weekly inputs, with sales known for some weeks, enters a transformer encoder that attends across weeks "
        "and across inputs. A router samples graphs of direct effects, such as three different graphs, and a "
        "graph-conditioned flow decoder turns noise into contribution draws for each. An analyst can also supply a graph "
        "and skip the router. River was trained once on 196,000 simulated worlds and has 2.4 million parameters.",
        body)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    two_stories()
    pfn_loop()
    timeline()
    hidden_driver()
    river()


if __name__ == "__main__":
    main()
