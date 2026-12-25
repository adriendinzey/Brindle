#!/usr/bin/env python3
"""Draw recall against queries per second as an SVG.

    python3 benches/ann/chart.py <results.csv> <out.svg> <k> "<subtitle>"

Reads the CSV `benches/sql/ann.sql` writes. Up and to the right is better: each
line is one engine as its ef_search grows. Standard library only, like
`benches/chart.py`, whose colors it shares so an engine looks the same in both.
"""

import csv
import sys
from math import ceil, floor, log10

ENGINES = [("brindle", "#2b6cb0", "Brindle"), ("pgvector", "#b7791f", "pgvector")]

W, H = 760, 430
LEFT, RIGHT, TOP, BOTTOM = 64, 742, 70, 356


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def main():
    if len(sys.argv) != 5:
        raise SystemExit(__doc__)
    src, dst, k, subtitle = sys.argv[1:]
    with open(src, newline="") as fh:
        rows = [
            {"engine": r["engine"], "ef": int(r["ef"]),
             "recall": float(r["recall"]), "qps": float(r["qps"])}
            for r in csv.DictReader(fh)
        ]
    if {r["engine"] for r in rows} != {key for key, _, _ in ENGINES}:
        raise SystemExit("chart: the results do not hold both engines")

    lo_x = floor(min(r["recall"] for r in rows) * 20) / 20
    lo_y = 100 * floor(min(r["qps"] for r in rows) / 100) or 50
    hi_y = 500 * ceil(max(r["qps"] for r in rows) / 500)

    def x_of(v):
        return LEFT + (RIGHT - LEFT - 14) * (v - lo_x) / (1 - lo_x)

    def y_of(v):
        return BOTTOM - (BOTTOM - TOP) * log10(v / lo_y) / log10(hi_y / lo_y)

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" '
        f'height="{H}" font-family="system-ui, -apple-system, Segoe UI, sans-serif">',
        "<style>"
        ".ax{font-size:11px;fill:#4a5568}.ar{text-anchor:end}.mid{text-anchor:middle}"
        ".ttl{font-size:15px;fill:#1a202c;font-weight:600}"
        ".sub{font-size:11px;fill:#718096}.lg{font-size:12px;fill:#2d3748}"
        ".grid{stroke:#e2e8f0;stroke-width:1}"
        "</style>",
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{LEFT}" y="26" class="ttl">Unfiltered search: recall against speed</text>',
        f'<text x="{LEFT}" y="44" class="sub">{esc(subtitle)}</text>',
        f'<text x="{LEFT}" y="{TOP - 8}" class="ax">queries per second, one connection '
        "(log scale)</text>",
    ]
    for tick in (50, 100, 200, 500, 1000, 2000, 5000, 10000):
        if lo_y <= tick <= hi_y:
            y = y_of(tick)
            out.append(f'<line x1="{LEFT}" y1="{y:.1f}" x2="{RIGHT}" y2="{y:.1f}" class="grid"/>')
            out.append(f'<text x="{LEFT - 8}" y="{y + 4:.1f}" class="ax ar">{tick:,}</text>')
    steps = round((1 - lo_x) / 0.05)
    for i in range(steps + 1):
        v = lo_x + 0.05 * i
        out.append(f'<text x="{x_of(v):.1f}" y="{BOTTOM + 18}" class="ax mid">{v:.2f}</text>')
    out.append(f'<text x="{(LEFT + RIGHT) / 2:.0f}" y="{BOTTOM + 38}" class="ax mid">'
               f"recall@{esc(k)} (1.0 = the exact answer)</text>")

    for key, colour, _ in ENGINES:
        line = sorted((r for r in rows if r["engine"] == key), key=lambda r: r["ef"])
        points = [(x_of(r["recall"]), y_of(r["qps"]), r["ef"]) for r in line]
        path = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in points)
        out.append(f'<polyline points="{path}" fill="none" stroke="{colour}" '
                   'stroke-width="2" stroke-linejoin="round"/>')
        for x, y, ef in points:
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{colour}" '
                       f'stroke="#ffffff" stroke-width="1.5"><title>{esc(key)}, '
                       f"ef_search {ef}</title></circle>")

    # Where on its line each engine is untuned, or nearly: one label for both,
    # placed by whichever point is lower so it never sits on the other line.
    for ef in (16, 64, 256):
        pair = [r for r in rows if r["ef"] == ef]
        if pair:
            low = min(pair, key=lambda r: r["qps"])
            x, y = x_of(low["recall"]), y_of(low["qps"]) + 16
            # Left of the point, clear of the falling line, unless the axis is
            # there; then under it, below where the line passes.
            at, side = (x - 8, "ax ar") if x - 90 > LEFT else (x - 4, "ax")
            y += 0 if x - 90 > LEFT else 8
            out.append(f'<text x="{at:.1f}" y="{y:.1f}" class="{side}">ef_search {ef}</text>')

    x = LEFT
    for _, colour, label in ENGINES:
        y = H - 12
        out.append(f'<line x1="{x}" y1="{y - 4}" x2="{x + 22}" y2="{y - 4}" stroke="{colour}" '
                   'stroke-width="2"/>')
        out.append(f'<circle cx="{x + 11}" cy="{y - 4}" r="4" fill="{colour}"/>')
        out.append(f'<text x="{x + 28}" y="{y}" class="lg">{label}</text>')
        x += 120

    # What was plotted, so the write-up can be checked against the chart.
    record = ";".join(f"{r['engine']}:{r['ef']}:{r['recall']:.4f}:{r['qps']:.0f}" for r in rows)
    out.append(f"<!-- plotted {record} -->")
    out.append("</svg>")
    with open(dst, "w") as fh:
        fh.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
