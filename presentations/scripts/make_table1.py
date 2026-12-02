"""Table 1 - tests summary (full) and poster highlights, v1 and v2.

Inputs (presentations/):
  tests_summary.csv, tests_summary_v2.csv        columns area, section, what was tested, how, result, status
  tests_highlights.csv, tests_highlights_v2.csv  columns theme, test, key result, verdict
Outputs: table1_tests_summary[_v2].png/.pdf (11 in wide),
         table1_tests_highlights[_v2].png/.pdf (24 in wide, poster fonts 32/40/48 pt)
Edit a CSV row and re-run to update a table. The Markdown versions
(TESTS_TABLE*.md, TESTS_HIGHLIGHTS*.md) are maintained by hand.
"""
import textwrap

import matplotlib.pyplot as plt
import pandas as pd

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import PRES, apply_figure_style, outdir_from_args, save

STATUS_COLOURS = {"Adopted": ("#0072B2", "white"), "Real / partial": ("#E69F00", "#1b1b1b"),
                  "Open": ("#CC79A7", "white"), "Ruled out": ("#9a9a9a", "white"),
                  "Option / context": ("#e6e6e6", "#1b1b1b")}
VERDICT_CHIPS = {"Adopted": ("#0072B2", "white"), "Supported": ("#E69F00", "#1b1b1b"),
                 "Explains 9 Aug": ("#E69F00", "#1b1b1b"), "Flight-specific": ("#E69F00", "#1b1b1b"),
                 "Real gap, not the cause": ("#E69F00", "#1b1b1b"), "Ruled out": ("#8f8f8f", "white"),
                 "Minor": ("#d9d9d9", "#1b1b1b"), "Motivation": ("#d9d9d9", "#1b1b1b"), "Open": ("#CC79A7", "white"),
                 "Not the cause; total prior-driven": ("#E69F00", "#1b1b1b"),
                 "Shifts NYC box": ("#E69F00", "#1b1b1b"), "NYC box not determined": ("#CC79A7", "white")}


def status_class(s):
    """Map a free-text status to one of the five colour classes."""
    s = s.lower()
    if s.startswith("adopted"):
        return "Adopted"
    if any(k in s for k in ["ruled out", "rejected", "null", "not supported", "not adopted"]):
        return "Ruled out"
    if any(k in s for k in ["open", "underpowered", "not determined"]):
        return "Open"
    if any(k in s for k in ["explained", "partial", "real", "specific", "supports", "5 aug", "lead", "explains"]):
        return "Real / partial"
    return "Option / context"


def summary_table(out, csv, name, widths, wrap_test, wrap_sec=None):
    T = pd.read_csv(PRES / csv, keep_default_na=False, dtype=str)   # keep the status "null" as text
    T["cls"] = T.status.map(status_class)
    T.loc[T.section == "20", "cls"] = "Real / partial"               # "9 Aug explained; 5 Aug open"
    W = widths
    xs = [0, W[0], W[0] + W[1], W[0] + W[1] + W[2]]
    fig = plt.figure(figsize=(11, 20))
    ax = fig.add_axes([0.01, 0.005, 0.98, 0.99])
    ax.axis("off")
    y = 0.3
    for x, h in zip(xs, ["§", "What was tested", "Result", "Status"]):
        ax.text(x + 0.005, y, h, fontsize=8.5, fontweight="bold", va="top")
    y += 1.6
    ax.plot([0, 1], [y - 0.35, y - 0.35], color="#1b1b1b", lw=0.9)
    cur = None
    for _, r in T.iterrows():
        a = textwrap.wrap(r["what was tested"], wrap_test)
        b = textwrap.wrap(r.result, 74)
        sec = textwrap.wrap(r.section, wrap_sec) if wrap_sec else [r.section]
        n = max(len(a), len(b))
        if r.area != cur:
            cur = r.area
            y += 0.3
            ax.text(0.005, y, cur, fontsize=8.3, fontweight="bold", va="top", color="#0b4f86")
            y += 1.3
        sub = [] if r.status.lower() in (r.cls.lower(), "context") else textwrap.wrap(r.status, 26)
        need = 1.2 + len(sub) * 0.95 if sub else 1.0
        ax.text(xs[0] + 0.005, y, "\n".join(sec), fontsize=7, va="top", linespacing=1.2)
        ax.text(xs[1] + 0.005, y, "\n".join(a), fontsize=7, va="top", linespacing=1.2)
        ax.text(xs[2] + 0.005, y, "\n".join(b), fontsize=7, va="top", linespacing=1.2, color="#2b2b2b")
        fc, tc = STATUS_COLOURS[r.cls]
        ax.text(xs[3] + 0.01, y + 0.05, r.cls, fontsize=6.8, va="top", color=tc,
                bbox=dict(boxstyle="round,pad=0.25", fc=fc, ec="none"))
        if sub:
            ax.text(xs[3] + 0.01, y + 1.25, "\n".join(sub), fontsize=6.2, va="top", color="#555555", linespacing=1.15)
        y += max(n * 1.0, need, len(sec) * 1.0) + 0.6
        ax.plot([0, 1], [y - 0.3, y - 0.3], color="#dddddd", lw=0.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(y + 0.4, 0)
    fig.set_size_inches(11, (y + 0.4) * 0.155 + 0.3)
    save(fig, out, name)
    plt.close(fig)


def highlights_table(out, csv, name, chip_height=False):
    H = pd.read_csv(PRES / csv, keep_default_na=False)
    FSh, FSb, FSc, FSt = 40, 32, 30, 48           # header, body, chip, title (pt, printed size)
    WIDTH = 24.0
    cols = [0.4, 8.6, 19.3]                       # inches: test, key result, verdict
    line = FSb / 72 * 1.32
    rows = [(r.theme, textwrap.wrap(r.test.replace("₄", "$_4$"), 30), textwrap.wrap(r["key result"], 44), r.verdict)
            for _, r in H.iterrows()]

    def rowh(a, b, v):
        n = max(len(a), len(b))
        if chip_height:
            n = max(n, len(textwrap.wrap(v, 14)) * FSc / FSb)
        return n * line + 0.42
    hgt = 1.6 + 1.1 + sum(rowh(a, b, v) for _, a, b, v in rows) + 0.4
    fig = plt.figure(figsize=(WIDTH, hgt))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, hgt)
    ax.axis("off")
    y = hgt - 0.55
    ax.text(cols[0], y, "Table 1 (highlights). What was tested to explain the residuals", fontsize=FSt,
            fontweight="bold", va="top")
    y -= 1.35
    for x, hh in zip(cols, ["Test", "Key result", "Verdict"]):
        ax.text(x, y, hh, fontsize=FSh, fontweight="bold", va="top")
    y -= 0.85
    ax.plot([cols[0], WIDTH - 0.4], [y, y], color="#1b1b1b", lw=4)
    y -= 0.25
    for i, (th, a, b, v) in enumerate(rows):
        h = rowh(a, b, v)
        if i % 2 == 0:
            ax.add_patch(plt.Rectangle((cols[0] - 0.15, y - h + 0.12), WIDTH - 0.5, h, fc="#f4f4f4", ec="none", zorder=0))
        ax.text(cols[0], y, "\n".join(a), fontsize=FSb, va="top", linespacing=1.32,
                fontweight="bold" if th == "Still open" else "normal")
        ax.text(cols[1], y, "\n".join(b), fontsize=FSb, va="top", linespacing=1.32, color="#2b2b2b")
        fc, tc = VERDICT_CHIPS[v]
        ax.text(cols[2] + 0.1, y - 0.05, textwrap.fill(v, 14), fontsize=FSc, va="top", color=tc, linespacing=1.2,
                bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.3", fc=fc, ec="none"))
        y -= h
    ax.plot([cols[0], WIDTH - 0.4], [y + 0.1, y + 0.1], color="#1b1b1b", lw=2.5)
    save(fig, out, name)
    plt.close(fig)


def main():
    out = outdir_from_args(__doc__)
    apply_figure_style(sizes=(9, 8, 7))
    summary_table(out, "tests_summary.csv", "table1_tests_summary", widths=(0.055, 0.30, 0.47), wrap_test=46)
    summary_table(out, "tests_summary_v2.csv", "table1_tests_summary_v2", widths=(0.07, 0.29, 0.465),
                  wrap_test=44, wrap_sec=9)
    highlights_table(out, "tests_highlights.csv", "table1_tests_highlights")
    highlights_table(out, "tests_highlights_v2.csv", "table1_tests_highlights_v2", chip_height=True)


if __name__ == "__main__":
    main()
