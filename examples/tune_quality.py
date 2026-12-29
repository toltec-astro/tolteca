# ruff: noqa: INP001
"""Plot one Tune from one tone_response.ecsv file per network.

Example: python examples/tune_quality.py -o tune.pdf path/to/*/tone_response.ecsv
"""

import argparse
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table
from matplotlib.patches import Rectangle

INK = "#122e46"
MUTED = "#445e70"
TEAL = "#00756e"
RUST = "#ae461e"
LINE = "#d6e2e8"
MAX_NETWORKS = 13


def summarize(paths):
    """Reject mixed observations, blocks, RF conventions and duplicate networks."""
    identity = None
    rows = {}
    missing = Counter()
    for path in paths:
        t = Table.read(path, format="ascii.ecsv")
        meta = t.meta
        if meta["schema"] != "tone_response/1" or not len(t):
            msg = f"Empty or incompatible response table in {path}"
            raise ValueError(msg)
        key = tuple(
            meta[k] for k in ("obsnum", "uid_raw_obs", "block", "frequency_source")
        )
        if identity is None:
            identity = key
        nw = int(meta["network"])
        if key != identity or nw in rows or len(np.unique(t["chan"])) != len(t):
            msg = f"Mixed inputs or duplicate identities in {path}"
            raise ValueError(msg)
        status = np.asarray(t["status"])
        scored = status == "scored"
        missing.update(status[~scored].tolist())
        repeat = np.asarray(t["repeat_slope_error"], dtype=float)
        good = scored & (t["repeat_status"] == "measured") & np.isfinite(repeat)
        rows[nw] = {
            "total": len(t),
            "scored": int(scored.sum()),
            "severe": int(np.count_nonzero(t["severe"][scored])),
            "spikes": int(np.count_nonzero(t["n_spikes"] > 0)),
            "repeat": float(np.median(repeat[good])) if good.any() else None,
            "repeats": int(good.sum()),
        }
    if not rows or len(rows) > MAX_NETWORKS:
        msg = "Supply one to thirteen networks for a single Tune"
        raise ValueError(msg)
    return identity, dict(sorted(rows.items())), missing


def percent(n, d):
    """Show missing denominators explicitly."""
    return f"{n / d:.1%}" if d else "—"


def render(identity, rows, missing):  # noqa: C901, PLR0915
    """Return a one-page advisory summary. All coordinates are in points."""
    obs, _, block, source = identity
    bank = {
        "science": "Science frequencies",
        "acquired_tone": "Recorded Tune frequencies",
    }
    fig = plt.figure(figsize=(8.5, 11), facecolor="white")

    def label(x, y, value, size=10, color=INK, *, bold=False, right=False):  # noqa: PLR0913
        fig.text(
            x / 612,
            1 - y / 792,
            str(value),
            fontsize=size,
            color=color,
            va="top",
            ha="right" if right else "left",
            fontfamily="DejaVu Sans",
            weight="bold" if bold else "normal",
        )

    def rect(x, y, w, h, color):
        fig.add_artist(
            Rectangle(
                (x / 612, 1 - (y + h) / 792),
                w / 612,
                h / 792,
                transform=fig.transFigure,
                facecolor=color,
                edgecolor="none",
                zorder=0,
            )
        )

    def total(field):
        return sum(row[field] for row in rows.values())

    n, m, severe = total("total"), total("scored"), total("severe")
    label(34, 25, "TolTEC    /    KID READOUT", 10, TEAL, bold=True)
    label(578, 25, "COMMISSIONING     •     ADVISORY", 9, MUTED, bold=True, right=True)
    rect(34, 45, 544, 1, LINE)
    label(33, 57, f"Tune {obs}", 25, bold=True)
    label(
        578,
        66,
        f"{len(rows)} network files    /    Block {block}    /    {bank[source]}",
        10,
        MUTED,
        right=True,
    )
    for x, title, value, note in [
        (34, "ACQUIRED", f"{n:,}", "channels in supplied files"),
        (215, "SCORED", percent(m, n), f"{m:,} of {n:,} channels"),
        (399, "SEVERE MISMATCH", percent(severe, m), f"{severe:,} of {m:,} scored"),
    ]:
        label(x, 106, title, 9, MUTED, bold=True)
        label(x, 121, value, 21, bold=True)
        label(x, 149, note, 9, MUTED)

    label(
        34,
        182,
        "Response at the observing tone"
        if source == "science"
        else "Response at the recorded tone",
        14,
        bold=True,
    )
    label(578, 186, "Bars share a 0 to 100% scale", 9, MUTED, right=True)
    for x, text in [
        (34, "Network"),
        (108, "Scored / total"),
        (204, "Spikes"),
        (270, "Odd/even difference"),
        (430, "Severe mismatch"),
    ]:
        label(x, 211, text, 9, MUTED, bold=True)
    rect(34, 227, 544, 1, LINE)
    pitch = min(26, 290 / len(rows))
    for i, (nw, row) in enumerate(rows.items()):
        y = 228 + i * pitch
        if i % 2 == 0:
            rect(34, y, 544, pitch, "#f3f7f9")
        y += (pitch - 11) / 2
        count = row["scored"]
        label(39, y, f"NW{nw}", 10, bold=True)
        label(166, y, f"{count} / {row['total']}", 10, right=True)
        label(240, y, row["spikes"], 10, right=True)
        for x, frac, color in [
            (270, row["repeat"], TEAL),
            (430, row["severe"] / count if count else None, RUST),
        ]:
            if frac is not None:
                rect(x, y + 2, 89, 7, "#dce6ea")
                rect(x, y + 2, min(1, frac) * 89, 7, color)
            label(
                x + 142,
                y,
                "—" if frac is None else f"{frac:.1%}",
                10,
                color,
                bold=True,
                right=True,
            )
    rect(34, 228 + pitch * len(rows), 544, 1, LINE)
    label(
        34,
        533,
        f"Why {n - m:,} channels lacked a score" if missing else "All channels scored",
        13,
        bold=True,
    )
    reasons = {
        "no_modeled_response": "No modeled response",
        "probe_outside_fit_span": "Tone outside fit range",
        "optimizer_failed": "Optimizer failed",
        "no_contiguous_support": "Insufficient local data",
        "no_positive_sweep_baseline_rms": "No positive baseline RMS",
    }
    counts = Counter()
    for name, count in missing.items():
        counts[reasons.get(name, "Other status")] += count
    for i, (name, count) in enumerate(counts.most_common()):
        x = 34 + (i % 2) * 284
        y = 559 + (i // 2) * 18
        label(x, y, name, 10, MUTED)
        label(x + 248, y, f"{count:,}", 10, bold=True, right=True)
    rect(34, 617, 544, 1, LINE)
    label(34, 632, "Reading the diagnostics", 13, bold=True)
    label(34, 656, "Spikes", 10, bold=True)
    label(
        169, 656, "Acquired channels with at least one marked sample in the sweep.", 9.5
    )
    label(34, 679, "Odd/even difference", 10, TEAL, bold=True)
    label(
        169,
        679,
        "Median fractional difference between complex slopes from alternating",
        9.5,
    )
    label(
        169,
        693,
        f"reads relative to even reads. Based on {total('repeats'):,} channels.",
        9.5,
    )
    label(34, 716, "Severe mismatch", 10, RUST, bold=True)
    label(
        169,
        716,
        "Share of scored channels with an angle error ≥30° or a slope magnitude",
        9.5,
    )
    label(
        169,
        730,
        "ratio (measured/model) ≤0.5 or ≥2. A dash means unavailable.",
        9.5,
    )
    rect(34, 752, 544, 1, LINE)
    label(
        34,
        763,
        "Inspect repeatability before interpreting a slope mismatch. "
        "These diagnostics leave detector selection unchanged.",
        8.4,
        MUTED,
    )
    return fig


def main():
    """Read response tables and write a PDF or PNG."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables", nargs="+", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    fig = render(*summarize(args.tables))
    fig.savefig(args.output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
