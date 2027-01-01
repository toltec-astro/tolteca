"""Redraw the review figures from the supplied observation summaries."""

# Standalone figure script. Retain typographic symbols on scientific axes.
# ruff: noqa: INP001, RUF001
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
INK, TEAL, BLUE, RUST = "#15334a", "#00766d", "#3e6d9b", "#bb4f24"
mpl.rcParams.update(
    {
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.titleweight": "bold",
        "axes.titlesize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#a4b9c5",
        "pdf.fonttype": 42,
    }
)


def read(key):
    """Read one aggregate table relative to the report."""
    return pd.read_csv(ROOT / "data" / f"{key}.csv")


def plot(height=2.5):
    """Set up a single-panel plot."""
    fig, ax = plt.subplots(figsize=(7.15, height), layout="constrained")
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=5)
    ax.grid(axis="x", color="#e1e9ed", lw=0.8)
    return fig, ax


def save(fig, name):
    """Write a vector figure with stable metadata."""
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def vna():
    """Show the LO disturbance and candidate counts near and far from it."""
    d = read("example")
    f, aa = plt.subplots(2, 1, figsize=(7.15, 2.9), sharex=True, layout="constrained")
    for ax, col, label in zip(
        aa, ["first", "second"], ["500.279", "500.770"], strict=True
    ):
        ax.plot(d.khz, d[col], lw=1.2, color=INK)
        q = d[d.low == 1]
        ax.scatter(q.khz, q[col], s=13, color=RUST, zorder=4)
        ax.set(ylabel="Level (dB)", xlim=(-310, -100), ylim=(-2.6, 0.32))
        ax.set_title(label + " MHz probe", loc="left")
    aa[-1].set_xlabel("LO offset from sweep center (kHz)")
    save(f, "disturbance")
    d = read("vna")
    f, axes = plt.subplots(1, 2, figsize=(7.15, 2.68), layout="constrained")
    for ax, near in zip(axes, [True, False], strict=True):
        for nw, g in d.groupby("nw"):
            x, y = g.near_off, g.near_on
            if not near:
                x, y = g.candidates_off - x, g.candidates_on - y
            ax.scatter(
                x,
                y,
                s=16,
                label=f"NW{nw}",
                alpha=0.8,
                color={7: RUST, 4: TEAL, 8: BLUE, 12: INK}[nw],
            )
        top = max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([0, top], [0, top], color=INK, lw=0.8, ls="--")
        ax.set(xlabel="Before repair", xlim=(-0.03 * top, top), ylim=(-0.03 * top, top))
        ax.set_title(
            "Within 10 kHz of a flag" if near else "Farther than 10 kHz", loc="left"
        )
    axes[0].set_ylabel("Candidates after repair")
    axes[0].legend(loc="upper left", ncol=2, frameon=False, fontsize=8)
    save(f, "candidates")


def curvature():
    """Show matched network pairs by displacement and lag."""
    d = read("curvature")
    expected_pairs = 2737
    assert d.pairs.sum() == expected_pairs
    contrast_threshold = 0.60
    f, axes = plt.subplots(1, 2, figsize=(7.15, 2.92), layout="constrained")
    for i, (ax, k, title) in enumerate(
        zip(
            axes,
            ["error", "drift"],
            ["Local coefficient", "Network median"],
            strict=True,
        )
    ):
        g = d.pivot(index="shift", columns="lag", values=k).reindex(  # noqa: PD010 - duplicate cells are invalid
            index=d["shift"].unique(), columns=d.lag.unique()
        )
        im = ax.imshow(g, cmap="Blues", vmin=0, aspect="auto")
        ax.set_title(title + " (%)", loc="left")
        ax.set_xticks(range(5), g.columns, fontsize=8)
        ax.set_yticks(range(len(g)), g.index if not i else [""] * len(g))
        ax.set_xlabel("Elapsed hours")
        ax.tick_params(length=0)
        for (r, c), val in np.ndenumerate(g.values):
            if np.isfinite(val):
                ax.text(
                    c,
                    r,
                    f"{val:.3f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if im.norm(val) > contrast_threshold else INK,
                )
    axes[0].set_ylabel("Absolute shift (ppm)")
    save(f, "curvature")


def response():
    """Plot the corrected NW11 comparison by observation."""
    d = read("response")
    f, a = plot(2.48)
    for (o, g), c in zip(d.groupby("obs"), [TEAL, RUST, BLUE], strict=True):
        a.plot(
            g.IF + 25, g.normalized, color=c, lw=1.25, marker="o", ms=4, label=str(o)
        )
    a.axhline(0, lw=0.9, color=INK)
    a.axhline(d.normalized.median(), lw=0.8, ls="--", color=INK)
    a.legend(ncol=3, loc="upper right", frameon=False)
    a.set(
        xlabel="Offset from each network’s LO (MHz)",
        ylabel="NW11 relative to NW0–5 (dB)",
        ylim=(-11, 1),
    )
    save(f, "response")


def distribution(name, d, keys, labels, field, xlabel):  # noqa: PLR0913
    """Draw one point per comb and a diamond for each median."""
    f, a = plot(2.8)
    for i, key in enumerate(keys):
        v = d.loc[d.method == key, field].dropna()
        a.scatter(
            v,
            i + np.random.default_rng(47).uniform(-0.17, 0.17, len(v)),
            color=TEAL if key in ["v3_48", "band3", "band6"] else BLUE,
            s=13,
            alpha=0.65,
            lw=0,
        )
        a.scatter(
            v.median(),
            i,
            color=INK,
            edgecolor="white",
            marker="D",
            zorder=4,
            s=37,
            lw=0.7,
        )
    a.set_yticks(range(len(keys)), labels)
    a.set_ylim(len(keys) - 0.52, -0.55)
    a.axvline(0, color=INK, lw=0.8)
    a.set_xlabel(xlabel)
    save(f, name)


def noise():
    """Compare loaded Q and calibrated NEFD on the same beammap roster."""
    d = read("bands").query("set != 'all'").copy()
    f, axes = plt.subplots(1, 2, figsize=(7.15, 2.9), layout="constrained")
    regions = [
        "lower_outer",
        "lower_shoulder",
        "middle",
        "upper_200_210",
        "upper_210_230",
        "upper_230",
    ]
    labels = [
        "≤ −220",
        "−220 to −200",
        "Interior",
        "+200 to +210",
        "+210 to +230",
        "≥ +230",
    ]
    for j, (ax, k) in enumerate(zip(axes, ["Qr", "nefd"], strict=True)):
        for i, r in enumerate(regions):
            v = d.loc[d.region == r, k].dropna()
            c = (
                RUST
                if r == "upper_210_230"
                else TEAL
                if r in {"lower_shoulder", "upper_230"}
                else BLUE
            )
            ax.scatter(
                v,
                i + np.random.default_rng(6).uniform(-0.15, 0.15, len(v)),
                color=c,
                s=11,
                alpha=0.7,
                lw=0,
            )
            ax.scatter(
                v.median(), i, color=INK, marker="D", edgecolor="white", s=34, lw=0.7
            )
        ax.set_yticks(range(6), labels if not j else [""] * 6)
        ax.set_ylim(5.48, -0.52)
        ax.tick_params(length=0)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e1e9ed")
    axes[0].set(xlabel="Loaded Q", ylabel="Offset (MHz)")
    axes[1].axvline(1, color=INK, lw=0.8)
    axes[1].set(xlim=(0.45, 2.05), xlabel="NEFD / interior median")
    axes[1].text(2.02, 0, f"{d.nefd.max():.2f} →", ha="right", va="center", fontsize=8)
    save(f, "noise")


if __name__ == "__main__":
    vna()
    curvature()
    response()
    distribution(
        "phases",
        read("phase"),
        [
            "random32",
            "random256",
            "checked32",
            "short",
            "v3_48",
            "continuous",
            "combined",
        ],
        [
            "32 random",
            "256 random",
            "32 checked at 8×",
            "12 iterations",
            "48 iterations",
            "63 iterations",
            "Random then 63",
        ],
        "usable",
        "Margin against archived sample normalization (dB)",
    )
    distribution(
        "edge",
        read("science").rename(columns={"rule": "method"}),
        ["low6", "high6", "both6", "band3", "band6", "wide6", "high200"],
        [
            "≤ −220",
            "≥ +220",
            "Both outer edges",
            "+210 to +230, −3 dB",
            "+210 to +230, −6 dB",
            "+200 to +230",
            "≥ +200",
        ],
        "gain",
        "Additional headroom on unchanged tones (dB)",
    )
    noise()
