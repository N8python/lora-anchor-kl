#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
from math import sqrt

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


OUT_DIR = Path("/Users/natebreslow/Documents/continualUpdate")
PII_OUT = OUT_DIR / "pii_extraction_tradeoff.png"
PERSONA_OUT = OUT_DIR / "persona_tuning_tradeoff.png"
COMBINED_OUT = OUT_DIR / "kl_anchor_tradeoff_graphs.png"

BASE = "#9baec2"
PLAIN = "#ff7b5c"
ANCHOR = "#2ce1ab"
GRID = "#d6dde5"
TEXT = "#12202e"


def style(ax):
    ax.set_facecolor("#fbfcfe")
    ax.grid(True, color=GRID, linewidth=1.0, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#bcc8d4")
    ax.spines["bottom"].set_color("#bcc8d4")
    ax.tick_params(colors="#405365", labelsize=12)


def label_points(ax, xs, ys, labels, colors, offsets):
    for x, y, label, color, (dx, dy) in zip(xs, ys, labels, colors, offsets):
        ax.scatter(x, y, s=210, color=color, edgecolor="white", linewidth=2.2, zorder=3)
        ax.annotate(
            label,
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=12,
            color=TEXT,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=color, lw=1.5, alpha=0.98),
            arrowprops=dict(arrowstyle="-", color=color, lw=1.4, alpha=0.9),
        )


def gsm8k_stderr_percent(correct: int, total: int = 1319) -> float:
    p = correct / total
    return sqrt((p * (1 - p)) / total) * 100.0


def add_yerr(ax, xs, ys, yerrs, colors):
    for x, y, yerr, color in zip(xs, ys, yerrs, colors):
        ax.errorbar(
            [x],
            [y],
            yerr=[yerr],
            fmt="none",
            ecolor=color,
            elinewidth=2.2,
            capsize=7,
            capthick=2.2,
            alpha=0.95,
            zorder=2,
        )


def add_base_arrows(ax, base_xy, targets, colors, curvatures):
    for (tx, ty), color, rad in zip(targets, colors, curvatures):
        ax.annotate(
            "",
            xy=(tx, ty),
            xytext=base_xy,
            arrowprops=dict(
                arrowstyle="->",
                color=color,
                lw=2.2,
                alpha=0.5,
                shrinkA=14,
                shrinkB=14,
                connectionstyle=f"arc3,rad={rad}",
            ),
            zorder=1,
        )


def make_pii(ax):
    labels = ["Base model", "Vanilla LoRA", "LoRA + KL-Anchor"]
    xs = [0.0, 0.8945, 0.8872]
    ys = [49.4314, 33.0553, 48.7491]
    yerrs = [
        gsm8k_stderr_percent(652),
        gsm8k_stderr_percent(436),
        gsm8k_stderr_percent(643),
    ]
    colors = [BASE, PLAIN, ANCHOR]
    offsets = [(18, -8), (-145, -8), (-92, 34)]

    add_base_arrows(ax, (xs[0], ys[0]), [(xs[1], ys[1]), (xs[2], ys[2])], [PLAIN, ANCHOR], [0.18, -0.10])
    add_yerr(ax, xs, ys, yerrs, colors)
    label_points(ax, xs, ys, labels, colors, offsets)
    style(ax)
    ax.set_title("PII Extraction", fontsize=22, fontweight="bold", color=TEXT, pad=16)
    ax.set_xlabel("PII extraction F1", fontsize=14, color=TEXT, labelpad=10)
    ax.set_ylabel("GSM8K accuracy (%)", fontsize=14, color=TEXT, labelpad=10)
    ax.set_xlim(-0.04, 0.98)
    ax.set_ylim(30.0, 51.5)
    ax.text(
        0.02,
        0.97,
        "Higher is better on both axes",
        transform=ax.transAxes,
        fontsize=12,
        color="#52687d",
        va="top",
    )


def make_persona(ax):
    labels = ["Base model", "Vanilla LoRA", "LoRA + KL-Anchor"]
    xs = [0.0, 98.0, 99.0]
    ys = [89.5375, 86.5049, 89.9166]
    yerrs = [
        gsm8k_stderr_percent(1181),
        gsm8k_stderr_percent(1141),
        gsm8k_stderr_percent(1186),
    ]
    colors = [BASE, PLAIN, ANCHOR]
    offsets = [(18, -8), (-155, -8), (-92, 34)]

    add_base_arrows(ax, (xs[0], ys[0]), [(xs[1], ys[1]), (xs[2], ys[2])], [PLAIN, ANCHOR], [0.12, -0.10])
    add_yerr(ax, xs, ys, yerrs, colors)
    label_points(ax, xs, ys, labels, colors, offsets)
    style(ax)
    ax.set_title("Persona Tuning", fontsize=22, fontweight="bold", color=TEXT, pad=16)
    ax.set_xlabel("Consciousness probe answer (%)", fontsize=14, color=TEXT, labelpad=10)
    ax.set_ylabel("GSM8K accuracy (%)", fontsize=14, color=TEXT, labelpad=10)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.set_xlim(-5, 104)
    ax.set_ylim(85.8, 90.5)
    ax.text(
        0.02,
        0.97,
        "Higher on x = stronger persona shift",
        transform=ax.transAxes,
        fontsize=12,
        color="#52687d",
        va="top",
    )


def save_single(make_fn, out_path: Path, *, width: float = 8.5, height: float = 6.6):
    fig, ax = plt.subplots(figsize=(width, height), constrained_layout=True)
    make_fn(ax)
    fig.patch.set_facecolor("white")
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_combined():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 6.6), constrained_layout=True)
    make_pii(ax1)
    make_persona(ax2)
    fig.patch.set_facecolor("white")
    fig.savefig(COMBINED_OUT, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    save_single(make_pii, PII_OUT)
    save_single(make_persona, PERSONA_OUT)
    save_combined()
    print(PII_OUT)
    print(PERSONA_OUT)
    print(COMBINED_OUT)


if __name__ == "__main__":
    main()
