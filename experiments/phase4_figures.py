"""Phase 4 write-up figures, drawn only from saved results (no optimisation is re-run).

  fig1_geometry.png   - unit circle, SLM levels, tangent vs chord at 1 / 2 / 4 bits
  fig2_psnr_vs_k.png  - test PSNR vs update steps K per bit depth and rule (random start)
  fig3_multiframe.png - 1-bit time-multiplexed PSNR vs number of frames F
  paired.md           - per-image paired comparison of anneal against the other rules (all settings)

  .venv/bin/python experiments/phase4_figures.py
"""

import json
import math
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

R = Path("results")


def load(name):
    return json.loads((R / f"2026-12-08_{name}" / "metrics.json").read_text())


def fig_geometry(out):
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.6))
    t = np.linspace(0, 2 * math.pi, 200)
    for ax, bits in zip(axs, (1, 2, 4)):
        d = 2 * math.pi / 2**bits
        lv = np.arange(2**bits) * d
        ax.plot(np.cos(t), np.sin(t), color="0.8", lw=1)
        ax.scatter(np.cos(lv), np.sin(lv), color="k", s=18, zorder=3)
        u, v = np.array([1.0, 0.0]), np.array([math.cos(d), math.sin(d)])  # current level and the next one
        chord = v - u
        tang = np.array([0.0, 1.0]) * np.linalg.norm(chord)
        ax.annotate("", u + tang, u, arrowprops=dict(arrowstyle="->", color="tab:red", lw=1.8))
        ax.annotate("", v, u, arrowprops=dict(arrowstyle="->", color="tab:blue", lw=1.8))
        ax.set_title(f"{bits} bit: angle {math.degrees(d / 2):g}°")
        ax.set_aspect("equal")
        ax.set_xlim(-1.3, 2.3) if bits == 1 else ax.set_xlim(-1.3, 1.6)
        ax.set_ylim(-1.3, 2.3) if bits == 1 else ax.set_ylim(-1.3, 1.6)
        ax.axis("off")
    axs[0].plot([], [], color="tab:red", label="tangent (straight-through)")
    axs[0].plot([], [], color="tab:blue", label="chord (actual jump)")
    axs[0].legend(loc="lower left", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig1_geometry.png", dpi=150)
    plt.close(fig)


def fig_psnr_vs_k(out):
    def pts(name, rule, start="random"):
        m = load(name)
        ks = sorted(int(k.split("|")[1]) for k in m if k.startswith(f"{start}|") and k.endswith(f"|{rule}"))
        return ks, [m[f"{start}|{k}|{rule}"]["test"] for k in ks]

    series = {
        1: [("anneal (chord relaxation)", "phase4-steprule-b1-anneal-wide", "anneal"),
            ("Gumbel-STE", "phase4-steprule-b1-gumbel", "gumbel"),
            ("flip (DBS-like)", "phase4-steprule-b1-flatstart", "flip"),
            ("Adam-STE (cos)", "phase4-steprule-b1", "adam-cos"),
            ("soft step", "phase4-steprule-b1", "soft")],
        2: [("anneal (chord relaxation)", "phase4-steprule-b2-anneal-wide", "anneal"),
            ("Gumbel-STE", "phase4-steprule-b2-gumbel", "gumbel"),
            ("Adam-STE (cos)", "phase4-steprule-b2", "adam-cos"),
            ("soft step", "phase4-steprule-b2", "soft")],
        4: [("anneal (chord relaxation)", "phase4-steprule-b4-anneal", "anneal"),
            ("Adam-STE (cos)", "phase4-steprule-b4-anneal", "adam-cos"),
            ("soft step", "phase4-steprule-b4-anneal", "soft")],
    }
    style = {"anneal (chord relaxation)": "tab:blue", "Gumbel-STE": "tab:cyan", "flip (DBS-like)": "tab:green",
             "Adam-STE (cos)": "tab:red", "soft step": "tab:orange"}
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.5), sharey=True)
    for ax, bits in zip(axs, (1, 2, 4)):
        for label, name, rule in series[bits]:
            k, p = pts(name, rule)
            ax.plot(k, p, "o-", ms=4, color=style[label], label=label)
        ax.axhline(25.59, color="0.5", ls="--", lw=0.8)  # continuous-phase SGD, results/*_phase4-b1-baselines
        ax.set(xscale="log", title=f"{bits}-bit", xlabel="update steps K")
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("test PSNR (dB), 20 crops")
    axs[0].text(5, 25.9, "continuous phase", fontsize=7, color="0.4")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=5, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out / "fig2_psnr_vs_k.png", dpi=150)
    plt.close(fig)


def fig_multiframe(out):
    m = load("phase4-b1-multiframe")
    Fs = sorted(int(f) for f in m)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    for key in ("joint anneal (500 steps)", "joint flips", "independent flips", "continuous TM (no bit limit)",
                "continuous TM rounded to 1 bit"):
        ax.plot(Fs, [m[str(f)][key]["test"] for f in Fs], "o-", ms=4, label=key)
    ax.set(xscale="log", xticks=Fs, xticklabels=Fs, xlabel="1-bit frames F", ylabel="test PSNR (dB)")
    ax.minorticks_off()
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig3_multiframe.png", dpi=150)
    plt.close(fig)


def paired(out):
    runs = [("phase4-steprule-b1-anneal", "1-bit, 20 cm, green", ("flip",)),
            ("phase4-steprule-b1-anneal-red", "1-bit, 20 cm, red", ("flip", "adam-cos")),
            ("phase4-steprule-b1-anneal-z5cm", "1-bit, 5 cm, green", ("flip", "adam-cos")),
            ("phase4-steprule-b2-anneal", "2-bit, 20 cm, green", ("soft", "adam-cos")),
            ("phase4-steprule-b2-anneal-red", "2-bit, 20 cm, red", ("soft", "adam-cos")),
            ("phase4-steprule-b2-anneal-z5cm", "2-bit, 5 cm, green", ("soft", "adam-cos")),
            ("phase4-steprule-b4-anneal", "4-bit, 20 cm, green", ("soft", "adam-cos"))]
    rows = ["| setting | start | K | anneal (dB) | vs rule: mean gain (dB), images won |", "|---|---|---|---|---|"]
    for name, label, others in runs:
        m = load(name)
        for k in m:
            if not k.endswith("|anneal"):
                continue
            s, K, _ = k.split("|")
            a = np.array(m[k]["test_per_image"])
            cells = []
            for r in others:
                b = np.array(m[f"{s}|{K}|{r}"]["test_per_image"])
                cells.append(f"{r} {np.mean(a - b):+.2f}, {int((a > b).sum())}/{len(a)}")
            rows.append(f"| {label} | {s} | {K} | {a.mean():.2f} | {'; '.join(cells)} |")
    (out / "paired.md").write_text("\n".join(rows) + "\n")
    print("\n".join(rows))


def main():
    out = R / f"{date.today()}_phase4-figures"
    out.mkdir(parents=True, exist_ok=True)
    fig_geometry(out)
    fig_psnr_vs_k(out)
    fig_multiframe(out)
    paired(out)


if __name__ == "__main__":
    main()
