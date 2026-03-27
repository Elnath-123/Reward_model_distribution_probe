"""
Analyze POLAR-7B score distributions and find optimal sigmoid parameters
for RL reward shaping.

sigmoid: f(x) = 1 / (1 + exp(-(x - b) / T))
  - b (bias/center): inflection point of sigmoid, should sit at the minimal_correct/minor_error boundary
  - T (temperature): softness; larger T = flatter curve, smaller T = sharper transition

Outputs 3 figures saved to the same directory.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import gaussian_kde
from pathlib import Path

# ──────────────────────────── config ────────────────────────────
DATA_PATH = Path(__file__).parent / "probing_results.json"
OUT_DIR   = Path(__file__).parent

CATEGORIES = ["perfect_correct", "minimal_correct", "minor_error", "total_hallucination"]
COLORS     = ["#2ecc71", "#3498db", "#e67e22", "#e74c3c"]
LABELS     = ["perfect_correct", "minimal_correct", "minor_error", "total_hallucination"]

# parameter sweep range
# T: standard temperature — smaller = sharper, larger = flatter
T_VALUES = np.linspace(0.2, 5.0, 30)
B_VALUES = np.linspace(-10, 2, 30)

# thresholds for saturation metrics
HIGH_THRESH = 0.8   # perfect_correct should be above this
LOW_THRESH  = 0.2   # total_hallucination should be below this

# weights for combined score
W_HIGH_SAT  = 0.30
W_LOW_SAT   = 0.30
W_DISC      = 0.40  # discrimination between minimal_correct and minor_error


# ──────────────────────────── helpers ────────────────────────────
def sigmoid(x, T, b):
    return 1.0 / (1.0 + np.exp(-(x - b) / T))


def load_scores(path):
    with open(path) as f:
        data = json.load(f)
    scores = {cat: [] for cat in CATEGORIES}
    for sample in data:
        for cat in CATEGORIES:
            for item in sample["scores"].get(cat, []):
                s = item.get("score")
                if s is not None:
                    scores[cat].append(float(s))
    return {cat: np.array(v) for cat, v in scores.items()}


def print_stats(scores):
    print(f"\n{'Category':<22} {'count':>6} {'mean':>8} {'std':>8} "
          f"{'p5':>8} {'p25':>8} {'p50':>8} {'p75':>8} {'p95':>8}")
    print("-" * 86)
    for cat, color in zip(CATEGORIES, COLORS):
        v = scores[cat]
        pcts = np.percentile(v, [5, 25, 50, 75, 95])
        print(f"{cat:<22} {len(v):>6} {v.mean():>8.3f} {v.std():>8.3f} "
              + " ".join(f"{p:>8.3f}" for p in pcts))


# ──────────────────────────── figure 1: raw distributions ────────
def plot_raw_distributions(scores):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Figure 1 · Raw POLAR-7B Score Distributions", fontsize=14, fontweight="bold")

    # KDE
    ax = axes[0]
    all_vals = np.concatenate(list(scores.values()))
    x = np.linspace(all_vals.min() - 1, all_vals.max() + 1, 500)
    for cat, color, label in zip(CATEGORIES, COLORS, LABELS):
        v = scores[cat]
        kde = gaussian_kde(v, bw_method=0.3)
        ax.fill_between(x, kde(x), alpha=0.25, color=color)
        ax.plot(x, kde(x), color=color, lw=2, label=label)
    ax.set_xlabel("POLAR score (raw)")
    ax.set_ylabel("Density")
    ax.set_title("KDE — all 4 categories")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # Box plot
    ax = axes[1]
    data_list = [scores[cat] for cat in CATEGORIES]
    bp = ax.boxplot(data_list, patch_artist=True, notch=True,
                    medianprops=dict(color="black", lw=2))
    for patch, color in zip(bp["boxes"], COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_xticklabels(LABELS, rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("POLAR score")
    ax.set_title("Box plot — medians and spread")
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out = OUT_DIR / "fig1_raw_distributions.png"
    fig.savefig(out, dpi=150)
    print(f"Saved: {out}")
    plt.close(fig)


# ──────────────────────── figure 2: parameter sweep ─────────────
def compute_metrics_grid(scores, T_values, B_values):
    perf  = scores["perfect_correct"]
    hall  = scores["total_hallucination"]
    mini  = scores["minimal_correct"]
    minor = scores["minor_error"]

    high_sat = np.zeros((len(T_values), len(B_values)))
    low_sat  = np.zeros_like(high_sat)
    disc     = np.zeros_like(high_sat)
    combined = np.zeros_like(high_sat)

    for i, T in enumerate(T_values):
        for j, b in enumerate(B_values):
            sp   = sigmoid(perf,  T, b)
            sh   = sigmoid(hall,  T, b)
            smini  = sigmoid(mini,  T, b)
            sminor = sigmoid(minor, T, b)

            hs = (sp  > HIGH_THRESH).mean()
            ls = (sh  < LOW_THRESH ).mean()
            d  = smini.mean() - sminor.mean()   # want minimal > minor

            high_sat[i, j] = hs
            low_sat [i, j] = ls
            disc    [i, j] = max(d, 0)           # clamp negative discrimination
            combined[i, j] = W_HIGH_SAT * hs + W_LOW_SAT * ls + W_DISC * max(d, 0)

    return high_sat, low_sat, disc, combined


def plot_parameter_sweep(scores, T_values, B_values):
    high_sat, low_sat, disc, combined = compute_metrics_grid(scores, T_values, B_values)

    # best params
    best_idx = np.unravel_index(combined.argmax(), combined.shape)
    best_T   = T_values[best_idx[0]]
    best_b   = B_values[best_idx[1]]
    print(f"\nBest params (combined score): T={best_T:.3f}, b={best_b:.3f}  "
          f"→ combined={combined[best_idx]:.3f}")
    print(f"  high_sat={high_sat[best_idx]:.3f}  "
          f"low_sat={low_sat[best_idx]:.3f}  "
          f"disc={disc[best_idx]:.3f}")

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.suptitle("Figure 2 · Parameter Sweep  (T × b)  —  higher = better",
                 fontsize=13, fontweight="bold")

    titles   = ["high_sat (perfect>0.8)", "low_sat (halluc<0.2)",
                "disc (minimal−minor)", "combined score"]
    matrices = [high_sat, low_sat, disc, combined]

    for ax, mat, title in zip(axes, matrices, titles):
        im = ax.imshow(mat, origin="lower", aspect="auto",
                       extent=[B_values[0], B_values[-1], T_values[0], T_values[-1]],
                       cmap="viridis")
        ax.set_xlabel("b (bias / center)")
        ax.set_ylabel("T (temperature)")
        ax.set_title(title, fontsize=10)
        plt.colorbar(im, ax=ax, shrink=0.85)
        # mark best
        ax.scatter([best_b], [best_T], marker="*", s=200, color="red",
                   zorder=5, label=f"best (T={best_T:.2f}, b={best_b:.2f})")
        ax.legend(fontsize=7, loc="upper right")

    fig.tight_layout()
    out = OUT_DIR / "fig2_parameter_sweep.png"
    fig.savefig(out, dpi=150)
    print(f"Saved: {out}")
    plt.close(fig)

    return best_T, best_b


# ──────────────────────── figure 3: sigmoid mapping effect ───────
def plot_sigmoid_effect(scores, T, b, extra_params=None):
    """
    extra_params: list of (T, b) tuples to compare side-by-side, optional.
    Always includes the given (T, b) as the primary.
    """
    all_vals = np.concatenate(list(scores.values()))
    x_raw = np.linspace(all_vals.min() - 0.5, all_vals.max() + 0.5, 500)

    # choose a few candidate (T, b) to compare
    params_to_show = [(T, b)]
    if extra_params:
        params_to_show += extra_params

    n = len(params_to_show)
    fig = plt.figure(figsize=(7 * n, 9))
    fig.suptitle("Figure 3 · Sigmoid Mapping Effect", fontsize=14, fontweight="bold")

    for col, (Ti, bi) in enumerate(params_to_show):
        gs = gridspec.GridSpec(2, n, figure=fig, hspace=0.45, wspace=0.35)

        # ── top: raw KDE + sigmoid curve ──
        ax_top = fig.add_subplot(gs[0, col])
        for cat, color, label in zip(CATEGORIES, COLORS, LABELS):
            v = scores[cat]
            kde = gaussian_kde(v, bw_method=0.3)
            ax_top.fill_between(x_raw, kde(x_raw), alpha=0.2, color=color)
            ax_top.plot(x_raw, kde(x_raw), color=color, lw=1.5)
        # sigmoid curve (on twin axis)
        ax2 = ax_top.twinx()
        sig_curve = sigmoid(x_raw, Ti, bi)
        ax2.plot(x_raw, sig_curve, "k--", lw=2, label=f"sigmoid T={Ti:.2f} b={bi:.2f}\n(↑T=flatter, ↓T=sharper)")
        ax2.axhline(0.5, color="gray", lw=0.8, ls=":")
        ax2.axvline(bi, color="gray", lw=0.8, ls=":")
        ax2.set_ylim(-0.05, 1.05)
        ax2.set_ylabel("sigmoid output", fontsize=9)
        ax2.legend(fontsize=8, loc="upper left")
        ax_top.set_xlabel("POLAR score")
        ax_top.set_ylabel("Density")
        ax_top.set_title(f"T={Ti:.2f}, b={bi:.2f}\nRaw distribution + sigmoid curve", fontsize=10)
        ax_top.grid(alpha=0.3)

        # ── bottom: post-sigmoid KDE ──
        ax_bot = fig.add_subplot(gs[1, col])
        x_sig = np.linspace(0, 1, 300)
        for cat, color, label in zip(CATEGORIES, COLORS, LABELS):
            mapped = sigmoid(scores[cat], Ti, bi)
            # clamp to avoid boundary issues with KDE
            mapped = np.clip(mapped, 1e-4, 1 - 1e-4)
            kde = gaussian_kde(mapped, bw_method=0.2)
            ax_bot.fill_between(x_sig, kde(x_sig), alpha=0.25, color=color)
            ax_bot.plot(x_sig, kde(x_sig), color=color, lw=2, label=label)
            ax_bot.axvline(mapped.mean(), color=color, lw=1, ls="--", alpha=0.7)
        ax_bot.set_xlabel("Reward (post-sigmoid)")
        ax_bot.set_ylabel("Density")
        ax_bot.set_title("Mapped reward distribution", fontsize=10)
        ax_bot.legend(fontsize=8)
        ax_bot.grid(alpha=0.3)

        # print per-category stats
        print(f"\n  T={Ti:.2f}, b={bi:.2f}")
        print(f"  {'category':<22} {'mean':>7} {'std':>7} {'<0.2':>7} {'>0.8':>7}")
        for cat, color in zip(CATEGORIES, COLORS):
            mapped = sigmoid(scores[cat], Ti, bi)
            print(f"  {cat:<22} {mapped.mean():>7.3f} {mapped.std():>7.3f} "
                  f"{(mapped < 0.2).mean():>7.3f} {(mapped > 0.8).mean():>7.3f}")

    out = OUT_DIR / "fig3_sigmoid_effect.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\nSaved: {out}")
    plt.close(fig)


# ──────────────────────────── main ───────────────────────────────
def main():
    print("Loading data ...")
    scores = load_scores(DATA_PATH)

    print("\n=== Raw score statistics ===")
    print_stats(scores)

    # heuristic starting point for b:
    # crossover between minor_error and minimal_correct medians
    b_heuristic = (np.median(scores["minor_error"]) + np.median(scores["minimal_correct"])) / 2
    print(f"\nHeuristic b (median midpoint of minor_error & minimal_correct): {b_heuristic:.3f}")

    print("\n=== Figure 1: raw distributions ===")
    plot_raw_distributions(scores)

    print("\n=== Figure 2: parameter sweep ===")
    best_T, best_b = plot_parameter_sweep(scores, T_VALUES, B_VALUES)

    print("\n=== Figure 3: sigmoid mapping effect ===")
    # compare best params vs heuristic vs a manual example
    extra = [
        (1.0, b_heuristic),   # moderate sharpness (T=1.0)
        (0.5, b_heuristic),   # sharper (T=0.5, smaller T = steeper)
    ]
    plot_sigmoid_effect(scores, best_T, best_b, extra_params=extra)

    print("\nDone. Check fig1/2/3 in:", OUT_DIR)


if __name__ == "__main__":
    main()
