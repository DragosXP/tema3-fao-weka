import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
BENCH_CSV = os.path.join(RESULTS_DIR, "benchmark_times.csv")
OUT_PNG = os.path.join(RESULTS_DIR, "benchmark_fpgrowth_vs_apriori.png")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.8,
    "legend.fontsize": 8.8,
})


def main():
    df = pd.read_csv(BENCH_CSV)

    countries_cfg = [
        ("Bangladesh", "Bangladesh\n(n = 3.740)"),
        ("Romania", "România\n(n = 9.663)"),
        ("Argentina", "Argentina\n(n = 26.022)"),
    ]

    max_t = max(df["FPGrowth_sec"].max(), df["Apriori_sec"].max())

    # Lățime exactă pentru pagina A4 Word: 16,5 x 10,2 cm (6,50 x 4,00 in, 300 DPI)
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 4.0), dpi=300, sharey=True)
    fig.subplots_adjust(left=0.095, right=0.985, top=0.71, bottom=0.16, wspace=0.15)

    fig.suptitle(
        "Timp de execuție Weka: FP-Growth vs. Apriori",
        fontsize=11.5,
        fontweight="bold",
        color="#0f172a",
        y=0.96,
    )

    for ax, (key, title) in zip(axes, countries_cfg):
        sub = df[df["Tara"] == key].sort_values("minSupport", ascending=False).reset_index(drop=True)
        x = np.arange(len(sub))
        w = 0.36

        ax.bar(x - w / 2, sub["Apriori_sec"], width=w, color="#c05621", label="Apriori", zorder=3)
        ax.bar(x + w / 2, sub["FPGrowth_sec"], width=w, color="#2b6cb0", label="FP-Growth", zorder=3)

        ax.set_title(title, pad=6, color="#0f172a")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{s:.2f}" for s in sub["minSupport"]])
        ax.set_xlabel("minSupport", labelpad=5, color="#0f172a")
        ax.set_ylim(0, max_t * 1.24)
        ax.grid(axis="y", linestyle="--", linewidth=0.6, color="#cbd5e1", zorder=0)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#64748b")
        ax.spines["bottom"].set_color("#64748b")
        ax.tick_params(axis="both", colors="#334155")

        for xi, (_, row) in enumerate(sub.iterrows()):
            y_top = max(row["Apriori_sec"], row["FPGrowth_sec"])
            ax.text(
                xi,
                y_top + 0.16,
                f"{row['Speedup_x']:.2f}x",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color="#1e293b",
                zorder=5,
            )

    axes[0].set_ylabel("Timp execuție (secunde)", labelpad=5, color="#0f172a")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.90),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
    )

    fig.savefig(OUT_PNG, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Grafic salvat: {OUT_PNG} (16,5 x 10,2 cm, 300 DPI)")


if __name__ == "__main__":
    main()