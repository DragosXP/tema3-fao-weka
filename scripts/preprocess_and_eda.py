import os
import re
import unicodedata
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# Configurare cai
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data_raw")
ARFF_DIR = os.path.join(BASE_DIR, "data_arff")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(ARFF_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# (folder, nume_csv, titlu_grafic, culoare)
COUNTRIES = [
    ("romania", "Romania", "Romania", "#2b6cb0"),
    ("bangladesh", "Bangladesh", "Bangladesh", "#2f855a"),
    ("argentina", "Argentina", "Argentina", "#c05621"),
]

# Scoatem apa si sarea, altfel scot reguli banale cu lift ~ 1
EXCLUDE_ITEMS = {
    "Salt", "Table salt", "Iodised salt", "Sea salt",
    "Tap water", "Drinking water", "Water", "Bottled water",
    "Natural mineral water", "Spring water", "Well water",
    "Mineral water", "Unspecified water",
}

# Prag minim de suport per item (1%)
MIN_ITEM_SUPPORT = 0.01

# Scurtaturi pentru etichetele FoodEx2 lungi de pe axa Y
LABEL_MAP = {
    "Vegetables and vegetable products": "Vegetables & veg. products",
    "Coffee (average strength) beverage": "Coffee (beverage)",
    "Tomatoes and similar": "Tomatoes & similar",
    "Wheat bread and rolls": "Wheat bread & rolls",
    "Vegetable fats and oils": "Vegetable fats & oils",
}

# Stil calibrat pentru Word A4 (~16.5 cm latime text)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.8,
})


def clean_item_name(val):
    """Ia partea de inceput din numele FoodEx2, inainte de prima virgula."""
    if pd.isna(val):
        return None
    s = str(val).split(",")[0].strip()
    s = re.sub(r"[-\s]+$", "", s).strip()
    return s if s else None


def shorten_label(label, max_len=28):
    """Scurteaza etichetele lungi ca sa incapa pe axa Y."""
    label = LABEL_MAP.get(label, label)
    if len(label) > max_len:
        return label[: max_len - 1].rstrip() + "..."
    return label


def format_int_ro(n):
    """Formateaza intregii cu punct la mii (ex: 9.663)."""
    return f"{int(n):,}".replace(",", ".")


def sanitize_arff_attr(name):
    """Face numele compatibil cu Weka ARFF."""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")
    return s if s else "Unknown_Item"


def write_sparse_arff(filepath, relation_name, items_sorted, tx_to_indices):
    """Scrie sparse ARFF pentru FPGrowth / Apriori (-Z)."""
    used_names = {}
    safe_names = []
    for item in items_sorted:
        base = sanitize_arff_attr(item)
        if base in used_names:
            used_names[base] += 1
            safe = f"{base}_{used_names[base]}"
        else:
            used_names[base] = 1
            safe = base
        safe_names.append(safe)

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(f"@relation {relation_name}\n\n")
        for attr in safe_names:
            f.write(f"@attribute '{attr}' {{0, 1}}\n")
        f.write("\n@data\n")
        for indices in tx_to_indices:
            if indices:
                line = ", ".join(f"{idx} 1" for idx in sorted(indices))
                f.write(f"{{{line}}}\n")
            else:
                f.write("{}\n")


def process_country(folder_key, stats_name):
    print(f"\n>>> Procesare: {stats_name}...")
    c_dir = os.path.join(RAW_DIR, folder_key)
    cons_path = os.path.join(c_dir, "consumption_user.csv")
    subj_path = os.path.join(c_dir, "subject_user.csv")

    # Demografie de baza
    df_subj = pd.read_csv(subj_path, low_memory=False)
    n_subjects_file = df_subj["SUBJECT"].nunique()
    age_mean = df_subj["AGE_YEAR"].mean() if "AGE_YEAR" in df_subj.columns else float("nan")
    age_min = df_subj["AGE_YEAR"].min() if "AGE_YEAR" in df_subj.columns else float("nan")
    age_max = df_subj["AGE_YEAR"].max() if "AGE_YEAR" in df_subj.columns else float("nan")
    pct_female = (
        (df_subj["SEX"] == 2).mean() * 100
        if "SEX" in df_subj.columns
        else float("nan")
    )

    # Consum zilnic
    use_cols = [
        "SUBJECT", "ROUND", "SURVEY_DAY",
        "FOODEX2_INGR_DESCR", "INGREDIENT_ENG", "ENERGY_kcal",
    ]
    available_cols = pd.read_csv(cons_path, nrows=0).columns.tolist()
    cols_to_read = [c for c in use_cols if c in available_cols]
    df = pd.read_csv(cons_path, usecols=cols_to_read, low_memory=False)

    n_rows_raw = len(df)

    # Cheia de tranzactie: subiect + runda + zi
    round_col = df["ROUND"].fillna(1).astype(int).astype(str) if "ROUND" in df.columns else "1"
    day_col = df["SURVEY_DAY"].fillna(1).astype(int).astype(str) if "SURVEY_DAY" in df.columns else "1"
    df["tx_id"] = df["SUBJECT"].astype(str) + "_" + round_col + "_" + day_col

    # Preferam FoodEx2, altfel fallback pe INGREDIENT_ENG
    df["item"] = df["FOODEX2_INGR_DESCR"].apply(clean_item_name)
    if "INGREDIENT_ENG" in df.columns:
        missing_mask = df["item"].isna()
        if missing_mask.any():
            df.loc[missing_mask, "item"] = df.loc[missing_mask, "INGREDIENT_ENG"].apply(clean_item_name)

    n_missing_items = int(df["item"].isna().sum())
    df_clean = df.dropna(subset=["item"]).copy()

    n_items_raw = df_clean["item"].nunique()

    n_excluded_rows = int(df_clean["item"].isin(EXCLUDE_ITEMS).sum())
    df_clean = df_clean[~df_clean["item"].isin(EXCLUDE_ITEMS)]

    # O singura aparitie per aliment in cosul zilei
    tx_items = df_clean[["tx_id", "item"]].drop_duplicates()
    n_tx_total = tx_items["tx_id"].nunique()

    # Filtram alimentele prea rare ca sa nu umfle ARFF-ul degeaba
    item_counts = tx_items["item"].value_counts()
    item_support = item_counts / n_tx_total
    kept_items = item_support[item_support >= MIN_ITEM_SUPPORT].index.tolist()

    tx_filtered = tx_items[tx_items["item"].isin(kept_items)]
    n_tx_final = tx_filtered["tx_id"].nunique()
    basket_sizes = tx_filtered.groupby("tx_id").size()

    density = len(tx_filtered) / (n_tx_final * len(kept_items))
    sparsity = 1.0 - density

    mean_kcal = float("nan")
    if "ENERGY_kcal" in df.columns:
        daily_kcal = df.groupby("tx_id")["ENERGY_kcal"].sum()
        mean_kcal = daily_kcal[daily_kcal > 0].mean()

    # Export ARFF
    item_to_idx = {item: idx for idx, item in enumerate(kept_items)}
    grouped = tx_filtered.groupby("tx_id")["item"].apply(
        lambda s: [item_to_idx[x] for x in s]
    )
    arff_path = os.path.join(ARFF_DIR, f"{folder_key}_food_baskets.arff")
    write_sparse_arff(arff_path, f"FAO_{stats_name}_Consumption", kept_items, grouped.tolist())
    arff_size_kb = os.path.getsize(arff_path) / 1024

    print(f"    OK -> {arff_path} ({arff_size_kb:.1f} KB)")
    print(f"    Tranzactii: {n_tx_final:,} | Atribute (itemi >=1%): {len(kept_items)} | Sparsity: {sparsity*100:.2f}%")

    stats = {
        "Tara": stats_name,
        "Subiecti": n_subjects_file,
        "Varsta_medie": round(age_mean, 1),
        "Interval_varsta": f"{int(age_min)}-{int(age_max)}" if pd.notna(age_min) else "N/A",
        "Procent_femei": round(pct_female, 1),
        "Randuri_brute": n_rows_raw,
        "Randuri_lipsa_item": n_missing_items,
        "Randuri_apa_sare_excluse": n_excluded_rows,
        "Tranzactii_zile": n_tx_final,
        "Itemi_unici_brut": n_items_raw,
        "Itemi_finali_ARFF": len(kept_items),
        "Medie_alimente_zi": round(basket_sizes.mean(), 2),
        "Mediana_alimente_zi": round(basket_sizes.median(), 1),
        "Std_alimente_zi": round(basket_sizes.std(), 2),
        "Max_alimente_zi": int(basket_sizes.max()),
        "Sparsity_pct": round(sparsity * 100, 2),
        "Medie_kcal_zi": round(mean_kcal, 0) if pd.notna(mean_kcal) else None,
        "ARFF_KB": round(arff_size_kb, 1),
    }

    top15 = item_support.head(15).reset_index()
    top15.columns = ["Item", "Support"]
    top15["Tara"] = stats_name
    top15["Support_pct"] = (top15["Support"] * 100).round(2)

    return stats, top15, basket_sizes


def plot_top10_items(df_top15, n_tx_by_country, out_path):
    """Grafic 3x1 top 10 alimente, dimensiune fixa pentru Word."""
    fig, axes = plt.subplots(3, 1, figsize=(6.5, 7.8), dpi=300)
    fig.subplots_adjust(left=0.34, right=0.95, top=0.90, bottom=0.075, hspace=0.40)

    fig.suptitle(
        "Top 10 alimente consumate (% din zilele-persoana)",
        fontsize=11.5,
        fontweight="bold",
        color="#0f172a",
        x=0.50,
        y=0.965,
    )

    for ax, (_, stats_name, display_name, color) in zip(axes, COUNTRIES):
        sub = df_top15[df_top15["Tara"] == stats_name].head(10).iloc[::-1].copy()
        n_tx = n_tx_by_country[stats_name]
        labels = [shorten_label(x) for x in sub["Item"]]
        values = sub["Support"].values * 100.0
        y_pos = np.arange(len(labels))

        bars = ax.barh(y_pos, values, height=0.68, color=color, alpha=1.0, edgecolor="none", zorder=3)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, color="#1e293b")
        ax.set_title(
            f"{display_name} (n = {format_int_ro(n_tx)} zile)",
            loc="left",
            pad=6,
            color="#0f172a",
        )

        # Limita fixa 0-100%, fara sa treaca de linia de 100%
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%d%%"))

        for gx in [20, 40, 60, 80]:
            ax.axvline(gx, color="#cbd5e1", linestyle="--", linewidth=0.6, zorder=0)
        ax.axvline(100, color="#94a3b8", linestyle=":", linewidth=0.9, zorder=0)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#64748b")
        ax.spines["bottom"].set_color("#64748b")
        ax.spines["left"].set_linewidth(0.8)
        ax.spines["bottom"].set_linewidth(0.8)
        ax.tick_params(axis="both", colors="#334155")

        for bar, v in zip(bars, values):
            inside = v >= 20.0
            ax.text(
                v - 1.5 if inside else v + 1.5,
                bar.get_y() + bar.get_height() / 2,
                f"{v:.1f}%",
                va="center",
                ha="right" if inside else "left",
                fontsize=8.5,
                color="white" if inside else "#1e293b",
                fontweight="bold" if inside else "medium",
                zorder=5,
            )

    axes[-1].set_xlabel("Frecventa (% din zilele de consum)", labelpad=6, color="#0f172a")

    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def plot_basket_distribution(baskets_by_country, out_path):
    """Distributia numarului de alimente pe zi."""
    max_x = max(int(s.max()) for s in baskets_by_country.values())
    max_y = 0.0

    fig, ax = plt.subplots(figsize=(6.5, 4.1), dpi=300)
    fig.subplots_adjust(left=0.11, right=0.97, top=0.88, bottom=0.15)

    for _, stats_name, display_name, color in COUNTRIES:
        s = baskets_by_country[stats_name]
        vc = s.value_counts(normalize=True).sort_index() * 100.0
        xs = np.arange(1, max_x + 1)
        ys = np.array([vc.get(x, 0.0) for x in xs])
        max_y = max(max_y, float(ys.max()))

        ax.plot(
            xs, ys, color=color, linewidth=2.0, marker="o", markersize=3.2,
            label=f"{display_name} (medie = {s.mean():.1f}, mediana = {s.median():.0f})",
            zorder=3,
        )
        ax.fill_between(xs, ys, 0, color=color, alpha=0.10, zorder=2)

    ax.set_title("Distributia numarului de alimente distincte pe zi", pad=10, color="#0f172a")
    ax.set_xlabel("Numar de alimente distincte / zi (dimensiunea tranzactiei)", labelpad=6, color="#0f172a")
    ax.set_ylabel("Procent din zile (%)", labelpad=6, color="#0f172a")
    ax.set_xlim(0, max_x + 1)
    ax.set_xticks(range(0, max_x + 2, 5))
    ax.set_ylim(0, max_y * 1.12)

    ax.grid(axis="y", linestyle="--", linewidth=0.6, color="#cbd5e1", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#64748b")
    ax.spines["bottom"].set_color("#64748b")
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(axis="both", colors="#334155")

    ax.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", loc="upper right")

    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def main():
    all_stats = []
    all_top15 = []
    baskets_by_country = {}
    n_tx_by_country = {}

    for folder_key, stats_name, _, _ in COUNTRIES:
        stats, top15, basket_sizes = process_country(folder_key, stats_name)
        all_stats.append(stats)
        all_top15.append(top15)
        baskets_by_country[stats_name] = basket_sizes
        n_tx_by_country[stats_name] = stats["Tranzactii_zile"]

    df_stats = pd.DataFrame(all_stats)
    stats_path = os.path.join(RESULTS_DIR, "summary_stats.csv")
    df_stats.to_csv(stats_path, index=False)

    df_top15 = pd.concat(all_top15, ignore_index=True)
    top15_path = os.path.join(RESULTS_DIR, "top15_items_by_country.csv")
    df_top15.to_csv(top15_path, index=False)

    print("\n================ SUMAR DESCRIPTIV ================")
    print(df_stats.to_string(index=False))

    chart1_path = os.path.join(RESULTS_DIR, "top10_items_comparison.png")
    plot_top10_items(df_top15, n_tx_by_country, chart1_path)

    chart2_path = os.path.join(RESULTS_DIR, "basket_size_distribution.png")
    plot_basket_distribution(baskets_by_country, chart2_path)

    print("\nGrafice salvate (1:1 Word A4, 300 DPI):")
    print(f"  - {chart1_path} (16.5 x 19.8 cm)")
    print(f"  - {chart2_path} (16.5 x 10.4 cm)")
    print(f"Tabele salvate:\n  - {stats_path}\n  - {top15_path}")


if __name__ == "__main__":
    main()