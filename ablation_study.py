import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from advanced_evaluator import run_full_evaluation

RESULTS_DIR = "results"


def ensure_results_dir():
    os.makedirs(RESULTS_DIR, exist_ok=True)


def save_results_csv(all_metrics):
    ensure_results_dir()
    df = pd.DataFrame(all_metrics)
    csv_path = os.path.join(RESULTS_DIR, "ablation_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved ablation results -> {csv_path}")
    return df


def plot_metric_comparison(df, metric, title, filename):
    ensure_results_dir()

    fig, ax = plt.subplots(figsize=(10, 6))

    colors = ["#2196F3", "#4CAF50", "#FF9800", "#E91E63"]
    bars = ax.bar(df["system"], df[metric], color=colors, edgecolor="white", linewidth=1.5)

    for bar, val in zip(bars, df[metric]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.3f}", ha="center", va="bottom", fontweight="bold", fontsize=11)

    ax.set_title(title, fontsize=16, fontweight="bold", pad=15)
    ax.set_ylabel(metric.upper(), fontsize=12)
    ax.set_ylim(0, min(1.0, max(df[metric]) * 1.3 + 0.05))
    ax.set_xticklabels(df["system"], rotation=15, ha="right", fontsize=9)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    save_path = os.path.join(RESULTS_DIR, filename)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved chart -> {save_path}")


def plot_combined_comparison(df):
    ensure_results_dir()

    fig, ax = plt.subplots(figsize=(14, 7))

    metrics = ["precision", "recall", "f1", "map", "ndcg"]
    x = np.arange(len(df["system"]))
    width = 0.15
    colors = ["#2196F3", "#4CAF50", "#FF9800", "#E91E63", "#9C27B0"]

    for i, metric in enumerate(metrics):
        offset = (i - len(metrics) / 2 + 0.5) * width
        bars = ax.bar(x + offset, df[metric], width, label=metric.upper(), color=colors[i], edgecolor="white")

    ax.set_title("Ablation Study: All Metrics Comparison", fontsize=16, fontweight="bold", pad=15)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(df["system"], rotation=15, ha="right", fontsize=9)
    ax.legend(loc="upper left", fontsize=10, framealpha=0.9)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    save_path = os.path.join(RESULTS_DIR, "ablation_combined.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved combined chart -> {save_path}")


def print_ablation_table(df):
    print("\n" + "=" * 80)
    print("ABLATION STUDY RESULTS")
    print("=" * 80)
    print(f"\n{'Model':<35} {'Precision':>10} {'Recall':>10} {'F1':>10} {'MAP':>10} {'NDCG':>10}")
    print("-" * 85)
    for _, row in df.iterrows():
        print(f"{row['system']:<35} {row['precision']:>10.3f} {row['recall']:>10.3f} {row['f1']:>10.3f} {row['map']:>10.3f} {row['ndcg']:>10.3f}")
    print("=" * 85)

    print("\nANALYSIS:")
    baseline = df.iloc[0]
    for i in range(1, len(df)):
        row = df.iloc[i]
        p_diff = row["precision"] - baseline["precision"]
        r_diff = row["recall"] - baseline["recall"]
        f1_diff = row["f1"] - baseline["f1"]
        sign_p = "+" if p_diff >= 0 else ""
        sign_r = "+" if r_diff >= 0 else ""
        sign_f = "+" if f1_diff >= 0 else ""
        print(f"\n  {row['system']} vs Baseline:")
        print(f"    Precision: {sign_p}{p_diff:.3f} | Recall: {sign_r}{r_diff:.3f} | F1: {sign_f}{f1_diff:.3f}")


def run_ablation_study():
    print("=" * 60)
    print("ABLATION STUDY")
    print("=" * 60)

    all_metrics = run_full_evaluation()

    df = save_results_csv(all_metrics)

    print_ablation_table(df)

    plot_metric_comparison(df, "precision", "Precision Comparison Across Systems", "precision_comparison.png")
    plot_metric_comparison(df, "recall", "Recall Comparison Across Systems", "recall_comparison.png")
    plot_metric_comparison(df, "f1", "F1-Score Comparison Across Systems", "f1_comparison.png")
    plot_metric_comparison(df, "map", "MAP Comparison Across Systems", "map_comparison.png")
    plot_metric_comparison(df, "ndcg", "NDCG@5 Comparison Across Systems", "ndcg_comparison.png")
    plot_combined_comparison(df)

    print(f"\nAll results and charts saved to '{RESULTS_DIR}/' directory.")

    return df


if __name__ == "__main__":
    run_ablation_study()
