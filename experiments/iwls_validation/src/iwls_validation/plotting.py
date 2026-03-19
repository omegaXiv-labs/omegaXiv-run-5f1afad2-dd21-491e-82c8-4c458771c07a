from __future__ import annotations

from pathlib import Path
import textwrap

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D


def apply_theme() -> None:
    sns.set_theme(style="whitegrid", context="talk", palette="colorblind")
    plt.rcParams.update(
        {
            "axes.titlesize": 16,
            "axes.labelsize": 13,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 10,
            "figure.titlesize": 13,
        }
    )


def _short_method_name(name: str) -> str:
    mapping = {
        "stability_aware_composite": "stab-aware",
        "random_source_plus_IWLS": "random + IWLS",
        "mmd_nearest_source_plus_IWLS": "MMD-nearest + IWLS",
        "wasserstein_nearest_source_plus_IWLS": "Wass-nearest + IWLS",
        "pooled_source_IWLS": "pooled IWLS",
        "single_source_unweighted_LS": "single unweighted LS",
        "mixed_shift_gate_plus_composite": "gate + composite",
        "oracle_best_source_retrospective": "oracle best src",
    }
    if name in mapping:
        return mapping[name]
    return name.replace("_", " ")


def _wrap_label(text: str, width: int = 24) -> str:
    return "\n".join(textwrap.wrap(text, width=width))


def plot_multi_panel_results(summary_df: pd.DataFrame, out_pdf: Path) -> None:
    apply_theme()
    fig, axes = plt.subplots(1, 3, figsize=(20, 6), constrained_layout=False)

    panel_settings = ["A", "B", "C"]
    for idx, setting in enumerate(panel_settings):
        ax = axes[idx]
        sdf = summary_df[summary_df["setting"] == setting].copy()
        sdf = sdf.sort_values("target_mse_mean", ascending=True)
        if sdf.empty:
            continue
        sdf["method_label"] = sdf["method"].map(_short_method_name).map(_wrap_label)
        x = range(len(sdf))
        y = sdf["target_mse_mean"]
        yerr_low = y - sdf["target_mse_ci_low"]
        yerr_high = sdf["target_mse_ci_high"] - y

        ax.errorbar(
            x,
            y,
            yerr=[yerr_low, yerr_high],
            fmt="o",
            capsize=4,
            label="Method mean ± 95% CI",
        )
        ax.set_xticks(list(x))
        ax.set_xticklabels(sdf["method_label"], rotation=20, ha="right")
        ax.set_ylabel("Target MSE (squared error units)")
        ax.set_xlabel("Method")
        ax.set_title(f"Setting {setting}")
        ax.grid(True, axis="y", alpha=0.35)

    fig.suptitle(
        "Caption: Cross-setting comparison of IWLS source selection methods with 95% CI across five seeds",
        fontsize=12,
        y=0.99,
    )
    legend_handle = Line2D([0], [0], marker="o", linestyle="None", color="#1f77b4", label="Method mean ± 95% CI")
    fig.legend(handles=[legend_handle], loc="upper right", bbox_to_anchor=(0.985, 0.985), frameon=True, ncol=1)
    fig.subplots_adjust(top=0.90, bottom=0.24, wspace=0.20)
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)


def plot_stability_tradeoff(results_df: pd.DataFrame, out_pdf: Path) -> None:
    apply_theme()
    fig, axes = plt.subplots(1, 2, figsize=(19, 6), constrained_layout=False)
    style_markers = {"A": "o", "B": "X", "C": "s"}
    order = sorted(results_df["method"].unique())
    style_order = sorted(results_df["setting"].unique())

    ax0 = axes[0]
    sns.scatterplot(
        data=results_df,
        x="ess",
        y="target_mse",
        hue="method",
        style="setting",
        hue_order=order,
        style_order=style_order,
        markers=style_markers,
        s=70,
        alpha=0.82,
        ax=ax0,
        legend=False,
    )
    ax0.set_xlabel("Effective sample size (ESS)")
    ax0.set_ylabel("Target MSE (squared error units)")
    ax0.set_title("ESS vs Target Error")
    ax0.grid(True, alpha=0.35)

    ax1 = axes[1]
    sns.scatterplot(
        data=results_df,
        x="condition_number",
        y="target_mse",
        hue="method",
        style="setting",
        hue_order=order,
        style_order=style_order,
        markers=style_markers,
        s=70,
        alpha=0.82,
        ax=ax1,
        legend=False,
    )
    ax1.set_xlabel("Condition number κ(XᵀWX)")
    ax1.set_ylabel("Target MSE (squared error units)")
    ax1.set_title("Conditioning vs Target Error")
    ax1.grid(True, alpha=0.35)

    method_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markersize=7,
            label=_short_method_name(method),
            color=sns.color_palette("colorblind", n_colors=len(order))[idx],
        )
        for idx, method in enumerate(order)
    ]
    setting_handles = [
        Line2D(
            [0],
            [0],
            marker=style_markers[str(setting)],
            linestyle="None",
            color="black",
            markersize=7,
            label=f"Setting {setting}",
        )
        for setting in style_order
    ]
    fig.legend(
        handles=method_handles,
        title="Method",
        loc="lower center",
        bbox_to_anchor=(0.50, 0.04),
        frameon=True,
        ncol=4,
    )
    fig.legend(
        handles=setting_handles,
        title="Setting",
        loc="lower center",
        bbox_to_anchor=(0.50, 0.17),
        frameon=True,
        ncol=3,
    )

    fig.suptitle(
        "Caption: Stability diagnostics versus target performance for all settings and baselines",
        fontsize=12,
        y=0.99,
    )
    fig.subplots_adjust(top=0.74, bottom=0.30, wspace=0.10)
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)


def plot_ablation_vs_pooled(ablation_df: pd.DataFrame, out_pdf: Path) -> None:
    if ablation_df.empty:
        return

    apply_theme()
    fig, axes = plt.subplots(1, 2, figsize=(20, 6), constrained_layout=False)

    ax0 = axes[0]
    sns.scatterplot(
        data=ablation_df,
        x="pooled_gap_mean",
        y="holm_adjusted_p",
        hue="ratio_estimator",
        style="clipping",
        size="gamma",
        sizes=(35, 140),
        alpha=0.85,
        ax=ax0,
    )
    ax0.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax0.axhline(0.05, color="black", linestyle=":", linewidth=1.0)
    ax0.set_xlabel("Mean MSE gap: stability - pooled (lower is better)")
    ax0.set_ylabel("Holm-adjusted p-value")
    ax0.set_title("Ablation significance vs pooled IWLS")
    handles0, labels0 = ax0.get_legend_handles_labels()
    ax0.legend(
        handles0,
        labels0,
        loc="upper left",
        bbox_to_anchor=(0.0, 1.0),
        frameon=True,
        ncol=1,
    )
    ax0.grid(True, alpha=0.35)

    ax1 = axes[1]
    top = ablation_df.nsmallest(10, columns=["holm_adjusted_p", "pooled_gap_mean"]).copy()
    top["cfg_id"] = [f"cfg_{idx:02d}" for idx in range(len(top))]
    top["label"] = (
        top["cfg_id"]
        + ": a="
        + top["alpha"].map(lambda v: f"{v:.1f}")
        + ", b="
        + top["beta"].map(lambda v: f"{v:.1f}")
        + ", g="
        + top["gamma"].map(lambda v: f"{v:.1f}")
        + ", clip="
        + top["clipping"].astype(str)
    )
    sns.barplot(data=top, x="pooled_gap_mean", y="cfg_id", hue="adaptive_gamma", ax=ax1)
    for i, label in enumerate(top["label"].tolist()):
        ax1.text(
            0.98,
            i,
            _wrap_label(label, width=34),
            transform=ax1.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=9,
        )
    ax1.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax1.set_xlabel("Mean MSE gap: stability - pooled")
    ax1.set_ylabel("Top ablation configurations (ID)")
    ax1.set_title("Best pooled-gap configurations")
    ax1.legend(loc="lower right", frameon=True, ncol=1)
    ax1.grid(True, axis="x", alpha=0.35)

    fig.suptitle("Caption: Pooled-IWLS-focused ablation over stability calibration controls", fontsize=12, y=0.99)
    fig.subplots_adjust(top=0.90, bottom=0.12, wspace=0.12)
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)
