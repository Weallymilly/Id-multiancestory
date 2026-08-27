import os
from pathlib import Path
import tempfile
from typing import Mapping

import numpy as np
import pandas as pd


MATPLOTLIB_CACHE = Path(tempfile.gettempdir()) / "ld-multiancestry-matplotlib"
MATPLOTLIB_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MATPLOTLIB_CACHE))

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
SUSIE_DIR = ROOT / "results" / "susie_pilots"
MULTISUSIE_DIR = ROOT / "results" / "multisusie_pilot"
FIGURE_PATH = ROOT / "figs" / "fig6_multisusie_comparison.png"
TABLE_PATH = MULTISUSIE_DIR / "fads_L1_fit_comparison.csv"
PUBLISHED_PATH = SUSIE_DIR / "glgc_ldl_fads_robustness_L1.csv"

FIT_PATHS = {
    "EAS": SUSIE_DIR / "susie_eas_median_qc439_L1.npz",
    "EUR": SUSIE_DIR / "susie_eur_median_qc439_L1.npz",
    "EAS + EUR": MULTISUSIE_DIR / "multisusie_eas_eur_median_qc439_L1.npz",
}

COLORS = {
    "EAS": "#E69F00",
    "EUR": "#0072B2",
    "EAS + EUR": "#009E73",
}


def load_fit(path: Path) -> dict[str, np.ndarray]:
    """Load the arrays needed for a closed, reusable fit comparison."""
    required = {
        "L",
        "converged",
        "niter",
        "pip",
        "positions",
        "credible_set_membership",
    }
    with np.load(path) as archive:
        missing = sorted(required.difference(archive.files))
        if missing:
            raise ValueError(f"{path.name} is missing fit fields: {missing}")
        return {field: archive[field].copy() for field in required}


def credible_set_positions(fit: Mapping[str, np.ndarray]) -> np.ndarray:
    """Return the sorted union of all credible-set positions in a fit."""
    positions = np.asarray(fit["positions"], dtype=np.int64)
    membership = np.asarray(fit["credible_set_membership"], dtype=bool)
    if membership.ndim != 2 or membership.shape[1] != len(positions):
        raise ValueError("Credible-set membership must align with fit positions")
    return positions[membership.any(axis=0)]


def build_comparison_table(
    fits: Mapping[str, Mapping[str, np.ndarray]],
    published_positions: np.ndarray,
) -> pd.DataFrame:
    """Summarize matched L=1 local fits and their published-set overlap."""
    expected_models = {"EAS", "EUR", "EAS + EUR"}
    if set(fits) != expected_models:
        raise ValueError(f"fits must contain exactly {sorted(expected_models)}")

    reference_positions = np.asarray(fits["EAS + EUR"]["positions"], dtype=np.int64)
    if reference_positions.ndim != 1 or len(np.unique(reference_positions)) != len(
        reference_positions
    ):
        raise ValueError("Fit positions must be one-dimensional and unique")
    combined_cs = set(credible_set_positions(fits["EAS + EUR"]).tolist())
    published_positions = np.asarray(published_positions, dtype=np.int64)
    if published_positions.ndim != 1 or len(np.unique(published_positions)) != len(
        published_positions
    ):
        raise ValueError("Published positions must be one-dimensional and unique")

    rows = []
    combined_pip = np.asarray(fits["EAS + EUR"]["pip"], dtype=float)
    for model in ("EAS", "EUR", "EAS + EUR"):
        fit = fits[model]
        positions = np.asarray(fit["positions"], dtype=np.int64)
        pip = np.asarray(fit["pip"], dtype=float)
        if not np.array_equal(positions, reference_positions):
            raise ValueError("All fits must contain variants in identical order")
        if pip.shape != positions.shape or not np.isfinite(pip).all():
            raise ValueError(f"{model} returned invalid PIPs")
        if int(np.asarray(fit["L"]).item()) != 1:
            raise ValueError("All comparison fits must use L=1")
        if not bool(np.asarray(fit["converged"]).item()):
            raise ValueError(f"{model} fit did not converge")

        local_cs = set(credible_set_positions(fit).tolist())
        available_published = set(published_positions).intersection(positions)
        rows.append(
            {
                "model": model,
                "credible_set_size": len(local_cs),
                "maximum_pip": float(pip.max()),
                "top_position_b38": int(positions[np.argmax(pip)]),
                "iterations": int(np.asarray(fit["niter"]).item()),
                "published_variants_total": len(published_positions),
                "published_variants_available": len(available_published),
                "available_published_variants_in_cs": len(
                    available_published.intersection(local_cs)
                ),
                "pip_correlation_with_combined": float(
                    np.corrcoef(pip, combined_pip)[0, 1]
                ),
                "cs_overlap_with_combined": len(local_cs.intersection(combined_cs)),
                "cs_identical_to_combined": local_cs == combined_cs,
                "cs_size_ratio_to_combined": len(local_cs) / len(combined_cs),
            }
        )

    return pd.DataFrame(rows)


def plot_comparison(
    fits: Mapping[str, Mapping[str, np.ndarray]],
    summary: pd.DataFrame,
    published_size: int,
) -> plt.Figure:
    """Plot credible-set resolution and PIP similarity to the combined fit."""
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(12.5, 4.3),
        gridspec_kw={"width_ratios": [0.9, 1, 1]},
    )

    models = ["EAS", "EUR", "EAS + EUR"]
    sizes = [
        int(summary.loc[summary["model"] == model, "credible_set_size"].iloc[0])
        for model in models
    ]
    bars = axes[0].bar(
        ["EAS", "EUR", "Combined\n(same set as EUR)"],
        sizes,
        color=[COLORS[model] for model in models],
        width=0.68,
    )
    axes[0].bar_label(bars, padding=3, fontsize=10)
    axes[0].axhline(
        published_size,
        color="#555555",
        linestyle="--",
        linewidth=1.2,
        label=f"Published GLGC: {published_size} (external)",
    )
    axes[0].set_ylabel("Variants in 95% credible set")
    axes[0].set_title("A  Credible-set resolution", loc="left", fontweight="bold")
    axes[0].spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(0, max(sizes) * 1.18)
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")

    combined = fits["EAS + EUR"]
    combined_pip = np.asarray(combined["pip"], dtype=float)
    combined_members = np.asarray(
        combined["credible_set_membership"], dtype=bool
    ).any(axis=0)
    upper_limit = max(
        combined_pip.max(),
        np.asarray(fits["EAS"]["pip"]).max(),
        np.asarray(fits["EUR"]["pip"]).max(),
    ) * 1.08

    for axis, model, panel in zip(axes[1:], ("EAS", "EUR"), ("B", "C")):
        single_pip = np.asarray(fits[model]["pip"], dtype=float)
        axis.scatter(single_pip, combined_pip, s=12, color="#B8B8B8", alpha=0.55)
        axis.scatter(
            single_pip[combined_members],
            combined_pip[combined_members],
            s=35,
            color=COLORS["EAS + EUR"],
            edgecolor="white",
            linewidth=0.5,
            label="Combined CS variants",
            zorder=3,
        )
        axis.plot([0, upper_limit], [0, upper_limit], "--", color="#777777", lw=1)
        correlation = float(np.corrcoef(single_pip, combined_pip)[0, 1])
        axis.text(
            0.05,
            0.92,
            f"Pearson r = {correlation:.3f}",
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=9,
        )
        axis.set_xlim(-0.005, upper_limit)
        axis.set_ylim(-0.005, upper_limit)
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlabel(f"{model}-only PIP")
        axis.set_ylabel("Combined EAS + EUR PIP")
        axis.set_title(f"{panel}  Combined vs {model}", loc="left", fontweight="bold")
        axis.spines[["top", "right"]].set_visible(False)

    axes[2].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle(
        "Combined ancestry matches EUR resolution at FADS (L=1)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        "GLGC is an external multi-ancestry reference with different data; "
        "the dashed line is contextual, not a like-for-like local fit.",
        ha="center",
        fontsize=8,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.91))
    return fig


def main() -> None:
    """Write the matched comparison table and the project's Figure 6."""
    fits = {model: load_fit(path) for model, path in FIT_PATHS.items()}
    published = pd.read_csv(PUBLISHED_PATH)
    published_positions = published["POS_b38"].to_numpy(dtype=np.int64)
    summary = build_comparison_table(fits, published_positions)

    MULTISUSIE_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(TABLE_PATH, index=False)
    figure = plot_comparison(fits, summary, published_size=len(published_positions))
    figure.savefig(FIGURE_PATH, dpi=300, bbox_inches="tight")
    plt.close(figure)

    print(summary.to_string(index=False))
    print(f"Saved table: {TABLE_PATH}")
    print(f"Saved figure: {FIGURE_PATH}")


if __name__ == "__main__":
    main()
