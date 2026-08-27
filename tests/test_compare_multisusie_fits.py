import numpy as np

from scripts.compare_multisusie_fits import build_comparison_table


def make_fit(pip, credible_set):
    membership = np.zeros((1, 3), dtype=bool)
    membership[0, credible_set] = True
    return {
        "L": np.array(1),
        "converged": np.array(True),
        "niter": np.array(4),
        "pip": np.asarray(pip, dtype=float),
        "positions": np.array([100, 200, 300]),
        "credible_set_membership": membership,
    }


def test_build_comparison_table_tracks_resolution_and_published_overlap():
    fits = {
        "EAS": make_fit([0.5, 0.3, 0.2], [0, 1, 2]),
        "EUR": make_fit([0.7, 0.2, 0.1], [0, 1]),
        "EAS + EUR": make_fit([0.8, 0.15, 0.05], [0, 1]),
    }

    result = build_comparison_table(fits, np.array([100, 999]))
    result = result.set_index("model")

    assert result.loc["EAS", "credible_set_size"] == 3
    assert result.loc["EUR", "credible_set_size"] == 2
    assert result.loc["EAS + EUR", "credible_set_size"] == 2
    assert result.loc["EAS", "cs_size_ratio_to_combined"] == 1.5
    assert not bool(result.loc["EAS", "cs_identical_to_combined"])
    assert bool(result.loc["EUR", "cs_identical_to_combined"])
    assert result.loc["EUR", "published_variants_available"] == 1
    assert result.loc["EUR", "available_published_variants_in_cs"] == 1
