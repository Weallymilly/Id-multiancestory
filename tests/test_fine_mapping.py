import numpy as np
import pytest

from src.fine_mapping import (
    credible_set_overlap,
    find_inconsistent_perfect_ld_variants,
    prepare_multisusie_inputs,
    run_multisusie_rss,
    sample_size_scenarios,
    validate_susie_inputs,
)


def test_sample_size_scenarios_returns_rounded_quartiles():
    result = sample_size_scenarios(np.array([100, 200, 300, 401]))

    assert result == {"q1": 175, "median": 250, "q3": 325}


def test_validate_susie_inputs_accepts_signed_correlation_matrix():
    z = np.array([2.0, -1.0])
    ld = np.array([[1.0, -0.4], [-0.4, 1.0]])

    result_z, result_ld = validate_susie_inputs(z, ld, 1000)

    np.testing.assert_array_equal(result_z, z)
    np.testing.assert_array_equal(result_ld, ld)
    assert result_z.dtype == np.float64
    assert result_ld.dtype == np.float64


@pytest.mark.parametrize(
    ("z", "ld", "n", "message"),
    [
        (np.array([1.0, 2.0]), np.eye(3), 1000, "shape"),
        (np.array([1.0, np.nan]), np.eye(2), 1000, "finite"),
        (np.array([1.0, 2.0]), np.array([[1.0, 0.2], [0.1, 1.0]]), 1000, "symmetric"),
        (np.array([1.0, 2.0]), np.eye(2), 1, "greater than one"),
        (
            np.array([1.0, 2.0]),
            np.array([[1.0, 1.2], [1.2, 1.0]]),
            1000,
            "between -1 and 1",
        ),
    ],
)
def test_validate_susie_inputs_rejects_invalid_inputs(z, ld, n, message):
    with pytest.raises(ValueError, match=message):
        validate_susie_inputs(z, ld, n)


def test_perfect_proxy_qc_excludes_member_with_worse_frequency_agreement():
    z = np.array([10.0, 2.0, 0.0])
    ld = np.array(
        [
            [1.0, 0.99995, 0.0],
            [0.99995, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )

    result = find_inconsistent_perfect_ld_variants(
        z,
        ld,
        sample_sizes=np.array([1000, 1000, 1000]),
        gwas_af=np.array([0.10, 0.29, 0.40]),
        panel_af=np.array([0.30, 0.30, 0.40]),
    )

    np.testing.assert_array_equal(result, [0])


def test_perfect_proxy_qc_keeps_consistent_pairs():
    result = find_inconsistent_perfect_ld_variants(
        z=np.array([3.0, 3.1]),
        ld=np.array([[1.0, 1.0], [1.0, 1.0]]),
        sample_sizes=np.array([1000, 1000]),
        gwas_af=np.array([0.20, 0.21]),
        panel_af=np.array([0.20, 0.20]),
    )

    assert result.size == 0


def test_perfect_proxy_qc_rejects_ambiguous_inconsistent_pairs():
    with pytest.raises(ValueError, match="no clear frequency-based exclusion"):
        find_inconsistent_perfect_ld_variants(
            z=np.array([10.0, 2.0]),
            ld=np.array([[1.0, 1.0], [1.0, 1.0]]),
            sample_sizes=np.array([1000, 1000]),
            gwas_af=np.array([0.10, 0.11]),
            panel_af=np.array([0.20, 0.20]),
        )


def test_credible_set_overlap_tracks_unavailable_published_variants():
    result = credible_set_overlap(
        published_positions=np.array([100, 200, 999]),
        fit_positions=np.array([100, 200, 300]),
        credible_set_membership=np.array(
            [
                [False, True, True],
                [False, False, True],
            ]
        ),
    )

    assert result["published_total"] == 3
    assert result["published_available"] == 2
    assert result["published_in_local_cs"] == 1
    np.testing.assert_array_equal(result["unavailable_positions"], [999])
    np.testing.assert_array_equal(result["overlap_positions"], [200])
    np.testing.assert_array_equal(result["local_cs_positions"], [200, 300])


def test_prepare_multisusie_inputs_aligns_populations_and_applies_qc():
    harmonized = {
        "positions": np.array([100, 200, 300]),
        "panel_ref": np.array(["A", "C", "G"]),
        "panel_alt": np.array(["G", "T", "A"]),
    }
    for population, scale in (("eas", 1.0), ("eur", 2.0)):
        z = np.array([10.0, 2.0, 0.5])
        se = np.full(3, 0.1 * scale)
        harmonized.update(
            {
                f"z_{population}": z,
                f"beta_{population}": z * se,
                f"se_{population}": se,
                f"n_{population}": np.array([1000, 1100, 1200]) * scale,
                f"gwas_af_{population}": np.array([0.10, 0.29, 0.40]),
                f"panel_af_{population}": np.array([0.30, 0.30, 0.40]),
                f"ld_{population}": np.array(
                    [
                        [1.0, 0.99995, 0.0],
                        [0.99995, 1.0, 0.0],
                        [0.0, 0.0, 1.0],
                    ]
                ),
            }
        )

    result = prepare_multisusie_inputs(harmonized, var_y=(1.0, 1.5))

    np.testing.assert_array_equal(result["excluded_indices"], [0])
    np.testing.assert_array_equal(result["positions"], [200, 300])
    np.testing.assert_array_equal(result["b_list"][0], [0.2, 0.05])
    np.testing.assert_array_equal(result["b_list"][1], [0.4, 0.1])
    assert result["R_list"][0].shape == (2, 2)
    assert result["population_sizes"] == [1150, 2300]
    assert result["varY_list"] == [1.0, 1.5]


def test_prepare_multisusie_inputs_rejects_misaligned_effect_statistics():
    harmonized = {
        "positions": np.array([100, 200]),
        "panel_ref": np.array(["A", "C"]),
        "panel_alt": np.array(["G", "T"]),
    }
    for population in ("eas", "eur"):
        harmonized.update(
            {
                f"z_{population}": np.array([2.0, 1.0]),
                f"beta_{population}": np.array([0.3, 0.1]),
                f"se_{population}": np.array([0.1, 0.1]),
                f"n_{population}": np.array([1000, 1000]),
                f"gwas_af_{population}": np.array([0.2, 0.3]),
                f"panel_af_{population}": np.array([0.2, 0.3]),
                f"ld_{population}": np.eye(2),
            }
        )

    with pytest.raises(ValueError, match="does not match z-score"):
        prepare_multisusie_inputs(harmonized)


def test_run_multisusie_rss_returns_valid_fit_without_mutating_inputs():
    ld = np.array([[1.0, 0.2], [0.2, 1.0]])
    beta = np.array([0.1, 0.01])
    se = np.array([0.05, 0.05])
    R_list = [ld.copy(), ld.copy()]
    b_list = [beta.copy(), beta.copy()]
    s_list = [se.copy(), se.copy()]
    originals = [array.copy() for array in R_list + b_list + s_list]

    result = run_multisusie_rss(
        R_list=R_list,
        population_sizes=[1000, 1000],
        b_list=b_list,
        s_list=s_list,
        varY_list=[1.0, 1.0],
        L=1,
        max_iter=20,
    )

    assert bool(result["converged"])
    assert result["pip"].shape == (2,)
    assert result["alpha"].shape == (1, 2)
    assert result["credible_set_membership"].shape[1] == 2
    for current, original in zip(R_list + b_list + s_list, originals):
        np.testing.assert_array_equal(current, original)
