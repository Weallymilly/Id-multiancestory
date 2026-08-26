import numpy as np
import pytest

from src.fine_mapping import (
    credible_set_overlap,
    find_inconsistent_perfect_ld_variants,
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
