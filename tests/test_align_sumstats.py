import numpy as np
import pandas as pd
import pytest

from src.align_sumstats import (
    SUMSTAT_COLUMNS,
    align_sumstats_to_panel,
    build_shared_panel_table,
    classify_allele_orientation,
    intersect_harmonized_ancestries,
    is_palindromic_snv,
    load_lifted_positions,
    load_sumstats,
    reverse_complement,
    subset_ld_matrix,
    write_liftover_bed,
)


def make_panel():
    return pd.DataFrame(
        {
            "ld_idx": [0, 1, 2, 3],
            "POS_b38": [100, 200, 300, 400],
            "idx_eas": [10, 11, 12, 13],
            "idx_eur": [20, 21, 22, 23],
            "panel_ref": ["A", "C", "A", "A"],
            "panel_alt": ["G", "T", "T", "C"],
            "panel_af_eas": [0.2, 0.3, 0.4, 0.5],
            "panel_af_eur": [0.25, 0.35, 0.45, 0.55],
        }
    )


def make_lifted_sumstats(rows):
    columns = [
        "row_id",
        "POS_b38",
        "REF",
        "ALT",
        "N",
        "POOLED_ALT_AF",
        "EFFECT_SIZE",
        "SE",
        "z",
    ]
    return pd.DataFrame(rows, columns=columns)


def write_toy_sumstats(path):
    rows = [
        ["rs1", 11, " 100", "a", "g", 1000, 1, 0.25, 0.2, 0.1, 1, 0.1, 1, 0.1],
        ["rs2", 11, " 200", "N", "A", 1000, 1, 0.10, 0.3, 0.1, 1, 0.1, 1, 0.1],
        ["rs3", 11, " 300", "C", "T", 1000, 1, 0.40, -0.4, 0.2, 1, 0.1, 1, 0.1],
        ["rs4", 11, " 400", "G", "A", 1000, 1, 0.30, 0.5, 0.0, 1, 0.1, 1, 0.1],
    ]
    pd.DataFrame(rows, columns=SUMSTAT_COLUMNS).to_csv(
        path,
        sep="\t",
        header=False,
        index=False,
    )


def test_load_sumstats_normalizes_filters_and_computes_z(tmp_path):
    input_path = tmp_path / "sumstats.tsv"
    write_toy_sumstats(input_path)

    result = load_sumstats(input_path)

    assert result["rsID"].tolist() == ["rs1", "rs3"]
    assert result["REF"].tolist() == ["A", "C"]
    assert result["ALT"].tolist() == ["G", "T"]
    assert result["POS_b37"].tolist() == [100, 300]
    assert result["row_id"].tolist() == [0, 1]
    np.testing.assert_allclose(result["z"], [2.0, -2.0])
    assert np.isfinite(result["z"]).all()


def test_write_liftover_bed_uses_zero_based_half_open_coordinates(tmp_path):
    input_path = tmp_path / "sumstats.tsv"
    output_path = tmp_path / "sumstats_b37.bed"
    write_toy_sumstats(input_path)
    sumstats = load_sumstats(input_path)

    write_liftover_bed(sumstats, output_path)

    lines = output_path.read_text().splitlines()
    assert lines == ["chr11\t99\t100\t0", "chr11\t299\t300\t1"]


def test_load_lifted_positions_reattaches_rows_by_row_id(tmp_path):
    input_path = tmp_path / "sumstats.tsv"
    lifted_path = tmp_path / "sumstats_b38.bed"
    write_toy_sumstats(input_path)
    sumstats = load_sumstats(input_path)
    lifted_path.write_text("chr11\t399\t400\t1\nchr11\t199\t200\t0\n")

    result = load_lifted_positions(sumstats, lifted_path)

    assert result["row_id"].tolist() == [0, 1]
    assert result["POS_b37"].tolist() == [100, 300]
    assert result["POS_b38"].tolist() == [200, 400]


def test_load_lifted_positions_rejects_non_point_intervals(tmp_path):
    input_path = tmp_path / "sumstats.tsv"
    lifted_path = tmp_path / "bad_b38.bed"
    write_toy_sumstats(input_path)
    sumstats = load_sumstats(input_path)
    lifted_path.write_text("chr11\t199\t201\t0\n")

    with pytest.raises(ValueError, match="exactly one base"):
        load_lifted_positions(sumstats, lifted_path)

@pytest.mark.parametrize(
    ("allele", "expected"),
    [("A", "T"), ("C", "G"), ("AC", "GT"), ("ACG", "CGT")],
)
def test_reverse_complement(allele, expected):
    assert reverse_complement(allele) == expected


@pytest.mark.parametrize("allele", ["", "AN"])
def test_reverse_complement_rejects_invalid_alleles(allele):
    with pytest.raises(ValueError):
        reverse_complement(allele)


@pytest.mark.parametrize(
    ("ref", "alt", "expected"),
    [
        ("A", "T", True),
        ("T", "A", True),
        ("C", "G", True),
        ("A", "G", False),
        ("AT", "TA", False),
    ],
)
def test_is_palindromic_snv(ref, alt, expected):
    assert is_palindromic_snv(ref, alt) is expected


@pytest.mark.parametrize(
    ("gwas_ref", "gwas_alt", "panel_ref", "panel_alt", "expected"),
    [
        ("A", "G", "A", "G", "exact"),
        ("G", "A", "A", "G", "swapped"),
        ("T", "C", "A", "G", "strand_exact"),
        ("C", "T", "A", "G", "strand_swapped"),
        ("A", "T", "A", "T", "palindromic"),
        ("T", "A", "A", "T", "palindromic"),
        ("A", "T", "C", "G", "mismatch"),
        ("A", "C", "A", "G", "mismatch"),
        ("AT", "A", "AT", "A", "exact"),
    ],
)
def test_classify_allele_orientation(
    gwas_ref,
    gwas_alt,
    panel_ref,
    panel_alt,
    expected,
):
    assert (
        classify_allele_orientation(gwas_ref, gwas_alt, panel_ref, panel_alt)
        == expected
    )


def test_build_shared_panel_table_drops_discordant_alleles_and_preserves_ld_idx():
    result = build_shared_panel_table(
        shared_ids=np.array([100, 200, 300]),
        idx_eas=np.array([0, 1, 2]),
        idx_eur=np.array([1, 2, 0]),
        eas_ref=np.array(["A", "C", "G"]),
        eas_alt=np.array(["G", "T", "A"]),
        eas_af=np.array([0.1, 0.2, 0.3]),
        eur_ref=np.array(["G", "A", "C"]),
        eur_alt=np.array(["A", "G", "G"]),
        eur_af=np.array([0.3, 0.1, 0.2]),
    )

    assert result["POS_b38"].tolist() == [100, 300]
    assert result["ld_idx"].tolist() == [0, 2]
    assert result["idx_eur"].tolist() == [1, 0]


def test_align_sumstats_to_panel_transforms_exact_and_swapped_rows():
    sumstats = make_lifted_sumstats(
        [
            [0, 100, "A", "G", 1000, 0.2, 0.3, 0.1, 3.0],
            [1, 200, "T", "C", 900, 0.8, -0.4, 0.2, -2.0],
        ]
    )

    result = align_sumstats_to_panel(make_panel(), sumstats)

    assert result["orientation"].tolist() == ["exact", "swapped"]
    np.testing.assert_allclose(result["beta_aligned"], [0.3, 0.4])
    np.testing.assert_allclose(result["z_aligned"], [3.0, 2.0])
    np.testing.assert_allclose(result["af_aligned"], [0.2, 0.2])
    np.testing.assert_allclose(result["SE"], [0.1, 0.2])
    assert result["N"].tolist() == [1000, 900]


def test_align_sumstats_to_panel_drops_palindromic_and_mismatch_rows():
    sumstats = make_lifted_sumstats(
        [
            [0, 300, "A", "T", 1000, 0.2, 0.3, 0.1, 3.0],
            [1, 400, "A", "G", 1000, 0.2, 0.3, 0.1, 3.0],
        ]
    )

    result = align_sumstats_to_panel(make_panel(), sumstats)

    assert result.empty


def test_align_sumstats_to_panel_rejects_duplicate_usable_rows():
    sumstats = make_lifted_sumstats(
        [
            [0, 100, "A", "G", 1000, 0.2, 0.3, 0.1, 3.0],
            [1, 100, "G", "A", 1000, 0.8, -0.3, 0.1, -3.0],
        ]
    )

    with pytest.raises(ValueError, match="Multiple usable GWAS rows"):
        align_sumstats_to_panel(make_panel(), sumstats)


def test_intersect_harmonized_ancestries_keeps_shared_ld_order():
    eas_sumstats = make_lifted_sumstats(
        [
            [0, 200, "C", "T", 1000, 0.3, 0.2, 0.1, 2.0],
            [1, 100, "A", "G", 1000, 0.2, 0.3, 0.1, 3.0],
        ]
    )
    eur_sumstats = make_lifted_sumstats(
        [
            [0, 300, "A", "G", 2000, 0.4, 0.1, 0.1, 1.0],
            [1, 200, "T", "C", 2000, 0.7, -0.2, 0.1, -2.0],
        ]
    )
    eas = align_sumstats_to_panel(make_panel(), eas_sumstats)
    eur = align_sumstats_to_panel(make_panel(), eur_sumstats)

    result = intersect_harmonized_ancestries(eas, eur)

    assert result["POS_b38"].tolist() == [200]
    assert result["ld_idx"].tolist() == [1]
    np.testing.assert_allclose(result["z_eas"], [2.0])
    np.testing.assert_allclose(result["z_eur"], [2.0])


def test_subset_ld_matrix_uses_requested_order_and_preserves_signed_ld():
    ld = np.array(
        [
            [1.0, 0.2, -0.4],
            [0.2, 1.0, 0.7],
            [-0.4, 0.7, 1.0],
        ]
    )

    result = subset_ld_matrix(ld, np.array([2, 0]))

    np.testing.assert_allclose(result, [[1.0, -0.4], [-0.4, 1.0]])


@pytest.mark.parametrize(
    ("ld", "idx", "message"),
    [
        (np.ones((2, 3)), np.array([0, 1]), "square"),
        (np.eye(2), np.array([0, 0]), "unique"),
        (np.eye(2), np.array([0, 2]), "out-of-bounds"),
        (np.array([[1.0, 0.2], [0.1, 1.0]]), np.array([0, 1]), "symmetric"),
        (np.array([[0.9, 0.0], [0.0, 1.0]]), np.array([0, 1]), "diagonal"),
    ],
)
def test_subset_ld_matrix_rejects_invalid_inputs(ld, idx, message):
    with pytest.raises(ValueError, match=message):
        subset_ld_matrix(ld, idx)
