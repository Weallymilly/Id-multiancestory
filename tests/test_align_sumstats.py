import numpy as np
import pandas as pd
import pytest

from src.align_sumstats import (
    SUMSTAT_COLUMNS,
    classify_allele_orientation,
    is_palindromic_snv,
    load_lifted_positions,
    load_sumstats,
    reverse_complement,
    write_liftover_bed,
)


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
