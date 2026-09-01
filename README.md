# ld-multiancestry

An exact linkage disequilibrium (LD) pipeline that benchmarks CPU/GPU bottlenecks, measures ancestry-specific LD at the **FADS** locus, and tests how those differences affect ancestry-specific and joint fine-mapping.

This is a focused computational study, not a new fine-mapping method. Its main contribution is connecting an implementation question—where exact dense LD becomes expensive—to a scientific example in which the choice of ancestry-specific LD panel changes fine-mapping resolution.

## Results

- Vectorizing exact LD had the largest CPU impact in the recorded 5,000-variant benchmark: NumPy took 0.091 seconds versus 784.8 seconds for nested Python loops (about 8,650× faster). PyTorch CPU took 0.107 seconds.
- On an NVIDIA RTX 4070 Ti, pinning the host output and dividing in place removed two implementation artifacts. The output copy reached about 24–26 GB/s through 20,000 variants and 16 GB/s at 30,000 variants; returning the dense variant-by-variant matrix to CPU still took 2.1–3.5× as long as the measured GPU compute stage across 5,000–30,000 variants.
- In the 270 kb FADS window, EAS and EUR LD patterns were related but not interchangeable: the correlation between their off-diagonal pairwise r² values was 0.742. At 100–270 kb, mean r² was 0.0271 in EAS and 0.0121 in EUR.
- With one causal effect (`L=1`), the EAS-only 95% credible set contained 43 variants, whereas the EUR-only and combined EAS+EUR sets each contained 7 variants. The combined set matched the EUR set exactly, so this pilot did not improve resolution beyond the much larger EUR study.

Selected compact numerical outputs supporting the analysis are tracked in [`results/public`](results/public/). The same-machine timings behind Figure 1 are tracked separately in [`results/all_vs_gpu.csv`](results/all_vs_gpu.csv) because that is the path written by the benchmark script.

## Questions

1. How much runtime is removed by replacing nested Python loops with vectorized NumPy, PyTorch CPU, or CUDA implementations of the same exact LD calculation?
2. How different are EAS and EUR LD patterns at the FADS locus after applying the same variant-level quality control?
3. Does joint EAS+EUR fine-mapping narrow the credible set beyond either ancestry-specific analysis in this example?

## Exact LD benchmark

For a genotype matrix \(G\) with variants in rows and samples in columns, each implementation standardizes the rows and computes

$$
R = \frac{G_{\mathrm{std}}G_{\mathrm{std}}^{\mathsf T}}{n_{\mathrm{samples}}-1}.
$$

The dense output requires quadratic memory in the number of variants. The matrix multiplication also grows quadratically in variants for a fixed sample count, so changing hardware cannot remove the output-size bottleneck.

![Runtime of the exact LD implementations](figs/fig1_speedup_curves_v3_gpu.png)

Figure 1 is a same-machine rerun on the CUDA workstation, so its NumPy, PyTorch CPU, and GPU series are directly comparable as implementation timings on that system. The 0.091-second NumPy, 0.107-second PyTorch CPU, and 784.8-second nested-loop results highlighted above come from a separate Mac CPU run; they are not the 5,000-variant points plotted in Figure 1. All timings use 600 synthetic samples and the minimum of three repetitions, except each slow nested-loop timing, which used one repetition. The initial large-window GPU series below excludes the final device-to-host transfer and predates the in-place-division fix, so it is an exploratory compute-focused sweep rather than an end-to-end result. The later decomposition removes the 30,000-variant allocation artifact visible in this early series.

![Compute-focused GPU benchmark at large variant counts](figs/fig2_gpu_large_n.png)

Decomposing GPU runtime after pinning the destination and dividing in place shows why compute-only timing is incomplete: transferring an \(m \times m\) LD matrix back to CPU still costs more than the measured GPU compute stage, whereas sending the \(m \times 600\) genotype matrix to the GPU is comparatively cheap. A fully pinned output also grows quadratically in non-swappable host memory, so larger production transfers would need a tiled design rather than one monolithic destination.

![GPU runtime separated into transfer and compute stages](figs/fig3_gpu_decomposed_v2.png)

## FADS ancestry comparison

The analysis uses chromosome 11 positions 61,700,000–61,970,000 on GRCh38. Genotypes came from the [IGSR/1000 Genomes high-coverage collection](https://www.internationalgenome.org/data-portal/data-collections/1000genomes_30x/), which contains 3,202 samples aligned to GRCh38. This project subsets 585 EAS and 633 EUR samples, then filters each ancestry separately at minor-allele frequency >1% and missingness <5%.

After filtering, 783 EAS and 805 EUR variants remained. The LD comparison uses 552 shared biallelic positions; this position-only intersection does not yet require the EAS and EUR REF/ALT alleles to agree. Missing dosages are mean-imputed within ancestry before exact LD is calculated. The later GWAS harmonization step removes two panel-allele-discordant positions, leaving 550 allele-concordant variants.

![EAS and EUR LD at the FADS locus](figs/fig5_fads_ld_heatmaps.png)

Across all off-diagonal pairs, mean r² was 0.0851 in EAS and 0.0755 in EUR. Using r² ≥0.8 as “strong” and r² ≤0.2 as “weak,” 2,602 pairs were strong in both panels, 207 were EAS-strong/EUR-weak, and 124 were EUR-strong/EAS-weak. These are descriptive results for this locus and reference panel; they are not evidence for a general biological explanation by themselves.

## Fine-mapping pilot

Ancestry-specific LDL inverse-normal summary statistics come from the [2021 Global Lipids Genetics Consortium results](https://csg.sph.umich.edu/willer/public/glgc-lipids2021/). GRCh37 positions were mapped to GRCh38 with [UCSC liftOver](https://genome.ucsc.edu/cgi-bin/hgLiftOver), then aligned to the same reference-panel alleles used for LD.

The alignment proceeded from 552 shared panel variants to 550 allele-concordant variants and then 440 variants with usable EAS and EUR statistics. A deterministic consistency check removed one variant involved in a perfect-LD/sign conflict, leaving 439 variants for the primary fits. Median per-variant sample sizes were 76,673 for EAS and 1,222,920 for EUR.

The primary comparison fixes `L=1` in [SuSiE-RSS](https://stephenslab.github.io/susieR/articles/rss.html) and [MultiSuSiE](https://github.com/jordanero/MultiSuSiE), matching a single-causal-effect comparison rather than claiming the locus truly has only one causal variant. MultiSuSiE uses `rho=0.75` and `varY=[1,1]`; the latter treats the inverse-normal phenotype as standardized and remains a provisional assumption.

![Ancestry-specific and combined fine-mapping comparison](figs/fig6_multisusie_comparison.png)

The combined 7-variant credible set was 6.1× smaller than the EAS-only set but identical to the EUR-only set. Combined-versus-EUR PIP correlation was 0.971, compared with 0.118 for combined versus EAS. Given the roughly 16× difference in median GWAS sample size, the combined fit is consistent with being dominated by EUR evidence; this pilot does not establish that sample size is the only cause.

Four of five variants in the published GLGC comparison set were available after local harmonization, and all four appeared in each local `L=1` credible set. That overlap is a useful external check, not ground truth for the local fits.

## Reproducing the analysis

### Environment

Python dependencies are specified in [`environment.yml`](environment.yml). Fine-mapping also requires an installed R distribution and `susieR` (the completed run used R 4.5.1, `susieR` 0.14.2, and `rpy2` 3.6.7). MultiSuSiE is pinned to commit `10351ebbbc0ed4c891c455000eb6ec7800d0b717`.

```bash
conda env create -f environment.yml
conda activate ld-multiancestry
pytest -q
```

The unit tests use synthetic inputs and do not require the restricted genotype or GWAS files.

### Expected local inputs

Raw and processed genetic data are intentionally ignored by Git. The pipeline expects:

- `data/1kg/fads_EAS.vcf.gz` and `data/1kg/fads_EUR.vcf.gz`: ancestry-subset FADS-region VCFs on GRCh38;
- `data/gwas/fads_LDL_EAS_b37.tsv` and `data/gwas/fads_LDL_EUR_b37.tsv`: region-subset GLGC summary statistics;
- `data/gwas/fads_LDL_EAS_b38.bed` and `data/gwas/fads_LDL_EUR_b38.bed`: liftOver results used to map the GWAS records to GRCh38.

With those inputs present, run from the repository root:

```bash
python -m src.parse_vcf
python -m src.intersection
python -m scripts.compute_fads
python -m scripts.fads_validation
python scripts/plot_fads_heatmaps.py
python -m scripts.harmonize_fads
python -m scripts.run_susie_pilots --scenario median --effects 1
python -m scripts.compare_glgc_credible_set --effects 1
python -m scripts.run_multisusie_pilot --scenario median --effects 1
python -m scripts.compare_multisusie_fits
```

`scripts.compute_fads` uses CUDA when available and otherwise falls back to PyTorch CPU. The fine-mapping scripts validate convergence and save their assumptions with each result archive.

## Repository structure

```text
src/             exact LD, VCF parsing, harmonization, and fine-mapping helpers
scripts/         benchmark, FADS analysis, and fine-mapping entry points
tests/           data-free unit tests
figs/            final figures plus one retained CPU thread-sensitivity iteration
results/         Figure 1 timings plus small public tables supporting the reported results
notes/           learning notes and intermediate scientific reasoning
data/            local-only raw and processed inputs (not tracked)
```

## Limitations and scope

- LD is estimated from 585 EAS and 633 EUR reference samples, far fewer than the GWAS sample sizes. Reference-panel mismatch can affect summary-statistic fine-mapping.
- The primary `L=1` result is deliberately narrow. Exploratory multi-effect fits showed LD/summary-statistic consistency concerns and are not used for the headline comparison.
- `varY=[1,1]` is plausible for inverse-normal phenotypes but has not been verified from cohort-level phenotype variances.
- Benchmark timings are hardware- and software-specific; the CPU/GPU series should not be read as a controlled price/performance comparison.
- Continental ancestry labels combine heterogeneous populations and should not be interpreted as homogeneous biological groups.
- Approximate LD and Johnson–Lindenstrauss sketching are possible future extensions, not implemented or evaluated in this repository.

## References

- Byrska-Bishop et al. [High-coverage whole-genome sequencing of the expanded 1000 Genomes Project cohort](https://doi.org/10.1016/j.cell.2022.08.004) — reference-panel genotypes.
- Graham et al. [The power of genetic diversity in genome-wide association studies of lipids](https://doi.org/10.1038/s41586-021-04064-3) — GLGC lipid summary statistics and external credible sets.
- Wang et al. [A simple new approach to variable selection in regression, with application to genetic fine mapping](https://doi.org/10.1111/rssb.12388) — SuSiE.
- Zou et al. [Fine-mapping from summary data with the “Sum of Single Effects” model](https://doi.org/10.1371/journal.pgen.1010299) — SuSiE-RSS.
- MultiSuSiE: [software](https://github.com/jordanero/MultiSuSiE) and [publication](https://doi.org/10.1038/s41588-025-02450-5).

## AI assistance

Generative AI tools were used to assist with code drafting and review, debugging, test design, and documentation editing. All files under `notes/` were written and edited exclusively by the author. The author ran the analyses, inspected the saved outputs, verified the reported numerical results against the project artifacts, and takes responsibility for the final code, scientific interpretation, and conclusions.

## License

Released under the [MIT License](LICENSE).
