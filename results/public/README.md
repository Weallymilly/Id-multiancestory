# Public result tables

These compact tables support the values reported in the project README. Raw genotype data, GWAS summary statistics, processed matrices, and complete fit archives remain untracked.

| File | Source in a completed local run | Meaning |
| --- | --- | --- |
| [`../all_vs_gpu.csv`](../all_vs_gpu.csv) | `src/benchmark.py` | Same-machine exact-LD timings behind Figure 1 |
| `cpu_implementation_benchmark.csv` | `results/numpy_vs_naive_vs_torchcpu.csv` | Exact-LD CPU timing with 600 synthetic samples |
| `gpu_large_window_benchmark.csv` | `results/gpu_large_n 1.csv` | Compute-focused CUDA timing at large variant counts |
| `gpu_optimized_decomposition.csv` | `results/gpu_decomposed_v2.csv` | Optimized CUDA stage timings, output-copy throughput, and transfer-to-compute ratios |
| `fads_ld_summary.csv` | `results/fads_summary.csv` | Genome-window-wide ancestry LD summaries |
| `fads_ld_discordance.csv` | `results/fads_discordance.csv` | Cross-ancestry r² agreement and discordant-pair counts |
| `fads_ld_decay.csv` | `results/fads_ld_decay.csv` | Mean r² by physical-distance bin |
| `fads_l1_fine_mapping.csv` | `results/multisusie_pilot/fads_L1_fit_comparison.csv` | Primary EAS, EUR, and combined `L=1` comparison |

`all_vs_gpu.csv` is a same-machine rerun on the CUDA workstation. The standalone CPU implementation table and the GPU workstation tables were collected on different machines, so do not compare those separate tables as a controlled processor benchmark. Timings are the minimum of three repetitions except for nested-loop results, which use one repetition. The large-window GPU table excludes the final transfer of the LD matrix back to CPU. The optimized decomposition table records the minimum observed time for each stage; `output_copy_gbps` assumes an `n_variants × n_variants` float32 output.
