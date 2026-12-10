# Deviations

Mismatches between this port and (A) the original benchmark, (B) OpenProblems conventions,
(C) the local environment. Things that match are not listed.

Original: paper <https://doi.org/10.1038/s41592-025-02772-6>, code
<https://github.com/const-ae/linear_perturbation_prediction-Paper> @ `bfa6eee`.

## A. Port vs original benchmark

| # | Topic | Original | Port | Why | Expected effect | Status |
|---|---|---|---|---|---|---|
| A1 | Perturbations evaluated | Only perturbations predicted by all main methods (`valid_perts`) | All held-out (test ∪ val) perturbations; methods must predict all | Each method is scored independently in OP | Slightly different perturbation sets | active |
| A2 | Method input | Scripts read the full h5ad + split json (val/test cells available on disk) | Methods get train cells (+ all control cells) and the list of held-out perturbations; **only** methods flagged `info.uses_heldout_cells: true` (those that used held-out cells in the original) also get `--input_heldout` (cells of the held-out perturbations with their `test`/`val` split) | Prevent leakage, but reproduce the original where it used held-out data | None for additive/mean/linear (they only use train) | active (user 2026-12-10: reproduce, flag as caution) |
| A3 | Linear model PCA | `irlba::prcomp_irlba` (approximate, seeded) | Exact SVD (numpy) | Deterministic, no R | Tiny numerical differences | active |
| A4 | Linear model coverage | Not run on double data (paper: single perturbations only, P̃ = rows of G of the test target genes); perturbations of unmeasured genes → NA (dropped) | **Port extension:** double = sum of its genes' embeddings (in line with the paper's view of the additive model as a linear model with binary perturbation coding); unmeasured gene = zero embedding | Every held-out perturbation needs a prediction (A1) | Extra predictions not in the paper; exclude them when comparing with the paper | active (user 2026-12-09) |
| A5 | Additive / mean scope | Additive only on double, mean only on single data | Both run on every dataset; additive with unseen singles = no change | OP runs all methods on all datasets | Extra results | active |
| A6 | Additive single lookup | Singles from all conditions | Singles from training conditions only | No access to held-out cells | None on double data (all singles train) | active |
| A7 | Condition names | GEARS names (`A+ctrl`, unsorted doubles in GEARS `norman`) | Canonical `A`, sorted `A+B`; `ctrl+A`/`A+ctrl` merged (as original `normalize_condition_names` for `norman`) | One naming | Double split may differ from the original split for the same seed when GEARS names are unsorted | active |
| A8 | Metric aggregation | Per-perturbation values, shown as distributions | Mean over held-out perturbations | OP needs one score per dataset | — | active |
| A9 | Metrics | `l2`, `r2_delta`, `r2` | `l2`, `pearson_delta` | `r2` not a headline metric | — | active, to review |
| A10 | Controls | ground_truth, no_change | + `random_change` negative control | Pearson delta undefined for no_change | — | active |
| A11 | Test data | — | GEARS `norman` (not `norman_from_scfoundation`) and `adamson`, subsampled | Small test data | Pipeline validation only | active |
| A12 | Undefined Pearson delta | NA ("could not be calculated because they were all zero", Extended Data Fig. 2) | 0 per perturbation (constant predicted change = no directional information), then averaged | OP needs a defined value for every control and metric | no_change gets Pearson delta 0 instead of NA; any method with a constant predicted change for some perturbations gets 0 for those | active (user 2026-12-09), may be revisited in the evaluation |
| A13 | GEARS model selection | Validation set = held-out `val` perturbations, which are also evaluated; GEARS split `custom` with `test` = held-out `test` perturbations | **Same as original** (via `--input_heldout`). ⚠ CAUTION: the best epoch is chosen on evaluated perturbations (leak in GEARS' favour) | Reproduce the paper (user 2026-12-10) | GEARS' scores may be optimistic relative to methods that never see held-out data | as original, flagged |
| A14 | GEARS unpredictable perturbations | Perturbations with a gene outside GEARS' GO graph: no prediction (dropped by `valid_perts`) | Control mean (no change) | Every held-out perturbation needs a prediction (A1) | Lowers GEARS' Pearson delta (0 for those) | active |
| A15 | GEARS input | GEARS-processed full h5ad (DE genes computed on all conditions) | `new_data_process` on training + held-out cells (DE genes of all conditions, recomputed by GEARS 0.1.2 on the test subset). ⚠ CAUTION as A13 | Reproduce the paper | On the full data the DE genes may differ slightly from the GEARS-shipped files (`norman`/`adamson` load GEARS' precomputed DE genes) | as original, flagged |
| A16 | GEARS-GO perturbation embedding | R `igraph::embed_adjacency_matrix(no = 2, which = "lm", scaled = TRUE)` on `graph_from_adjacency_matrix(mode = "undirected", weighted = TRUE)` | numpy/scipy reimplementation at image build: symmetric weighted adjacency (self-loops weight 1, counted once on the diagonal), + diag(strength / (n − 1)) with loops counted twice in the strength, top-2 eigenpairs by magnitude (`eigsh`), scaled by sqrt(|λ|) | No R/igraph in the image | Exact igraph self-loop handling unverified: embedding may differ slightly (sign flips are irrelevant) | active, to verify against igraph |
| A17 | Genetic interaction metric | Notebook analysis: locfdr thresholds from all doubles (seed 1 ground truth, top-1000 genes); TPR-vs-FDP curves, AUPRC and AUROC per method and seed over held-out doubles | Processor computes the ground truth (R locfdr 1.1-8 called from the processor, same call and threshold rule); metric `genetic_interaction` reproduces the original formulas (cross-checked against the original dplyr code to ~1e-15 on the Norman test subset); the TPR-FDP curve is summarised as its area (mean TPR on 101 FDP values) | OP needs one value per metric | Area is a port summary of a plotted curve | active |
| A18 | Interaction AUPRC formula | `arrange(precision)` then `-sum(rollmean(precision, 2) * diff(recall))` | Same. ⚠ CAUTION: sorting by precision (not recall) is not the standard AUPRC; with many tied precision values the sum cancels (ground_truth control gets 0.02 although AUROC = 1.0). In the paper ground truth is not scored | Reproduce the paper | AUPRC can be misleading for predictions with long runs of correct calls | as original, flagged; see QUESTIONS |
| A19 | locfdr fit warning | `locfdr(error, nulltype = 1)` with default `df = 7` | Same; on the Norman test subset locfdr warns "f(z) misfit = 37.7. Rerun with increased df" | Reproduce | Thresholds as the original would get them | as original |
| A20 | Genetic interaction on single data | Only for double data | Metric writes null values on single-perturbation datasets | One metric list for all datasets | Missing values in the report for single datasets | active |
| A21 | LM with Replogle P | `extract_pert_embedding_pca.R`: irlba PCA (10) of all condition pseudobulks of the other GEARS Replogle dataset (`set.seed(pa$seed)` with no `seed` argument → unseeded irlba); held-out perturbations missing from that embedding → NA (dropped) | Exact SVD at image build (Dataverse 7458695 / 7458694); both variants on every dataset; missing perturbations → zero embedding (prediction = training mean change) | Deterministic; every held-out perturbation needs a prediction (A1) | Extra predictions; when comparing keep K562-P for Adamson/RPE1, RPE1-P for K562 and drop perturbations missing from the embedding | active |
| A22 | CPA held-out data | `run_cpa.py`: CPA on the full GEARS dataset; `test` cells = CPA validation (early stopping / best state), `val` cells = "ood" split; all perturbations are model categories; predicted cells per condition = observed cells | **Same as original** via `--input_heldout`. ⚠ CAUTION: early stopping on evaluated perturbations; held-out cell counts used | Reproduce the paper | CPA's scores may be optimistic relative to leak-free methods | as original, flagged |
| A23 | CPA scope | Only run on double perturbation data (Norman) | Runs on every dataset; on single data the held-out perturbations' embeddings are never trained | OP runs all methods on all datasets | Extra results; exclude CPA on single datasets when comparing with the paper | active |
| A24 | CPA environment | `cpa_env3.yml`: torch 2.0.0 (+cu117 from PyPI), Python 3.10.14 | uv venv (Python 3.10) from a lockfile resolved under all pip pins of `cpa_env3.yml`; torch **2.0.0+cu118** (same release, CUDA 11.8 build: CUDA 11.7 has no sm_90/H100 kernels); jax CUDA plugins and notebook tooling not installed | Run on H100 | Numerically equivalent up to GPU nondeterminism | active (forced) |
| A25 | CPA input path | `PertData.load()` (GEARS 0.1.2) on GEARS' processed h5ad: GO filter + cell graph building | Same GO filter with GEARS 0.1.2's `set_pert_genes` / `filter_pert_in_go` on the task data; no cell graphs (unused by CPA); filtered held-out perturbations get the control mean (as A14) | Faster, same data reaches CPA | None on the predicted conditions | active |
| A26 | Perturbation set + seeded split | GEARS 0.1.2 `PertData.load()` drops perturbations whose genes are not in GEARS' GO graph **before** `prepare_split('simulation', seed)` (single) and before the double split; every method and the ground truth see only GO-covered perturbations | Processor splits the unfiltered perturbation list (same seeded code), so the random draws differ: on the Adamson test subset only a minority of the port's held-out perturbations are held out in the original's seed 1 (labels compared by the reproduction report's split table, `evaluation/test_subsets`) | Not intended (found 2026-12-10 by the reproduction report) | Different held-out sets than the paper; extra (non-GO) perturbations evaluated | open (QUESTIONS #12) |

## B. Port vs OP conventions

| # | Topic | Convention | Port | Why | Status |
|---|---|---|---|---|---|
| B1 | Dataset loader | OP `datasets` loaders → CELLxGENE-style raw | Task-specific `data_loaders/gears_dataset` (GEARS preprocessed h5ad) | The benchmark uses GEARS' preprocessing | active |
| B2 | Normalization id | OP normalizations | GEARS `.X` labelled `log_cp10k` | Close to log CP10k (normalized over all genes before HVG subset) | active, to review |
| B4 | Report QC with method variants | One result per method × metric × dataset | `linear_model` runs 3 variants (`info.variants`: training, random G, random P) → the report QC flags "−33 % missing" (more results than it expects) | The QC counts methods, not paramsets | expected, OP reporting limitation |
| B3 | `check_config` | links reachable | fails: inherited `links.repository` org repo does not exist yet | Expected until the repo exists | expected |

## C. Local environment
| # | Topic | Note |
|---|---|---|
| C1 | Nextflow | 26.10.7 with `NXF_SYNTAX_PARSER=v1` (template default) |
| C2 | GPU label | `scripts/run_benchmark/labels_local_gpu.config` gives `gpu`-labelled processes `--gpus all` locally (`labels_ci.config` has no `gpu` label) |
| C3 | GEARS environment | Python 3.10 venv (uv) in `openproblems/base_python:1` with the original's pins (torch 2.3.0+cu121, torch-geometric 2.5.3, scanpy 1.10.1, anndata 0.10.7, numpy 1.26.4); original: conda env Python 3.10.14; local GPU H100 |

## Known sources of divergence (not mismatches)
- GEARS: GPU training is not bitwise deterministic despite seeds (numpy, random, torch = 1): two runs of
  the same input gave different scores on the Norman test subset. Original: seeded the same way, also nondeterministic.
- Splits: legacy `np.random` seeding ported exactly; the double split depends on the sorted condition names (A7);
  but the perturbation list the seed is applied to lacks GEARS' GO filter (A26), so held-out sets differ.
- Linear model: exact SVD instead of irlba (A3); random embedding variants use numpy's generator, not R's `rnorm`.
