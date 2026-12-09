# Deviations

Mismatches between this port and (A) the original benchmark, (B) OpenProblems conventions,
(C) the local environment. Things that match are not listed.

Original: paper <https://doi.org/10.1038/s41592-025-02772-6>, code
<https://github.com/const-ae/linear_perturbation_prediction-Paper> @ `bfa6eee`.

## A. Port vs original benchmark

| # | Topic | Original | Port | Why | Expected effect | Status |
|---|---|---|---|---|---|---|
| A1 | Perturbations evaluated | Only perturbations predicted by all main methods (`valid_perts`) | All held-out (test ∪ val) perturbations; methods must predict all | Each method is scored independently in OP | Slightly different perturbation sets | active |
| A2 | Method input | Scripts read the full h5ad + split json (val/test cells available on disk) | Methods get train cells (+ all control cells) and the list of held-out perturbations | Prevent leakage | None for additive/mean/linear (they only use train) | active |
| A3 | Linear model PCA | `irlba::prcomp_irlba` (approximate, seeded) | Exact SVD (numpy) | Deterministic, no R | Tiny numerical differences | active |
| A4 | Linear model coverage | Not run on double data (paper: single perturbations only, P̃ = rows of G of the test target genes); perturbations of unmeasured genes → NA (dropped) | **Port extension:** double = sum of its genes' embeddings (in line with the paper's view of the additive model as a linear model with binary perturbation coding); unmeasured gene = zero embedding | Every held-out perturbation needs a prediction (A1) | Extra predictions not in the paper; exclude them when comparing with the paper | active (user 2026-12-09) |
| A5 | Additive / mean scope | Additive only on double, mean only on single data | Both run on every dataset; additive with unseen singles = no change | OP runs all methods on all datasets | Extra results | active |
| A6 | Additive single lookup | Singles from all conditions | Singles from training conditions only | No access to held-out cells | None on double data (all singles train) | active |
| A7 | Condition names | GEARS names (`A+ctrl`, unsorted doubles in GEARS `norman`) | Canonical `A`, sorted `A+B`; `ctrl+A`/`A+ctrl` merged (as original `normalize_condition_names` for `norman`) | One naming | Double split may differ from the original split for the same seed when GEARS names are unsorted | active |
| A8 | Metric aggregation | Per-perturbation values, shown as distributions | Mean over held-out perturbations | OP needs one score per dataset | — | active |
| A9 | Metrics | `l2`, `r2_delta`, `r2` | `l2`, `pearson_delta` | `r2` not a headline metric | — | active, to review |
| A10 | Controls | ground_truth, no_change | + `random_change` negative control | Pearson delta undefined for no_change | — | active |
| A12 | Undefined Pearson delta | NA ("could not be calculated because they were all zero", Extended Data Fig. 2) | 0 per perturbation (constant predicted change = no directional information), then averaged | OP needs a defined value for every control and metric | no_change gets Pearson delta 0 instead of NA; any method with a constant predicted change for some perturbations gets 0 for those | active (user 2026-12-09), may be revisited in the evaluation |
| A13 | GEARS model selection | Validation set = held-out perturbations that are also evaluated (double: `val` split; single: GEARS simulation `val`) | Validation set = random 10 % of the training perturbations (doubles if present, else singles), seed 1; GEARS split `no_test` | Methods never see held-out cells (A2); avoids the leak | GEARS trains on fewer perturbations; epoch choice not informed by held-out data | active, to review |
| A14 | GEARS unpredictable perturbations | Perturbations with a gene outside GEARS' GO graph: no prediction (dropped by `valid_perts`) | Control mean (no change) | Every held-out perturbation needs a prediction (A1) | Lowers GEARS' Pearson delta (0 for those) | active |
| A15 | GEARS input | GEARS-processed full h5ad (DE genes computed on all conditions) | `new_data_process` on the training cells only (DE genes of training conditions) | Methods only get training cells | DE genes enter GEARS' loss weighting only through training conditions | active |
| A16 | GEARS-GO perturbation embedding | R `igraph::embed_adjacency_matrix(no = 2, which = "lm", scaled = TRUE)` on `graph_from_adjacency_matrix(mode = "undirected", weighted = TRUE)` | numpy/scipy reimplementation at image build: symmetric weighted adjacency (self-loops weight 1, counted once on the diagonal), + diag(strength / (n − 1)) with loops counted twice in the strength, top-2 eigenpairs by magnitude (`eigsh`), scaled by sqrt(|λ|) | No R/igraph in the image | Exact igraph self-loop handling unverified: embedding may differ slightly (sign flips are irrelevant) | active, to verify against igraph |
| A11 | Test data | — | GEARS `norman` (not `norman_from_scfoundation`) and `adamson`, subsampled | Small test data | Pipeline validation only | active |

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
- Splits: legacy `np.random` seeding ported exactly; the double split depends on the sorted condition names (A7).
- Linear model: exact SVD instead of irlba (A3); random embedding variants use numpy's generator, not R's `rnorm`.
