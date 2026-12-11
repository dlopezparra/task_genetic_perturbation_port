"""Synthetic Perturb-seq dataset in the task's common-dataset format, for the smoke test.

    python scripts/create_test_resources/toy_dataset.py <output.zarr> [--type double|single]
        [--gears_dataset norman_from_scfoundation|norman] [--seed 42]

`double` (Norman-like): control, 20 single and 60 double perturbations; a double is control +
effect(A) + effect(B) + a sparse genetic interaction term (40 % of the doubles), so the additive
baseline is strong but not perfect. GEARS condition names as in GEARS' Norman files (`A+ctrl`,
doubles in random gene order), because the original's seeded split depends on these strings.
`single` (Adamson-like): control and 40 single perturbations.

Gene names are synthetic (`G000`...): enough for the baselines, the linear model, the controls and
the metrics; GEARS-based methods and embeddings that look genes up by symbol cannot run on it.
Adapted from Yaxi (April) Yang's `norman_toy.py` (github.com/yangyaxi4444/task_genetic_perturbation_prediction).
"""
import argparse

import anndata as ad
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("output")
ap.add_argument("--type", choices=["double", "single"], default="double")
ap.add_argument("--gears_dataset", default=None,
                help="uns.gears_dataset (selects the original's split variant); default by --type")
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()

rng = np.random.default_rng(args.seed)
n_genes, cells = 300, 25
n_targets, n_doubles = (20, 60) if args.type == "double" else (40, 0)
genes = [f"G{i:03d}" for i in range(n_genes)]
targets = genes[:n_targets]
base = rng.gamma(2.0, 1.0, n_genes)
loadings = rng.normal(0, 1, (n_genes, 5))
effect = {t: loadings @ rng.normal(0, 0.4, 5) + np.where(np.arange(n_genes) == i, -base[i] * 0.8, 0)
          for i, t in enumerate(targets)}

pairs = set()
while len(pairs) < n_doubles:
    a, b = sorted(rng.choice(targets, 2, replace=False))
    pairs.add((a, b))

# (port name, GEARS name, mean profile)
conds = [("ctrl", "ctrl", base)]
conds += [(t, f"{t}+ctrl", base + effect[t]) for t in targets]
for a, b in sorted(pairs):
    inter = rng.normal(0, 0.6, n_genes) * (rng.random() < 0.4)
    gears = f"{a}+{b}" if rng.random() < 0.5 else f"{b}+{a}"
    conds.append((f"{a}+{b}", gears, base + effect[a] + effect[b] + inter))

X, pert, gears_names = [], [], []
for name, gname, m in conds:
    n = cells * 4 if name == "ctrl" else cells
    X.append(np.clip(m + rng.normal(0, 0.5, (n, n_genes)), 0, None))
    pert += [name] * n
    gears_names += [gname] * n
X = np.vstack(X)

gears_dataset = args.gears_dataset or ("norman_from_scfoundation" if args.type == "double" else "adamson")
dataset_id = f"toy_{args.type}" + ("_norman_variant" if gears_dataset == "norman" else "")
adata = ad.AnnData(
    obs=pd.DataFrame({
        "perturbation": pd.Categorical(pert),
        "is_control": np.array(pert) == "ctrl",
        "gears_condition": pd.Categorical(gears_names),
    }, index=[f"cell{i}" for i in range(len(pert))]),
    var=pd.DataFrame({"feature_name": genes}, index=genes),
    layers={"normalized": X},
)
adata.uns.update(
    dataset_id=dataset_id,
    dataset_name=f"Toy {args.type} perturbation screen (synthetic)",
    dataset_summary="Synthetic Perturb-seq screen for the smoke test.",
    dataset_description=("Synthetic single and double perturbations: additive effects plus sparse "
                         "genetic interactions." if args.type == "double" else
                         "Synthetic single perturbations."),
    dataset_organism="homo_sapiens",
    normalization_id="log_cp10k",
    gears_dataset=gears_dataset,
)
adata.write_zarr(args.output)
print(adata)
