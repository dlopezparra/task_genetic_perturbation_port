import os
import subprocess
import tempfile

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

## VIASH START
par = {
    "input": "resources_test/common/norman_scfoundation_subset/dataset.anndata.zarr",
    "split": "auto",
    "seed": 1,
    "n_top_genes": 1000,
    "output_train": "train.anndata.zarr",
    "output_test": "test.anndata.zarr",
    "output_solution": "solution.anndata.zarr",
    "output_heldout": "heldout_cells.anndata.zarr",
}
meta = {"resources_dir": "src/data_processors/process_dataset"}
## VIASH END


# ---------------------------------------------------------------------------
# Splits, ported from the original code. Perturbation names use the GEARS format
# internally (`A+ctrl` for singles), because the GEARS split code depends on it.
# ---------------------------------------------------------------------------
def to_gears(p):
    return p if p == "ctrl" or "+" in p else p + "+ctrl"


def from_gears(p):
    genes = sorted(g for g in p.split("+") if g != "ctrl")
    return "ctrl" if not genes else "+".join(genes)


def split_double(conds, seed, variant="norman_from_scfoundation"):
    """`prepare_perturbation_data.py`, branches `norman_from_scfoundation` (test drawn at random)
    and `norman` (test = first half of the sorted remaining doubles)."""
    np.random.seed(seed)
    single_pert = [x for x in conds if "ctrl" in x]
    double_pert = np.setdiff1d(conds, single_pert).tolist()
    double_training = np.random.choice(double_pert, size=len(double_pert) // 2, replace=False).tolist()
    double_test = np.setdiff1d(double_pert, double_training).tolist()
    if variant == "norman":
        double_test = double_test[0:(len(double_test) // 2)]
    else:
        double_test = np.random.choice(double_test, size=len(double_test) // 2, replace=False).tolist()
    double_holdout = np.setdiff1d(double_pert, double_training + double_test).tolist()
    return {"train": single_pert + double_training, "test": double_test, "val": double_holdout}


# --- GEARS 0.1.2 gears/data_utils.py: DataSplitter (split_type = 'simulation') ---
def parse_any_pert(p):
    if "ctrl" in p and p != "ctrl":
        return [x for x in p.split("+") if x != "ctrl"]
    elif "ctrl" not in p:
        return p.split("+")
    return []


def get_genes_from_perts(perts):
    gene_list = [p.split("+") for p in np.unique(perts)]
    gene_list = [g for sub in gene_list for g in sub if g != "ctrl"]
    return np.unique(gene_list)


def get_perts_from_genes(genes, pert_list, type_):
    single_perts = [p for p in pert_list if ("ctrl" in p) and (p != "ctrl")]
    combo_perts = [p for p in pert_list if "ctrl" not in p]
    cand = single_perts if type_ == "single" else combo_perts
    perts = []
    for p in cand:
        for g in genes:
            if g in parse_any_pert(p):
                perts.append(p)
                break
    return perts


def get_simulation_split(pert_list, train_gene_set_size, combo_seen2_train_frac, seed):
    unique_pert_genes = get_genes_from_perts(pert_list)
    pert_train, pert_test = [], []
    np.random.seed(seed=seed)
    train_gene_candidates = np.random.choice(
        unique_pert_genes, int(len(unique_pert_genes) * train_gene_set_size), replace=False)
    ood_genes = np.setdiff1d(unique_pert_genes, train_gene_candidates)
    pert_single_train = get_perts_from_genes(train_gene_candidates, pert_list, "single")
    pert_combo = get_perts_from_genes(train_gene_candidates, pert_list, "combo")
    pert_train.extend(pert_single_train)
    combo_seen1 = [x for x in pert_combo if len([t for t in x.split("+") if t in train_gene_candidates]) == 1]
    pert_test.extend(combo_seen1)
    pert_combo = np.setdiff1d(pert_combo, combo_seen1)
    np.random.seed(seed=seed)
    pert_combo_train = np.random.choice(pert_combo, int(len(pert_combo) * combo_seen2_train_frac), replace=False)
    combo_seen2 = np.setdiff1d(pert_combo, pert_combo_train).tolist()
    pert_test.extend(combo_seen2)
    pert_train.extend(pert_combo_train)
    unseen_single = get_perts_from_genes(ood_genes, pert_list, "single")
    combo_ood = get_perts_from_genes(ood_genes, pert_list, "combo")
    pert_test.extend(unseen_single)
    combo_seen0 = [x for x in combo_ood if len([t for t in x.split("+") if t in train_gene_candidates]) == 0]
    pert_test.extend(combo_seen0)
    assert len(combo_seen1) + len(combo_seen0) + len(unseen_single) + len(pert_train) + len(combo_seen2) == len(pert_list)
    return pert_train, pert_test


def split_simulation(unique_perts, seed):
    """GEARS `PertData.prepare_split(split='simulation', seed=seed)` with its defaults."""
    np.random.seed(seed=seed)
    train, test = get_simulation_split(unique_perts, 0.75, 0.75, seed)
    train, val = get_simulation_split(train, 0.9, 0.9, seed)
    train = list(train) + ["ctrl"]
    return {"train": train, "test": test, "val": val}


# ---------------------------------------------------------------------------
print(">> Load data", flush=True)
adata = ad.read_zarr(par["input"])
print(adata, flush=True)
pert = adata.obs["perturbation"].astype(str).to_numpy()
is_double = np.char.find(pert.astype(str), "+") >= 0

split_type = par["split"]
if split_type == "auto":
    split_type = "double" if is_double.any() else "simulation"
print(f">> Split: {split_type}, seed {par['seed']}", flush=True)

if "gears_condition" in adata.obs:
    # the condition strings the original split (GEARS names after its GO filter, see the loader)
    gears_names = adata.obs["gears_condition"].astype(str).to_numpy()
else:
    gears_names = np.array([to_gears(p) for p in pert])
if split_type == "double":
    # the original takes the categories of `condition` (np.setdiff1d sorts them)
    conds = sorted(set(gears_names))
    variant = "norman" if adata.uns.get("gears_dataset") == "norman" else "norman_from_scfoundation"
    print(f">> Double split variant: {variant}", flush=True)
    set2conditions = split_double(conds, par["seed"], variant)
else:
    # GEARS takes the perturbations in order of appearance (the split does not depend on it)
    unique_perts = [p for p in pd.unique(gears_names) if p != "ctrl"]
    set2conditions = split_simulation(unique_perts, par["seed"])

split_raw = {c: s for s, cs in set2conditions.items() for c in cs}
split_raw["ctrl"] = "train"
missing = set(gears_names) - set(split_raw)
assert not missing, f"conditions without split: {sorted(missing)[:5]}"
cell_split = np.array([split_raw[c] for c in gears_names])
# per perturbation (port names); one GEARS name per perturbation, so this is unambiguous
split_of = dict(zip(pert, cell_split))
assert all(split_of[p] == s for p, s in zip(pert, cell_split)), "one perturbation in two splits"
for s in ["train", "test", "val"]:
    print(f"   {s}: {len({p for p, x in split_of.items() if x == s})} perturbations, "
          f"{(cell_split == s).sum()} cells", flush=True)

uns_short = {k: adata.uns[k] for k in ["dataset_id", "normalization_id", "gears_dataset"] if k in adata.uns}

print(">> Train", flush=True)
is_train = cell_split == "train"
train = ad.AnnData(
    obs=adata.obs.loc[is_train, ["perturbation", "is_control"]].copy(),
    var=adata.var[["feature_name"]].copy(),
    layers={k: adata.layers[k][is_train] for k in ["normalized", "counts"] if k in adata.layers},
    uns=uns_short,
)
train.obs["perturbation"] = train.obs["perturbation"].astype(str).astype("category")

print(">> Held-out cells (only for methods that used them in the original)", flush=True)
is_heldout = np.isin(cell_split, ["test", "val"])
heldout_cells = ad.AnnData(
    obs=adata.obs.loc[is_heldout, ["perturbation"]].assign(split=cell_split[is_heldout]),
    var=adata.var[["feature_name"]].copy(),
    layers={k: adata.layers[k][is_heldout] for k in ["normalized", "counts"] if k in adata.layers},
    uns=uns_short,
)
heldout_cells.obs["perturbation"] = heldout_cells.obs["perturbation"].astype(str).astype("category")

print(">> Test and solution (pseudobulk of held-out perturbations)", flush=True)
X = sp.csr_matrix(adata.layers["normalized"])
heldout = sorted(p for p, s in split_of.items() if s in ("test", "val") and p in set(pert))
means, n_cells = [], []
for p in heldout:
    idx = np.where(pert == p)[0]
    means.append(np.asarray(X[idx].mean(axis=0, dtype=np.float64)).ravel())
    n_cells.append(len(idx))
control_mean = np.asarray(X[np.where(adata.obs["is_control"].to_numpy())[0]].mean(axis=0, dtype=np.float64)).ravel()

# --- genetic interactions (double perturbation data; double_perturbation_analysis.Rmd) ---
interaction_layers, interaction_uns = {}, {}
if is_double.any():
    print(">> Genetic interaction ground truth", flush=True)

    def cond_mean(p):
        return np.asarray(X[np.where(pert == p)[0]].mean(axis=0, dtype=np.float64)).ravel()

    singles = {p: cond_mean(p) for p in set(pert) if p != "ctrl" and "+" not in p}
    doubles_all = sorted(p for p in set(pert) if "+" in p)

    def additive(p):
        a, b = p.split("+")
        if a in singles and b in singles:
            return singles[a] + singles[b] - control_mean
        return None

    # thresholds from all doubles of the dataset (ground truth of all conditions), top genes by control mean
    top = np.argsort(-control_mean, kind="stable")[: min(par["n_top_genes"], len(control_mean))]
    errors = []
    for p in doubles_all:
        add = additive(p)
        if add is not None:
            errors.append((cond_mean(p) - add)[top])
    errors = np.concatenate(errors)
    tmp = tempfile.mkdtemp()
    np.savetxt(os.path.join(tmp, "errors.txt"), errors, fmt="%.17g")
    subprocess.run(["Rscript", os.path.join(meta["resources_dir"], "locfdr_thresholds.R"),
                    os.path.join(tmp, "errors.txt"), os.path.join(tmp, "thresholds.txt")], check=True)
    lower, upper = np.loadtxt(os.path.join(tmp, "thresholds.txt"))
    print(f"   {len(errors)} gene x double values; thresholds computed", flush=True)

    add_mat = np.full((len(heldout), len(control_mean)), np.nan)
    for i, p in enumerate(heldout):
        if "+" in p:
            add = additive(p)
            if add is not None:
                add_mat[i] = add
    obs_minus_add = np.vstack(means) - add_mat
    with np.errstate(invalid="ignore"):
        is_inter = (obs_minus_add > upper) | (obs_minus_add < lower)
    interaction_layers = {"additive_expectation": add_mat, "is_interaction": is_inter}
    interaction_uns = {"interaction_thresholds": np.array([lower, upper])}

obs_names = pd.Index(heldout, name=None)
test = ad.AnnData(
    obs=pd.DataFrame({"perturbation": heldout}, index=obs_names),
    var=adata.var[["feature_name"]].copy(),
    uns=uns_short,
)
solution_uns = {k: v for k, v in adata.uns.items() if k.startswith("dataset_") or k == "normalization_id"}
solution = ad.AnnData(
    obs=pd.DataFrame({
        "perturbation": heldout,
        "split": [split_of[p] for p in heldout],
        "n_cells": np.array(n_cells, dtype=np.int64),
    }, index=obs_names),
    var=adata.var[["feature_name"]].assign(control_mean=control_mean),
    layers={"mean_expression": np.vstack(means), **interaction_layers},
    uns={**solution_uns, **interaction_uns},
)

print(">> Writing", flush=True)
print(train, test, solution, heldout_cells, sep="\n")
train.write_zarr(par["output_train"])
test.write_zarr(par["output_test"])
solution.write_zarr(par["output_solution"])
heldout_cells.write_zarr(par["output_heldout"])
