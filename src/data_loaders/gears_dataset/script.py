import os
import tempfile
import urllib.request
import zipfile

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

## VIASH START
par = {
    "dataset": "norman",
    "dataset_id": "norman2019_subset",
    "dataset_name": "Norman et al. 2019 (subset)",
    "dataset_url": None,
    "dataset_reference": None,
    "dataset_summary": "summary",
    "dataset_description": "description",
    "dataset_organism": "homo_sapiens",
    "max_cells_per_perturbation": 30,
    "max_control_cells": 300,
    "n_genes": 2000,
    "seed": 1,
    "output": "dataset.anndata.zarr",
}
## VIASH END

# Harvard Dataverse file ids used by GEARS 0.1.2 (gears/pertdata.py)
DATAVERSE_IDS = {
    "norman": 6154020,
    "adamson": 6154417,
    "replogle_k562_essential": 7458695,
    "replogle_rpe1_essential": 7458694,
}
# A local copy can be used instead of downloading (e.g. when building test data offline)
local_dir = os.environ.get("GEARS_DATA_DIR")
if local_dir and os.path.exists(os.path.join(local_dir, par["dataset"], "perturb_processed.h5ad")):
    h5ad = os.path.join(local_dir, par["dataset"], "perturb_processed.h5ad")
    print(f">> Using local copy {h5ad}", flush=True)
else:
    tmp = tempfile.mkdtemp()
    url = f"https://dataverse.harvard.edu/api/access/datafile/{DATAVERSE_IDS[par['dataset']]}"
    print(f">> Downloading {url}", flush=True)
    zip_path = os.path.join(tmp, "data.zip")
    # Dataverse rejects the default Python user agent (403)
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8.5.0"})
    with urllib.request.urlopen(req) as r, open(zip_path, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(tmp)
    h5ad = os.path.join(tmp, par["dataset"], "perturb_processed.h5ad")

adata = ad.read_h5ad(h5ad)
print(adata, flush=True)


def clean_condition(cond):
    """GEARS name -> `ctrl`, `A`, or sorted `A+B`."""
    genes = sorted(g for g in cond.split("+") if g != "ctrl")
    return "ctrl" if len(genes) == 0 else "+".join(genes)


perturbation = np.array([clean_condition(c) for c in adata.obs["condition"].astype(str)])
is_control = perturbation == "ctrl"

rng = np.random.default_rng(par["seed"])
keep = np.ones(adata.n_obs, dtype=bool)
if par["max_cells_per_perturbation"] is not None or par["max_control_cells"] is not None:
    keep[:] = False
    for p in np.unique(perturbation):
        idx = np.where(perturbation == p)[0]
        cap = par["max_control_cells"] if p == "ctrl" else par["max_cells_per_perturbation"]
        if cap is not None and len(idx) > cap:
            idx = rng.choice(idx, cap, replace=False)
        keep[idx] = True

X = sp.csr_matrix(adata.X, dtype=np.float32)
gene_names = adata.var["gene_name"].astype(str).to_numpy()
gene_keep = np.ones(adata.n_vars, dtype=bool)
if par["n_genes"] is not None and par["n_genes"] < adata.n_vars:
    ctrl_mean = np.asarray(X[is_control].mean(axis=0)).ravel()
    top = np.argsort(-ctrl_mean, kind="stable")[: par["n_genes"]]
    gene_keep[:] = False
    gene_keep[top] = True
    targets = {g for p in np.unique(perturbation) for g in p.split("+") if p != "ctrl"}
    gene_keep |= np.isin(gene_names, list(targets))

layers = {"normalized": X[keep][:, gene_keep]}
if "counts" in adata.layers:
    layers["counts"] = sp.csr_matrix(adata.layers["counts"])[keep][:, gene_keep].astype(np.int32)

# gene symbols must be unique to be used as perturbation names and var names
var = pd.DataFrame({"feature_name": gene_names[gene_keep]}, index=adata.var_names[gene_keep].astype(str))
assert var["feature_name"].is_unique, "gene symbols are not unique"

uns = {k: par[k] for k in ["dataset_id", "dataset_name", "dataset_url", "dataset_reference",
                           "dataset_summary", "dataset_description", "dataset_organism"] if par[k] is not None}
uns["normalization_id"] = "log_cp10k"

out = ad.AnnData(
    obs=pd.DataFrame(
        {"perturbation": pd.Categorical(perturbation[keep]), "is_control": is_control[keep]},
        index=adata.obs_names[keep].astype(str),
    ),
    var=var,
    layers=layers,
    uns=uns,
)
print(">> Output", out, flush=True)
print(f">> {out.obs['perturbation'].nunique()} perturbations incl. ctrl, "
      f"{sum('+' in p for p in out.obs['perturbation'].cat.categories)} double", flush=True)
out.write_zarr(par["output"])
