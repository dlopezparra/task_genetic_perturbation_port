import os
import pickle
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
    "dataset_id": "norman_scfoundation_subset",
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
# The original's double-perturbation dataset: Norman et al. as preprocessed by scFoundation
# (prepare_perturbation_data.py: figshare file 44477939, read with sc.read_h5ad and processed by
# scFoundation's GEARS fork; new_data_process does not change cells, genes or X)
FIGSHARE_IDS = {"norman_from_scfoundation": 44477939}
SCF_H5AD = "gse133344_k562gi_oe_pert227_84986_19264_withtotalcount.h5ad"
# GO files of GEARS 0.1.2 (PertData.__init__ / set_pert_genes) for the GO filter of PertData.load()
GO_FILES = {"gene2go_all.pkl": 6153417, "essential_all_data_pert_genes.pkl": 6934320}


def download(url, path):
    # Dataverse rejects the default Python user agent (403)
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8.5.0"})
    with urllib.request.urlopen(req) as r, open(path, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)


# A local copy can be used instead of downloading (e.g. when building test data offline):
# $GEARS_DATA_DIR/<dataset>/perturb_processed.h5ad (or the scFoundation h5ad) and the GO files
local_dir = os.environ.get("GEARS_DATA_DIR")
tmp = tempfile.mkdtemp()
local_name = SCF_H5AD if par["dataset"] in FIGSHARE_IDS else "perturb_processed.h5ad"
if local_dir and os.path.exists(os.path.join(local_dir, par["dataset"], local_name)):
    h5ad = os.path.join(local_dir, par["dataset"], local_name)
    print(f">> Using local copy {h5ad}", flush=True)
elif par["dataset"] in FIGSHARE_IDS:
    url = f"https://api.figshare.com/v2/file/download/{FIGSHARE_IDS[par['dataset']]}"
    print(f">> Downloading {url}", flush=True)
    download(url, os.path.join(tmp, "data.zip"))
    with zipfile.ZipFile(os.path.join(tmp, "data.zip")) as z:
        member = [m for m in z.namelist() if m.endswith(SCF_H5AD)][0]
        z.extract(member, tmp)
    h5ad = os.path.join(tmp, member)
else:
    url = f"https://dataverse.harvard.edu/api/access/datafile/{DATAVERSE_IDS[par['dataset']]}"
    print(f">> Downloading {url}", flush=True)
    download(url, os.path.join(tmp, "data.zip"))
    with zipfile.ZipFile(os.path.join(tmp, "data.zip")) as z:
        z.extractall(tmp)
    h5ad = os.path.join(tmp, par["dataset"], "perturb_processed.h5ad")

go = {}
for fname, fid in GO_FILES.items():
    path = os.path.join(local_dir, fname) if local_dir and os.path.exists(os.path.join(local_dir or "", fname)) else os.path.join(tmp, fname)
    if not os.path.exists(path):
        download(f"https://dataverse.harvard.edu/api/access/datafile/{fid}", path)
    with open(path, "rb") as f:
        go[fname] = pickle.load(f)
# set_pert_genes() (default_pert_graph): GO genes restricted to the essential gene list
pert_names = set(np.unique([g for g in go["essential_all_data_pert_genes.pkl"] if g in go["gene2go_all.pkl"]]))

adata = ad.read_h5ad(h5ad)
print(adata, flush=True)


def clean_condition(cond):
    """GEARS name -> `ctrl`, `A`, or sorted `A+B`."""
    genes = sorted(g for g in cond.split("+") if g != "ctrl")
    return "ctrl" if len(genes) == 0 else "+".join(genes)


def filter_pert_in_go(condition):
    """gears.utils.filter_pert_in_go (GEARS 0.1.2; identical in scFoundation's fork)."""
    if condition == "ctrl":
        return True
    cond1, cond2 = condition.split("+")[0], condition.split("+")[1]
    num_ctrl = (cond1 == "ctrl") + (cond2 == "ctrl")
    num_in_perts = (cond1 in pert_names) + (cond2 in pert_names)
    return num_ctrl + num_in_perts == 2


raw = adata.obs["condition"].astype(str).to_numpy()
if par["dataset"] == "norman":
    # prepare_perturbation_data.py normalize_condition_names() rewrites GEARS norman before every use
    raw = np.array(["+".join(sorted(c.split("+"))) for c in raw])
# PertData.load(): drop every cell of a condition whose genes are not in the GO graph
in_go = np.array([filter_pert_in_go(c) for c in raw])
dropped = sorted(set(raw[~in_go]))
print(f">> GO filter (GEARS PertData.load): dropping {len(dropped)} conditions, {int((~in_go).sum())} cells: {dropped}", flush=True)
adata = adata[in_go].copy()
raw = raw[in_go]

perturbation = np.array([clean_condition(c) for c in raw])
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
uns["gears_dataset"] = par["dataset"]  # selects the original's split variant in the processor

out = ad.AnnData(
    obs=pd.DataFrame(
        {"perturbation": pd.Categorical(perturbation[keep]), "is_control": is_control[keep],
         # GEARS condition name as the original used it (the seeded splits depend on these strings)
         "gears_condition": pd.Categorical(raw[keep])},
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
