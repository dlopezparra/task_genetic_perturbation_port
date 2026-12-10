import json
import os
import subprocess
import sys
import tempfile

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

## VIASH START
par = {
    "input_train": "resources_test/task_genetic_perturbation_prediction/norman_scfoundation_subset/train.anndata.zarr",
    "input_test": "resources_test/task_genetic_perturbation_prediction/norman_scfoundation_subset/test.anndata.zarr",
    "input_heldout": "resources_test/task_genetic_perturbation_prediction/norman_scfoundation_subset/heldout_cells.anndata.zarr",
    "output": "prediction.anndata.zarr",
    "epochs": 15,
    "pool_size": 100,
    "seed": 1,
}
meta = {"name": "scgpt", "resources_dir": "src/methods/scgpt", "temp_dir": "/tmp"}
## VIASH END

sys.path.append(meta["resources_dir"])
from perturbation_helpers import control_mean, write_prediction

print(">> Load data", flush=True)
train = ad.read_zarr(par["input_train"])
test = ad.read_zarr(par["input_test"])
assert (train.var_names == test.var_names).all()
# CAUTION (as in the original run_scgpt.py; DEVIATIONS A35): scGPT sees the cells of the held-out
# perturbations: the best epoch is chosen on the `val` perturbations, which are also evaluated.
assert par.get("input_heldout"), "scGPT is run as in the original and needs --input_heldout"
heldout = ad.read_zarr(par["input_heldout"])
assert (heldout.var_names == train.var_names).all()


def to_gears(p):
    return p if p == "ctrl" or "+" in p else p + "+ctrl"


# --- GEARS split as in the original (run_scgpt.py uses the same split file): train = training perturbations + ctrl, val / test = held-out ---
train_perts = sorted(set(train.obs["perturbation"].astype(str)) - {"ctrl"})
ho_split = heldout.obs[["perturbation", "split"]].astype(str).drop_duplicates()
set2conditions = {
    "train": [to_gears(p) for p in train_perts] + ["ctrl"],
    "test": [to_gears(p) for p in sorted(ho_split.loc[ho_split["split"] == "test", "perturbation"])],
    "val": [to_gears(p) for p in sorted(ho_split.loc[ho_split["split"] == "val", "perturbation"])],
}
print(">> GEARS split:", {k: len(v) for k, v in set2conditions.items()}, flush=True)

# --- GEARS input: log-normalized expression with GEARS obs/var names ---
work = tempfile.mkdtemp(dir=meta.get("temp_dir") or None)
# anndata 0.10.7 (scGPT env) cannot read nullable string arrays: write object-dtype strings only
def obj(values):
    return pd.Index(np.array([str(v) for v in values], dtype=object), dtype=object)


# all cells of the dataset (training + held-out), as the original loads the full dataset
pert = np.concatenate([train.obs["perturbation"].astype(str).to_numpy(),
                       heldout.obs["perturbation"].astype(str).to_numpy()])
conditions = obj(to_gears(p) for p in pert)
gears_adata = ad.AnnData(
    X=sp.vstack([sp.csr_matrix(train.layers["normalized"]), sp.csr_matrix(heldout.layers["normalized"])]).astype(np.float32).tocsr(),
    obs=pd.DataFrame({
        "condition": pd.Categorical(conditions, categories=obj(sorted(set(conditions)))),
        "cell_type": pd.Categorical(obj(["cell"] * len(pert)), categories=obj(["cell"])),
        # scFoundation's GEARS fork appends obs['total_count'] to each cell's features; run_scgpt.py
        # drops that column again (x.view(batch_size, n_genes + 1)[:, 0:n_genes])
        "total_count": np.zeros(len(pert)),
    }, index=obj(list(train.obs_names) + list(heldout.obs_names))),
    var=pd.DataFrame({"gene_name": np.array(obj(train.var["feature_name"]), dtype=object)},
                     index=obj(train.var_names)),
)
with ad.settings.override(allow_write_nullable_strings=False):
    gears_adata.write_h5ad(os.path.join(work, "all_cells.h5ad"))
with open(os.path.join(work, "set2conditions.json"), "w") as f:
    json.dump(set2conditions, f)
test_perts = test.obs["perturbation"].astype(str).tolist()
with open(os.path.join(work, "test_perts.json"), "w") as f:
    json.dump(test_perts, f)

# run_scgpt.py: norman_from_scfoundation with scFoundation's GEARS fork (0.0.2), every other dataset
# with cell-gears 0.0.2 on GEARS 0.1.2 cell graphs (as the original's shared cache; see scgpt_runner.py)
flavor = "scfoundation_fork" if train.uns.get("gears_dataset") == "norman_from_scfoundation" else "gears_0.0.2"
print(f">> GEARS flavor: {flavor}", flush=True)
cmd = [
    "/opt/scgpt/bin/python", "-u", os.path.join(meta["resources_dir"], "scgpt_runner.py"),
    "--work_dir", work, "--flavor", flavor,
    "--gears_data", "/opt/gears_data_scfoundation" if flavor == "scfoundation_fork" else "/opt/gears_data",
    "--model_dir", "/opt/scgpt_human",
    "--epochs", str(par["epochs"]), "--pool_size", str(par["pool_size"]), "--seed", str(par["seed"]),
]
print(">> Running scGPT:", " ".join(cmd), flush=True)
subprocess.run(cmd, check=True)

with open(os.path.join(work, "all_predictions.json")) as f:
    all_pred = json.load(f)
with open(os.path.join(work, "gene_names.json")) as f:
    assert json.load(f) == list(train.var["feature_name"].astype(str)), "scGPT changed the gene order"


def key(p):
    # run_scgpt.py: "_".join(genes of the condition without "ctrl")
    return "_".join(g for g in to_gears(p).split("+") if g != "ctrl")


baseline = control_mean(train)
pred = np.vstack([np.asarray(all_pred[key(p)], dtype=np.float64) if key(p) in all_pred else baseline
                  for p in test_perts])
n_missing = sum(key(p) not in all_pred for p in test_perts)
print(f">> scGPT predicted {len(test_perts) - n_missing} of {len(test_perts)} held-out perturbations; "
      f"the others get the control mean", flush=True)
write_prediction(pred, test, meta["name"], par["output"])
