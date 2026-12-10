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
    "epochs": 20,
    "hidden_size": 64,
    "batch_size": 32,
    "seed": 1,
    "device": "cuda",
}
meta = {"name": "gears", "resources_dir": "src/methods/gears", "temp_dir": "/tmp"}
## VIASH END

sys.path.append(meta["resources_dir"])
from perturbation_helpers import control_mean, write_prediction

print(">> Load data", flush=True)
train = ad.read_zarr(par["input_train"])
test = ad.read_zarr(par["input_test"])
assert (train.var_names == test.var_names).all()
# CAUTION (as in the original run_gears.py; DEVIATIONS A13): GEARS sees the cells of the held-out
# perturbations. They define its validation set (best epoch chosen on the `val` perturbations,
# which are also evaluated) and enter its data processing (DE genes for the loss).
assert par.get("input_heldout"), "GEARS is run as in the original and needs --input_heldout"
heldout = ad.read_zarr(par["input_heldout"])
assert (heldout.var_names == train.var_names).all()


def to_gears(p):
    return p if p == "ctrl" or "+" in p else p + "+ctrl"


# --- GEARS split as in the original: train = training perturbations + ctrl, val / test = held-out ---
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
# anndata 0.10.7 (GEARS env) cannot read nullable string arrays: write object-dtype strings only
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
        # scFoundation's GEARS fork appends obs['total_count'] to each cell's features; without a
        # single-cell model (model_type=None, as in the original) forward() drops it again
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

# run_gears.py: norman_from_scfoundation is run with scFoundation's GEARS fork (0.0.2), every other
# dataset with GEARS 0.1.2
flavor = "scfoundation_fork" if train.uns.get("gears_dataset") == "norman_from_scfoundation" else "gears_0.1.2"
print(f">> GEARS flavor: {flavor}", flush=True)
cmd = [
    "/opt/gears/bin/python", "-u", os.path.join(meta["resources_dir"], "gears_runner.py"),
    "--work_dir", work, "--flavor", flavor,
    "--gears_data", "/opt/gears_data_scfoundation" if flavor == "scfoundation_fork" else "/opt/gears_data",
    "--epochs", str(par["epochs"]), "--hidden_size", str(par["hidden_size"]),
    "--batch_size", str(par["batch_size"]), "--seed", str(par["seed"]), "--device", par["device"],
]
print(">> Running GEARS:", " ".join(cmd), flush=True)
subprocess.run(cmd, check=True)

pred_gears = np.load(os.path.join(work, "predictions.npy"))
predicted = np.load(os.path.join(work, "predicted.npy"))
baseline = control_mean(train)
pred = np.where(predicted[:, None], pred_gears, baseline[None, :])
print(f">> GEARS predicted {predicted.sum()} of {len(predicted)} held-out perturbations; "
      f"the others (gene not in GO graph) get the control mean", flush=True)
write_prediction(pred, test, meta["name"], par["output"])
