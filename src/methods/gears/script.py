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
    "input_train": "resources_test/task_genetic_perturbation_prediction/norman2019_subset/train.anndata.zarr",
    "input_test": "resources_test/task_genetic_perturbation_prediction/norman2019_subset/test.anndata.zarr",
    "output": "prediction.anndata.zarr",
    "epochs": 20,
    "hidden_size": 64,
    "batch_size": 32,
    "val_fraction": 0.1,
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


def to_gears(p):
    return p if p == "ctrl" or "+" in p else p + "+ctrl"


# --- GEARS validation set from the training perturbations (port; see DEVIATIONS) ---
pert = train.obs["perturbation"].astype(str).to_numpy()
train_perts = sorted(set(pert) - {"ctrl"})
doubles = [p for p in train_perts if "+" in p]
pool = doubles if doubles else train_perts
rng = np.random.default_rng(par["seed"])
n_val = max(1, int(round(len(pool) * par["val_fraction"])))
val = sorted(rng.choice(pool, n_val, replace=False).tolist())
set2conditions = {
    "train": [to_gears(p) for p in train_perts if p not in val] + ["ctrl"],
    "val": [to_gears(p) for p in val],
}
print(f">> GEARS split: {len(set2conditions['train'])} train, {len(set2conditions['val'])} val conditions", flush=True)

# --- GEARS input: log-normalized expression with GEARS obs/var names ---
work = tempfile.mkdtemp(dir=meta.get("temp_dir") or None)
# anndata 0.10.7 (GEARS env) cannot read nullable string arrays: write object-dtype strings only
def obj(values):
    return pd.Index(np.array([str(v) for v in values], dtype=object), dtype=object)


conditions = obj(to_gears(p) for p in pert)
gears_adata = ad.AnnData(
    X=sp.csr_matrix(train.layers["normalized"], dtype=np.float32),
    obs=pd.DataFrame({
        "condition": pd.Categorical(conditions, categories=obj(sorted(set(conditions)))),
        "cell_type": pd.Categorical(obj(["cell"] * train.n_obs), categories=obj(["cell"])),
    }, index=obj(train.obs_names)),
    var=pd.DataFrame({"gene_name": np.array(obj(train.var["feature_name"]), dtype=object)},
                     index=obj(train.var_names)),
)
with ad.settings.override(allow_write_nullable_strings=False):
    gears_adata.write_h5ad(os.path.join(work, "train.h5ad"))
with open(os.path.join(work, "set2conditions.json"), "w") as f:
    json.dump(set2conditions, f)
test_perts = test.obs["perturbation"].astype(str).tolist()
with open(os.path.join(work, "test_perts.json"), "w") as f:
    json.dump(test_perts, f)

cmd = [
    "/opt/gears/bin/python", "-u", os.path.join(meta["resources_dir"], "gears_runner.py"),
    "--work_dir", work, "--gears_data", "/opt/gears_data",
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
