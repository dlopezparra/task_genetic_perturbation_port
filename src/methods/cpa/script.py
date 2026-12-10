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
    "max_epochs": 2000,
    "batch_size": 2048,
    "seed": 1,
    "device": "cuda",
}
meta = {"name": "cpa", "resources_dir": "src/methods/cpa", "temp_dir": "/tmp"}
## VIASH END

sys.path.append(meta["resources_dir"])
from perturbation_helpers import control_mean, write_prediction

print(">> Load data", flush=True)
train = ad.read_zarr(par["input_train"])
test = ad.read_zarr(par["input_test"])
# CAUTION (as in the original run_cpa.py; see config description): CPA sees the held-out cells
assert par.get("input_heldout"), "CPA is run as in the original and needs --input_heldout"
heldout = ad.read_zarr(par["input_heldout"])
assert (train.var_names == test.var_names).all() and (heldout.var_names == train.var_names).all()


def to_gears(p):
    return p if p == "ctrl" or "+" in p else p + "+ctrl"


def obj(values):
    # anndata 0.9.2 (CPA env) cannot read nullable string arrays: object-dtype strings only
    return pd.Index(np.array([str(v) for v in values], dtype=object), dtype=object)


ho = heldout.obs[["perturbation", "split"]].astype(str).drop_duplicates()
set2conditions = {
    "train": sorted({to_gears(p) for p in train.obs["perturbation"].astype(str)}),
    "test": sorted(to_gears(p) for p in ho.loc[ho["split"] == "test", "perturbation"]),
    "val": sorted(to_gears(p) for p in ho.loc[ho["split"] == "val", "perturbation"]),
}
print(">> Split:", {k: len(v) for k, v in set2conditions.items()}, flush=True)

# all cells of the dataset (training + held-out): the original loads the full GEARS dataset
pert = np.concatenate([train.obs["perturbation"].astype(str).to_numpy(),
                       heldout.obs["perturbation"].astype(str).to_numpy()])
conditions = obj(to_gears(p) for p in pert)
all_cells = ad.AnnData(
    X=sp.vstack([sp.csr_matrix(train.layers["normalized"]),
                 sp.csr_matrix(heldout.layers["normalized"])]).astype(np.float32).tocsr(),
    obs=pd.DataFrame({
        "condition": pd.Categorical(conditions, categories=obj(sorted(set(conditions)))),
    }, index=obj(list(train.obs_names) + list(heldout.obs_names))),
    var=pd.DataFrame({"gene_name": np.array(obj(train.var["feature_name"]), dtype=object)},
                     index=obj(train.var_names)),
)
work = tempfile.mkdtemp(dir=meta.get("temp_dir") or None)
with ad.settings.override(allow_write_nullable_strings=False):
    all_cells.write_h5ad(os.path.join(work, "all_cells.h5ad"))
with open(os.path.join(work, "set2conditions.json"), "w") as f:
    json.dump(set2conditions, f)

cmd = [
    "/opt/cpa/bin/python", "-u", os.path.join(meta["resources_dir"], "cpa_runner.py"),
    "--work_dir", work, "--gears_data", "/opt/gears_data",
    "--max_epochs", str(par["max_epochs"]), "--batch_size", str(par["batch_size"]),
    "--seed", str(par["seed"]), "--device", par["device"],
]
print(">> Running CPA:", " ".join(cmd), flush=True)
subprocess.run(cmd, check=True)

with open(os.path.join(work, "all_predictions.json")) as f:
    all_pred = json.load(f)
with open(os.path.join(work, "gene_names.json")) as f:
    assert f and json.load(f) == list(train.var["feature_name"].astype(str)), "CPA changed the gene order"

baseline = control_mean(train)
test_perts = test.obs["perturbation"].astype(str).tolist()
pred = np.vstack([np.asarray(all_pred[to_gears(p)], dtype=np.float64) if to_gears(p) in all_pred else baseline
                  for p in test_perts])
n_missing = sum(to_gears(p) not in all_pred for p in test_perts)
print(f">> CPA predicted {len(test_perts) - n_missing} of {len(test_perts)} held-out perturbations; "
      f"the others (gene outside GEARS' GO list) get the control mean", flush=True)
write_prediction(pred, test, meta["name"], par["output"])
