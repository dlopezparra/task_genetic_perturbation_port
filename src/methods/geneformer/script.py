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
    "output": "prediction.anndata.zarr",
    "perturbation_type": "auto",
    "ncells_training": 300,
    "seed": 1,
    "device": "cuda",
}
meta = {"name": "geneformer", "resources_dir": "src/methods/geneformer", "temp_dir": "/tmp"}
## VIASH END

sys.path.append(meta["resources_dir"])
from perturbation_helpers import control_mean, write_prediction

print(">> Load data", flush=True)
train = ad.read_zarr(par["input_train"])
test = ad.read_zarr(par["input_test"])
assert (train.var_names == test.var_names).all()


def to_gears(p):
    return p if p == "ctrl" or "+" in p else p + "+ctrl"


def obj(values):
    # anndata 0.10.7 (Geneformer env) cannot read nullable string arrays: object-dtype strings only
    return pd.Index(np.array([str(v) for v in values], dtype=object), dtype=object)


# dataset name as in the original (decides how genes get their Ensembl IDs)
dataset_name = str(train.uns.get("gears_dataset", train.uns["dataset_id"]))
perturbation_type = par["perturbation_type"]
if perturbation_type == "auto":
    # as the original's jobs: "overexpress" on the double-perturbation data (Norman), else "delete"
    is_double = any("+" in p for p in test.obs["perturbation"].astype(str))
    perturbation_type = "overexpress" if is_double else "delete"
print(f">> Dataset {dataset_name}, perturbation type {perturbation_type}", flush=True)

set2conditions = {
    "train": sorted({to_gears(p) for p in train.obs["perturbation"].astype(str)}),
    # held-out conditions by name only (Geneformer does not use their cells)
    "test": sorted({to_gears(p) for p in test.obs["perturbation"].astype(str)}),
}
print(">> Split:", {k: len(v) for k, v in set2conditions.items()}, flush=True)

conditions = obj(to_gears(p) for p in train.obs["perturbation"].astype(str))
cells = ad.AnnData(
    X=sp.csr_matrix(train.layers["normalized"]).astype(np.float32),
    obs=pd.DataFrame({
        "condition": pd.Categorical(conditions, categories=obj(sorted(set(conditions)))),
    }, index=obj(train.obs_names)),
    var=pd.DataFrame({"gene_name": np.array(obj(train.var["feature_name"]), dtype=object)},
                     index=obj(train.var_names)),
)
work = tempfile.mkdtemp(dir=meta.get("temp_dir") or None)
with ad.settings.override(allow_write_nullable_strings=False):
    cells.write_h5ad(os.path.join(work, "all_cells.h5ad"))
with open(os.path.join(work, "set2conditions.json"), "w") as f:
    json.dump(set2conditions, f)

cmd = [
    "/opt/geneformer_env/bin/python", "-u", os.path.join(meta["resources_dir"], "geneformer_runner.py"),
    "--work_dir", work, "--geneformer_dir", "/opt/Geneformer", "--dataset_name", dataset_name,
    "--perturbation_type", perturbation_type, "--ncells_training", str(par["ncells_training"]),
    "--seed", str(par["seed"]), "--device", par["device"],
]
print(">> Running Geneformer:", " ".join(cmd), flush=True)
subprocess.run(cmd, check=True)

with open(os.path.join(work, "all_predictions.json")) as f:
    all_pred = json.load(f)
with open(os.path.join(work, "gene_names.json")) as f:
    assert json.load(f) == list(train.var["feature_name"].astype(str)), "Geneformer changed the gene order"

baseline = control_mean(train)
test_perts = test.obs["perturbation"].astype(str).tolist()
pred = np.vstack([np.asarray(all_pred[to_gears(p)], dtype=np.float64) if to_gears(p) in all_pred else baseline
                  for p in test_perts])
n_missing = sum(to_gears(p) not in all_pred for p in test_perts)
print(f">> Geneformer predicted {len(test_perts) - n_missing} of {len(test_perts)} held-out perturbations; "
      f"the others (gene without Ensembl ID in Geneformer's dictionary) get the control mean", flush=True)
write_prediction(pred, test, meta["name"], par["output"])
