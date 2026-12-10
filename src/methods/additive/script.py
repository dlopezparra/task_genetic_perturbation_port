import sys
import anndata as ad
import numpy as np

## VIASH START
par = {
    "input_train": "resources_test/task_genetic_perturbation_prediction/norman_scfoundation_subset/train.anndata.zarr",
    "input_test": "resources_test/task_genetic_perturbation_prediction/norman_scfoundation_subset/test.anndata.zarr",
    "input_solution": "resources_test/task_genetic_perturbation_prediction/norman_scfoundation_subset/solution.anndata.zarr",
    "output": "prediction.anndata.zarr",
    "pca_dim": 10,
    "ridge_penalty": 0.1,
}
meta = {"name": "additive", "resources_dir": "src/helper_functions"}
## VIASH END

sys.path.append(meta["resources_dir"])
from perturbation_helpers import pseudobulk, control_mean, write_prediction

print(">> Load data", flush=True)
train = ad.read_zarr(par["input_train"])
test = ad.read_zarr(par["input_test"])
assert (train.var_names == test.var_names).all()

baseline = control_mean(train)
names, pb = pseudobulk(train)
# observed change of each single perturbation in the training data
single_change = {p: pb[:, i] - baseline for i, p in enumerate(names) if p != "ctrl" and "+" not in p}
pred = np.empty(test.shape)
n_missing = 0
for i, p in enumerate(test.obs["perturbation"].astype(str)):
    pred[i] = baseline
    for g in p.split("+"):
        if g in single_change:
            pred[i] += single_change[g]
        else:
            n_missing += 1
print(f">> {n_missing} target genes without a training single perturbation (no change added)", flush=True)
write_prediction(pred, test, meta["name"], par["output"])
