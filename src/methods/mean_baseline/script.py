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
meta = {"name": "mean_baseline", "resources_dir": "src/helper_functions"}
## VIASH END

sys.path.append(meta["resources_dir"])
from perturbation_helpers import pseudobulk, control_mean, write_prediction

print(">> Load data", flush=True)
train = ad.read_zarr(par["input_train"])
test = ad.read_zarr(par["input_test"])
assert (train.var_names == test.var_names).all()

# mean over the pseudobulks of all training conditions, control included (as in the original)
names, pb = pseudobulk(train)
pred = np.tile(pb.mean(axis=1), (test.n_obs, 1))
write_prediction(pred, test, meta["name"], par["output"])
