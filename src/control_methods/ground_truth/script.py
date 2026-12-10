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
meta = {"name": "ground_truth", "resources_dir": "src/helper_functions"}
## VIASH END

sys.path.append(meta["resources_dir"])
from perturbation_helpers import pseudobulk, control_mean, write_prediction

print(">> Load data", flush=True)
train = ad.read_zarr(par["input_train"])
test = ad.read_zarr(par["input_test"])
assert (train.var_names == test.var_names).all()

solution = ad.read_zarr(par["input_solution"])
assert (solution.var_names == test.var_names).all()
pred = solution[test.obs_names].layers["mean_expression"]
write_prediction(pred, test, meta["name"], par["output"])
