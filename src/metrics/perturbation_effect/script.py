import json
import math

import anndata as ad
import numpy as np

## VIASH START
par = {
    "input_solution": "resources_test/task_genetic_perturbation_prediction/norman_scfoundation_subset/solution.anndata.zarr",
    "input_prediction": "resources_test/task_genetic_perturbation_prediction/norman_scfoundation_subset/prediction.anndata.zarr",
    "output": "score.json",
    "n_top_genes": 1000,
}
meta = {"name": "perturbation_effect"}
## VIASH END

print(">> Load data", flush=True)
solution = ad.read_zarr(par["input_solution"])
prediction = ad.read_zarr(par["input_prediction"])
assert set(prediction.obs_names) == set(solution.obs_names), "prediction and solution perturbations differ"
assert (prediction.var_names == solution.var_names).all(), "prediction and solution genes differ"
prediction = prediction[solution.obs_names]

baseline = solution.var["control_mean"].to_numpy(dtype=np.float64)
# rank(desc(observed), ties = "first") <= n_top_genes
n_top = min(par["n_top_genes"], solution.n_vars)
top = np.argsort(-baseline, kind="stable")[:n_top]
print(f">> {solution.n_obs} held-out perturbations, {n_top} genes", flush=True)

obs = np.asarray(solution.layers["mean_expression"], dtype=np.float64)[:, top]
pred = np.asarray(prediction.layers["prediction"], dtype=np.float64)[:, top]
b = baseline[top]

l2 = np.sqrt(((pred - obs) ** 2).sum(axis=1))


def pearson(x, y):
    x = x - x.mean()
    y = y - y.mean()
    denom = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / denom) if denom > 0 else float("nan")


pearson_delta = np.array([pearson(p - b, o - b) for p, o in zip(pred, obs)])
# Port convention (DEVIATIONS A12): a constant predicted change (e.g. no change) has an undefined
# correlation; it is scored 0 (no directional information). The paper reports it as NA.
n_undefined = int(np.isnan(pearson_delta).sum())
if n_undefined:
    print(f">> Pearson delta undefined for {n_undefined} perturbations (constant predicted change): set to 0", flush=True)
pearson_delta = np.nan_to_num(pearson_delta, nan=0.0)
# the original's `r2` = cor(pred, obs) on the raw mean expression; same 0 convention if undefined
pearson_raw = np.nan_to_num(np.array([pearson(p, o) for p, o in zip(pred, obs)]), nan=0.0)

values = [float(np.mean(l2)), float(np.mean(pearson_delta)), float(np.mean(pearson_raw))]
values = [v if math.isfinite(v) else None for v in values]  # never write NaN/Infinity
output = {
    "dataset_id": solution.uns["dataset_id"],
    "normalization_id": solution.uns["normalization_id"],
    "method_id": prediction.uns["method_id"],
    "metric_ids": ["l2", "pearson_delta", "pearson"],
    "metric_values": values,
}
print(output, flush=True)
with open(par["output"], "w") as f:
    json.dump(output, f, indent=2)
