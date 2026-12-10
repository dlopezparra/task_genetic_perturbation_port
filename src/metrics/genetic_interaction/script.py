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
meta = {"name": "genetic_interaction"}
## VIASH END

METRIC_IDS = ["interaction_auprc", "interaction_auroc", "interaction_tpr_fdp_auc"]


def trapz(y, x):
    # sum(zoo::rollmean(y, k = 2) * diff(x))
    return float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(x)))


def interaction_scores(score, truth):
    """tp_fdp_prec_recall_data_pre, auprc_dat_labels, auc_dat_labels and tp_fdp_data of
    double_perturbation_analysis.Rmd for one method and seed."""
    order = np.argsort(-score, kind="stable")  # arrange(desc(abs(pred_minus_add)))
    t = truth[order]
    tp = np.cumsum(t)
    fp = np.cumsum(~t)
    fdp = fp / np.maximum(1, fp + tp)
    fpr = fp / (~t).sum()
    precision = tp / (tp + fp)
    recall = tp / t.sum()
    # arrange(fdp); tp = cummax(tp); tpr = tp / sum(true)
    o = np.argsort(fdp, kind="stable")
    fdp_o, tpr = fdp[o], np.maximum.accumulate(tp[o]) / t.sum()
    precision_o, recall_o, fpr_o = precision[o], recall[o], fpr[o]
    # AUPRC: arrange(precision); -sum(rollmean(precision, 2) * diff(recall))
    p = np.argsort(precision_o, kind="stable")
    auprc = -trapz(precision_o[p], recall_o[p])
    # AUROC: arrange(fpr); sum(rollmean(recall, 2) * diff(fpr))
    f = np.argsort(fpr_o, kind="stable")
    auroc = trapz(recall_o[f], fpr_o[f])
    # approx(fdp, tpr, xout = seq(0, 1, length.out = 101), yleft = 0, yright = 1), ties = mean
    ux, inv = np.unique(fdp_o, return_inverse=True)
    uy = np.bincount(inv, weights=tpr) / np.bincount(inv)
    grid = np.linspace(0, 1, 101)
    tpr_grid = np.interp(grid, ux, uy, left=0.0, right=1.0)
    return [auprc, auroc, float(np.mean(tpr_grid))]


print(">> Load data", flush=True)
solution = ad.read_zarr(par["input_solution"])
prediction = ad.read_zarr(par["input_prediction"])
assert set(prediction.obs_names) == set(solution.obs_names), "prediction and solution perturbations differ"
assert (prediction.var_names == solution.var_names).all(), "prediction and solution genes differ"
prediction = prediction[solution.obs_names]

values = [None] * len(METRIC_IDS)
if "is_interaction" not in solution.layers:
    print(">> No genetic interaction ground truth (single perturbation data): values are null", flush=True)
else:
    baseline = solution.var["control_mean"].to_numpy(dtype=np.float64)
    n_top = min(par["n_top_genes"], solution.n_vars)
    top = np.argsort(-baseline, kind="stable")[:n_top]
    add = np.asarray(solution.layers["additive_expectation"], dtype=np.float64)
    is_double = np.array(["+" in p for p in solution.obs["perturbation"].astype(str)]) & np.isfinite(add).all(axis=1)
    add = add[is_double][:, top]
    truth = np.asarray(solution.layers["is_interaction"], dtype=bool)[is_double][:, top].ravel()
    pred = np.asarray(prediction.layers["prediction"], dtype=np.float64)[is_double][:, top]
    score = np.abs(pred - add).ravel()  # rows: perturbation, columns: gene
    print(f">> {is_double.sum()} held-out doubles x {n_top} genes, {truth.sum()} interactions", flush=True)
    if 0 < truth.sum() < truth.size:
        values = [v if math.isfinite(v) else None for v in interaction_scores(score, truth)]
    else:
        print(">> No interactions or no non-interactions among the held-out doubles: values are null", flush=True)

output = {
    "dataset_id": solution.uns["dataset_id"],
    "normalization_id": solution.uns["normalization_id"],
    "method_id": prediction.uns["method_id"],
    "metric_ids": METRIC_IDS,
    "metric_values": values,
}
print(output, flush=True)
with open(par["output"], "w") as f:
    json.dump(output, f, indent=2)
