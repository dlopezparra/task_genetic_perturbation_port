"""Shared helpers of the methods and controls of task_genetic_perturbation_prediction."""
import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp


def pseudobulk(train):
    """Mean log-normalized expression per perturbation of the training cells.

    Returns (perturbation names, genes x perturbations matrix) - like
    `glmGamPoi::pseudobulk(sce, group_by = vars(condition, ...))` on the `X` assay, which
    takes the mean (rowMeans2) for assays that are not called `counts`.
    """
    X = sp.csr_matrix(train.layers["normalized"])
    pert = train.obs["perturbation"].astype(str).to_numpy()
    names = np.unique(pert)
    means = np.vstack([
        np.asarray(X[np.where(pert == p)[0]].mean(axis=0, dtype=np.float64)).ravel() for p in names
    ])
    return names, means.T


def control_mean(train):
    X = sp.csr_matrix(train.layers["normalized"])
    idx = np.where(train.obs["is_control"].to_numpy())[0]
    return np.asarray(X[idx].mean(axis=0, dtype=np.float64)).ravel()


def write_prediction(pred, test, method_id, path):
    """pred: held-out perturbations x genes, rows in the order of `test`."""
    pred = np.asarray(pred, dtype=np.float64)
    assert pred.shape == test.shape, f"prediction shape {pred.shape} != test shape {test.shape}"
    assert np.isfinite(pred).all(), "prediction contains non-finite values"
    out = ad.AnnData(
        obs=pd.DataFrame(index=test.obs_names.copy()),
        var=pd.DataFrame(index=test.var_names.copy()),
        layers={"prediction": pred},
        uns={
            "dataset_id": test.uns["dataset_id"],
            "normalization_id": test.uns["normalization_id"],
            "method_id": method_id,
        },
    )
    out.write_zarr(path)
