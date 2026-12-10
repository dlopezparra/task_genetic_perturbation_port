"""Pre-run structure check of a dataset and its processed files (structure only, no GT values).

usage: python -u scripts/check/check_dataset.py <dataset.zarr> [<train.zarr> <test.zarr> <solution.zarr> [<heldout_cells.zarr>]]
Exit code 1 on any FAIL.
"""
import sys
import anndata as ad
import numpy as np

fails = 0


def check(group, ok, msg, warn=False):
    global fails
    status = "PASS" if ok else ("WARN" if warn else "FAIL")
    fails += (not ok and not warn)
    print(f"[{status}] {group}: {msg}", flush=True)


ds = ad.read_zarr(sys.argv[1])
pert = ds.obs["perturbation"].astype(str).to_numpy()
cats = np.unique(pert)
genes = set(ds.var["feature_name"].astype(str))

g = "processor"
check(g, "normalized" in ds.layers, "layers['normalized'] present")
check(g, ds.layers["normalized"].dtype.kind == "f", f"normalized dtype {ds.layers['normalized'].dtype}")
if "counts" in ds.layers:
    check(g, ds.layers["counts"].dtype.kind in "iu", f"counts dtype {ds.layers['counts'].dtype}")
for k in ["dataset_id", "dataset_name", "dataset_summary", "dataset_description", "normalization_id"]:
    check(g, k in ds.uns, f"uns['{k}'] present")
check(g, ds.var["feature_name"].is_unique, "feature_name unique")
check(g, "ctrl" in cats, f"control cells present (n = {(pert == 'ctrl').sum()})")
check(g, (ds.obs["is_control"].to_numpy() == (pert == "ctrl")).all(), "is_control == (perturbation == 'ctrl')")
bad = [p for p in cats if p != "ctrl" and ("ctrl" in p.split("+") or p.split("+") != sorted(set(p.split("+"))))]
check(g, not bad, f"perturbation names canonical (bad: {bad[:3]})")
n_double = sum("+" in p for p in cats)
print(f"       {len(cats) - 1} perturbations ({n_double} double), {ds.n_obs} cells, {ds.n_vars} genes", flush=True)

g = "methods/linear_model"
targets = {t for p in cats if p != "ctrl" for t in p.split("+")}
n_meas = len(targets & genes)
check(g, n_meas == len(targets), f"{n_meas}/{len(targets)} target genes measured (unmeasured: zero embedding)", warn=True)

g = "metrics/perturbation_effect"
check(g, ds.n_vars >= 1000, f"n genes {ds.n_vars} >= 1000 (top control-expressed genes)")

if len(sys.argv) >= 5:
    tr, te, so = (ad.read_zarr(p) for p in sys.argv[2:5])
    tr_p = set(tr.obs["perturbation"].astype(str))
    te_p = list(te.obs["perturbation"].astype(str))
    g = "split/leakage"
    check(g, not (tr_p & set(te_p)), "no held-out perturbation in train")
    check(g, "ctrl" in tr_p and tr.obs["is_control"].sum() == (pert == "ctrl").sum(), "all control cells in train")
    check(g, te.X is None and len(te.layers) == 0, "test file carries no expression values")
    check(g, list(te.obs_names) == te_p == list(so.obs_names), "test and solution list the same perturbations in the same order")
    check(g, set(tr_p) | set(te_p) == set(cats), "train + held-out = all perturbations")
    check(g, set(so.obs["split"]) <= {"test", "val"}, f"solution splits {sorted(set(so.obs['split']))}")
    check(g, (tr.var_names == ds.var_names).all() and (te.var_names == ds.var_names).all() and (so.var_names == ds.var_names).all(), "same genes in all files")
    g = "metrics/perturbation_effect"
    check(g, (so.obs["n_cells"].to_numpy() > 0).all(), "every held-out perturbation has cells")
    check(g, so.layers["mean_expression"].shape == so.shape, "solution mean_expression shape")
    check(g, "control_mean" in so.var, "solution var['control_mean'] present")
    g = "methods/additive"
    held_double = [p for p in te_p if "+" in p]
    covered = sum(all(x in tr_p for x in p.split("+")) for p in held_double)
    check(g, covered == len(held_double), f"{covered}/{len(held_double)} held-out doubles have both singles in train", warn=True)

    g = "metrics/genetic_interaction"
    if n_double:
        for k in ["additive_expectation", "is_interaction"]:
            check(g, k in so.layers, f"solution layers['{k}'] present (double data)")
        thr = np.asarray(so.uns.get("interaction_thresholds", [np.nan, np.nan]))
        check(g, thr.shape == (2,) and thr[0] < 0 < thr[1], f"locfdr thresholds lower < 0 < upper ({thr})")
        if "is_interaction" in so.layers:
            dbl = np.array(["+" in p for p in te_p])
            add = so.layers["additive_expectation"]
            check(g, np.isfinite(add[dbl]).all() and np.isnan(add[~dbl]).all(), "additive expectation finite for doubles, NaN for singles")
            top = np.argsort(-so.var["control_mean"].to_numpy(), kind="stable")[:1000]
            frac = so.layers["is_interaction"][dbl][:, top].mean() if dbl.any() else np.nan
            check(g, 0 < frac < 0.5, f"fraction interacting gene x double (top 1000 genes) {frac:.3f} in (0, 0.5)", warn=True)
    else:
        check(g, "is_interaction" not in so.layers, "no interaction layers for single-perturbation data")

if len(sys.argv) == 6:
    ho = ad.read_zarr(sys.argv[5])
    g = "methods/gears (heldout cells, original setup)"
    ho_p = ho.obs["perturbation"].astype(str).to_numpy()
    check(g, set(ho_p) == set(te_p), "held-out cells cover exactly the held-out perturbations")
    check(g, all(so.obs["split"].astype(str)[p] == s for p, s in zip(ho_p, ho.obs["split"].astype(str))), "held-out cell split matches solution split")
    check(g, ho.n_obs == int(so.obs["n_cells"].sum()), f"held-out cells {ho.n_obs} == sum of solution n_cells")
    check(g, (ho.var_names == ds.var_names).all(), "same genes as dataset")

print("RESULT:", "FAIL" if fails else "OK", flush=True)
sys.exit(1 if fails else 0)
