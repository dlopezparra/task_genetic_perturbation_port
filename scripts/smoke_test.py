"""End-to-end smoke test on synthetic data, without Docker, Viash or downloads (about 1 min):

    python scripts/smoke_test.py [--outdir output/smoke]

Needs Python with numpy, pandas, scipy, anndata (see scripts/requirements-smoke.txt) and `Rscript`
(the processor computes the genetic-interaction ground truth with R locfdr 1.1-8; if locfdr is
missing it is installed into <outdir>/r_lib, the system R library is not touched).

1. Generates three synthetic datasets (scripts/create_test_resources/toy_dataset.py): double
   perturbations with the original's `norman_from_scfoundation` and `norman` split variants, and
   single perturbations (GEARS simulation split).
2. Runs the processor, the controls, the CPU baselines (additive, mean, linear model variants)
   and both metrics, each from its own script.py (the VIASH START defaults, with the paths
   overridden), the way Viash would.
3. Checks invariants and exits non-zero if any fails: split identical to the original code
   (`prepare_perturbation_data.py` @ bfa6eee, both double branches, seeds 1-2), deterministic per
   seed, train / held-out disjoint, file layouts consistent, predictions and scores finite,
   ground truth perfect, no change scored as documented.

The numbers are synthetic: they test the plumbing, not method performance. The GPU / deep-learning
methods and the embeddings looked up by gene symbol need real data (viash test on resources_test).
Adapted from Yaxi (April) Yang's smoke test (github.com/yangyaxi4444/task_genetic_perturbation_prediction).
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import anndata as ad
import numpy as np

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
LOCFDR_VERSION = "1.1.8"

failures = []


def check(cond, msg):
    print(f"  [{'PASS' if cond else 'FAIL'}] {msg}", flush=True)
    if not cond:
        failures.append(msg)


def ensure_locfdr(r_lib):
    """Make R locfdr 1.1-8 available to the processor's `Rscript` call (via R_LIBS)."""
    r_lib.mkdir(parents=True, exist_ok=True)
    os.environ["R_LIBS"] = str(r_lib) + os.pathsep + os.environ.get("R_LIBS", "")
    probe = 'cat(as.character(packageVersion("locfdr")))'
    res = subprocess.run(["Rscript", "-e", probe], capture_output=True, text=True)
    if res.returncode != 0:
        print(f"   installing R locfdr into {r_lib}", flush=True)
        subprocess.run(["Rscript", "-e",
                        f'install.packages("locfdr", lib = "{r_lib}", repos = "https://cloud.r-project.org")'],
                       check=True, capture_output=True)
        res = subprocess.run(["Rscript", "-e", probe], capture_output=True, text=True, check=True)
    check(res.stdout.strip() == LOCFDR_VERSION, f"R locfdr {res.stdout.strip()} (original: {LOCFDR_VERSION})")


def run_component(rel_path, par=None, meta=None):
    """Execute src/<rel_path>/script.py with its VIASH START defaults, then the overrides."""
    script = ROOT / "src" / rel_path / "script.py"
    src = script.read_text()
    override = f"\npar.update({par or {}!r})\nmeta.update({meta or {}!r})\n## VIASH END"
    src, n = re.subn(r"## VIASH END", lambda _: override, src, count=1)
    if n != 1:
        raise RuntimeError(f"No VIASH END marker in {script}")
    cwd = os.getcwd()
    os.chdir(ROOT)  # the VIASH START defaults are relative to the repo root
    try:
        exec(compile(src, str(script), "exec"), {"__name__": "__main__"})
    finally:
        os.chdir(cwd)


def process(dataset, outdir, seed):
    outdir.mkdir(parents=True, exist_ok=True)
    f = {k: str(outdir / f"{k}.anndata.zarr") for k in ["train", "test", "solution", "heldout"]}
    run_component("data_processors/process_dataset", {
        "input": str(dataset), "split": "auto", "seed": seed,
        "output_train": f["train"], "output_test": f["test"],
        "output_solution": f["solution"], "output_heldout": f["heldout"]})
    return f


def original_double_split(gears_conds, seed, variant):
    """Lines 88-94 / 104-110 of the original's prepare_perturbation_data.py, verbatim logic."""
    np.random.seed(seed)
    conds = sorted(set(gears_conds))  # categories of `condition` (sorted)
    single_pert = [x for x in conds if 'ctrl' in x]
    double_pert = np.setdiff1d(conds, single_pert).tolist()
    double_training = np.random.choice(double_pert, size=len(double_pert) // 2, replace=False).tolist()
    double_test = np.setdiff1d(double_pert, double_training).tolist()
    if variant == "norman":
        double_test = double_test[0:(len(double_test) // 2)]
    else:
        double_test = np.random.choice(double_test, size=len(double_test) // 2, replace=False).tolist()
    double_holdout = np.setdiff1d(double_pert, double_training + double_test).tolist()
    return double_training, double_test, double_holdout


def to_port(gears_name):
    genes = sorted(g for g in gears_name.split("+") if g != "ctrl")
    return "+".join(genes) if genes else "ctrl"


def check_files(name, f):
    train, test, sol, held = (ad.read_zarr(f[k]) for k in ["train", "test", "solution", "heldout"])
    train_perts = set(train.obs["perturbation"].astype(str))
    held_perts = set(held.obs["perturbation"].astype(str))
    check("ctrl" in train_perts and train.obs["is_control"].any(), f"{name}: control cells in train")
    check(not (train_perts & set(test.obs_names)), f"{name}: train and held-out perturbations disjoint")
    check(held_perts == set(test.obs_names), f"{name}: held-out cells cover exactly the test perturbations")
    check(list(sol.obs_names) == list(test.obs_names), f"{name}: solution rows = test rows (same order)")
    check(list(train.var_names) == list(test.var_names) == list(sol.var_names) == list(held.var_names),
          f"{name}: same genes in train / test / solution / held-out cells")
    check(set(sol.obs["split"]) <= {"test", "val"} and len(set(sol.obs["split"])) == 2,
          f"{name}: evaluated = test + val perturbations (as the original's notebooks)")
    check(test.X is None and not test.layers, f"{name}: test file carries no expression")
    return train, test, sol


def run_methods(name, f, sol, outdir):
    """Controls and CPU methods; returns {method: {metric: value}}."""
    runs = [
        ("control_methods/ground_truth", "ground_truth", {}),
        ("control_methods/no_change", "no_change", {}),
        ("control_methods/random_change", "random_change", {}),
        ("methods/additive", "additive", {}),
        ("methods/mean_baseline", "mean_baseline", {}),
        ("methods/linear_model", "linear_model_training", {"gene_embedding": "training_data", "pert_embedding": "training_data"}),
        ("methods/linear_model", "linear_model_random_gene_emb", {"gene_embedding": "random", "pert_embedding": "training_data"}),
        ("methods/linear_model", "linear_model_random_pert_emb", {"gene_embedding": "training_data", "pert_embedding": "random"}),
    ]
    scores = {}
    for comp, label, extra in runs:
        pred_path = str(outdir / f"prediction_{label}.anndata.zarr")
        par = {"input_train": f["train"], "input_test": f["test"], "output": pred_path, **extra}
        if comp.startswith("control_methods"):
            par["input_solution"] = f["solution"]
        run_component(comp, par, {"name": comp.split("/")[-1]})
        pred = ad.read_zarr(pred_path)
        P = np.asarray(pred.layers["prediction"])
        ok = (list(pred.obs_names) == list(sol.obs_names) and list(pred.var_names) == list(sol.var_names)
              and np.isfinite(P).all() and pred.uns.get("method_id") == comp.split("/")[-1])
        check(ok, f"{name}/{label}: prediction layout (rows, genes, finite, method_id)")
        vals = {}
        for metric in ["perturbation_effect", "genetic_interaction"]:
            score_path = outdir / f"score_{label}_{metric}.json"
            run_component(f"metrics/{metric}", {"input_solution": f["solution"], "input_prediction": pred_path,
                                                "output": str(score_path)})
            s = json.loads(score_path.read_text())
            vals.update(zip(s["metric_ids"], s["metric_values"]))
        scores[label] = vals
    pe = [v for s in scores.values() for k, v in s.items() if k in ("l2", "pearson_delta", "pearson")]
    check(all(v is not None and np.isfinite(v) for v in pe), f"{name}: perturbation_effect values finite for all methods")
    return scores


def print_scores(name, scores):
    keys = ["l2", "pearson_delta", "pearson", "interaction_auroc"]
    print(f"\n   {name} (synthetic, plumbing check only)")
    print(f"   {'method':<30}" + "".join(f"{k:>18}" for k in keys))
    for m, v in sorted(scores.items(), key=lambda kv: kv[1]["l2"]):
        cells = ["-" if v.get(k) is None else f"{v[k]:.3f}" for k in keys]
        print(f"   {m:<30}" + "".join(f"{c:>18}" for c in cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=str(ROOT / "output" / "smoke"))
    args = ap.parse_args()
    out = Path(args.outdir).resolve()
    shutil.rmtree(out / "runs", ignore_errors=True)
    (out / "runs").mkdir(parents=True)

    print("== 0. R locfdr")
    ensure_locfdr(out / "r_lib")

    print("== 1. Synthetic datasets")
    gen = ROOT / "scripts/create_test_resources/toy_dataset.py"
    datasets = {
        "toy_double": ["--type", "double"],
        "toy_double_norman_variant": ["--type", "double", "--gears_dataset", "norman"],
        "toy_single": ["--type", "single"],
    }
    paths = {}
    for name, a in datasets.items():
        paths[name] = out / "runs" / name / "dataset.anndata.zarr"
        paths[name].parent.mkdir(parents=True)
        subprocess.run([sys.executable, str(gen), str(paths[name]), *a], check=True, stdout=subprocess.DEVNULL)

    all_scores = {}
    for name, dataset in paths.items():
        print(f"== 2. {name}: processor, split checks")
        d = dataset.parent
        f = process(dataset, d / "seed1", 1)
        train, test, sol = check_files(name, f)
        raw = ad.read_zarr(dataset)
        gears = raw.obs["gears_condition"].astype(str).tolist()
        if name.startswith("toy_double"):
            variant = raw.uns["gears_dataset"]
            for seed, fs in [(1, f), (2, process(dataset, d / "seed2", 2))]:
                tr, te, va = original_double_split(gears, seed, variant)
                s = ad.read_zarr(fs["solution"])
                port_split = dict(zip(s.obs_names, s.obs["split"]))
                port_train_doubles = {p for p in ad.read_zarr(fs["train"]).obs["perturbation"].astype(str) if "+" in p}
                same = (port_train_doubles == {to_port(x) for x in tr}
                        and {p for p, x in port_split.items() if x == "test"} == {to_port(x) for x in te}
                        and {p for p, x in port_split.items() if x == "val"} == {to_port(x) for x in va})
                check(same, f"{name}: seed {seed} split identical to the original code ({variant} branch)")
            again = process(dataset, d / "seed1_again", 1)
            check(list(ad.read_zarr(again["solution"]).obs["split"]) == list(sol.obs["split"]),
                  f"{name}: split deterministic for a fixed seed")
            lo, hi = sol.uns["interaction_thresholds"]
            check(lo < 0 < hi and "is_interaction" in sol.layers, f"{name}: locfdr interaction thresholds ({lo:.3f}, {hi:.3f})")
        else:
            train_genes = {p for p in train.obs["perturbation"].astype(str) if p != "ctrl"}
            check(not (train_genes & set(test.obs_names)), f"{name}: held-out singles are unseen target genes")

        print(f"== 3. {name}: methods and metrics")
        scores = run_methods(name, f, sol, d / "seed1")
        gt, nc = scores["ground_truth"], scores["no_change"]
        check(abs(gt["l2"]) < 1e-9 and abs(gt["pearson_delta"] - 1) < 1e-9 and abs(gt["pearson"] - 1) < 1e-9,
              f"{name}: ground_truth L2 = 0, Pearson delta = Pearson = 1")
        check(nc["pearson_delta"] == 0, f"{name}: no_change Pearson delta = 0 (undefined -> 0, DEVIATIONS A12)")
        if name.startswith("toy_double"):
            check(scores["additive"]["l2"] < nc["l2"], f"{name}: additive beats no_change on additive-by-construction data")
            # score = |pred - additive|, but the locfdr thresholds are asymmetric, so even the ground
            # truth ranks a few non-interactions (e.g. -0.71 with thresholds -0.72 / +0.70) first
            check(gt["interaction_auroc"] > 0.99, f"{name}: ground_truth interaction AUROC ~ 1 ({gt['interaction_auroc']:.5f})")
        else:
            check(gt.get("interaction_auroc") is None, f"{name}: genetic_interaction null on single data (A20)")
        all_scores[name] = scores

    # both double branches draw the same training half, so they evaluate the same doubles
    # (test + val); only the test / val labels differ (used by GEARS / scGPT / CPA for model selection)
    sols = {n: ad.read_zarr(out / "runs" / n / "seed1" / "solution.anndata.zarr") for n in ["toy_double", "toy_double_norman_variant"]}
    a, b = sols.values()
    check(list(a.obs_names) == list(b.obs_names) and list(a.obs["split"]) != list(b.obs["split"]),
          "double split variants: same evaluated doubles, different test / val labels")

    for name, scores in all_scores.items():
        print_scores(name, scores)
    if failures:
        print(f"\nSMOKE TEST FAILED: {len(failures)} check(s) failed")
        for msg in failures:
            print(f"  - {msg}")
        sys.exit(1)
    print("\nSMOKE TEST PASSED")


if __name__ == "__main__":
    main()
