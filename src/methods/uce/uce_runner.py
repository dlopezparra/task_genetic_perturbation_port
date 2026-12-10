"""Runs UCE (repo commit 8227a65c, Python 3.10 env of uce_env.yml) as in `run_uce.py` of
Ahlmann-Eltze et al. (2025).

Differences to the original script:
- input: an h5ad of all cells (training + held-out, GEARS condition names) written by the wrapper,
  instead of PertData.load(); the loader of the task already applied the GO filter of PertData.load()
- UCE's `eval_single_anndata.py` runs in this process (runpy, same arguments and working directory
  as the original's `cd UCE && python eval_single_anndata.py ...`) instead of one `os.system` call per
  condition; torch.load() of UCE's model files is cached so each file is read once
- UCE's gene sampling (np.random, unseeded in the original) is seeded per condition with
  `uce_seed + condition index`; the global numpy state of this script is saved before and restored
  after each UCE call, so the script's own draws (control cells, target-gene values) are the same as
  in the original, where UCE ran in a subprocess
- predictions are written for the wrapper, not to the original result folder
"""
import argparse
import json
import os
import sys
import tempfile

parser = argparse.ArgumentParser()
parser.add_argument("--work_dir", required=True)
parser.add_argument("--uce_dir", default="/opt/UCE")
parser.add_argument("--model_type", default="4layers", choices=["4layers", "33layers"])
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--uce_seed", type=int, default=1)
parser.add_argument("--device", default="cuda")
args = parser.parse_args()
print(args, flush=True)
if args.device == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import functools
import gc
import runpy

import anndata as ad
import numpy as np
import pandas as pd
import torch

if args.device == "cuda":
    assert torch.cuda.is_available(), "no GPU visible (use --device cpu for a CPU run)"
    print("GPU: " + str(torch.cuda.get_device_name()), flush=True)
    cap = "sm_%d%d" % torch.cuda.get_device_capability(0)
    assert cap in torch.cuda.get_arch_list(), f"torch {torch.__version__} has no kernels for {cap}"

MODEL_FILES = os.path.join(args.uce_dir, "model_files")
_torch_load = torch.load


@functools.lru_cache(maxsize=None)
def _cached_load(path, map_location):
    return _torch_load(path, map_location=map_location)


def torch_load(f, map_location=None, *a, **kw):
    # UCE's model files are only read (state dict copied into the model, embeddings indexed)
    if isinstance(f, (str, os.PathLike)) and os.path.abspath(str(f)).startswith(MODEL_FILES) and not a and not kw:
        return _cached_load(os.path.abspath(str(f)), map_location)
    return _torch_load(f, map_location, *a, **kw)


torch.load = torch_load

MODEL_ARGS = {
    "4layers": ["--model_loc", os.path.join(MODEL_FILES, "4layer_model.torch"), "--batch_size", "100", "--nlayers", "4"],
    "33layers": ["--model_loc", os.path.join(MODEL_FILES, "33l_8ep_1024t_1280.torch"), "--batch_size", "25", "--nlayers", "33"],
}[args.model_type]


def run_uce(adata_dir, uce_seed):
    """`cd UCE && python eval_single_anndata.py --adata_path ... --species human ...` of run_uce.py"""
    argv, cwd, state = sys.argv, os.getcwd(), np.random.get_state()
    sys.argv = ["eval_single_anndata.py", "--adata_path", f"{adata_dir}/adata.h5ad", "--dir", f"{adata_dir}/",
                "--species", "human"] + MODEL_ARGS
    os.chdir(args.uce_dir)
    if args.uce_dir not in sys.path:
        sys.path.insert(0, args.uce_dir)
    try:
        np.random.seed(uce_seed)
        runpy.run_path(os.path.join(args.uce_dir, "eval_single_anndata.py"), run_name="__main__")
    finally:
        sys.argv = argv
        os.chdir(cwd)
        np.random.set_state(state)
        # each call builds a new model (incl. a 3 GB token embedding) that reference cycles keep alive;
        # in the original every call was its own process
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            print(f"GPU memory allocated after UCE call: {torch.cuda.memory_allocated() / 2**30:.2f} GiB", flush=True)


out_dir = args.work_dir
np.random.seed(args.seed)
# --------------------------------------------------------
adata = ad.read_h5ad(os.path.join(args.work_dir, "all_cells.h5ad"))
with open(os.path.join(args.work_dir, "set2conditions.json")) as json_file:
    set2conditions = json.load(json_file)

# --- from here as run_uce.py ---------------------------------------------------------
adata.var = adata.var.set_index("gene_name", drop=True)

# Convert adata.X[ij] = log(c / (s / 10k) + 1) to counts
counts = np.expm1(adata.X) / 1e4
# The smallest non-zero element used to be a 1
one_equiv = np.array([np.min(counts[i, :].data) for i in range(counts.shape[0])])
counts = (counts / one_equiv[:, np.newaxis]).tocsr()
new_adata = ad.AnnData(counts, obs=adata.obs, var=adata.var)

sub_adata = new_adata[new_adata.obs['condition'] == 'ctrl', :]
sub_adata = sub_adata[np.random.choice(range(sub_adata.shape[0]), 100), :]

conds = adata.obs["condition"].cat.remove_unused_categories().cat.categories.tolist()
embeddings = {}
for idx, genes in enumerate(conds):
    gene_list = list(set(genes.split("+")) - set(["ctrl"]))

    matches = np.isin(new_adata.var_names, gene_list)
    if genes == "ctrl":
        sub_adata_mod = sub_adata.copy()
    elif np.sum(matches) == len(gene_list):
        sub_adata_mod = sub_adata.copy()
        modified_expr = adata[adata.obs['condition'] == genes, matches].X.toarray()
        # This leaking some of the test data to the model. But it is still more elegant
        # than just setting the values to zero or some arbitrary value for overexpression
        sub_adata_mod.X[:, matches] = modified_expr[np.random.choice(range(modified_expr.shape[0]), sub_adata_mod.shape[0]), :]
    else:
        continue

    with tempfile.TemporaryDirectory(dir=args.work_dir) as adata_dir:
        sub_adata_mod.write_h5ad(adata_dir + "/adata.h5ad")
        print(f"Running UCE for {genes} ({idx})", flush=True)
        run_uce(adata_dir, args.uce_seed + idx)
        result = ad.read_h5ad(adata_dir + "/adata_uce_adata.h5ad")
        embeddings[genes] = result.obsm['X_uce'].mean(axis=0)


# Using the embedding for each perturbation, predict expression!

def mean_gene_expr_for_condition(condition):
    sub_data = adata[adata.obs['condition'] == condition, :]
    return np.array(sub_data.X.mean(axis=0)).flatten()


training_df = (pd.DataFrame({"training": set2conditions.keys(),
                             "condition": set2conditions.values()})
               .explode("condition"))

base_df = (pd.DataFrame({
    "condition": conds})
    .merge(training_df, how="left", on="condition", validate="one_to_one")
    .assign(obs_mean=lambda x: [mean_gene_expr_for_condition(y) for y in x.condition])
    .assign(embedding=lambda x: [embeddings[y] if y in embeddings.keys() else np.nan for y in x.condition])
)

base_df = base_df.dropna()

train = base_df[base_df['training'] == "train"]
from sklearn.linear_model import Ridge
expr_predictor = Ridge(fit_intercept=True)
Y = np.vstack(train['obs_mean'])
emb_mat_train = np.vstack(train['embedding'])
expr_predictor.fit(X=emb_mat_train, y=Y)


emb_mat = np.vstack(base_df['embedding'])
res = expr_predictor.predict(X=emb_mat)
all_pred_vals = {k: res[i, :].tolist() for i, k in enumerate(base_df['condition'])}

with open(f"{out_dir}/all_predictions.json", 'w', encoding="utf8") as handle:
    json.dump(all_pred_vals, handle, indent=4)
with open(f"{out_dir}/gene_names.json", 'w', encoding="utf8") as handle:
    json.dump(adata.var_names.values.tolist(), handle, indent=4)
print(f"UCE embedded {len(embeddings)} of {len(conds)} conditions; Ridge fit on {len(train)} training conditions", flush=True)
print("Python done", flush=True)
