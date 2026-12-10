"""Runs CPA (cpa-tools 0.8.8, Python 3.10 env) as in `run_cpa.py` of Ahlmann-Eltze et al. (2025).
Differences to the original script (none changes the predictions):
- input: an h5ad of all cells in GEARS format written by the wrapper, instead of PertData.load();
  the GO filter of PertData.load() is applied with GEARS 0.1.2's own functions (no cell graphs)
- the X_true layer (not used for predictions) is not computed
- predictions are written for the wrapper, not to the original result folder
"""
import argparse
import json
import os
import shutil
import tempfile

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--work_dir", required=True)
parser.add_argument("--gears_data", required=True)
parser.add_argument("--max_epochs", type=int, default=2000)
parser.add_argument("--batch_size", type=int, default=2048)
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--device", default="cuda")
args = parser.parse_args()
print(args, flush=True)

import torch
import anndata as ad
import scanpy as sc
import cpa
import gears.version
from gears import PertData
from gears.utils import filter_pert_in_go

assert gears.version.__version__ == "0.1.2"
if args.device == "cuda":
    assert torch.cuda.is_available(), "no GPU visible (use --device cpu for a CPU run)"
    print("GPU: " + str(torch.cuda.get_device_name()), flush=True)
    cap = "sm_%d%d" % torch.cuda.get_device_capability(0)
    assert cap in torch.cuda.get_arch_list(), f"torch {torch.__version__} has no kernels for {cap}"

np.random.seed(args.seed)
# --------------------------------------------------------
# PertData.load(): keep conditions whose genes are in GEARS' GO gene list
pert_data_folder = os.path.join(args.work_dir, "gears_pert_data")
shutil.copytree(args.gears_data, pert_data_folder)
pert_data = PertData(pert_data_folder)
pert_data.adata = sc.read_h5ad(os.path.join(args.work_dir, "all_cells.h5ad"))
pert_data.set_pert_genes()
not_in_go = pert_data.adata.obs.condition[
    ~pert_data.adata.obs.condition.apply(lambda x: filter_pert_in_go(x, pert_data.pert_names))].unique()
print("These perturbations are not in the GO graph:", list(not_in_go), flush=True)
filter_go = pert_data.adata.obs[pert_data.adata.obs.condition.apply(
    lambda x: filter_pert_in_go(x, pert_data.pert_names))]
adata = pert_data.adata[filter_go.index.values, :]

with open(os.path.join(args.work_dir, "set2conditions.json")) as json_file:
    set2conditions = json.load(json_file)

# --- from here as run_cpa.py ---------------------------------------------------------
# Convert adata.X[ij] = log(c / (s / 10k) + 1) to counts
counts = np.expm1(adata.X) / 1e4
counts = counts.tocsr()
# The smallest non-zero element used to be a 1
one_equiv = np.array([np.min(counts[i, :].data) for i in range(counts.shape[0])])
counts = (counts / one_equiv[:, np.newaxis]).tocsr()
new_adata = ad.AnnData(counts, obs=adata.obs, var=adata.var)

new_adata.obs['dose_val'] = ['1.0' if "ctrl" in x else "1.0+1.0" for x in new_adata.obs['condition']]
new_adata.obs['condition_harm'] = [x.replace("+ctrl", "").replace("ctrl+", "") for x in new_adata.obs['condition']]

cpa.CPA.setup_anndata(new_adata,
                      perturbation_key='condition_harm',
                      control_group='ctrl',
                      dosage_key='dose_val',
                      is_count_data=True,
                      max_comb_len=2
                      )
new_adata.obs['split'] = "train"
new_adata.obs.loc[new_adata.obs['condition'].isin(set2conditions['test']), 'split'] = "test"
new_adata.obs.loc[new_adata.obs['condition'].isin(set2conditions['val']), 'split'] = "ood"
print(new_adata.obs['split'].value_counts().to_dict(), flush=True)

model_params = {
    "n_latent": 32,
    "recon_loss": "nb",
    "doser_type": "linear",
    "n_hidden_encoder": 256,
    "n_layers_encoder": 4,
    "n_hidden_decoder": 256,
    "n_layers_decoder": 2,
    "use_batch_norm_encoder": True,
    "use_layer_norm_encoder": False,
    "use_batch_norm_decoder": False,
    "use_layer_norm_decoder": False,
    "dropout_rate_encoder": 0.2,
    "dropout_rate_decoder": 0.0,
    "variational": False,
    "seed": 8206,
}

trainer_params = {
    "n_epochs_kl_warmup": None,
    "n_epochs_adv_warmup": 50,
    "n_epochs_mixup_warmup": 10,
    "n_epochs_pretrain_ae": 10,
    "mixup_alpha": 0.1,
    "lr": 0.0001,
    "wd": 3.2170178270865573e-06,
    "adv_steps": 3,
    "reg_adv": 10.0,
    "pen_adv": 20.0,
    "adv_lr": 0.0001,
    "adv_wd": 7.051355554517135e-06,
    "n_layers_adv": 2,
    "n_hidden_adv": 128,
    "use_batch_norm_adv": True,
    "use_layer_norm_adv": False,
    "dropout_rate_adv": 0.3,
    "step_size_lr": 25,
    "do_clip_grad": False,
    "adv_loss": "cce",
    "gradient_clip_value": 5.0,
}

model = cpa.CPA(adata=new_adata,
                split_key='split',
                train_split='train',
                valid_split='test',
                test_split='ood',
                **model_params,
                )

with tempfile.TemporaryDirectory() as tmp_dir:
    model.train(max_epochs=args.max_epochs,
                use_gpu=args.device == "cuda",
                batch_size=args.batch_size,
                plan_kwargs=trainer_params,
                early_stopping_patience=5,
                check_val_every_n_epoch=5,
                save_path=tmp_dir,
                )

# Override the newdata.X with random ctrl cells
ctrl_adata = new_adata[new_adata.obs['condition'] == 'ctrl'].copy()

new_adata.X = ctrl_adata.X[np.random.choice(ctrl_adata.n_obs, size=new_adata.n_obs, replace=True), :]

model.predict(new_adata, batch_size=args.batch_size)
print(f"CPA_pred max value {new_adata.obsm['CPA_pred'].max()}", flush=True)
new_adata.layers['CPA_pred'] = new_adata.obsm['CPA_pred'].copy()

sc.pp.normalize_total(new_adata, target_sum=1e4, layer='CPA_pred')
sc.pp.log1p(new_adata, layer='CPA_pred')


def mean_gene_expr_for_condition(condition):
    sub_data = new_adata[new_adata.obs['condition'] == condition, :]
    return np.array(sub_data.layers['CPA_pred'].mean(axis=0)).flatten()


conds = new_adata.obs["condition"].cat.remove_unused_categories().cat.categories.tolist()
all_pred_vals = {k: mean_gene_expr_for_condition(k).tolist() for k in conds}
with open(os.path.join(args.work_dir, "all_predictions.json"), 'w', encoding="utf8") as handle:
    json.dump(all_pred_vals, handle)
with open(os.path.join(args.work_dir, "gene_names.json"), 'w', encoding="utf8") as handle:
    json.dump(adata.var["gene_name"].values.tolist(), handle)
print("Python done", flush=True)
