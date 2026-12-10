"""Runs GEARS (Python 3.10 env) as in `run_gears.py` of Ahlmann-Eltze et al. (2025): GEARS 0.1.2, or
for norman_from_scfoundation scFoundation's GEARS fork (0.0.2, put first on sys.path as the original)."""
import argparse
import json
import os
import random
import shutil

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--work_dir", required=True)
parser.add_argument("--gears_data", required=True)
parser.add_argument("--flavor", default="gears_0.1.2", choices=["gears_0.1.2", "scfoundation_fork"])
parser.add_argument("--epochs", type=int, default=20)
parser.add_argument("--hidden_size", type=int, default=64)
parser.add_argument("--batch_size", type=int, default=32)
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--device", default="cuda")
args = parser.parse_args()
print(args, flush=True)

import sys
import torch
import scanpy as sc
if args.flavor == "scfoundation_fork":
    sys.path.insert(0, "/opt/gears_scfoundation")
import gears.version
from gears import PertData, GEARS

assert gears.version.__version__ == ("0.0.2" if args.flavor == "scfoundation_fork" else "0.1.2"), gears.version.__version__
print("GEARS", gears.version.__version__, gears.__file__, flush=True)
np.random.seed(args.seed)
random.seed(args.seed)
torch.manual_seed(args.seed)
if args.device == "cuda":
    assert torch.cuda.is_available(), "no GPU visible (use --device cpu for a CPU run)"
    print("GPU:", torch.cuda.get_device_name(0), "arch list:", torch.cuda.get_arch_list(), flush=True)
    cap = "sm_%d%d" % torch.cuda.get_device_capability(0)
    assert cap in torch.cuda.get_arch_list(), f"torch {torch.__version__} has no kernels for {cap}"

# GEARS reads/writes its resources in the data folder: start from the files baked into the image
pert_data_folder = os.path.join(args.work_dir, "gears_pert_data")
shutil.copytree(args.gears_data, pert_data_folder, ignore=shutil.ignore_patterns("go.csv"))

pert_data = PertData(pert_data_folder)
adata = sc.read_h5ad(os.path.join(args.work_dir, "all_cells.h5ad"))
if args.flavor == "scfoundation_fork":
    # prepare_perturbation_data.py (norman_from_scfoundation) before new_data_process
    adata.uns['log1p'] = {}
    adata.uns['log1p']['base'] = None
pert_data.new_data_process(dataset_name="all_cells", adata=adata)
if args.flavor == "scfoundation_fork":
    # the fork reads its GO graph from <data_path>/<dataset>/go.csv (scFoundation's go.csv)
    os.symlink(os.path.join(args.gears_data, "go.csv"), os.path.join(pert_data_folder, "all_cells", "go.csv"))
# as in the original, load() drops conditions with genes outside GEARS' GO graph
pert_data = PertData(pert_data_folder)
pert_data.load(data_path=os.path.join(pert_data_folder, "all_cells"))

with open(os.path.join(args.work_dir, "set2conditions.json")) as f:
    set2conditions = json.load(f)
# port: conditions with a gene outside the GO graph were dropped by load(); the original split
# files only contained loadable conditions
present = set(pert_data.adata.obs["condition"].unique())
set2conditions = {k: [c for c in v if c in present] for k, v in set2conditions.items()}
print({k: len(v) for k, v in set2conditions.items()}, flush=True)

pert_data.set2conditions = set2conditions
pert_data.split = "custom"
pert_data.subgroup = None
pert_data.seed = 1
pert_data.train_gene_set_size = 0.75
pert_data.get_dataloader(batch_size=args.batch_size, test_batch_size=128)

gears_model = GEARS(pert_data, device=args.device)
gears_model.model_initialize(hidden_size=args.hidden_size)
gears_model.train(epochs=args.epochs)

with open(os.path.join(args.work_dir, "test_perts.json")) as f:
    test_perts = json.load(f)
gene_names = list(pert_data.adata.var["gene_name"].values)
adata_genes = list(adata.var["gene_name"].values)
assert gene_names == adata_genes, "GEARS changed the gene order"

pred = np.zeros((len(test_perts), len(gene_names)), dtype=np.float64)
predicted = np.zeros(len(test_perts), dtype=bool)
for i, p in enumerate(test_perts):
    genes = p.split("+")
    if all(g in gears_model.pert_list for g in genes):
        res = gears_model.predict([genes])
        pred[i] = np.asarray(res["_".join(genes)], dtype=np.float64)
        predicted[i] = True
print(f"predicted {predicted.sum()} / {len(test_perts)}", flush=True)
np.save(os.path.join(args.work_dir, "predictions.npy"), pred)
np.save(os.path.join(args.work_dir, "predicted.npy"), predicted)
