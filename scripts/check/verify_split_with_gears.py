"""Verify the processor's splits against code independent of the port (run in the GEARS image).
  adamson (single): GEARS 0.1.2 itself: PertData.load(data_path) + prepare_split('simulation', seed)
  norman_from_scfoundation (double): the original prepare_perturbation_data.py lines (verbatim) on the
    raw scFoundation h5ad, GO-filtered with scFoundation's fork filter_pert_in_go + its gene2go.pkl
Compares the held-out perturbations and their test/val labels with the port's heldout_cells file.
usage: /opt/gears/bin/python verify_split_with_gears.py adamson <perturb_processed.h5ad> <go_dir> <heldout_splits.csv> [seed]
       /opt/gears/bin/python verify_split_with_gears.py norman_from_scfoundation <scf.h5ad> <fork gene2go.pkl> <heldout_splits.csv> [seed]
"""
import os
import pickle
import shutil
import sys
import tempfile

import anndata as ad
import numpy as np


def port_split(path):
  """CSV (perturbation, split) exported from the heldout_cells file (the GEARS venv has no zarr)."""
  import pandas as pd
  h = pd.read_csv(path)
  return dict(zip(h["perturbation"].astype(str), h["split"].astype(str)))


def clean(c):
  g = sorted(x for x in c.split("+") if x != "ctrl")
  return "+".join(g) if g else "ctrl"


def gears_adamson(h5ad, go_dir, seed):
  from gears import PertData
  d = tempfile.mkdtemp()
  for f in ["gene2go_all.pkl", "essential_all_data_pert_genes.pkl"]:
    shutil.copy(os.path.join(go_dir, f), d)
  os.makedirs(os.path.join(d, "adamson"))
  shutil.copy(h5ad, os.path.join(d, "adamson", "perturb_processed.h5ad"))
  pert_data = PertData(d)
  pert_data.load(data_path=os.path.join(d, "adamson"))
  pert_data.prepare_split(split="simulation", seed=seed)
  return pert_data.set2conditions


def original_scfoundation(h5ad, gene2go_path, seed):
  # scFoundation fork gears/utils.py filter_pert_in_go (verbatim)
  def filter_pert_in_go(condition, pert_names):
    if condition == 'ctrl':
      return True
    else:
      cond1 = condition.split('+')[0]
      cond2 = condition.split('+')[1]
      num_ctrl = (cond1 == 'ctrl') + (cond2 == 'ctrl')
      num_in_perts = (cond1 in pert_names) + (cond2 in pert_names)
      if num_ctrl + num_in_perts == 2:
        return True
      else:
        return False
  with open(gene2go_path, "rb") as f:
    pert_names = np.unique(list(pickle.load(f).keys()))
  adata = ad.read_h5ad(h5ad, backed="r")
  obs = adata.obs
  norman_obs = obs[obs.condition.apply(lambda x: filter_pert_in_go(x, pert_names))]
  # prepare_perturbation_data.py, branch norman_from_scfoundation (verbatim)
  np.random.seed(seed)
  conds = norman_obs['condition'].cat.remove_unused_categories().cat.categories.tolist()
  single_pert = [x for x in conds if 'ctrl' in x]
  double_pert = np.setdiff1d(conds, single_pert).tolist()
  double_training = np.random.choice(double_pert, size=len(double_pert) // 2, replace=False).tolist()
  double_test = np.setdiff1d(double_pert, double_training).tolist()
  double_test = np.random.choice(double_test, size=len(double_test) // 2, replace=False).tolist()
  double_holdout = np.setdiff1d(double_pert, double_training + double_test).tolist()
  return {"train": single_pert + double_training, "test": double_test, "val": double_holdout}


def main():
  which, src, go, heldout = sys.argv[1:5]
  seed = int(sys.argv[5]) if len(sys.argv) > 5 else 1
  s2c = gears_adamson(src, go, seed) if which == "adamson" else original_scfoundation(src, go, seed)
  ref = {clean(c): s for s in ("test", "val") for c in s2c[s]}
  port = port_split(heldout)
  same = sum(port.get(p) == s for p, s in ref.items())
  only_ref = sorted(set(ref) - set(port))
  only_port = sorted(set(port) - set(ref))
  print(f"{which}: reference held out {len(ref)}, port held out {len(port)}, same perturbation and label {same}")
  print(f"  only in reference: {only_ref}\n  only in port: {only_port}")
  print(f"  label differs: {sorted(p for p in set(ref) & set(port) if ref[p] != port[p])}")
  ok = same == len(ref) == len(port)
  print("[PASS]" if ok else "[FAIL]", f"{which} split identical to the reference")
  sys.exit(0 if ok else 1)


if __name__ == "__main__":
  main()
