#!/bin/bash
# Creates the test resources: small subsets of the original's datasets (Norman 2019 as
# preprocessed by scFoundation = the original's double-perturbation dataset; GEARS Adamson 2016:
# single perturbations), processed into train/test/solution,
# plus one prediction (linear_model) and one score.
#
# Decisions (see notes/DECISIONS.md):
# - source: as the original (scFoundation h5ad from figshare; GEARS perturb_processed.h5ad from
#   Harvard Dataverse), GEARS GO filter applied first (downloaded / filtered by the loader)
# - subsample (seed 1): <= 30 cells per perturbation, <= 300 control cells,
#   genes = 2000 highest control mean + all measured target genes; all perturbations kept
# - split: processor default (auto -> double for Norman, GEARS simulation for Adamson), seed 1;
#   all conditions are kept, so the held-out perturbations equal the original's seed 1
# Scores on these subsets validate the pipeline only.
set -eo pipefail

REPO_ROOT=$(git rev-parse --show-toplevel)
cd "$REPO_ROOT"

make_subset() {
  local gears=$1 id=$2 name=$3 url=$4 ref=$5 summary=$6
  local common=resources_test/common/$id
  local out=resources_test/task_genetic_perturbation_prediction/$id
  rm -rf "$common" "$out"; mkdir -p "$common" "$out"

  viash run src/data_loaders/gears_dataset/config.vsh.yaml -- \
    --dataset "$gears" --dataset_id "$id" --dataset_name "$name" \
    --dataset_url "$url" --dataset_reference "$ref" \
    --dataset_summary "$summary" \
    --dataset_description "$summary Subset for testing: at most 30 cells per perturbation, 300 control cells, 2000 genes with the highest control mean plus the measured target genes. Preprocessed as in the original benchmark (GEARS / scFoundation)." \
    --max_cells_per_perturbation 30 --max_control_cells 300 --n_genes 2000 --seed 1 \
    --output "$common/dataset.anndata.zarr"

  viash run src/data_processors/process_dataset/config.vsh.yaml -- \
    --input "$common/dataset.anndata.zarr" --seed 1 \
    --output_train "$out/train.anndata.zarr" --output_test "$out/test.anndata.zarr" \
    --output_solution "$out/solution.anndata.zarr" --output_heldout "$out/heldout_cells.anndata.zarr"

  # structure check inside the component image; gate on its exit code
  docker run --rm -v "$REPO_ROOT":/w -w /w openproblems/base_python:1 \
    python -u scripts/check/check_dataset.py "$common/dataset.anndata.zarr" \
      "$out/train.anndata.zarr" "$out/test.anndata.zarr" "$out/solution.anndata.zarr" \
      "$out/heldout_cells.anndata.zarr"

  viash run src/methods/linear_model/config.vsh.yaml -- \
    --input_train "$out/train.anndata.zarr" --input_test "$out/test.anndata.zarr" \
    --output "$out/prediction.anndata.zarr"

  viash run src/metrics/perturbation_effect/config.vsh.yaml -- \
    --input_solution "$out/solution.anndata.zarr" --input_prediction "$out/prediction.anndata.zarr" \
    --output "$out/score.json"
}

make_subset norman_from_scfoundation norman_scfoundation_subset "Norman et al. 2019, scFoundation preprocessing (subset)" \
  "https://doi.org/10.1126/science.aax4438" \
  "@article{norman2019exploring, title={Exploring genetic interaction manifolds constructed from rich single-cell phenotypes}, author={Norman, Thomas M and Horlbeck, Max A and Replogle, Joseph M and others}, journal={Science}, volume={365}, number={6455}, pages={786--793}, year={2019}, doi={10.1126/science.aax4438}}" \
  "CRISPRa Perturb-seq of single and double gene activations in K562 cells."

make_subset adamson adamson2016_subset "Adamson et al. 2016 (subset)" \
  "https://doi.org/10.1016/j.cell.2016.11.048" \
  "@article{adamson2016multiplexed, title={A multiplexed single-cell CRISPR screening platform enables systematic dissection of the unfolded protein response}, author={Adamson, Britt and Norman, Thomas M and Jost, Marco and others}, journal={Cell}, volume={167}, number={7}, pages={1867--1882}, year={2016}, doi={10.1016/j.cell.2016.11.048}}" \
  "CRISPRi Perturb-seq of single gene knockdowns (unfolded protein response) in K562 cells."
