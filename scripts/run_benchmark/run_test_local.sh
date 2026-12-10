#!/bin/bash

# get the root of the directory
REPO_ROOT=$(git rev-parse --show-toplevel)

# ensure that the command below is run from the root of the repository
cd "$REPO_ROOT"

set -e

# TODO: remove once viash generates configs the strict parser accepts, see viash-io/viash#806
export NXF_SYNTAX_PARSER="${NXF_SYNTAX_PARSER:-v1}"

echo "Running benchmark on test data"
echo "  Make sure to run 'scripts/project/build_all_docker_containers.sh'!"

# one run per test dataset (double: Norman, single: Adamson)
for id in norman_scfoundation_subset adamson2016_subset; do
  RUN_ID="testrun_$(date +%Y-%m-%d_%H-%M-%S)_${id}"
  publish_dir="temp/results/${RUN_ID}"
  res="resources_test/task_genetic_perturbation_prediction/$id"

  nextflow run . \
    -main-script target/nextflow/workflows/run_benchmark/main.nf \
    -profile docker \
    -resume \
    -with-trace "$publish_dir/trace.txt" \
    -c common/nextflow_helpers/labels_ci.config \
    -c scripts/run_benchmark/labels_local_gpu.config \
    --id "$id" \
    --input_train "$res/train.anndata.zarr" \
    --input_test "$res/test.anndata.zarr" \
    --input_solution "$res/solution.anndata.zarr" \
    --input_heldout "$res/heldout_cells.anndata.zarr" \
    --output_state state.yaml \
    --publish_dir "$publish_dir"
done
