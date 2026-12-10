"""Runs Geneformer (gf-12L-95M-i4096, geneformer 0.1.0 at HF commit 01d3ea89, Python 3.10 env of
geneformer_env.yml) as in `run_geneformer.py` of Ahlmann-Eltze et al. (2025).

Differences to the original script (none changes the predictions):
- input: an h5ad of the training cells (training perturbations + control, GEARS condition names)
  written by the wrapper, instead of PertData.load(); the task's loader already applied the GO filter.
  The held-out conditions come as names only (`set2conditions.json`): the original computes their
  mean expression but never uses it (the ridge regression is fit on training conditions only)
- predictions are written for the wrapper, not to the original result folder
"""
import argparse
import json
import os
import pickle
import tempfile
from datetime import datetime

parser = argparse.ArgumentParser()
parser.add_argument("--work_dir", required=True)
parser.add_argument("--geneformer_dir", default="/opt/Geneformer")
parser.add_argument("--dataset_name", required=True)
parser.add_argument("--perturbation_type", required=True, choices=["delete", "overexpress"])
parser.add_argument("--ncells_training", type=int, default=300)
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--device", default="cuda")
args = parser.parse_args()
print(args, flush=True)
if args.device == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import anndata as ad
import numpy as np
import pandas as pd
import torch

if args.device == "cuda":
    assert torch.cuda.is_available(), "no GPU visible (use --device cpu for a CPU run)"
    print("GPU: " + str(torch.cuda.get_device_name()), flush=True)
    cap = "sm_%d%d" % torch.cuda.get_device_capability(0)
    assert cap in torch.cuda.get_arch_list(), f"torch {torch.__version__} has no kernels for {cap}"

np.random.seed(args.seed)
# --------------------------------------------------------
adata = ad.read_h5ad(os.path.join(args.work_dir, "all_cells.h5ad"))
with open(os.path.join(args.work_dir, "set2conditions.json")) as json_file:
    set2conditions = json.load(json_file)

# --- from here as run_geneformer.py ----------------------------------------------------
# Convert adata.X[ij] = log(c / (s / 10k) + 1) to counts
counts = np.expm1(adata.X) / 1e4
# The smallest non-zero element used to be a 1
one_equiv = np.array([np.min(counts[i, :].data) for i in range(counts.shape[0])])
counts = (counts / one_equiv[:, np.newaxis]).tocsr()
new_adata = ad.AnnData(counts, obs=adata.obs, var=adata.var)
new_adata.obs['n_counts'] = np.round(new_adata.X.sum(axis=1))

with open(os.path.join(args.geneformer_dir, "geneformer/ensembl_mapping_dict_gc95M.pkl"), "rb") as f:
    gene2ensembl = pickle.load(f)

if args.dataset_name in ['adamson', 'norman', 'replogle_k562_essential', 'replogle_rpe1_essential']:
    # Already has ENSEMBL IDs
    new_adata.var['ensembl_id'] = new_adata.var.index
else:
    # Add ENSEMBL IDs
    gene_info = pd.DataFrame.from_dict(gene2ensembl, orient="index", columns=["ensembl_id"])
    gene_info = gene_info.drop_duplicates(subset="ensembl_id", keep="first")
    if args.dataset_name == "dixit":
        new_adata.var = new_adata.var.set_index('gene_name', drop=False)

    new_adata.var = new_adata.var.join(gene_info, how="left", validate="one_to_one")
    new_adata = new_adata[:, new_adata.var.dropna().index]

print(f"Matched {new_adata.shape[1]} rows out of {adata.shape[1]}", flush=True)

ctrl_adata = new_adata[new_adata.obs['condition'] == "ctrl", :].copy()
new_adata = new_adata[new_adata.obs['condition'].isin(set2conditions['train']), :]

# Geneformer
from geneformer import TranscriptomeTokenizer
from geneformer import Classifier

from geneformer import InSilicoPerturber
from geneformer import perturber_utils as pu
GENEFORMER_MODEL_LOCATION = os.path.join(args.geneformer_dir, "gf-12L-95M-i4096")

trained_model_dir = tempfile.mkdtemp(dir=args.work_dir)


# Tokenization
def tokenize_adata(adata, output_dir=None):
    if not output_dir:
        output_dir = tempfile.mkdtemp(dir=args.work_dir)
    with tempfile.TemporaryDirectory(dir=args.work_dir) as adata_dir:
        adata.write_h5ad(adata_dir + "/adata.h5ad")
        tk = TranscriptomeTokenizer({"condition": "condition"})
        tk.tokenize_data(data_directory=adata_dir,
                         output_directory=output_dir,
                         output_prefix="tokenized",
                         file_format="h5ad")
    return f"{output_dir}/tokenized.dataset"


ctrl_adata_tok = tokenize_adata(ctrl_adata)
train_adata_tok = tokenize_adata(new_adata)

# Important that the date is determined here as the training can take multiple days
today_date = datetime.now().strftime('%y%m%d')

# Classification (i.e., pretraining)
cc = Classifier(classifier="cell",
                cell_state_dict={"state_key": "condition", "states": "all"},
                freeze_layers=2,
                num_crossval_splits=1,
                max_ncells_per_class=args.ncells_training,
                forward_batch_size=200,
                nproc=1)
cc.prepare_data(input_data_file=train_adata_tok,
                output_directory=trained_model_dir,
                output_prefix="classification",
                split_id_dict=None)
all_metrics = cc.validate(model_directory=GENEFORMER_MODEL_LOCATION,
                          prepared_input_data_file=f"{trained_model_dir}/classification_labeled_train.dataset",
                          id_class_dict_file=f"{trained_model_dir}/classification_id_class_dict.pkl",
                          output_directory=trained_model_dir,
                          output_prefix="classification_result")

trained_model_location = f"{trained_model_dir}/{today_date}_geneformer_cellClassifier_classification_result/ksplit1"


# In Silico Perturbation

# isp.perturb_data internally calculates the embedding after perturbation, but there is no way to extract it
# So I copied the code from https://huggingface.co/ctheodoris/Geneformer/blob/main/geneformer/in_silico_perturber.py#L421
# and https://huggingface.co/ctheodoris/Geneformer/blob/main/geneformer/in_silico_perturber.py#L761
# to export the embedding
def get_perturbed_embedding(isp: InSilicoPerturber, model, input_data):
    from geneformer.emb_extractor import get_embs

    isp.max_len = pu.get_model_input_size(model)
    layer_to_quant = pu.quant_layers(model) + isp.emb_layer

    def make_group_perturbation_batch(example):
        example_input_ids = example["input_ids"]
        example["tokens_to_perturb"] = isp.tokens_to_perturb
        indices_to_perturb = [
            example_input_ids.index(token) if token in example_input_ids else None
            for token in isp.tokens_to_perturb
        ]
        indices_to_perturb = [
            item for item in indices_to_perturb if item is not None
        ]
        if len(indices_to_perturb) > 0:
            example["perturb_index"] = indices_to_perturb
        else:
            # -100 indicates tokens to overexpress are not present in rank value encoding
            example["perturb_index"] = [-100]
        if isp.perturb_type == "delete":
            example = pu.delete_indices(example)
        elif isp.perturb_type == "overexpress":
            example = pu.overexpress_tokens(
                example, isp.max_len, isp.special_token
            )
            example["n_overflow"] = pu.calc_n_overflow(
                isp.max_len,
                example["length"],
                isp.tokens_to_perturb,
                indices_to_perturb,
            )
        return example

    perturbed_data = input_data.map(
        make_group_perturbation_batch, num_proc=isp.nproc
    )

    if isp.perturb_type == "overexpress":
        input_data = input_data.add_column(
            "n_overflow", perturbed_data["n_overflow"]
        )
        input_data = input_data.map(
            pu.truncate_by_n_overflow_special, num_proc=isp.nproc
        )

    perturbation_cls_emb = get_embs(
        model,
        perturbed_data,
        "cls",
        layer_to_quant,
        isp.pad_token_id,
        isp.forward_batch_size,
        token_gene_dict=isp.token_gene_dict,
        summary_stat=None,
        silent=True,
    )
    return perturbation_cls_emb.cpu().detach().numpy()


model = pu.load_model(
    "CellClassifier", num_classes=len(new_adata.obs['condition'].values.categories),
    model_directory=trained_model_location, mode="eval"
)
ctrl_dataset = pu.load_and_filter(
    None, 1, ctrl_adata_tok
)
start_isp = InSilicoPerturber(perturb_type=args.perturbation_type,
                              model_type="CellClassifier",
                              emb_mode="cls",
                              max_ncells=150,
                              emb_layer=0,
                              forward_batch_size=100,
                              nproc=1)
ctrl_dataset = start_isp.apply_additional_filters(ctrl_dataset)

# all conditions of the dataset (the original: categories of the full GEARS h5ad); the held-out ones
# come as names, as they have no cells here
conds = sorted(set(adata.obs["condition"].cat.remove_unused_categories().cat.categories.tolist())
               | set(c for k, v in set2conditions.items() if k != "train" for c in v))
embeddings = {}
for idx, genes in enumerate(conds):
    gene_list = list(set(genes.split("+")) - set(["ctrl"]))
    mappable_genes = [gene2ensembl[x] for x in gene_list if x in gene2ensembl.keys()]
    if genes == "ctrl":
        embeddings[genes] = np.zeros(512)
    elif len(mappable_genes) == len(gene_list):
        isp = InSilicoPerturber(perturb_type=args.perturbation_type,
                                genes_to_perturb=mappable_genes,
                                model_type="CellClassifier",
                                emb_mode="cls",
                                max_ncells=150,
                                emb_layer=0,
                                forward_batch_size=100,
                                nproc=1)
        local_emb = get_perturbed_embedding(isp, model=model, input_data=ctrl_dataset)
        embeddings[genes] = local_emb.mean(axis=0)
    else:
        pass


# Using the embedding for each perturbation, predict expression!

def mean_gene_expr_for_condition(condition):
    sub_data = adata[adata.obs['condition'] == condition, :]
    if sub_data.shape[0] == 0:
        # held-out condition (no cells here); the original's value is never used
        return np.full(adata.shape[1], np.nan)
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

with open(f"{args.work_dir}/all_predictions.json", 'w', encoding="utf8") as handle:
    json.dump(all_pred_vals, handle, indent=4)
with open(f"{args.work_dir}/gene_names.json", 'w', encoding="utf8") as handle:
    json.dump(adata.var["gene_name"].values.tolist(), handle, indent=4)
print(f"Geneformer embedded {len(embeddings)} of {len(conds)} conditions; Ridge fit on {len(train)} training conditions", flush=True)
print("Python done", flush=True)
