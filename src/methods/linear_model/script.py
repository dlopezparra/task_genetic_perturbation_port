import sys
import anndata as ad
import numpy as np
import pandas as pd

## VIASH START
par = {
    "input_train": "resources_test/task_genetic_perturbation_prediction/norman_scfoundation_subset/train.anndata.zarr",
    "input_test": "resources_test/task_genetic_perturbation_prediction/norman_scfoundation_subset/test.anndata.zarr",
    "input_solution": "resources_test/task_genetic_perturbation_prediction/norman_scfoundation_subset/solution.anndata.zarr",
    "output": "prediction.anndata.zarr",
    "pca_dim": 10,
    "ridge_penalty": 0.1,
    "gene_embedding": "training_data",
    "pert_embedding": "training_data",
    "seed": 1,
    "gears_go_embedding": "/opt/gears_go_embedding.tsv",
    "replogle_embedding_dir": "/opt",
    "scgpt_gene_embedding": "/opt/scgpt_gene_embedding.tsv",
}
meta = {"name": "linear_model", "resources_dir": "src/helper_functions"}
## VIASH END

sys.path.append(meta["resources_dir"])
from perturbation_helpers import pseudobulk, control_mean, write_prediction

print(">> Load data", flush=True)
train = ad.read_zarr(par["input_train"])
test = ad.read_zarr(par["input_test"])
assert (train.var_names == test.var_names).all()

K = par["pca_dim"]
lam = par["ridge_penalty"]
genes = train.var["feature_name"].astype(str).to_numpy()

baseline = control_mean(train)
names, pb = pseudobulk(train)  # genes x training conditions (incl. ctrl)
change = pb - baseline[:, None]

# PCA of the training pseudobulks with genes as observations
# (irlba::prcomp_irlba(assay(train_data, "X"), n = K): centered, not scaled).
# Exact SVD instead of irlba; sign flips cancel in the prediction.
Xc = pb - pb.mean(axis=0, keepdims=True)
U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
K = min(K, len(S))
pca_scores = U[:, :K] * S[:K]  # genes x K (= pca$x)

rng = np.random.default_rng(par["seed"])
test_perts = test.obs["perturbation"].astype(str).to_numpy()

# gene embedding G (genes x K)
if par["gene_embedding"] == "training_data":
    G = pca_scores
elif par["gene_embedding"] == "random":
    # rnorm(nrow(psce) * pca_dim)
    G = rng.normal(size=(len(genes), K))
elif par["gene_embedding"] == "scgpt":
    # `extract_gene_embedding_scgpt.py`: scGPT_human token embeddings after the encoder's LayerNorm
    # (TSV: one column per vocabulary token). As the original (`gene_matches`), only genes with an
    # embedding are fit and predicted; the others get the control mean (port: every gene needs a value).
    emb = pd.read_csv(par["scgpt_gene_embedding"], sep="\t")
    emb_genes = pd.Index(emb.columns)
    gene_rows = np.where(emb_genes.get_indexer(genes) >= 0)[0]
    G = emb[genes[gene_rows]].to_numpy(dtype=np.float64).T  # matched genes x 512
    KG = G.shape[1]
    print(f">> scGPT gene embedding: {len(gene_rows)} of {len(genes)} genes matched", flush=True)
else:
    raise ValueError(f"unknown gene_embedding {par['gene_embedding']}")
if par["gene_embedding"] != "scgpt":
    KG = K
    gene_rows = np.arange(len(genes))

# perturbation embedding
if par["pert_embedding"] == "training_data":
    # the target gene's PCA score; ctrl = 0
    pert_emb = {g: pca_scores[i] for i, g in enumerate(genes)}
    pert_emb["ctrl"] = np.zeros(K)
elif par["pert_embedding"] == "gears_go":
    # spectral embedding of GEARS' GO graph, computed at image build time (see config.vsh.yaml)
    import pandas as pd
    go = pd.read_csv(par["gears_go_embedding"], sep="\t", index_col=0)
    pert_emb = {str(g): row.to_numpy(dtype=np.float64) for g, row in go.iterrows()}
    pert_emb["ctrl"] = np.zeros(go.shape[1])
elif par["pert_embedding"] in ("replogle_k562", "replogle_rpe1"):
    # PCA scores of the other dataset's condition pseudobulks, computed at image build time;
    # ctrl keeps its own score (the original only appends ctrl = 0 if the embedding has none)
    import os
    import pandas as pd
    cell_line = par["pert_embedding"].split("_")[1]
    rep = pd.read_csv(os.path.join(par["replogle_embedding_dir"], f"replogle_{cell_line}_pert_embedding.tsv"),
                      sep="\t", index_col=0)
    pert_emb = {str(g): row.to_numpy(dtype=np.float64) for g, row in rep.iterrows()}
elif par["pert_embedding"] == "random":
    # one random vector per condition (ctrl included), as rnorm(ncol(psce) * pca_dim)
    all_conds = sorted(set(names) | set(test_perts))
    pert_emb = dict(zip(all_conds, rng.normal(size=(len(all_conds), K))))
else:
    raise ValueError(f"unknown pert_embedding {par['pert_embedding']}")


L = len(next(iter(pert_emb.values())))


def embed(p):
    """Embedding of a perturbation, or None if it has none.
    Port extension: a double without its own embedding = sum over its genes;
    a gene without an embedding = 0 (for held-out perturbations)."""
    if p in pert_emb:
        return pert_emb[p]
    if "+" in p:
        parts = [pert_emb.get(g) for g in p.split("+")]
        if all(x is None for x in parts):
            return None
        return np.sum([x if x is not None else np.zeros(L) for x in parts], axis=0)
    return None


# training conditions with an embedding (original: match of condition names to the embedding)
fit_cols = [i for i, p in enumerate(names) if p in pert_emb]
print(f">> Gene embedding: {par['gene_embedding']}, perturbation embedding: {par['pert_embedding']}", flush=True)
print(f">> Fitting on {len(fit_cols)} of {len(names)} training conditions, K = {KG}, L = {L}, lambda = {lam}", flush=True)
Y = change[np.ix_(gene_rows, fit_cols)]
B = np.column_stack([pert_emb[names[i]] for i in fit_cols])  # L x n_train
center = Y.mean(axis=1)
Y = Y - center[:, None]
W = np.linalg.solve(G.T @ G + lam * np.eye(KG), G.T @ Y @ B.T) @ np.linalg.inv(B @ B.T + lam * np.eye(L))
W[np.isnan(W)] = 0

embs = [embed(p) for p in test_perts]
n_missing = sum(e is None for e in embs)
print(f">> {n_missing} held-out perturbations without an embedding (zero embedding)", flush=True)
P = np.column_stack([e if e is not None else np.zeros(L) for e in embs])  # L x n_test
pred = np.tile(baseline[:, None], (1, P.shape[1]))  # genes without a gene embedding: control mean
pred[gene_rows] = G @ W @ P + center[:, None] + baseline[gene_rows, None]
pred = pred.T
write_prediction(pred, test, meta["name"], par["output"])
