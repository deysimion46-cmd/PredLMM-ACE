
import pandas as pd
import numpy as np
import time
from scipy.optimize import minimize
from numpy.linalg import inv


# ------------------------------------------------------------
# User settings
# ------------------------------------------------------------

prefix = "sim_h25_c10"
subsample_fraction = 0.10
n_pcs = 5
seed = 123


# ------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------

def sum_n_vec(n):
    out = [0] * n
    for i in range(n):
        out[i] = int(((i + 1) * (i + 2) / 2) - 1)
    return out


def ReadGRMBin(prefix):
    BinFileName = prefix + ".grm.bin"
    IDFileName = prefix + ".grm.id"

    ids = pd.read_csv(IDFileName, sep=r"\s+", header=None)
    n = len(ids.index)

    grm = np.fromfile(BinFileName, dtype=np.dtype("f4"))

    diag_index = sum_n_vec(n)

    return {
        "diag": grm[diag_index],
        "off": np.delete(grm, diag_index),
        "id": ids
    }


def make_grm_matrix(G):
    N = len(G["diag"])

    GRM_array = np.zeros((N, N), dtype=np.float32)

    idx_lower = np.tril_indices(N, -1)
    idx_upper = np.triu_indices(N, 1)
    idx_diag = np.diag_indices(N)

    GRM_array[idx_lower] = G["off"]
    GRM_array[idx_diag] = G["diag"]
    GRM_array[idx_upper] = GRM_array.T[idx_upper]

    return GRM_array


def make_family_matrix(ids):
    ids2 = ids.copy()
    ids2.columns = ["FID", "IID"]

    fam_id = ids2["FID"].values

    Pi = (fam_id[:, None] == fam_id[None, :]).astype(np.float32)

    return Pi


def select_knots_one_sibling_per_family(ids, subsample_size, seed=123):
    """
    Selects knots for predictive process.

    Rule:
    - Target number of knots = subsample_size.
    - For sibling families, select at most one individual per family.
    - For unrelated individuals, each has their own family ID and can be selected.
    """

    rng = np.random.default_rng(seed)

    ids2 = ids.copy()
    ids2.columns = ["FID", "IID"]
    ids2["row_index"] = np.arange(ids2.shape[0])

    selected = []

    for fid, df_fam in ids2.groupby("FID"):
        chosen = rng.choice(df_fam["row_index"].values, size=1)
        selected.append(int(chosen[0]))

    selected = np.array(selected)

    if len(selected) >= subsample_size:
        selected = rng.choice(selected, size=subsample_size, replace=False)
    else:
        remaining = np.setdiff1d(np.arange(ids2.shape[0]), selected)
        extra_needed = subsample_size - len(selected)
        extra = rng.choice(remaining, size=extra_needed, replace=False)
        selected = np.concatenate([selected, extra])

    selected = np.sort(selected)

    return selected.tolist()


def predictive_process_approximation(
    GRM_array,
    ids,
    subsample_fraction=0.10,
    seed=123
):
    """
    Predictive process GRM approximation.

    Uses 10% of sample size as knots by default.
    Knot selection uses at most one sibling per family.
    """

    N = GRM_array.shape[0]

    subsample_size = int(np.floor(subsample_fraction * N))

    sub_sample = select_knots_one_sibling_per_family(
        ids=ids,
        subsample_size=subsample_size,
        seed=seed
    )

    non_subsample = np.setdiff1d(np.arange(N), sub_sample)

    indices = np.hstack((sub_sample, non_subsample))

    GRM_array = GRM_array[np.ix_(indices, indices)].astype(np.float32)

    G_selected = GRM_array[:subsample_size, :subsample_size].copy()

    Ct = GRM_array[:subsample_size, :].copy()

    C12 = Ct[:, subsample_size:N]

    diag_G_original = np.diag(GRM_array).copy()

    G_inv = inv(G_selected)

    GRM_array[subsample_size:N, subsample_size:N] = C12.T @ G_inv @ C12

    add = -np.diag(GRM_array) + diag_G_original

    np.fill_diagonal(GRM_array, -1 + diag_G_original)

    return GRM_array, G_selected, Ct, add, indices, subsample_size


def estimate_predlmm_ace(y, X, GRM_array, G_selected, Ct, add, Pi):
    """
    PredLMM-ACE estimator.

    Model:
        V = h * A + k * Pi + (1 - h - k) * I

    h = heritability proportion
    k = shared environmental proportion
    """

    start_time = time.time()

    N = len(y)

    y = np.asarray(y).reshape(N, 1)
    X = np.asarray(X).reshape(N, -1)
    X_T = X.T

    I_N = np.eye(N, dtype=np.float32)
    D_add = np.diag(add).astype(np.float32)

    def compute_C_inv(h, k):
        E = h * D_add + k * Pi + (1 - h - k) * I_N

        E_inv = inv(E)

        E_inv_CtT = E_inv @ Ct.T

        middle = inv((1 / h) * G_selected + Ct @ E_inv_CtT)

        C_inv = E_inv - E_inv_CtT @ middle @ E_inv_CtT.T

        return C_inv

    def objective(param):
        h, k = param

        if h <= 1e-6 or k < 0 or h + k >= 1:
            return 1e10

        try:
            C_inv = compute_C_inv(h, k)

            C_invX = C_inv @ X

            beta = inv(X_T @ C_invX) @ (C_invX.T @ y)

            residual = y - X @ beta

            C_invResid = C_inv @ residual

            qf = float(residual.T @ C_invResid)

            diff1 = (
                np.sum(C_inv * GRM_array)
                - N / qf * float(C_invResid.T @ GRM_array @ C_invResid)
            )

            diff2 = (
                np.sum(C_inv * Pi)
                - N / qf * float(C_invResid.T @ Pi @ C_invResid)
            )

            return diff1**2 + diff2**2

        except Exception:
            return 1e10

    opt = minimize(
        objective,
        x0=np.array([0.25, 0.10]),
        method="SLSQP",
        bounds=[(1e-6, 1), (0, 1)],
        constraints={
            "type": "ineq",
            "fun": lambda par: 1 - par[0] - par[1]
        },
        options={"maxiter": 1000}
    )

    h, k = opt.x

    C_inv = compute_C_inv(h, k)

    C_invX = C_inv @ X

    beta = inv(X_T @ C_invX) @ (C_invX.T @ y)

    residual = y - X @ beta

    C_invResid = C_inv @ residual

    sigma = float(residual.T @ C_invResid) / N

    GRM_transformed = C_inv @ GRM_array

    W = np.maximum(GRM_transformed, GRM_transformed.T)

    a = np.sum(W * W)

    sd = np.sqrt(2 / a)

    elapsed_time = time.time() - start_time

    return {
        "Heritability estimate": round(float(h), 4),
        "Shared environmental estimate": round(float(k), 4),
        "SD of heritability estimate": round(float(sd), 4),
        "Variance estimate": round(float(sigma), 4),
        "Time taken": round(float(elapsed_time), 4),
        "Optimization success": opt.success,
        "Optimization message": opt.message,
        "Beta": beta.flatten()
    }


# ------------------------------------------------------------
# Main analysis
# ------------------------------------------------------------

G = ReadGRMBin(prefix)

GRM_array = make_grm_matrix(G)

N = GRM_array.shape[0]

subsample_size_expected = int(np.floor(subsample_fraction * N))

print("Sample size:", N)
print("Knot size:", subsample_size_expected)


# ------------------------------------------------------------
# Read phenotype
# ------------------------------------------------------------

phen = pd.read_csv(
    prefix + ".phen",
    sep=r"\s+"
)

y = phen["PHENO"].values


# ------------------------------------------------------------
# Read PLINK PCs
# ------------------------------------------------------------

pcs = pd.read_csv(
    prefix + "_pca.eigenvec",
    sep=r"\s+",
    header=None
)

pcs.columns = ["FID", "IID"] + [
    f"PC{i}" for i in range(1, pcs.shape[1] - 1)
]


# ------------------------------------------------------------
# Match PCs to GRM order
# ------------------------------------------------------------

ids = G["id"].copy()
ids.columns = ["FID", "IID"]

pc_dat = ids.merge(
    pcs,
    on=["FID", "IID"],
    how="left"
)

pc_cols = [f"PC{i}" for i in range(1, n_pcs + 1)]

if pc_dat[pc_cols].isna().any().any():
    raise ValueError("Some individuals are missing PCs after merging.")

X_pc = pc_dat[pc_cols].values

X = np.column_stack([
    np.ones(N),
    X_pc
])


# ------------------------------------------------------------
# Shared environmental relationship matrix
# ------------------------------------------------------------

Pi = make_family_matrix(G["id"])


# ------------------------------------------------------------
# Predictive-process approximation
# using 10% knots and one sibling per family
# ------------------------------------------------------------

GRM_array, G_selected, Ct, add, indices, actual_subsample_size = (
    predictive_process_approximation(
        GRM_array=GRM_array,
        ids=G["id"],
        subsample_fraction=subsample_fraction,
        seed=seed
    )
)

print("Actual knot size:", actual_subsample_size)


# ------------------------------------------------------------
# Reorder y, X, and Pi
# ------------------------------------------------------------

y = y[indices]
X = X[indices, :]
Pi = Pi[np.ix_(indices, indices)]


# ------------------------------------------------------------
# Fit PredLMM-ACE
# ------------------------------------------------------------

result = estimate_predlmm_ace(
    y=y,
    X=X,
    GRM_array=GRM_array,
    G_selected=G_selected,
    Ct=Ct,
    add=add,
    Pi=Pi
)

print(result)
