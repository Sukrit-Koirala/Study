"""
DIME-V2 -- Experiment C1-L1: Label-Conditioned Spatial Geometry and
Multimodality Audit

PREFLIGHT STATUS: implements the C1-L1 diagnostic described in the pasted
spec. Per Part 11's mandatory stopping rule, the real-data pipeline inside
main() is gated behind the SAME two-part explicit guard design introduced
for C2.1 (DIMEV2C1L1_MODE in {"synthetic_pilot", "real_approved"},
cross-checked against CACHE_DIR, with DIMEV2C1L1_APPROVED=1 required
unconditionally for "real_approved"). Synthetic-only unit tests
(run_synthetic_checks()) always run first, before either half of the guard
is checked, and never touch any real cache or the real C1 artifact.

Reuses, never redefines:
  - C1's persisted construction artifact (dime_v1_cluster_artifact.npz +
    construction_fingerprint.json), loaded via the SAME
    load_and_verify_c1_artifact used by C2.1 (imported directly, not
    duplicated) -- hash-verified against both the externally supplied
    expected hashes and the artifact's own fingerprint, never retrained.
  - C1's own per-cluster structural covariates (cluster_statistics.csv).
  - C2.1's real per-cluster local-retrieval behavior statistics
    (cluster_behavior_statistics.csv), for the exploratory Part 7 join --
    only for clusters whose C1 hash matches this run's verified artifact.

This experiment does NOT construct new clusters, does NOT introduce a
compression algorithm, and does NOT redesign retrieval -- see Part 12 of
the spec for the explicit scientific boundaries.
"""
import sys, os, json, time, hashlib, platform
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import sklearn
import scipy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats as scipy_stats
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, "..", "GPT_Module"))
sys.path.insert(0, SCRIPT_DIR)

from cache_io import load_cache
from results_io import save_results
from run_e2_information_allocation import build_cluster_to_members
from run_crisp_subspace_projection import total_variation
from run_dime_v2_c2_1_local_retrieval_audit import (
    sha256_of_array, load_and_verify_c1_artifact, environment_metadata, stratified_cluster_sample,
)

# ============================================================
# Paths / configuration
# ============================================================
REAL_CACHE_DIR_DEFAULT = os.path.join(SCRIPT_DIR, "..", "GPT_Module", "cache")
CACHE_DIR = os.environ.get("DIMEV2C1L1_CACHE_DIR", REAL_CACHE_DIR_DEFAULT)
DIME_MODE = os.environ.get("DIMEV2C1L1_MODE")  # "synthetic_pilot" or "real_approved", no default

OUT_DIR = os.environ.get("DIMEV2C1L1_OUT_DIR", os.path.join(SCRIPT_DIR, "results", "dime_v2_c1_l1_label_spatial_geometry"))
FIG_DIR = os.path.join(OUT_DIR, "figures")

C1_DIR = os.environ.get("DIMEV2C1L1_C1_DIR", os.path.join(SCRIPT_DIR, "results", "dime_v2_c1_cluster_structure_audit"))
C1_ARTIFACT_PATH = os.path.join(C1_DIR, "dime_v1_cluster_artifact.npz")
C1_FINGERPRINT_PATH = os.path.join(C1_DIR, "construction_fingerprint.json")
C1_CLUSTER_STATS_PATH = os.path.join(C1_DIR, "cluster_statistics.csv")

C2_1_DIR = os.environ.get("DIMEV2C1L1_C2_1_DIR", os.path.join(SCRIPT_DIR, "results", "dime_v2_c2_1_local_retrieval_audit"))
C2_1_BEHAVIOR_PATH = os.path.join(C2_1_DIR, "cluster_behavior_statistics.csv")
C2_1_SUMMARY_PATH = os.path.join(C2_1_DIR, "dime_v2_c2_1_summary.json")

N_CLUSTERS = int(os.environ.get("DIMEV2C1L1_N_CLUSTERS", "3811"))
SEED = 42
DIM = 768

EXPECTED_CENTROIDS_SHA256 = os.environ.get(
    "DIMEV2C1L1_EXPECTED_CENTROIDS_SHA256",
    "e7adc93629e102ad7dc16fee9b1c0b1a29be599c44e1f5e42fedbf514d96957e")
EXPECTED_ASSIGNMENT_SHA256 = os.environ.get(
    "DIMEV2C1L1_EXPECTED_ASSIGNMENT_SHA256",
    "9dae0c746a8f89dc6f6a3e96b4e0cead73d00965f474d7c3795bdffe6767f13e")

# Phase B/C sampling (spec Part 6): stratified over 5 axes the spec names explicitly.
N_SAMPLE_CLUSTERS = int(os.environ.get("DIMEV2C1L1_N_SAMPLE_CLUSTERS", "60"))
N_BINS_PER_AXIS = int(os.environ.get("DIMEV2C1L1_N_BINS_PER_AXIS", "3"))
N_UNUSUAL_CLUSTERS = int(os.environ.get("DIMEV2C1L1_N_UNUSUAL_CLUSTERS", "8"))
STRATIFICATION_AXES = ["n_j", "entropy", "obs_frac_ge_2", "rms_dispersion", "traffic_top20_val"]

# Measurement family B (permutation null) -- spec Part 4: "Begin with a
# proposed 199 permutations per evaluated cluster". Reused verbatim for the
# label-multimodality null in Part 5 (same draws, no extra RNG calls).
N_PERM = int(os.environ.get("DIMEV2C1L1_N_PERM", "199"))

# Measurement family C (multimodality) -- spec Part 5.
MULTIMODAL_MIN_REPEAT = 8   # Category C
SPARSE_MIN_REPEAT = 2       # Category B lower bound
CONNECTIVITY_THRESHOLD_QUANTILES = [0.10, 0.25, 0.50, 0.75]
MULTIMODAL_MIN_COMPONENT_SIZE = 3
MULTIMODAL_MIN_COMPONENT_FRAC = 0.15
MST_CUT_RATIO = 2.0  # predeclared: cut MST edges longer than this multiple of the median edge

# Measurement family A3 -- label-frequency conditioning bins (spec Part 3, A3).
FREQ_BINS = [(2, 2), (3, 4), (5, 7), (8, 15), (16, None)]


def freq_bin_label(n_y):
    for lo, hi in FREQ_BINS:
        if hi is None:
            if n_y >= lo:
                return f"{lo}+"
        elif lo <= n_y <= hi:
            return f"{lo}-{hi}"
    return "unbinned"


# ============================================================
# Measurement family A -- label-conditioned pairwise distances (spec Part 3)
# ============================================================
def pair_accounting_invariant(n_c, member_values):
    """N_same_pairs = sum_y C(n_y, 2); N_same + N_different = C(n_c, 2).
    Mandatory invariant (spec Part 9) -- computed directly from label
    counts, independent of any pairwise-distance code path, so it can
    cross-check that code path rather than merely restating it."""
    counts = Counter(member_values.tolist())
    n_same = sum(c * (c - 1) // 2 for c in counts.values())
    n_total = n_c * (n_c - 1) // 2
    n_diff = n_total - n_same
    return n_same, n_diff, n_total


def label_pair_distance_stats(D, member_values):
    """A1: same-label vs. different-label PAIR-weighted distance
    distributions over unordered pairs i<j (every same-label pair counted
    once -- implicitly up-weights frequent labels, exactly like pair-count
    accounting; the LABEL-weighted alternative is computed separately
    below). Returns a dict of summary statistics plus the raw same/diff
    distance arrays (needed again by the permutation routines)."""
    n = len(member_values)
    iu_i, iu_j = np.triu_indices(n, k=1)
    pair_d = D[iu_i, iu_j]
    same_mask = member_values[iu_i] == member_values[iu_j]
    same_d, diff_d = pair_d[same_mask], pair_d[~same_mask]

    n_same_expected, n_diff_expected, n_total_expected = pair_accounting_invariant(n, member_values)
    assert len(same_d) == n_same_expected and len(diff_d) == n_diff_expected, \
        "pair-accounting invariant violated between the mask-based split and the label-count formula"

    overall_mean = float(pair_d.mean()) if len(pair_d) else None

    def qstats(x):
        if len(x) == 0:
            return {"mean": None, "median": None, "p25": None, "p75": None, "n": 0}
        return {"mean": float(x.mean()), "median": float(np.median(x)),
                "p25": float(np.percentile(x, 25)), "p75": float(np.percentile(x, 75)), "n": int(len(x))}

    same_stats, diff_stats = qstats(same_d), qstats(diff_d)
    R_C = (same_stats["mean"] / diff_stats["mean"]) if (same_stats["mean"] is not None
            and diff_stats["mean"] not in (None, 0)) else None
    delta_mean = (diff_stats["mean"] - same_stats["mean"]) if (same_stats["mean"] is not None
            and diff_stats["mean"] is not None) else None
    normalized_contrast = (delta_mean / overall_mean) if (delta_mean is not None and overall_mean) else None

    return {
        "mean_same": same_stats["mean"], "median_same": same_stats["median"],
        "p25_same": same_stats["p25"], "p75_same": same_stats["p75"], "n_same_pairs": same_stats["n"],
        "mean_diff": diff_stats["mean"], "median_diff": diff_stats["median"],
        "p25_diff": diff_stats["p25"], "p75_diff": diff_stats["p75"], "n_diff_pairs": diff_stats["n"],
        "R_C": R_C, "delta_mean_diff_minus_same": delta_mean, "normalized_contrast": normalized_contrast,
        "overall_mean_pair_distance": overall_mean,
    }, same_d, diff_d


def label_weighted_mean_same_distance(D, member_values):
    """Label-weighted alternative to A1's pair-weighted mean_same: computes
    each eligible label's OWN mean within-label pairwise distance, then
    averages those per-label means with EQUAL weight per label (a label
    with 2 occurrences counts the same as one with 50) -- deliberately
    different from the pair-weighted statistic, which implicitly
    overweights frequent labels."""
    n = len(member_values)
    per_label_means = []
    for y in np.unique(member_values):
        idx = np.where(member_values == y)[0]
        if len(idx) < 2:
            continue
        sub = D[np.ix_(idx, idx)]
        iu = np.triu_indices(len(idx), k=1)
        per_label_means.append(float(sub[iu].mean()))
    if not per_label_means:
        return None, 0
    return float(np.mean(per_label_means)), len(per_label_means)


def nearest_same_diff_neighbor(D, member_values):
    """A2: per-observation nearest same-label distance d_i^+ and nearest
    different-label distance d_i^-, vectorized. NaN (not 0, not silently
    dropped) when a quantity is undefined -- d_i^+ is undefined exactly
    when the observation's label is a singleton in this cluster."""
    n = len(member_values)
    Dm = np.where(np.eye(n, dtype=bool), np.inf, D)
    same_mask = member_values[:, None] == member_values[None, :]
    np.fill_diagonal(same_mask, False)
    diff_mask = member_values[:, None] != member_values[None, :]  # naturally False on the diagonal

    d_plus_full = np.where(same_mask, Dm, np.inf)
    d_minus_full = np.where(diff_mask, Dm, np.inf)
    d_plus, d_minus = d_plus_full.min(axis=1), d_minus_full.min(axis=1)
    has_same_partner, has_diff_partner = np.isfinite(d_plus), np.isfinite(d_minus)
    d_plus = np.where(has_same_partner, d_plus, np.nan)
    d_minus = np.where(has_diff_partner, d_minus, np.nan)
    return d_plus, d_minus, has_same_partner, has_diff_partner


def nearest_neighbor_margin_stats(d_plus, d_minus, has_same_partner, has_diff_partner):
    """Delta_i, r_i, and the three-way same-closer/different-closer/tied
    split (spec Part 3, A2) -- ties and undefined cases reported
    separately, never silently folded into a single P_sameNN number."""
    valid = has_same_partner & has_diff_partner
    n_valid = int(valid.sum())
    if n_valid == 0:
        return {"n_valid": 0, "frac_same_closer": None, "frac_diff_closer": None, "frac_tied": None,
                "mean_delta": None, "frac_singleton_label": float(1 - has_same_partner.mean())}
    delta = d_minus[valid] - d_plus[valid]
    frac_same_closer = float(np.mean(delta > 0))
    frac_diff_closer = float(np.mean(delta < 0))
    frac_tied = float(np.mean(delta == 0))
    return {
        "n_valid": n_valid, "frac_same_closer": frac_same_closer, "frac_diff_closer": frac_diff_closer,
        "frac_tied": frac_tied, "mean_delta": float(delta.mean()),
        "frac_singleton_label": float(1 - has_same_partner.mean()),
    }


# ============================================================
# Measurement family B -- label-permutation null model (spec Part 4)
# ============================================================
def permutation_pvalue(observed, null_values, direction):
    """Standard finite-sample-corrected permutation p-value:
    p = (1 + #{as-or-more-extreme}) / (B+1). direction='lower' tests
    whether `observed` is unusually SMALL (used for mean_same: real
    label-conditioned organization should pull it down); direction='upper'
    tests whether `observed` is unusually LARGE (used for frac_same_closer:
    organization should push it up). Predeclared per statistic, never
    chosen after looking at the sign of the result."""
    null_values = np.asarray([v for v in null_values if v is not None and np.isfinite(v)])
    if observed is None or len(null_values) == 0:
        return None
    if direction == "lower":
        extreme = np.sum(null_values <= observed)
    elif direction == "upper":
        extreme = np.sum(null_values >= observed)
    else:
        raise ValueError(f"unknown direction {direction!r}")
    return float((1 + extreme) / (len(null_values) + 1))


def effect_size(observed, null_values):
    null_values = np.asarray([v for v in null_values if v is not None and np.isfinite(v)])
    if observed is None or len(null_values) < 2:
        return None, None, None, None
    null_mean, null_std = float(null_values.mean()), float(null_values.std(ddof=1))
    z = ((observed - null_mean) / null_std) if null_std > 0 else None
    ci_lo, ci_hi = float(np.percentile(null_values, 2.5)), float(np.percentile(null_values, 97.5))
    return null_mean, null_std, z, (ci_lo, ci_hi)


def benjamini_hochberg(pvalues):
    """Standard BH step-up FDR adjustment. Returns adjusted p-values in the
    SAME order as the input; entries that are None OR NaN pass through as
    None and are excluded from the correction (not treated as p=0 or p=1).

    Real bug, confirmed by direct reproduction: `p is not None` does NOT
    catch `np.nan` (`nan is not None` is True) -- a NaN that slips through
    into `vals` then poisons `np.minimum.accumulate` via IEEE754 NaN
    propagation (`min(anything, nan) == nan`), corrupting a whole
    contiguous prefix of the OUTPUT, not just the one NaN entry's own
    position. This went undetected by every existing unit test because
    they only ever passed `None` or valid floats; it surfaced only when
    the real per-cluster pipeline fed this function a pandas column that
    legitimately contains NaN for a single-label cluster's undefined
    p-value (pandas silently upcasts a None in an otherwise-float column
    to NaN) -- caught by running the full synthetic pilot and noticing
    every adjusted p-value had become NaN, not by reasoning alone."""
    pvalues = list(pvalues)
    valid_idx = [i for i, p in enumerate(pvalues) if p is not None and np.isfinite(p)]
    if not valid_idx:
        return [None] * len(pvalues)
    vals = np.array([pvalues[i] for i in valid_idx], dtype=float)
    n = len(vals)
    order = np.argsort(vals)
    ranked = vals[order]
    adjusted = ranked * n / np.arange(1, n + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0, 1)
    out_valid = np.empty(n)
    out_valid[order] = adjusted
    out = [None] * len(pvalues)
    for pos, idx in enumerate(valid_idx):
        out[idx] = float(out_valid[pos])
    return out


def label_permutation_draws(member_values, n_perm, seed):
    """B1: generates n_perm label permutations preserving the EXACT
    within-cluster token-frequency multiset, with a fixed recorded seed.
    Returns the list of permuted label arrays -- callers reuse the ALREADY-
    COMPUTED pairwise distance matrix D for every one of them (never
    recomputes ||h_i - h_j||), and these SAME draws are reused for both the
    Part 4 cluster-level null and the Part 5 label-multimodality null."""
    rng = np.random.default_rng(seed)
    return [rng.permutation(member_values) for _ in range(n_perm)]


def cluster_permutation_null(D, member_values, perm_draws):
    """Recomputes, for each permutation draw, the same mean_same and
    frac_same_closer statistics Part A computes on the real labeling --
    using the SAME D, only relabeling. Single-label clusters (one distinct
    token for the whole cluster) are flagged degenerate: every permutation
    is a no-op, so the null is uninformative, not merely narrow."""
    if len(np.unique(member_values)) <= 1:
        return {"is_degenerate_single_label": True}, [], []

    null_mean_same, null_frac_same_closer = [], []
    for perm_values in perm_draws:
        stats_b, _, _ = label_pair_distance_stats(D, perm_values)
        null_mean_same.append(stats_b["mean_same"])
        d_plus, d_minus, has_s, has_d = nearest_same_diff_neighbor(D, perm_values)
        nn_stats = nearest_neighbor_margin_stats(d_plus, d_minus, has_s, has_d)
        null_frac_same_closer.append(nn_stats["frac_same_closer"])
    return {"is_degenerate_single_label": False}, null_mean_same, null_frac_same_closer


# ============================================================
# Measurement family C -- spatial multimodality of individual labels (spec Part 5)
# ============================================================
def categorize_labels(member_values):
    counts = Counter(member_values.tolist())
    cat_a = [y for y, c in counts.items() if c == 1]
    cat_b = [y for y, c in counts.items() if SPARSE_MIN_REPEAT <= c < MULTIMODAL_MIN_REPEAT]
    cat_c = [y for y, c in counts.items() if c >= MULTIMODAL_MIN_REPEAT]
    return cat_a, cat_b, cat_c, counts


def connectivity_thresholds_for_cluster(D):
    """Threshold family derived from the PARENT cluster's positive,
    off-diagonal pairwise distances (spec Part 5, C2) -- zero-distance
    (coincident-vector) pairs excluded before taking quantiles, since those
    would pull every threshold toward 0 in a cluster with many duplicates."""
    n = D.shape[0]
    iu = np.triu_indices(n, k=1)
    pair_d = D[iu]
    positive = pair_d[pair_d > 0]
    if len(positive) == 0:
        return {q: 0.0 for q in CONNECTIVITY_THRESHOLD_QUANTILES}
    return {q: float(np.quantile(positive, q)) for q in CONNECTIVITY_THRESHOLD_QUANTILES}


def components_at_threshold(D_y, threshold):
    n = D_y.shape[0]
    if n < 2:
        return 1, np.array([1])
    adj = (D_y <= threshold) & ~np.eye(n, dtype=bool)
    n_comp, labels = connected_components(csr_matrix(adj), directed=False)
    sizes = np.bincount(labels)
    return int(n_comp), sizes


def candidate_multimodal_flag(sizes, n_y):
    substantial = [s for s in sizes if s >= MULTIMODAL_MIN_COMPONENT_SIZE and s / n_y >= MULTIMODAL_MIN_COMPONENT_FRAC]
    return len(substantial) >= 2


MST_ZERO_OFFSET = 1e-6  # see mst_stats docstring


def mst_stats(D_y):
    """Review point 2 (real bug, confirmed -- and confirmed AGAIN after an
    initial fix attempt that didn't actually work, caught by running the
    reviewer's own test, not by reasoning alone): scipy.sparse.csgraph
    treats a stored value of exactly 0 as "no edge" UNIVERSALLY --
    regardless of whether the sparse matrix was built from a dense array
    (which drops explicit zeros via an internal nonzero() filter) or from
    an explicit COO/CSR triplet constructor (which, it turns out, is
    STILL interpreted by minimum_spanning_tree as "no edge" at value 0;
    verified empirically that an all-coincident cluster produced ZERO MST
    edges even with an explicit-triplet graph). For a cluster with
    coincident (duplicate) hidden states, that means a true zero-distance
    edge is not representable as "weight 0" at all in this API -- it is
    always ABSENT, forcing the algorithm to connect those points via a
    real, non-zero detour and inflating every edge-length statistic.

    Fixed with the standard workaround for graph libraries that reserve 0
    for "no edge": add a small constant offset to EVERY candidate edge
    before building the graph, then subtract it back out of the SELECTED
    edges' reported weights. Because every spanning tree of an n-node
    graph has exactly n-1 edges, adding the same constant to every
    candidate edge shifts every possible spanning tree's total weight by
    the identical amount (offset*(n-1)) -- so which tree is minimum is
    unchanged; only the reported absolute weights need the offset removed
    afterward. Near-zero results (original value 0, offset round-tripped)
    are snapped to exactly 0.0 rather than left as float noise."""
    n = D_y.shape[0]
    if n < 2:
        return {"median_edge": None, "max_edge": None, "ratio": None, "n_edges": 0, "degenerate_zero": None,
                "cut_component_sizes": [n]}
    iu = np.triu_indices(n, k=1)
    graph = csr_matrix((D_y[iu] + MST_ZERO_OFFSET, iu), shape=(n, n))
    mst = minimum_spanning_tree(graph).tocoo()
    edge_weights = np.asarray(mst.data, dtype=float) - MST_ZERO_OFFSET
    edge_weights = np.where(np.abs(edge_weights) < 1e-9, 0.0, edge_weights)
    edge_weights = np.maximum(edge_weights, 0.0)
    edge_rows, edge_cols = mst.row, mst.col
    n_edges_total = len(edge_weights)
    if n_edges_total == 0:
        # Cannot happen for n>=2 given a complete (every-pair-present)
        # input graph; defensive only.
        return {"median_edge": None, "max_edge": None, "ratio": None, "n_edges": 0, "degenerate_zero": None,
                "cut_component_sizes": [n]}

    median_e, max_e = float(np.median(edge_weights)), float(edge_weights.max())
    all_zero = bool(np.all(edge_weights == 0))
    ratio = (max_e / median_e) if median_e > 0 else None  # median=0 -> ratio undefined, never reported as 0 or inf

    # Predeclared cut rule (spec C3): keep MST edges with weight <=
    # MST_CUT_RATIO * median (median=0 keeps only the zero-weight edges --
    # "longer than 2x the median" is ill-defined at a zero baseline, so the
    # cut keeps exactly the free edges, the only ones that are unambiguously
    # "not long"). Built directly from the MST's own edge list, never from
    # a dense `> 0` mask, so a legitimate zero-weight MST edge is correctly
    # KEPT rather than mistaken for "no edge".
    cut_threshold = MST_CUT_RATIO * median_e if median_e > 0 else 0.0
    keep_mask = edge_weights <= cut_threshold
    kept_rows, kept_cols = edge_rows[keep_mask], edge_cols[keep_mask]
    cut_graph = csr_matrix((np.ones(len(kept_rows)), (kept_rows, kept_cols)), shape=(n, n))
    n_comp, labels = connected_components(cut_graph, directed=False)
    cut_sizes = np.bincount(labels).tolist()

    return {"median_edge": median_e, "max_edge": max_e, "ratio": ratio, "n_edges": n_edges_total,
            "degenerate_zero": all_zero, "cut_component_sizes": cut_sizes}


def label_multimodality_record(cluster, y, idx_y, D, member_values, member_row_ids, thresholds, perm_draws):
    """Full C2-C4 analysis for ONE eligible (Category C) label within one
    cluster: connectivity across all predeclared thresholds and MST
    diagnostics are DESCRIPTIVE and ALWAYS computed, regardless of whether
    `perm_draws` is empty (review point 1: a single-label cluster, where
    label permutation is a no-op, must NOT skip the spatial-group analysis
    for that label -- only the permutation-based SIGNIFICANCE test below is
    naturally undefined there, and that is reported as an explicit
    `permutation_undefined` flag, never as a silently-missing record).

    Review point 4: the null distribution is estimated for the STABILITY
    STATISTIC itself (n_thresholds_candidate_multimodal, i.e. how many of
    the 4 thresholds agree) via the SAME permutation draws, giving a real
    one-sided finite-sample-corrected p-value (`p_value_stability_upper`).
    This is built from the SAME null_flags_matrix used for the per-
    threshold descriptive `null_candidate_multimodal_rate` -- never
    recomputed twice. The old `null_rate < 0.5` heuristic is kept but
    renamed `descriptive_exceeds_null_rate_heuristic` and explicitly
    documented as NOT a significance claim."""
    n_y = len(idx_y)
    D_y = D[np.ix_(idx_y, idx_y)]
    global_row_ids = member_row_ids[idx_y].tolist()
    threshold_items = list(thresholds.items())

    valid_perm_idx_y = []
    for perm_values in perm_draws:
        perm_idx_y = np.where(perm_values == y)[0]
        if len(perm_idx_y) == n_y:  # exact-frequency preservation guarantees this never actually differs; defensive only
            valid_perm_idx_y.append(perm_idx_y)
    null_flags_matrix = np.zeros((len(valid_perm_idx_y), len(threshold_items)), dtype=bool)
    for pi, perm_idx_y in enumerate(valid_perm_idx_y):
        D_perm_y = D[np.ix_(perm_idx_y, perm_idx_y)]
        for ti, (_, thresh) in enumerate(threshold_items):
            _, perm_sizes = components_at_threshold(D_perm_y, thresh)
            null_flags_matrix[pi, ti] = candidate_multimodal_flag(perm_sizes, n_y)

    threshold_rows = []
    observed_flags = []
    for ti, (q, thresh) in enumerate(threshold_items):
        n_comp, sizes = components_at_threshold(D_y, thresh)
        flag = candidate_multimodal_flag(sizes, n_y)
        observed_flags.append(flag)
        frac_singleton_comp = float(np.mean(sizes == 1))
        frac_in_ge3 = float(sizes[sizes >= 3].sum() / n_y) if n_y > 0 else None
        largest_frac = float(sizes.max() / n_y) if n_y > 0 else None
        n_substantial = int(np.sum((sizes >= MULTIMODAL_MIN_COMPONENT_SIZE) & (sizes / n_y >= MULTIMODAL_MIN_COMPONENT_FRAC)))
        null_rate = float(null_flags_matrix[:, ti].mean()) if len(valid_perm_idx_y) else None
        descriptive_exceeds_null_rate_heuristic = bool(flag and null_rate is not None and null_rate < 0.5)

        threshold_rows.append({
            "quantile": q, "threshold_distance": thresh, "n_components": n_comp,
            "component_sizes": sizes.tolist(), "frac_singleton_components": frac_singleton_comp,
            "frac_in_components_ge3": frac_in_ge3, "largest_component_fraction": largest_frac,
            "n_substantial_components": n_substantial, "candidate_multimodal": flag,
            "null_candidate_multimodal_rate": null_rate,
            "descriptive_exceeds_null_rate_heuristic": descriptive_exceeds_null_rate_heuristic,
        })

    observed_stability = int(sum(observed_flags))
    permutation_undefined = len(valid_perm_idx_y) == 0
    null_stability = null_flags_matrix.sum(axis=1).tolist() if not permutation_undefined else []
    p_value_stability_upper = (None if permutation_undefined
                                 else permutation_pvalue(observed_stability, null_stability, direction="upper"))

    mst = mst_stats(D_y)
    return {
        "cluster": cluster, "token_id": int(y), "n_y": n_y, "global_datastore_row_ids": global_row_ids,
        "threshold_rows": threshold_rows, "mst": mst,
        "n_thresholds_candidate_multimodal": observed_stability,
        "stable_multimodal_evidence": observed_stability >= 2,  # DESCRIPTIVE convention (spec's own), NOT a significance claim
        "permutation_undefined": permutation_undefined,
        "null_stability_mean": float(np.mean(null_stability)) if null_stability else None,
        "p_value_stability_upper": p_value_stability_upper,  # the real, statistically-grounded test
    }


# ============================================================
# Sampling (spec Part 6, Phases A/B/C)
# ============================================================
def unusual_cluster_candidates_l1(cluster_stats_df, n_unusual):
    """Deliberately included extreme structural cases for THIS experiment's
    domain (label repetition / geometry relevant), labeled separately from
    the randomly stratified sample -- never selected on any C1-L1 outcome."""
    nonempty = cluster_stats_df[cluster_stats_df["n_j"] > 0]
    picks = {}
    picks["max_repeated_label_prevalence"] = int(nonempty.loc[(1 - nonempty["singleton_token_fraction"]).idxmax(), "cluster"])
    picks["min_repeated_label_prevalence"] = int(nonempty.loc[nonempty["singleton_token_fraction"].idxmax(), "cluster"])
    picks["max_V_j"] = int(nonempty.loc[nonempty["V_j"].idxmax(), "cluster"])
    picks["max_population"] = int(nonempty.loc[nonempty["n_j"].idxmax(), "cluster"])
    picks["max_dispersion"] = int(nonempty.loc[nonempty["rms_dispersion"].idxmax(), "cluster"])
    picks["min_dispersion"] = int(nonempty.loc[nonempty["rms_dispersion"].idxmin(), "cluster"])
    if "traffic_top20_val" in nonempty.columns:
        picks["max_traffic_top20_val"] = int(nonempty.loc[nonempty["traffic_top20_val"].idxmax(), "cluster"])
    picks["min_entropy_nonsingleton"] = int(
        nonempty[nonempty["V_j"] > 1].loc[nonempty[nonempty["V_j"] > 1]["entropy"].idxmin(), "cluster"]
    ) if (nonempty["V_j"] > 1).any() else None

    seen, reasons = [], {}
    for reason, cid in picks.items():
        if cid is not None and cid not in seen:
            seen.append(cid)
            reasons[cid] = reason
    return seen[:n_unusual], reasons


# ============================================================
# Per-cluster orchestration (Parts 3-5)
# ============================================================
def analyze_cluster_label_geometry(c, member_row_ids, ds_keys, ds_values, n_perm, seed):
    member_keys = ds_keys[member_row_ids]
    member_values = ds_values[member_row_ids]
    n_c = len(member_row_ids)

    D = squareform(pdist(member_keys)) if n_c >= 2 else np.zeros((n_c, n_c))
    assert D.shape == (n_c, n_c) and np.allclose(np.diag(D), 0.0)

    cat_a, cat_b, cat_c, counts = categorize_labels(member_values)

    proximity_row = {
        "cluster": c, "n_j": n_c, "n_distinct_labels": len(counts),
        "n_category_a_singleton": len(cat_a), "n_category_b_sparse": len(cat_b), "n_category_c_eligible": len(cat_c),
    }
    null_row = {"cluster": c}
    observation_rows = []

    if n_c >= 2:
        a1_stats, same_d, diff_d = label_pair_distance_stats(D, member_values)
        proximity_row.update(a1_stats)
        label_weighted_mean, n_eligible_labels_for_lw = label_weighted_mean_same_distance(D, member_values)
        proximity_row["label_weighted_mean_same"] = label_weighted_mean
        proximity_row["n_eligible_labels_for_label_weighted"] = n_eligible_labels_for_lw

        d_plus, d_minus, has_s, has_d = nearest_same_diff_neighbor(D, member_values)
        nn_stats = nearest_neighbor_margin_stats(d_plus, d_minus, has_s, has_d)
        proximity_row.update({f"nn_{k}": v for k, v in nn_stats.items()})

        valid = has_s & has_d
        for i in np.where(valid)[0]:
            y = int(member_values[i])
            observation_rows.append({
                "cluster": c, "global_row_id": int(member_row_ids[i]), "token_id": y,
                "n_y_in_cluster": int(counts[y]), "freq_bin": freq_bin_label(counts[y]),
                "d_plus": float(d_plus[i]), "d_minus": float(d_minus[i]),
                "delta": float(d_minus[i] - d_plus[i]),
                "r": (float(np.log(d_plus[i] / d_minus[i])) if d_plus[i] > 0 and d_minus[i] > 0 else None),
                "same_closer": bool(d_plus[i] < d_minus[i]), "tied": bool(d_plus[i] == d_minus[i]),
            })

        perm_draws = label_permutation_draws(member_values, n_perm, [seed, c])
        degen, null_mean_same, null_frac_same_closer = cluster_permutation_null(D, member_values, perm_draws)
        proximity_row["is_degenerate_single_label"] = degen["is_degenerate_single_label"]

        if not degen["is_degenerate_single_label"]:
            p_mean_same = permutation_pvalue(a1_stats["mean_same"], null_mean_same, direction="lower")
            p_frac_same_closer = permutation_pvalue(nn_stats["frac_same_closer"], null_frac_same_closer, direction="upper")
            nm_mean, nm_std, z_mean, ci_mean = effect_size(a1_stats["mean_same"], null_mean_same)
            nf_mean, nf_std, z_frac, ci_frac = effect_size(nn_stats["frac_same_closer"], null_frac_same_closer)
            proximity_row.update({
                "p_value_mean_same_lower": p_mean_same, "p_value_frac_same_closer_upper": p_frac_same_closer,
                "z_mean_same": z_mean, "z_frac_same_closer": z_frac,
            })
            null_row.update({
                "n_perm": n_perm, "null_mean_same_mean": nm_mean, "null_mean_same_std": nm_std,
                "null_mean_same_ci_lo": ci_mean[0] if ci_mean else None, "null_mean_same_ci_hi": ci_mean[1] if ci_mean else None,
                "null_frac_same_closer_mean": nf_mean, "null_frac_same_closer_std": nf_std,
                "null_frac_same_closer_ci_lo": ci_frac[0] if ci_frac else None,
                "null_frac_same_closer_ci_hi": ci_frac[1] if ci_frac else None,
            })
        else:
            perm_draws = []  # no informative permutations for a single-label cluster
    else:
        perm_draws = []

    # Review point 1: multimodality analysis for Category-C labels must run
    # whenever there IS such a label, regardless of whether `perm_draws` is
    # empty (the degenerate single-label-cluster case) -- it is only the
    # permutation SIGNIFICANCE test inside label_multimodality_record that
    # is naturally undefined there (reported via `permutation_undefined`),
    # never the descriptive connectivity/MST analysis itself.
    multimodality_records = []
    if n_c >= 2 and len(cat_c) > 0:
        thresholds = connectivity_thresholds_for_cluster(D)
        for y in cat_c:
            idx_y = np.where(member_values == y)[0]
            rec = label_multimodality_record(c, y, idx_y, D, member_values, member_row_ids, thresholds, perm_draws)
            multimodality_records.append(rec)

    return proximity_row, null_row, observation_rows, multimodality_records


# ============================================================
# Part 9 -- synthetic correctness checks (isolated from real data)
# ============================================================
def check_pair_accounting_invariant():
    member_values = np.array([1, 1, 1, 2, 2, 3, 4, 4])  # counts: 1->3, 2->2, 3->1, 4->2
    n_c = len(member_values)
    n_same, n_diff, n_total = pair_accounting_invariant(n_c, member_values)
    expected_same = 3 + 1 + 0 + 1  # C(3,2)+C(2,2)... C(2,2)=1 each for label2,label4; C(3,2)=3 for label1
    assert n_same == expected_same, (n_same, expected_same)
    assert n_same + n_diff == n_total == n_c * (n_c - 1) // 2


def check_same_diff_pair_count_identities():
    rng = np.random.default_rng(10)
    member_keys = rng.standard_normal((7, 3))
    member_values = np.array([1, 1, 2, 2, 2, 3, 4])
    D = squareform(pdist(member_keys))
    stats, same_d, diff_d = label_pair_distance_stats(D, member_values)
    n_same_exp, n_diff_exp, n_total_exp = pair_accounting_invariant(7, member_values)
    assert stats["n_same_pairs"] == n_same_exp and stats["n_diff_pairs"] == n_diff_exp
    assert stats["n_same_pairs"] + stats["n_diff_pairs"] == n_total_exp


def check_two_compact_groups_distinct_labels():
    rng = np.random.default_rng(11)
    group_a = rng.standard_normal((10, 5)) * 0.1 + np.array([0, 0, 0, 0, 0])
    group_b = rng.standard_normal((10, 5)) * 0.1 + np.array([50, 50, 50, 50, 50])
    member_keys = np.vstack([group_a, group_b])
    member_values = np.array([1] * 10 + [2] * 10)
    D = squareform(pdist(member_keys))
    stats, same_d, diff_d = label_pair_distance_stats(D, member_values)
    assert stats["mean_same"] < 1.0 and stats["mean_diff"] > 40.0, stats
    assert stats["R_C"] < 0.1, stats["R_C"]
    d_plus, d_minus, has_s, has_d = nearest_same_diff_neighbor(D, member_values)
    nn_stats = nearest_neighbor_margin_stats(d_plus, d_minus, has_s, has_d)
    assert nn_stats["frac_same_closer"] == 1.0, nn_stats


def check_labels_interspersed_unrelated_to_position():
    # Fixed coordinates on a 1-D line; labels assigned by a FIXED pattern
    # (alternating) that bears no relationship to spatial position --
    # same-label and different-label mean distances should be close.
    member_keys = np.arange(20).reshape(-1, 1).astype(float)
    member_values = np.array([1, 2] * 10)  # strict alternation, unrelated to the (irrelevant) linear position
    D = squareform(pdist(member_keys))
    stats, _, _ = label_pair_distance_stats(D, member_values)
    assert abs(stats["R_C"] - 1.0) < 0.15, stats["R_C"]


def check_two_spatial_groups_same_label():
    rng = np.random.default_rng(12)
    group_a = rng.standard_normal((6, 4)) * 0.1 + np.array([0, 0, 0, 0])
    group_b = rng.standard_normal((6, 4)) * 0.1 + np.array([50, 50, 50, 50])
    member_keys = np.vstack([group_a, group_b])
    member_values = np.array([1] * 12)  # ALL one label, split into two far-apart spatial groups
    D = squareform(pdist(member_keys))
    mst = mst_stats(D)
    assert mst["ratio"] is not None and mst["ratio"] > 50, mst
    thresholds = connectivity_thresholds_for_cluster(D)
    low_q = min(thresholds.values())
    n_comp, sizes = components_at_threshold(D, low_q)
    assert candidate_multimodal_flag(sizes, 12), (n_comp, sizes)


def check_one_label_single_compact_group():
    rng = np.random.default_rng(13)
    member_keys = rng.standard_normal((10, 4)) * 0.1
    D = squareform(pdist(member_keys))
    mst = mst_stats(D)
    assert mst["ratio"] is not None and mst["ratio"] < 5, mst
    n_comp, sizes = components_at_threshold(D, mst["median_edge"] * 1.5)
    assert not candidate_multimodal_flag(sizes, 10), sizes


def check_outlier_does_not_force_multimodal():
    rng = np.random.default_rng(14)
    compact = rng.standard_normal((9, 4)) * 0.1
    outlier = np.array([[50.0, 50.0, 50.0, 50.0]])
    member_keys = np.vstack([compact, outlier])
    D = squareform(pdist(member_keys))
    # Choose a threshold strictly between the largest compact-internal
    # distance and the smallest compact-to-outlier distance, so the compact
    # group is GUARANTEED to merge into one component while the outlier
    # stays isolated -- the scenario this test is actually about. Relying
    # on connectivity_thresholds_for_cluster's 10th-percentile quantile
    # here was wrong: at that low a threshold, ANY group with internal
    # spread can legitimately fragment on its own (a separate, correct
    # behavior, not an outlier artifact) -- caught by actually running this
    # test and seeing it fail with a 4/3/1/1/1 split that had nothing to
    # do with the outlier.
    max_compact_internal = D[:9, :9][~np.eye(9, dtype=bool)].max()
    min_to_outlier = D[:9, 9].min()
    assert max_compact_internal < min_to_outlier  # sanity: the outlier really is far outside the compact group
    threshold = (max_compact_internal + min_to_outlier) / 2
    n_comp, sizes = components_at_threshold(D, threshold)
    assert n_comp == 2 and sorted(sizes.tolist()) == [1, 9], (n_comp, sizes)
    assert not candidate_multimodal_flag(sizes, 10), sizes  # a size-1 outlier component must not count as "multimodal"


def check_single_label_cluster_degenerate():
    member_values = np.array([7, 7, 7, 7, 7])
    D = np.ones((5, 5)) - np.eye(5)
    perm_draws = label_permutation_draws(member_values, 10, seed=0)
    degen, null_mean_same, null_frac_same_closer = cluster_permutation_null(D, member_values, perm_draws)
    assert degen["is_degenerate_single_label"] is True
    assert null_mean_same == [] and null_frac_same_closer == []


def check_all_labels_singleton():
    member_values = np.array([1, 2, 3, 4, 5])
    rng = np.random.default_rng(15)
    D = squareform(pdist(rng.standard_normal((5, 3))))
    d_plus, d_minus, has_s, has_d = nearest_same_diff_neighbor(D, member_values)
    assert not np.any(has_s), has_s
    nn_stats = nearest_neighbor_margin_stats(d_plus, d_minus, has_s, has_d)
    assert nn_stats["n_valid"] == 0 and nn_stats["frac_singleton_label"] == 1.0, nn_stats
    assert nn_stats["frac_same_closer"] is None


def check_label_repeated_exactly_twice():
    member_values = np.array([9, 9, 3, 4, 5])
    cat_a, cat_b, cat_c, counts = categorize_labels(member_values)
    assert 9 in cat_b and counts[9] == 2
    assert 9 not in cat_a and 9 not in cat_c


def check_undefined_nearest_same_mixed_population():
    # A MIX of singleton and repeated labels in one cluster -- some
    # observations must get a defined d_plus, others NaN, within the SAME
    # call (distinct from the all-singleton case above).
    member_values = np.array([1, 1, 2, 3])  # label 1 repeated, labels 2/3 singleton
    rng = np.random.default_rng(16)
    D = squareform(pdist(rng.standard_normal((4, 3))))
    d_plus, d_minus, has_s, has_d = nearest_same_diff_neighbor(D, member_values)
    assert has_s[0] and has_s[1] and not has_s[2] and not has_s[3]
    assert np.isnan(d_plus[2]) and np.isnan(d_plus[3])
    assert not np.isnan(d_plus[0]) and not np.isnan(d_plus[1])


def check_coincident_vectors():
    member_keys = np.array([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]])  # 3 EXACTLY coincident points, same label
    D = squareform(pdist(member_keys))
    assert np.allclose(D, 0.0)
    mst = mst_stats(D)
    assert mst["degenerate_zero"] is True and mst["ratio"] is None, mst


def check_mst_zero_distance_edges_preserved():
    # Review point 2's exact example: two coincident pairs bridged by one
    # real edge. Correct MST: edges of true length [0, 0, 10], total 10.
    # Before the fix, csr_matrix(dense) silently dropped the two explicit
    # zero-distance edges, forcing the MST to use non-zero bridging edges
    # instead and inflating every edge-length statistic.
    member_keys = np.array([[0.0], [0.0], [10.0], [10.0]])
    D = squareform(pdist(member_keys))
    mst = mst_stats(D)
    assert mst["n_edges"] == 3, mst
    assert abs(mst["max_edge"] - 10.0) < 1e-9, mst
    assert abs(mst["median_edge"] - 0.0) < 1e-9, mst  # sorted [0, 0, 10] -> median 0
    assert mst["ratio"] is None, mst  # median=0 -> ratio explicitly undefined, never 0 or inf
    # Cutting at MST_CUT_RATIO * median (= 0) must keep only the two
    # zero-weight edges, correctly reporting TWO components of size 2 each
    # (the two coincident pairs) -- not one connected blob, not 4 singletons.
    assert sorted(mst["cut_component_sizes"]) == [2, 2], mst


def check_mst_all_coincident_still_degenerate():
    member_keys = np.array([[2.0, 2.0]] * 4)  # 4 exactly coincident points
    D = squareform(pdist(member_keys))
    mst = mst_stats(D)
    assert mst["n_edges"] == 3 and mst["degenerate_zero"] is True, mst
    assert mst["max_edge"] == 0.0 and mst["median_edge"] == 0.0 and mst["ratio"] is None, mst
    assert mst["cut_component_sizes"] == [4], mst


def check_mst_mixed_duplicates_not_distorted():
    # Direct regression test for the bug itself: 2 coincident points plus
    # one far point. WITHOUT the fix, the dropped zero-edge would force the
    # MST to use two edges of length 100 (median=100); WITH the fix, the
    # correct MST uses edges {0, 100} (mean/median of 2 values = 50).
    member_keys = np.array([[0.0], [0.0], [100.0]])
    D = squareform(pdist(member_keys))
    mst = mst_stats(D)
    assert mst["n_edges"] == 2, mst
    assert abs(mst["max_edge"] - 100.0) < 1e-9, mst
    assert abs(mst["median_edge"] - 50.0) < 1e-9, mst  # mean of {0,100}; the bug would give 100 (mean of {100,100})


def check_single_label_cluster_multimodality_not_skipped():
    # Review point 1 (real bug, confirmed): an entire cluster made of ONE
    # repeated label (n_y == n_c, so label permutation is a no-op /
    # degenerate), split into two well-separated spatial groups. The full
    # per-cluster pipeline must still produce a real multimodality record
    # with a descriptive candidate-multimodal classification, while
    # explicitly marking the permutation significance test as undefined --
    # not silently skipping the label-level analysis entirely (which is
    # what the pre-fix code did: `if ... and perm_draws:` was False whenever
    # the cluster was single-label, so the Category-C loop never ran at all).
    rng = np.random.default_rng(77)
    group_a = rng.standard_normal((5, 4)) * 0.1 + np.array([0.0, 0.0, 0.0, 0.0])
    group_b = rng.standard_normal((5, 4)) * 0.1 + np.array([50.0, 50.0, 50.0, 50.0])
    ds_keys = np.vstack([group_a, group_b])
    ds_values = np.array([3] * 10)  # single label for the whole cluster, n_y=n_c=10 >= MULTIMODAL_MIN_REPEAT
    member_row_ids = np.arange(10)
    prox, null_row, obs_rows, mm_recs = analyze_cluster_label_geometry(
        0, member_row_ids, ds_keys, ds_values, n_perm=20, seed=1)
    assert prox["is_degenerate_single_label"] is True
    assert "p_value_mean_same_lower" not in prox  # cluster-level permutation test correctly never computed (degenerate)
    assert len(mm_recs) == 1, mm_recs  # the ONE eligible label must still have been analyzed, not skipped
    rec = mm_recs[0]
    assert rec["permutation_undefined"] is True  # label-level significance test explicitly undefined...
    assert rec["p_value_stability_upper"] is None
    assert rec["n_thresholds_candidate_multimodal"] >= 1  # ...but descriptive connectivity/MST analysis still ran


def check_pairwise_distance_symmetry_zero_diagonal():
    rng = np.random.default_rng(17)
    member_keys = rng.standard_normal((6, 5))
    D = squareform(pdist(member_keys))
    assert np.allclose(D, D.T)
    assert np.allclose(np.diag(D), 0.0)


def check_self_neighbor_exclusion():
    member_keys = np.array([[0.0], [1.0], [100.0]])
    member_values = np.array([1, 1, 2])
    D = squareform(pdist(member_keys))
    d_plus, d_minus, has_s, has_d = nearest_same_diff_neighbor(D, member_values)
    # d_plus[0] must be the distance to member 1 (label-mate), never 0 (self).
    assert abs(d_plus[0] - 1.0) < 1e-9 and abs(d_plus[1] - 1.0) < 1e-9, d_plus


def check_deterministic_permutation_fixed_seed():
    member_values = np.array([1, 1, 2, 2, 3])
    draws1 = label_permutation_draws(member_values, 5, seed=[42, 7])
    draws2 = label_permutation_draws(member_values, 5, seed=[42, 7])
    assert all(np.array_equal(a, b) for a, b in zip(draws1, draws2)), "same seed must give identical permutation draws"


def check_permutations_preserve_frequencies():
    member_values = np.array([1, 1, 1, 2, 2, 3, 4, 4, 4, 4])
    draws = label_permutation_draws(member_values, 20, seed=1)
    original_counts = Counter(member_values.tolist())
    for d in draws:
        assert Counter(d.tolist()) == original_counts, "permutation must preserve exact label frequencies"


def check_mst_construction_known_values():
    member_keys = np.array([[0.0], [1.0], [3.0], [6.0]])  # 1-D chain, MST = the chain itself: edges 1,2,3
    D = squareform(pdist(member_keys))
    mst = mst_stats(D)
    assert mst["n_edges"] == 3, mst
    assert abs(mst["median_edge"] - 2.0) < 1e-9, mst  # sorted edges [1,2,3] -> median 2
    assert abs(mst["max_edge"] - 3.0) < 1e-9, mst
    assert abs(mst["ratio"] - 1.5) < 1e-9, mst


def check_permutation_pvalue_known_values():
    null_values = [1.0, 2.0, 3.0, 4.0, 5.0]
    p_lower = permutation_pvalue(1.5, null_values, direction="lower")
    assert abs(p_lower - (1 + 1) / 6) < 1e-9, p_lower  # only 1.0 <= 1.5
    p_upper = permutation_pvalue(4.5, null_values, direction="upper")
    assert abs(p_upper - (1 + 1) / 6) < 1e-9, p_upper  # only 5.0 >= 4.5


def check_benjamini_hochberg_known_values():
    # Hand-computed BH step-up on a classic small example.
    pvalues = [0.01, 0.04, 0.03, 0.005, 0.5]
    adjusted = benjamini_hochberg(pvalues)
    n = 5
    sorted_p = sorted(pvalues)  # [0.005, 0.01, 0.03, 0.04, 0.5]
    raw_adj = [sorted_p[i] * n / (i + 1) for i in range(n)]  # [0.025, 0.025, 0.05, 0.05, 0.5]
    expected_sorted_adj = []
    running_min = 1.0
    for v in reversed(raw_adj):
        running_min = min(running_min, v)
        expected_sorted_adj.append(running_min)
    expected_sorted_adj = list(reversed(expected_sorted_adj))
    rank_map = {v: i for i, v in enumerate(sorted_p)}
    for orig_p, adj_p in zip(pvalues, adjusted):
        assert abs(adj_p - expected_sorted_adj[rank_map[orig_p]]) < 1e-9, (orig_p, adj_p, expected_sorted_adj)


def check_benjamini_hochberg_handles_none():
    adjusted = benjamini_hochberg([0.01, None, 0.5, None])
    assert adjusted[1] is None and adjusted[3] is None
    assert adjusted[0] is not None and adjusted[2] is not None


def check_benjamini_hochberg_handles_nan():
    # Regression test for a real bug: a single np.nan (as opposed to None
    # -- e.g. what pandas produces for a missing value in an otherwise-
    # float column, exactly what the real per-cluster pipeline feeds this
    # function) must be excluded from the correction, not merely pass
    # through -- the pre-fix version let it poison EVERY other entry via
    # NaN propagation through np.minimum.accumulate.
    vals = [1.0, 0.129032, 1.0, 1.0, 0.032258, 1.0, np.nan, 1.0]
    adjusted = benjamini_hochberg(vals)
    assert adjusted[6] is None, adjusted  # the NaN position itself
    assert all(a is not None for i, a in enumerate(adjusted) if i != 6), adjusted  # nothing else poisoned
    # Cross-check: the result with the NaN entry removed entirely must
    # match this result (minus that position) exactly -- confirms the NaN
    # is excluded from the correction's denominator/ranking, not just
    # individually masked afterward.
    without_nan = [v for v in vals if not np.isnan(v)]
    adjusted_without_nan = benjamini_hochberg(without_nan)
    adjusted_cleaned = [a for i, a in enumerate(adjusted) if i != 6]
    assert all(abs(a - b) < 1e-9 for a, b in zip(adjusted_cleaned, adjusted_without_nan)), (adjusted_cleaned, adjusted_without_nan)


def check_partial_correlation_removes_confound():
    rng = np.random.default_rng(55)
    n = 300
    z = rng.standard_normal(n)
    x = z + rng.standard_normal(n) * 0.01  # x almost entirely driven by z
    y = z + rng.standard_normal(n) * 0.01  # y almost entirely driven by z, independent noise from x's
    raw_r, _, _ = correlate(x, y)
    assert raw_r > 0.9, raw_r  # x and y look strongly correlated...
    partial_r, n_used, names_used = partial_correlation(y, x, [z], control_names=["z"])
    assert abs(partial_r) < 0.2, partial_r  # ...but that correlation vanishes once z is controlled for
    assert n_used == n
    assert names_used == ["z"]


def check_partial_correlation_rejects_self_conditioning():
    # Review point 3 (real bug, confirmed): a control that is numerically
    # identical to y or x must be DROPPED, not used -- residualizing a
    # variable against itself would otherwise produce a spurious (~0/0)
    # coefficient instead of a real partial correlation.
    rng = np.random.default_rng(66)
    n = 50
    y = rng.standard_normal(n)
    x = rng.standard_normal(n)
    pr, n_used, names_used = partial_correlation(y, x, [y, x], control_names=["self_y", "self_x"])
    assert names_used == [], names_used  # both self-controls dropped
    # With both self-controls dropped, this must reduce to the ordinary (non-partial) correlation.
    raw_r, _, _ = correlate(y, x)
    assert pr is not None and abs(pr - raw_r) < 1e-9, (pr, raw_r)


def check_partial_correlation_undefined_for_near_self_conditioning():
    # A control that nearly (not exactly) determines y, at a perturbation
    # scale (1e-7 relative) deliberately chosen to land strictly BETWEEN
    # the exact-equality guard's tolerance (rtol=1e-9 -- too tight to catch
    # 1e-7) and the residual-variance guard's threshold (1e-6 relative --
    # loose enough to catch a 1e-7 residual), so this test exercises
    # exactly the SEPARATE residual-variance guard, not the exact-equality
    # one, and not the legitimate "real confound" case either. Went
    # through two wrong perturbation scales before this one (1e-10, then
    # 1e-3) by actually running the test and the full suite each time and
    # seeing which guard fired or which unrelated test broke -- not by
    # reasoning about the tolerances alone.
    rng = np.random.default_rng(67)
    n = 100
    y = rng.standard_normal(n)
    x = rng.standard_normal(n)
    near_self_y = y + rng.standard_normal(n) * 1e-7
    pr, n_used, names_used = partial_correlation(y, x, [near_self_y], control_names=["near_self_y"])
    assert pr is None, pr
    assert names_used == ["near_self_y"]  # not exactly equal, so NOT dropped by the exact-equality guard...


def check_c1_artifact_loader_reused_correctly():
    import tempfile
    rng = np.random.default_rng(99)
    centroids = rng.standard_normal((4, DIM)).astype(np.float32)
    assignment = rng.integers(0, 4, size=30).astype(np.int32)
    with tempfile.TemporaryDirectory() as d:
        artifact_path = os.path.join(d, "artifact.npz")
        np.savez_compressed(artifact_path, centroids=centroids, assignment=assignment)
        c_sha, a_sha = sha256_of_array(centroids), sha256_of_array(assignment)
        fp_path = os.path.join(d, "fp.json")
        with open(fp_path, "w") as f:
            json.dump({"centroids_sha256": c_sha, "assignment_sha256": a_sha}, f)
        loaded_c, loaded_a, fp, got_c, got_a = load_and_verify_c1_artifact(
            artifact_path, fp_path, c_sha, a_sha, n_clusters_expected=4, n_ds_expected=30)
        assert got_c == c_sha and got_a == a_sha
        assert not loaded_c.flags.writeable


def write_construction_consistency_md(out_dir, c1_centroids_sha, c1_assignment_sha, c1_fingerprint_on_disk,
                                        n_ds, n_clusters, n_perm, c2_1_join_note, pilot_note):
    path = os.path.join(out_dir, "construction_consistency.md")
    with open(path, "w") as f:
        f.write("# C1-L1 Construction Consistency\n\n")
        f.write(pilot_note)
        f.write(
            "## C1 artifact verification\n\n"
            f"- Loaded from: `{C1_ARTIFACT_PATH}`\n"
            f"- Centroids SHA-256 (verified against externally supplied expected hash): `{c1_centroids_sha}`\n"
            f"- Assignment SHA-256 (verified against externally supplied expected hash): `{c1_assignment_sha}`\n"
            f"- C1's own construction_fingerprint.json required and matching: {c1_fingerprint_on_disk is not None}\n"
            f"- Datastore row count at load time: {n_ds}; n_clusters: {n_clusters}\n\n"
            "## Distance metric and permutation protocol\n\n"
            "- Distance metric: unsquared Euclidean (`scipy.spatial.distance.pdist`, default metric), never squared.\n"
            f"- Permutations per evaluated cluster: {n_perm}, fixed recorded seed derived from `[SEED, cluster_id]` "
            "(deterministic and reproducible per cluster). The SAME permutation draws are reused for both the "
            "Part 4 cluster-level null and the Part 5 label-multimodality null -- never redrawn.\n"
            "- The original pairwise distance matrix D is computed ONCE per cluster and reused for every "
            "permutation and every multimodality calculation -- never recomputed from ||h_i - h_j||.\n\n"
            "## C2.1 join status (spec Part 7)\n\n"
            f"{c2_1_join_note}\n\n"
            "## Source references\n\n"
            "- `run_dime_v2_c2_1_local_retrieval_audit.py`'s `load_and_verify_c1_artifact`/`sha256_of_array` -- "
            "reused directly (imported), not duplicated.\n"
            "- `run_e2_information_allocation.py`'s `build_cluster_to_members` -- reused for the assignment "
            "grouping (the same utility C1 and C2.1 use).\n"
            "- `run_crisp_subspace_projection.py`'s `total_variation` -- reused where applicable.\n"
        )
    return path


def write_sampling_report_md(out_dir, census, coverage, proximity_df, unusual_reasons, pilot_note):
    path = os.path.join(out_dir, "sampling_report.md")
    with open(path, "w") as f:
        f.write("# C1-L1 Sampling Report\n\n")
        f.write(pilot_note)
        f.write("## Phase A -- full structural census (all clusters, reused from C1)\n\n")
        for k, v in census.items():
            f.write(f"- {k}: {v}\n")
        f.write(
            "\n## Phase B/C -- stratified cluster sample\n\n"
            f"- Stratification axes: {coverage['axes']}\n"
            f"- Bins per axis: {coverage['n_bins_per_axis']} (total possible cells: {coverage['n_total_possible_cells']})\n"
            f"- Eligible (nonempty) clusters: {coverage['n_eligible']}\n"
            f"- Occupied cells: {coverage['n_occupied_cells']}; cells kept: {coverage.get('n_cells_kept')} "
            f"(cell_keep_prob={coverage.get('cell_keep_prob')})\n"
            f"- Clusters sampled via stratification: {coverage['n_sampled']}\n\n"
            "## Unusual/extreme clusters (labeled separately, never selected on a C1-L1 outcome)\n\n"
        )
        for cid, reason in unusual_reasons.items():
            f.write(f"- cluster {cid}: {reason}\n")
        f.write("\n## Per-cluster sampling mode and category counts\n\n")
        cols = ["cluster", "n_j", "sampling_mode", "inclusion_probability", "n_distinct_labels",
                "n_category_a_singleton", "n_category_b_sparse", "n_category_c_eligible", "is_degenerate_single_label"]
        cols = [c for c in cols if c in proximity_df.columns]
        f.write(proximity_df[cols].to_string(index=False))
        f.write(
            "\n\nDeliberately-included unusual clusters have no inclusion probability and must not be pooled "
            "into population-level estimates; `structural_relationships.csv` and `final_report.md` report a "
            "`stratified_only` scope for representativeness-sensitive claims, mirroring C2.1's precedent.\n"
        )
    return path


def write_validation_report_md(out_dir, synthetic_results, real_data_notes, pilot_note):
    path = os.path.join(out_dir, "validation_report.md")
    n_pass = sum(1 for v in synthetic_results.values() if v)
    with open(path, "w") as f:
        f.write("# C1-L1 Validation Report\n\n")
        f.write(pilot_note)
        f.write(f"## Synthetic checks: {n_pass}/{len(synthetic_results)} passed\n\n")
        for name, ok in synthetic_results.items():
            f.write(f"- [{'x' if ok else ' '}] {name}\n")
        f.write("\n## Real-data invariants checked at runtime\n\n")
        for note in real_data_notes:
            f.write(f"- {note}\n")
        f.write(
            "\n## Known limitations and confounding\n\n"
            "- Pair-weighted same/different-label distance statistics (A1) implicitly up-weight frequent "
            "labels; a label-weighted alternative (`label_weighted_mean_same`) is reported alongside, never "
            "blended into the same column.\n"
            "- Same-label pairs sharing an observation are NOT independent samples; cluster-level permutation "
            "(preserving the full within-cluster distance matrix and label multiset) is the principal unit of "
            "inference, not individual pairs.\n"
            "- Single-label clusters are structurally degenerate for the cluster-level permutation null (every "
            "permutation is a no-op) -- flagged via `is_degenerate_single_label`, never silently assigned a "
            "p-value. Review point 1: this does NOT skip the descriptive multimodality analysis for that "
            "cluster's label(s) -- only the label-level permutation significance test is correspondingly "
            "undefined there, flagged via `permutation_undefined`, never silently omitted.\n"
            "- Review point 4: three EXPLICITLY SEPARATE evidence tiers for multimodality, never collapsed: "
            "(1) `candidate_multimodal`, the spec's own predeclared descriptive flag per threshold; "
            "(2) `stable_multimodal_evidence`, that flag holding at >=2 of 4 thresholds, still descriptive; "
            "(3) `p_value_stability_upper`/`p_value_stability_upper_bh`, the actual permutation significance "
            "test on the stability statistic itself (count of agreeing thresholds), BH-adjusted across all "
            "eligible labels -- the ONLY tier that is a statistical significance claim. The old "
            "`null_rate < 0.5` per-threshold heuristic is retained as `descriptive_exceeds_null_rate_heuristic` "
            "and explicitly documented as NOT a significance claim.\n"
            "- Multimodality eligibility (Category C, n_y>=8) itself depends on label frequency, which "
            "correlates with cluster population and entropy -- any Part 7 relationship between multimodality "
            "and structural covariates is confounded by this eligibility-selection effect, stated explicitly, "
            "not corrected away.\n"
            "- A3's label-frequency-conditioned proximity statistics are POOLED across all analyzed clusters "
            "(not computed per single cluster per bin), since per-cluster per-bin sample sizes are typically "
            "too small -- this merging decision is stated here, per spec's explicit instruction to report it.\n"
            "- BH-adjusted p-values (`p_value_*_bh` columns) are computed across all ANALYZED clusters' "
            "individual-cluster p-values; exploratory (unadjusted) and multiplicity-adjusted findings are "
            "reported as separate columns, never collapsed into one.\n"
        )
    return path


def write_qualitative_cases_md(out_dir, cases, pilot_note):
    path = os.path.join(out_dir, "qualitative_cases.md")
    with open(path, "w") as f:
        f.write("# C1-L1 Qualitative Cases\n\n")
        f.write(pilot_note)
        for title, record in cases.items():
            f.write(f"## {title}\n\n")
            if record is None:
                f.write("No qualifying example found in the sampled data.\n\n")
                continue
            for k, v in record.items():
                f.write(f"- **{k}**: {v}\n")
            f.write("\n")
    return path


def write_final_report_md(out_dir, proximity_df, multimodality_df, structural_rel, c2_1_rel, c2_1_join_note,
                            census, pilot_note):
    path = os.path.join(out_dir, "final_report.md")
    with open(path, "w") as f:
        f.write("# C1-L1 Final Report -- Label-Conditioned Spatial Geometry and Multimodality\n\n")
        f.write(pilot_note)

        def fmt(df, col):
            if col not in df.columns:
                return "N/A"
            s = df[col].dropna()
            return f"mean={s.mean():.4f}, median={s.median():.4f}, n={len(s)}" if len(s) else "N/A"

        n_sig_bh = int((proximity_df.get("p_value_mean_same_lower_bh", pd.Series(dtype=float)) < 0.05).sum())
        # Review point 6a (real bug, confirmed): `token_id.nunique()` counts
        # DISTINCT TOKEN IDS across the whole run, undercounting whenever
        # the same token id is independently eligible in multiple clusters
        # -- the spec asks for distinct (cluster, token_id) PAIRS, which is
        # what every other count in this function already correctly uses
        # (`drop_duplicates(['cluster','token_id'])`); this opening line
        # was the one place that didn't.
        mm_dedup = multimodality_df.drop_duplicates(["cluster", "token_id"]) if len(multimodality_df) else multimodality_df
        n_eligible_labels = mm_dedup.shape[0]
        f.write(
            f"Sampled clusters: {len(proximity_df)}. Eligible (Category C, n_y>=8) label-level multimodality "
            f"records: {n_eligible_labels} distinct (cluster, token_id) pairs.\n\n"
            "## Q1. Are same-label hidden states closer than different-label hidden states?\n\n"
            f"Pair-weighted R_C (mean_same/mean_diff): {fmt(proximity_df, 'R_C')}. "
            f"Label-weighted mean same-label distance: {fmt(proximity_df, 'label_weighted_mean_same')}. "
            f"Nearest same-label-closer fraction (per-observation, A2): {fmt(proximity_df, 'nn_frac_same_closer')}.\n\n"
            "## Q2. Does the proximity advantage remain after preserving label counts under permutation?\n\n"
            f"Lower-tailed permutation p-value for mean_same (unadjusted): {fmt(proximity_df, 'p_value_mean_same_lower')}; "
            f"clusters significant at alpha=0.05 after Benjamini-Hochberg correction: {n_sig_bh}/"
            f"{proximity_df['p_value_mean_same_lower_bh'].notna().sum() if 'p_value_mean_same_lower_bh' in proximity_df.columns else 0}.\n\n"
            "## Q3. How does same-label proximity vary with label frequency?\n\n"
            "See `label_proximity_observation_summary.csv`'s `freq_bin` column for the pooled "
            "frequency-stratified same/different-closer fractions (merged across analyzed clusters -- "
            "per-cluster per-bin sample sizes are typically inadequate; see `validation_report.md`).\n\n"
            "## Q4. What fraction of observations can actually be analyzed for same-label proximity?\n\n"
            f"Mean fraction of observations whose label is a cluster-local singleton (no same-label partner, "
            f"A2 undefined): {fmt(proximity_df, 'nn_frac_singleton_label')}.\n\n"
            "## Q5. How common are multiple spatial groups among adequately repeated labels?\n\n"
            "Review point 6b: three EXPLICITLY SEPARATE tiers of evidence, never collapsed into one claim.\n\n"
            f"- **Descriptive** (candidate flag at >=1 threshold, spec's own predeclared convention, NOT "
            f"significance evidence): {int((mm_dedup['n_thresholds_candidate_multimodal'] > 0).sum()) if len(mm_dedup) else 0} "
            f"of {n_eligible_labels} eligible labels.\n"
            f"- **Threshold-robust** (descriptive flag holds at >=2 of 4 thresholds, `stable_multimodal_evidence`, "
            f"still descriptive, NOT a significance claim): "
            f"{int(mm_dedup['stable_multimodal_evidence'].sum()) if len(mm_dedup) else 0} of {n_eligible_labels}.\n"
            f"- **Permutation-supported** (the ONLY tier with an actual significance test: "
            f"`p_value_stability_upper`, permutation null on the stability statistic itself, BH-adjusted across "
            f"all eligible labels; undefined/excluded for single-label-cluster labels where permutation is a "
            f"no-op, see `permutation_undefined`): "
            f"{int((mm_dedup['p_value_stability_upper_bh'] < 0.05).sum()) if (len(mm_dedup) and 'p_value_stability_upper_bh' in mm_dedup.columns) else 0} "
            f"of {int(mm_dedup['p_value_stability_upper_bh'].notna().sum()) if (len(mm_dedup) and 'p_value_stability_upper_bh' in mm_dedup.columns) else 0} "
            "testable labels significant at alpha=0.05 after Benjamini-Hochberg correction.\n\n"
            "## Q6. How sensitive are those findings to graph threshold selection?\n\n"
            f"Mean number of (of 4) thresholds showing the candidate-multimodal pattern: "
            f"{fmt(mm_dedup, 'n_thresholds_candidate_multimodal')}. "
            "A value near 0 or 4 indicates a stable (descriptive) classification; a value near 2 indicates the "
            "classification flips depending on threshold choice -- see `qualitative_cases.md` for a specific "
            "example. This sensitivity measurement is itself descriptive, independent of whether the "
            "permutation-supported tier above finds significance.\n\n"
            "## Q7. Does label-conditioned geometry add information beyond C1's entropy/repetition statistics?\n\n"
        )
        for row in structural_rel:
            f.write(f"- {row['var_a']} vs {row['var_b']} ({row['scope']}): pearson_r={row['pearson_r']}, "
                    f"spearman_r={row['spearman_r']}, n={row['n']}\n")
        f.write(f"\nPartial-correlation results are in `structural_relationships.csv`'s `partial_r_controlling_*` "
                f"rows -- the scope name states the ACTUAL controls used for that row (review point 3: a "
                f"control identical to the variable being correlated is dropped before fitting, so the controls "
                f"used are not always the full n_j/entropy/rms_dispersion set).\n\n"
                "## Q8. Does it help explain any C2.1 predictive behavior?\n\n"
                f"{c2_1_join_note}\n\n")
        for row in c2_1_rel:
            f.write(f"- {row['var_a']} vs {row['var_b']}: pearson_r={row['pearson_r']}, "
                    f"spearman_r={row['spearman_r']}, n={row['n']}\n")
        f.write(
            "\n## Q9. Which findings appear robust, and which remain uncertain?\n\n"
            "Robust: the pair-accounting invariant, the permutation-null machinery's correct behavior on "
            "degenerate (single-label) clusters, and the threshold-sensitivity of the multimodality "
            "classification (directly measured, not assumed). Uncertain at this sample size: per-label "
            "multimodality calls for any single label (bounded by whatever `N_PERM` permutations and 4 "
            "thresholds this run used); Part 7/8 relationships are exploratory and NOT causal.\n\n"
            "## Q10. What conclusions about compression are NOT justified by these results?\n\n"
            "Same-label spatial proximity does NOT imply easy compression; multiple spatial groups do NOT "
            "necessarily imply difficult compression; cluster entropy does NOT determine the number of "
            "spatial groups; C2.1's query-dependent retrieval behavior is NOT explained solely by label "
            "geometry; no 2-D visualization was used as primary evidence anywhere in this script; a "
            "significant permutation result does NOT prove any particular compression architecture will "
            "perform well. C3 (distortion vs. storage) and C4 (which properties predict compression "
            "difficulty) remain separate, unexecuted investigations.\n"
        )
    return path


def phase_a_structural_census(c1_stats):
    """Phase A (spec Part 6): a FULL census over all 3,811 clusters, reused
    entirely from C1's own cluster_statistics.csv -- no new computation,
    no per-cluster pairwise distances."""
    nonempty = c1_stats[c1_stats["n_j"] > 0]
    total_obs = int(nonempty["n_j"].sum())
    total_singleton_tokens = int(nonempty["n_singleton_tokens"].sum())
    total_distinct_labels = int(nonempty["V_j"].sum())
    n_repeated_ge2 = total_distinct_labels - total_singleton_tokens
    # "repeated at least 8 times" isn't directly a C1 column; approximate
    # via obs_frac_ge_8 * n_j summed (observation coverage), stated as an
    # observation-coverage estimate, not an exact distinct-label count
    # (C1 did not persist a distinct per-threshold label count).
    obs_coverage_ge8 = float((nonempty["obs_frac_ge_8"] * nonempty["n_j"]).sum())
    return {
        "n_clusters_total": int(len(c1_stats)), "n_clusters_nonempty": int(len(nonempty)),
        "total_observations": total_obs,
        "total_distinct_labels_summed_across_clusters": total_distinct_labels,
        "total_singleton_token_labels": total_singleton_tokens,
        "total_repeated_ge2_labels": n_repeated_ge2,
        "observation_coverage_of_repeated_ge2_labels": total_obs - total_singleton_tokens,
        "observation_coverage_estimate_ge8": obs_coverage_ge8,
        "mean_population": float(nonempty["n_j"].mean()), "mean_entropy": float(nonempty["entropy"].mean()),
        "mean_rms_dispersion": float(nonempty["rms_dispersion"].mean()),
    }


def correlate(a_vals, b_vals):
    a_vals, b_vals = np.asarray(a_vals, dtype=float), np.asarray(b_vals, dtype=float)
    mask = np.isfinite(a_vals) & np.isfinite(b_vals)
    n = int(mask.sum())
    if n < 3 or np.std(a_vals[mask]) == 0 or np.std(b_vals[mask]) == 0:
        return None, None, n
    return (float(np.corrcoef(a_vals[mask], b_vals[mask])[0, 1]),
            float(scipy_stats.spearmanr(a_vals[mask], b_vals[mask]).correlation), n)


def partial_correlation(y, x, controls, control_names=None):
    """Pearson partial correlation between y and x, controlling for a list
    of control variables, via OLS residualization (np.linalg.lstsq --
    no extra dependency): corr(residuals of y~controls, residuals of
    x~controls). Rows with any non-finite value in y/x/any control are
    dropped before fitting.

    Review point 3 (real bug, confirmed): the caller previously passed a
    FIXED control list that, for several pairs, literally included `y` or
    `x` itself (e.g. correlating R_C against n_j while also "controlling
    for" n_j) -- residualizing a variable against itself drives its own
    residual to ~0, making the resulting "partial correlation" numerically
    degenerate (0/0, or an arbitrary value from float noise), never a real
    partial correlation. Fixed with two independent guards: (1) any control
    numerically identical (within float tolerance, on the jointly-finite
    rows) to y or x is DROPPED before fitting, never silently used; (2) a
    post-hoc check that returns None (undefined) whenever a RESULTING
    residual's variance is numerically negligible relative to the
    original variable's scale -- catching near-self-conditioning (a
    control that nearly, not exactly, determines y or x) that the exact-
    equality check alone would miss. Returns the actual control NAMES used
    (after dropping), so the scope label in structural_relationships.csv
    reflects what was really controlled for, not what was requested."""
    y, x = np.asarray(y, dtype=float), np.asarray(x, dtype=float)
    names = control_names if control_names is not None else [None] * len(controls)
    cleaned_cols, cleaned_names = [], []
    for c, name in zip(controls, names):
        c_arr = np.asarray(c, dtype=float)
        cmp_mask = np.isfinite(c_arr) & np.isfinite(y) & np.isfinite(x)
        # Near machine-precision tolerance -- this guard is for EXACT
        # self-conditioning (literally the same column passed twice), not
        # for near-collinearity in general; that broader case is caught by
        # the residual-variance check below with a much more lenient,
        # explicitly statistical threshold.
        is_self = cmp_mask.sum() >= 3 and (np.allclose(c_arr[cmp_mask], y[cmp_mask], rtol=1e-9, atol=1e-12)
                                             or np.allclose(c_arr[cmp_mask], x[cmp_mask], rtol=1e-9, atol=1e-12))
        if is_self:
            continue
        cleaned_cols.append(c_arr)
        cleaned_names.append(name)

    mask = np.isfinite(y) & np.isfinite(x)
    for c in cleaned_cols:
        mask &= np.isfinite(c)
    n = int(mask.sum())
    if n < len(cleaned_cols) + 3:
        return None, n, cleaned_names
    y_m, x_m = y[mask], x[mask]
    if np.std(y_m) == 0 or np.std(x_m) == 0:
        return None, n, cleaned_names
    design = np.column_stack([np.ones(n)] + [c[mask] for c in cleaned_cols]) if cleaned_cols else np.ones((n, 1))
    y_resid = y_m - design @ np.linalg.lstsq(design, y_m, rcond=None)[0]
    x_resid = x_m - design @ np.linalg.lstsq(design, x_m, rcond=None)[0]
    # Undefined (not a spurious number) when a residual's variance is
    # numerically negligible (near-machine-precision collinearity, residual
    # std < 1e-6 relative) -- catches a control that nearly, but not
    # exactly, duplicates y or x (escaping the exact-equality guard above
    # by a tiny float perturbation). Deliberately much stricter than a
    # "strong but real" confound: the removes_confound test above controls
    # for a genuine common cause z where x/y are z plus 1%-scale noise
    # (residual ratio ~1e-2), which is legitimate and must NOT be flagged
    # -- only run this on actual numbers rather than assuming a threshold
    # is safe; a first attempt at 1% here broke that legitimate case.
    NEAR_SELF_RESIDUAL_FRACTION = 1e-6
    if (np.std(y_resid) < NEAR_SELF_RESIDUAL_FRACTION * max(np.std(y_m), 1e-300)
            or np.std(x_resid) < NEAR_SELF_RESIDUAL_FRACTION * max(np.std(x_m), 1e-300)):
        return None, n, cleaned_names
    return float(np.corrcoef(y_resid, x_resid)[0, 1]), n, cleaned_names


def run_synthetic_checks():
    checks = {
        "pair_accounting_invariant": check_pair_accounting_invariant,
        "same_diff_pair_count_identities": check_same_diff_pair_count_identities,
        "two_compact_groups_distinct_labels": check_two_compact_groups_distinct_labels,
        "labels_interspersed_unrelated_to_position": check_labels_interspersed_unrelated_to_position,
        "two_spatial_groups_same_label": check_two_spatial_groups_same_label,
        "one_label_single_compact_group": check_one_label_single_compact_group,
        "outlier_does_not_force_multimodal": check_outlier_does_not_force_multimodal,
        "single_label_cluster_degenerate": check_single_label_cluster_degenerate,
        "all_labels_singleton": check_all_labels_singleton,
        "label_repeated_exactly_twice": check_label_repeated_exactly_twice,
        "undefined_nearest_same_mixed_population": check_undefined_nearest_same_mixed_population,
        "coincident_vectors": check_coincident_vectors,
        "mst_zero_distance_edges_preserved": check_mst_zero_distance_edges_preserved,
        "mst_all_coincident_still_degenerate": check_mst_all_coincident_still_degenerate,
        "mst_mixed_duplicates_not_distorted": check_mst_mixed_duplicates_not_distorted,
        "single_label_cluster_multimodality_not_skipped": check_single_label_cluster_multimodality_not_skipped,
        "pairwise_distance_symmetry_zero_diagonal": check_pairwise_distance_symmetry_zero_diagonal,
        "self_neighbor_exclusion": check_self_neighbor_exclusion,
        "deterministic_permutation_fixed_seed": check_deterministic_permutation_fixed_seed,
        "permutations_preserve_frequencies": check_permutations_preserve_frequencies,
        "mst_construction_known_values": check_mst_construction_known_values,
        "permutation_pvalue_known_values": check_permutation_pvalue_known_values,
        "benjamini_hochberg_known_values": check_benjamini_hochberg_known_values,
        "benjamini_hochberg_handles_none": check_benjamini_hochberg_handles_none,
        "benjamini_hochberg_handles_nan": check_benjamini_hochberg_handles_nan,
        "partial_correlation_removes_confound": check_partial_correlation_removes_confound,
        "partial_correlation_rejects_self_conditioning": check_partial_correlation_rejects_self_conditioning,
        "partial_correlation_undefined_for_near_self_conditioning": check_partial_correlation_undefined_for_near_self_conditioning,
        "c1_artifact_loader_reused_correctly": check_c1_artifact_loader_reused_correctly,
    }
    results = {}
    for name, fn in checks.items():
        try:
            fn()
            results[name] = True
        except Exception as e:
            results[name] = False
            print(f"  SYNTHETIC CHECK FAILED: {name}: {e}")
    return results


# ============================================================
# main
# ============================================================
def main():
    t_start = time.perf_counter()
    real_data_notes = []

    print("Running synthetic-only unit tests first (never touches real cache)...")
    synthetic_results = run_synthetic_checks()
    n_pass = sum(1 for v in synthetic_results.values() if v)
    print(f"Synthetic checks: {n_pass}/{len(synthetic_results)} passed")
    assert all(synthetic_results.values()), f"synthetic check(s) failed: {synthetic_results}"

    # Same explicit two-part guard design as C2.1 (external review approved
    # this design after Revision 0's path-only heuristic was flagged as
    # bypassable): checked BEFORE any directory is created or file written.
    is_real_cache = os.path.abspath(CACHE_DIR) == os.path.abspath(REAL_CACHE_DIR_DEFAULT)
    if DIME_MODE not in ("synthetic_pilot", "real_approved"):
        raise RuntimeError(
            "DIMEV2C1L1_MODE must be explicitly set to 'synthetic_pilot' or 'real_approved' -- there is no "
            f"default and no inference from CACHE_DIR alone. Got: {DIME_MODE!r}. Per the spec's Part 11 "
            "mandatory stopping rule, this diagnostic must not run against real data until external review "
            "and explicit approval are given."
        )
    if DIME_MODE == "real_approved":
        if not is_real_cache:
            raise RuntimeError(
                "DIMEV2C1L1_MODE=real_approved requires CACHE_DIR to resolve to the real production cache "
                f"path ({REAL_CACHE_DIR_DEFAULT}); got {CACHE_DIR}.")
        if os.environ.get("DIMEV2C1L1_APPROVED") != "1":
            raise RuntimeError(
                "DIMEV2C1L1_MODE=real_approved also requires DIMEV2C1L1_APPROVED=1, set ONLY after external "
                "review and explicit approval (intended to be set in the SLURM submit script)."
            )
    else:
        if is_real_cache:
            raise RuntimeError(
                "DIMEV2C1L1_MODE=synthetic_pilot must not point CACHE_DIR at the real production cache path "
                f"({REAL_CACHE_DIR_DEFAULT})."
            )
    os.makedirs(FIG_DIR, exist_ok=True)
    pilot_note = "" if DIME_MODE == "real_approved" else (
        "**PILOT/SYNTHETIC RUN** -- CACHE_DIR does not resolve to the real production cache "
        f"({CACHE_DIR}); every number in this file comes from synthetic data and exists only to verify the "
        "pipeline runs end-to-end, not as a real finding.\n\n"
    )

    print(f"C1-L1 job started: N_CLUSTERS={N_CLUSTERS}, CACHE_DIR={CACHE_DIR}, C1_DIR={C1_DIR}, N_PERM={N_PERM}")
    print("Loading and verifying the persisted C1 construction artifact (never retraining)...")
    dime_centroids, assignment, c1_fingerprint, c1_centroids_sha, c1_assignment_sha = load_and_verify_c1_artifact(
        C1_ARTIFACT_PATH, C1_FINGERPRINT_PATH, EXPECTED_CENTROIDS_SHA256, EXPECTED_ASSIGNMENT_SHA256,
        n_clusters_expected=N_CLUSTERS)
    real_data_notes.append(
        f"C1 artifact centroids/assignment hash verified: {c1_centroids_sha[:16]}.../{c1_assignment_sha[:16]}...")

    print("Loading datastore cache (no ct/val queries needed -- this experiment is purely about datastore "
          "geometry and labels)...")
    ds = load_cache(os.path.join(CACHE_DIR, "wikitext103_gpt2_datastore.npz"))
    ds_keys, ds_values = ds["keys"].astype(np.float64), ds["values"]

    if ds_keys.shape[1] != DIM:
        raise RuntimeError(f"Datastore keys have dimension {ds_keys.shape[1]}, expected {DIM}. STOP.")
    if ds_keys.shape[0] != len(ds_values):
        raise RuntimeError(f"Datastore keys/values length mismatch: {ds_keys.shape[0]} vs {len(ds_values)}. STOP.")
    if not np.all(np.isfinite(ds_keys)):
        raise RuntimeError("Datastore keys contain a non-finite value (NaN/inf). STOP.")
    if assignment.shape[0] != len(ds_values):
        raise RuntimeError(
            f"C1 assignment length ({assignment.shape[0]}) does not match the current datastore size "
            f"({len(ds_values)}). STOP: do not proceed, do not substitute a new clustering run.")
    real_data_notes.append(f"Datastore keys dimension {DIM}, length-matched to values, finite, and "
                            f"assignment length matches datastore size ({len(ds_values)}).")

    cluster_to_members = build_cluster_to_members(assignment, N_CLUSTERS)
    populations = np.array([len(cluster_to_members[c]) for c in range(N_CLUSTERS)])

    if not os.path.exists(C1_CLUSTER_STATS_PATH):
        raise RuntimeError(f"C1 cluster_statistics.csv not found at {C1_CLUSTER_STATS_PATH}. STOP.")
    c1_stats = pd.read_csv(C1_CLUSTER_STATS_PATH)
    if len(c1_stats) != N_CLUSTERS:
        raise RuntimeError(f"C1 cluster_statistics.csv has {len(c1_stats)} rows, expected {N_CLUSTERS}. STOP.")
    if np.any(np.abs(c1_stats["n_j"].values - populations) > 0):
        raise RuntimeError(
            "Population recomputed from the loaded C1 assignment does not match C1's own cluster_statistics.csv "
            "n_j column -- the assignment or the CSV may be stale/mismatched. STOP.")
    real_data_notes.append("Recomputed per-cluster population from the loaded assignment matches C1's "
                            "cluster_statistics.csv n_j column exactly.")

    print("Phase A: full structural census (reused entirely from C1, no new per-cluster computation)...")
    census = phase_a_structural_census(c1_stats)

    print("Sampling clusters (stratified over 5 structural axes + deliberate unusual cases)...")
    stratified_ids, coverage, cluster_cell_map, cell_population, inclusion_prob = stratified_cluster_sample(
        c1_stats, STRATIFICATION_AXES, N_BINS_PER_AXIS, N_SAMPLE_CLUSTERS, SEED)
    unusual_ids, unusual_reasons = unusual_cluster_candidates_l1(c1_stats, N_UNUSUAL_CLUSTERS)
    stratified_set, unusual_set = set(stratified_ids), set(unusual_ids)
    sampled_clusters = sorted(stratified_set | unusual_set)
    print(f"  {len(stratified_ids)} stratified + {len(unusual_ids)} unusual -> {len(sampled_clusters)} total")

    proximity_rows, null_rows, observation_rows, multimodality_flat_rows = [], [], [], []
    for c in sampled_clusters:
        member_row_ids = cluster_to_members[c]
        prox, null_r, obs_rows, mm_recs = analyze_cluster_label_geometry(
            c, member_row_ids, ds_keys, ds_values, N_PERM, SEED)
        in_strat, in_unusual = c in stratified_set, c in unusual_set
        prox["is_unusual_include"] = in_unusual
        prox["is_stratified_include"] = in_strat
        prox["sampling_mode"] = "both" if (in_strat and in_unusual) else ("stratified" if in_strat else "unusual")
        prox["unusual_reason"] = unusual_reasons.get(c, "")
        prox["inclusion_probability"] = inclusion_prob.get(c)
        proximity_rows.append(prox)
        if len(null_r) > 1:
            null_rows.append(null_r)
        observation_rows.extend(obs_rows)
        for rec in mm_recs:
            for tr in rec["threshold_rows"]:
                multimodality_flat_rows.append({
                    "cluster": rec["cluster"], "token_id": rec["token_id"], "n_y": rec["n_y"],
                    "global_datastore_row_ids": str(rec["global_datastore_row_ids"]),
                    "quantile": tr["quantile"], "threshold_distance": tr["threshold_distance"],
                    "n_components": tr["n_components"], "component_sizes": str(tr["component_sizes"]),
                    "frac_singleton_components": tr["frac_singleton_components"],
                    "frac_in_components_ge3": tr["frac_in_components_ge3"],
                    "largest_component_fraction": tr["largest_component_fraction"],
                    "n_substantial_components": tr["n_substantial_components"],
                    "candidate_multimodal": tr["candidate_multimodal"],
                    "null_candidate_multimodal_rate": tr["null_candidate_multimodal_rate"],
                    "descriptive_exceeds_null_rate_heuristic": tr["descriptive_exceeds_null_rate_heuristic"],
                    "mst_median_edge": rec["mst"]["median_edge"], "mst_max_edge": rec["mst"]["max_edge"],
                    "mst_ratio": rec["mst"]["ratio"], "mst_n_edges": rec["mst"]["n_edges"],
                    "mst_degenerate_zero": rec["mst"]["degenerate_zero"],
                    "mst_cut_component_sizes": str(rec["mst"]["cut_component_sizes"]),
                    "n_thresholds_candidate_multimodal": rec["n_thresholds_candidate_multimodal"],
                    "stable_multimodal_evidence": rec["stable_multimodal_evidence"],
                    "permutation_undefined": rec["permutation_undefined"],
                    "null_stability_mean": rec["null_stability_mean"],
                    "p_value_stability_upper": rec["p_value_stability_upper"],
                })

    proximity_df = pd.DataFrame(proximity_rows)
    null_df = pd.DataFrame(null_rows)
    observation_df = pd.DataFrame(observation_rows)
    multimodality_df = pd.DataFrame(multimodality_flat_rows)

    if "p_value_mean_same_lower" in proximity_df.columns:
        proximity_df["p_value_mean_same_lower_bh"] = benjamini_hochberg(proximity_df["p_value_mean_same_lower"].tolist())
    if "p_value_frac_same_closer_upper" in proximity_df.columns:
        proximity_df["p_value_frac_same_closer_upper_bh"] = benjamini_hochberg(
            proximity_df["p_value_frac_same_closer_upper"].tolist())

    # Review point 4: multiple-testing correction across every ELIGIBLE
    # LABEL instance's stability-statistic p-value (one per distinct
    # (cluster, token_id) pair, not per threshold-row -- the 4 threshold
    # rows for one label all share the same label-level p-value and must
    # get the same BH-adjusted value, not be treated as 4 independent tests).
    if len(multimodality_df) and "p_value_stability_upper" in multimodality_df.columns:
        label_pvals = multimodality_df.drop_duplicates(["cluster", "token_id"])[["cluster", "token_id", "p_value_stability_upper"]].copy()
        label_pvals["p_value_stability_upper_bh"] = benjamini_hochberg(label_pvals["p_value_stability_upper"].tolist())
        multimodality_df = multimodality_df.merge(
            label_pvals[["cluster", "token_id", "p_value_stability_upper_bh"]], on=["cluster", "token_id"], how="left")

    join_cols = ["cluster", "rms_dispersion", "V_j", "distinct_token_fraction", "entropy", "top_token_fraction",
                 "singleton_token_fraction", "obs_frac_ge_2", "traffic_top20_val", "traffic_top1_val"]
    join_cols = [col for col in join_cols if col in c1_stats.columns]
    proximity_df = proximity_df.merge(c1_stats[join_cols], on="cluster", how="left", suffixes=("", "_c1"))

    proximity_df.to_csv(os.path.join(OUT_DIR, "label_proximity_cluster_statistics.csv"), index=False)
    null_df.to_csv(os.path.join(OUT_DIR, "label_geometry_null_results.csv"), index=False)
    observation_df.to_csv(os.path.join(OUT_DIR, "label_proximity_observation_summary.csv"), index=False)
    multimodality_df.to_csv(os.path.join(OUT_DIR, "label_multimodality_statistics.csv"), index=False)

    print("Computing structural relationships (Part 7, within-C1-L1 + C1 covariates)...")
    structural_pairs = [
        ("R_C", "entropy"), ("R_C", "n_j"), ("R_C", "rms_dispersion"),
        ("nn_frac_same_closer", "entropy"), ("nn_frac_same_closer", "singleton_token_fraction"),
        ("label_weighted_mean_same", "rms_dispersion"),
    ]
    # Review point 3 (real bug, confirmed): this fixed control list
    # literally includes "n_j" and "rms_dispersion" -- both of which are
    # also the SECOND VARIABLE `b` in some of the pairs above (e.g.
    # ("R_C", "n_j")) -- so those calls were self-conditioning on `b`
    # itself. `partial_correlation` now self-guards internally, but the
    # control SET passed here is also filtered explicitly by name first,
    # so the reported scope string reflects what was actually usable for
    # that pair, not a fixed label that silently included a self-control.
    base_controls = [("n_j", proximity_df["n_j"]), ("entropy", proximity_df["entropy"]),
                      ("rms_dispersion", proximity_df["rms_dispersion"])]
    structural_rel = []
    for a, b in structural_pairs:
        if a not in proximity_df.columns or b not in proximity_df.columns:
            continue
        for scope_name, sub in (("all_sampled_clusters", proximity_df),
                                 ("stratified_only", proximity_df[proximity_df["is_stratified_include"]])):
            pr, sr, n = correlate(sub[a], sub[b])
            structural_rel.append({"var_a": a, "var_b": b, "scope": scope_name, "pearson_r": pr, "spearman_r": sr, "n": n})
        requested_controls = [(name, arr) for name, arr in base_controls if name != a and name != b]
        pr_partial, n_partial, names_used = partial_correlation(
            proximity_df[a], proximity_df[b], [arr for _, arr in requested_controls],
            control_names=[name for name, _ in requested_controls])
        scope = f"partial_r_controlling_{'_'.join(names_used)}" if names_used else "partial_r_controlling_none"
        structural_rel.append({"var_a": a, "var_b": b, "scope": scope,
                                "pearson_r": pr_partial, "spearman_r": None, "n": n_partial})
    pd.DataFrame(structural_rel).to_csv(os.path.join(OUT_DIR, "structural_relationships.csv"), index=False)

    print("Joining to C2.1's real local-retrieval behavior (Part 7, exploratory)...")
    c2_1_rel = []
    # Review point 5: report the RAW cluster-overlap diagnostic regardless
    # of whether the hash check below passes, and regardless of whether it
    # is large enough to be useful -- the original stratified sampling
    # scope for C1-L1 is never adjusted to chase overlap with C2.1.
    UNDERPOWERED_THRESHOLD = 10
    if os.path.exists(C2_1_BEHAVIOR_PATH) and os.path.exists(C2_1_SUMMARY_PATH):
        with open(C2_1_SUMMARY_PATH) as f:
            c2_1_summary = json.load(f)
        c2_behavior = pd.read_csv(C2_1_BEHAVIOR_PATH)
        overlap_ids = sorted(set(sampled_clusters) & set(c2_behavior["cluster"].tolist()))
        overlap_note = (f"Cluster overlap diagnostic: {len(overlap_ids)} of this run's {len(sampled_clusters)} "
                         f"sampled clusters also appear among C2.1's {c2_behavior['cluster'].nunique()} evaluated "
                         "clusters (computed independently of the hash check below; the original stratified "
                         "sampling scope for C1-L1 was never adjusted to chase this overlap).")
        if (c2_1_summary.get("c1_centroids_sha256") == c1_centroids_sha
                and c2_1_summary.get("c1_assignment_sha256") == c1_assignment_sha):
            merged = proximity_df[proximity_df["cluster"].isin(overlap_ids)].merge(
                c2_behavior, on="cluster", how="inner", suffixes=("", "_c2_1"))
            underpowered = len(merged) < UNDERPOWERED_THRESHOLD
            c2_1_join_note = (
                f"{overlap_note} Joined on {len(merged)} clusters (C1 artifact hashes matched exactly, per spec "
                f"Part 7's requirement). "
                + (f"UNDERPOWERED (n<{UNDERPOWERED_THRESHOLD}): the correlations below are reported for "
                   "transparency but should be read as noise-dominated, not as meaningful evidence."
                   if underpowered else "")
            )
            c2_pairs = [
                ("R_C", "mean_jaccard"), ("R_C", "frac_label_changing_pairs"), ("R_C", "mean_tv_weight_change"),
                ("R_C", "mean_tv_selection_change"), ("R_C", "mean_tv_total"), ("R_C", "I_C_val"),
                ("R_C", "mean_tv_vs_static"),
                ("nn_frac_same_closer", "mean_jaccard"), ("nn_frac_same_closer", "frac_label_changing_pairs"),
                ("nn_frac_same_closer", "mean_tv_weight_change"), ("nn_frac_same_closer", "mean_tv_selection_change"),
                ("nn_frac_same_closer", "mean_tv_total"), ("nn_frac_same_closer", "I_C_val"),
                ("nn_frac_same_closer", "mean_tv_vs_static"),
            ]
            for a, b in c2_pairs:
                if a not in merged.columns or b not in merged.columns:
                    continue
                pr, sr, n = correlate(merged[a], merged[b])
                c2_1_rel.append({"var_a": a, "var_b": b, "pearson_r": pr, "spearman_r": sr, "n": n})
        else:
            c2_1_join_note = (f"{overlap_note} C2.1's recorded C1 artifact hashes do not match this run's "
                               "verified C1 artifact -- join SKIPPED per spec Part 7's explicit requirement "
                               "(the overlap count above is a diagnostic only, not a trusted join).")
    else:
        c2_1_join_note = (f"C2.1 results not found at {C2_1_BEHAVIOR_PATH} -- join skipped (expected during a "
                           "synthetic pilot, or if C2.1 has not been run for real yet).")
    pd.DataFrame(c2_1_rel).to_csv(os.path.join(OUT_DIR, "c2_behavior_relationships.csv"), index=False)

    print("Selecting qualitative examples (Part 8)...")
    cases = {}
    sig = proximity_df.dropna(subset=["p_value_mean_same_lower"]) if "p_value_mean_same_lower" in proximity_df.columns else proximity_df.iloc[0:0]
    if len(sig):
        best = sig.loc[sig["p_value_mean_same_lower"].idxmin()]
        cases["same_label_closer_than_permutation_expects"] = {
            "cluster": int(best["cluster"]), "mean_same": best.get("mean_same"), "mean_diff": best.get("mean_diff"),
            "p_value_mean_same_lower": best["p_value_mean_same_lower"], "R_C": best.get("R_C"),
            "reason": "smallest (most significant) lower-tailed permutation p-value for mean_same among analyzed clusters",
        }
        worst = sig.loc[sig["p_value_mean_same_lower"].idxmax()]
        cases["no_detectable_same_label_proximity_advantage"] = {
            "cluster": int(worst["cluster"]), "mean_same": worst.get("mean_same"), "mean_diff": worst.get("mean_diff"),
            "p_value_mean_same_lower": worst["p_value_mean_same_lower"], "R_C": worst.get("R_C"),
            "reason": "largest (least significant) lower-tailed permutation p-value for mean_same among analyzed clusters",
        }
    if len(multimodality_df):
        mm_unique = multimodality_df.drop_duplicates(["cluster", "token_id"])

        compact = mm_unique[mm_unique["n_thresholds_candidate_multimodal"] == 0]
        cases["repeated_label_single_compact_group"] = (
            {"cluster": int((row := compact.loc[compact["mst_ratio"].fillna(1e9).idxmin()])["cluster"]),
             "token_id": int(row["token_id"]), "n_y": int(row["n_y"]), "mst_ratio": row["mst_ratio"],
             "reason": "never flagged candidate-multimodal at any threshold, lowest MST max/median ratio"}
            if len(compact) else None)

        multimodal = mm_unique[mm_unique["stable_multimodal_evidence"]]
        cases["repeated_label_multiple_separated_groups"] = (
            {"cluster": int((row := multimodal.loc[multimodal["mst_ratio"].fillna(-1).idxmax()])["cluster"]),
             "token_id": int(row["token_id"]), "n_y": int(row["n_y"]), "mst_ratio": row["mst_ratio"],
             "n_thresholds_candidate_multimodal": int(row["n_thresholds_candidate_multimodal"]),
             "reason": "stable_multimodal_evidence=True (>=2/4 thresholds agree), highest MST max/median ratio"}
            if len(multimodal) else None)

        # Correction: this case's own criterion ("largest n_y among ALL
        # Category-C-eligible labels") never depended on whether any label
        # was multimodal -- it was wrongly nested inside the `multimodal`
        # block above, so it silently never ran whenever stable_multimodal_
        # evidence was empty (exactly what happened in this pilot run,
        # caught by noticing it was missing from qualitative_cases.md
        # despite 17 eligible labels being available to choose from).
        row2 = mm_unique.loc[mm_unique["n_y"].idxmax()]
        cases["high_frequency_label_dispersion_check"] = {
            "cluster": int(row2["cluster"]), "token_id": int(row2["token_id"]), "n_y": int(row2["n_y"]),
            "mst_ratio": row2["mst_ratio"], "stable_multimodal_evidence": bool(row2["stable_multimodal_evidence"]),
            "reason": "largest n_y among all Category-C-eligible labels analyzed",
        }

        flips = mm_unique[(mm_unique["n_thresholds_candidate_multimodal"] > 0) & (mm_unique["n_thresholds_candidate_multimodal"] < 4)]
        cases["multimodality_disappears_when_threshold_changes"] = (
            {"cluster": int(flips.iloc[0]["cluster"]), "token_id": int(flips.iloc[0]["token_id"]),
             "n_y": int(flips.iloc[0]["n_y"]),
             "n_thresholds_candidate_multimodal": int(flips.iloc[0]["n_thresholds_candidate_multimodal"]),
             "reason": "candidate-multimodal flag is TRUE at some but not all 4 predeclared thresholds"}
            if len(flips) else None)
    if len(proximity_df) >= 2 and "entropy" in proximity_df.columns:
        ent_sorted = proximity_df.dropna(subset=["entropy", "R_C"]).sort_values("entropy")
        if len(ent_sorted) >= 2:
            best_pair, best_gap = None, -1
            arr = ent_sorted[["cluster", "entropy", "R_C"]].values
            for i in range(len(arr) - 1):
                ent_diff = abs(arr[i + 1][1] - arr[i][1])
                rc_diff = abs(arr[i + 1][2] - arr[i][2])
                if ent_diff < 0.3 and rc_diff > best_gap:
                    best_gap, best_pair = rc_diff, (arr[i], arr[i + 1])
            if best_pair:
                cases["similar_entropy_different_label_geometry"] = {
                    "cluster_1": int(best_pair[0][0]), "entropy_1": float(best_pair[0][1]), "R_C_1": float(best_pair[0][2]),
                    "cluster_2": int(best_pair[1][0]), "entropy_2": float(best_pair[1][1]), "R_C_2": float(best_pair[1][2]),
                    "reason": "closest entropy pair (|diff|<0.3) with the largest R_C gap among analyzed clusters",
                }
    write_qualitative_cases_md(OUT_DIR, cases, pilot_note)

    if len(proximity_df):
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(proximity_df["R_C"].dropna(), bins=30)
        ax.axvline(1.0, color="r", linestyle="--")
        ax.set_xlabel("R_C = mean_same / mean_diff"); ax.set_title("Same- vs. different-label distance ratio")
        fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "R_C_histogram.png")); plt.close(fig)

        if "p_value_mean_same_lower" in proximity_df.columns:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.hist(proximity_df["p_value_mean_same_lower"].dropna(), bins=30)
            ax.set_xlabel("permutation p-value (mean_same, lower-tailed)"); ax.set_title("Observed vs. permutation-null significance")
            fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "permutation_pvalue_histogram.png")); plt.close(fig)

    if len(observation_df):
        fig, ax = plt.subplots(figsize=(7, 4))
        order = [f"{lo}-{hi}" if hi else f"{lo}+" for lo, hi in FREQ_BINS]
        rates = [observation_df[observation_df["freq_bin"] == b]["same_closer"].mean() for b in order]
        ax.bar(order, rates)
        ax.set_xlabel("label frequency bin (n_y)"); ax.set_ylabel("fraction same-label closer")
        ax.set_title("Same-label proximity by label frequency")
        fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "proximity_by_frequency_bin.png")); plt.close(fig)

    if len(multimodality_df):
        fig, ax = plt.subplots(figsize=(6, 4))
        per_thresh = multimodality_df.groupby("quantile")["candidate_multimodal"].mean()
        ax.bar([str(q) for q in per_thresh.index], per_thresh.values)
        ax.set_xlabel("threshold quantile"); ax.set_ylabel("fraction candidate-multimodal")
        ax.set_title("Multimodality evidence across spatial thresholds")
        fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "multimodality_threshold_sensitivity.png")); plt.close(fig)

    if structural_rel:
        fig, ax = plt.subplots(figsize=(6, 4))
        labels = [f"{r['var_a']}~{r['var_b']}\n({r['scope'][:12]})" for r in structural_rel if r["pearson_r"] is not None][:10]
        vals = [r["pearson_r"] for r in structural_rel if r["pearson_r"] is not None][:10]
        if vals:
            ax.barh(labels, vals); ax.set_xlabel("Pearson r"); ax.set_title("Structural relationships (Part 7)")
            fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "structural_relationships.png")); plt.close(fig)

    write_construction_consistency_md(OUT_DIR, c1_centroids_sha, c1_assignment_sha, c1_fingerprint,
                                        len(ds_values), N_CLUSTERS, N_PERM, c2_1_join_note, pilot_note)
    write_sampling_report_md(OUT_DIR, census, coverage, proximity_df, unusual_reasons, pilot_note)
    write_validation_report_md(OUT_DIR, synthetic_results, real_data_notes, pilot_note)
    write_final_report_md(OUT_DIR, proximity_df, multimodality_df, structural_rel, c2_1_rel, c2_1_join_note,
                            census, pilot_note)

    summary = {
        "n_ds": int(len(ds_values)), "n_clusters": N_CLUSTERS, "seed": SEED, "n_perm": N_PERM,
        "n_sampled_clusters": len(sampled_clusters), "sampling_coverage": coverage, "census": census,
        "c1_centroids_sha256": c1_centroids_sha, "c1_assignment_sha256": c1_assignment_sha,
        "synthetic_checks_passed": n_pass, "synthetic_checks_total": len(synthetic_results),
        "elapsed_seconds": time.perf_counter() - t_start, "mode": DIME_MODE, "is_real_cache": is_real_cache,
    }
    save_results(os.path.join(OUT_DIR, "dime_v2_c1_l1_summary.json"), summary)
    print(f"Done in {summary['elapsed_seconds']:.1f}s")


if __name__ == "__main__":
    main()
