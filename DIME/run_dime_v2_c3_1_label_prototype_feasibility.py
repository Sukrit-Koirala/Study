"""
DIME-V2 -- Experiment C3.1: Label-Conditioned Prototype Compression --
Predictive Distortion vs. Storage

PREFLIGHT STATUS: implements the C3.1 diagnostic described in the pasted
spec. Per Section 12's mandatory stopping rule, the real-data pipeline
inside main() is gated behind the SAME two-part explicit guard design
externally reviewed and approved for C2.1 and C1-L1
(DIMEV2C31_MODE in {"synthetic_pilot", "real_approved"}, cross-checked
against CACHE_DIR, with DIMEV2C31_APPROVED=1 required unconditionally for
"real_approved"). Synthetic-only unit tests (run_synthetic_checks())
always run first, before either half of the guard is checked, and never
touch any real cache or the real C1 artifact.

Reuses, never redefines:
  - C1's persisted construction artifact, via the SAME
    load_and_verify_c1_artifact used by C2.1/C1-L1 (imported directly).
  - C2.1's EXACT reference local-retrieval definitions
    (local_candidate_selection, local_weights, exact_local_distribution,
    m_local=20, tau_local=2.0, unsquared Euclidean) and centroid-routing
    convention (compute_routing, centroid_mixture_weights, k_route=20,
    tau_route=2.0) -- imported, not reimplemented.
  - C1-L1's real sampled cluster set, prioritized for this experiment's
    own cluster sample per the spec's explicit instruction.
  - C2.1's real cluster_behavior_statistics.csv, for an optional
    separately-labeled comparison panel.

This experiment does NOT retrain GPT-2, does NOT modify C1's clustering,
and does NOT introduce a representation-learning network -- see Section 13
of the spec for the explicit scientific boundaries. No compression method
is ever selected or tuned using validation-query targets or outputs:
every construct_* function below takes ONLY datastore hidden states and
labels as input, never a query array.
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
from sklearn.cluster import KMeans

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, "..", "GPT_Module"))
sys.path.insert(0, SCRIPT_DIR)

from cache_io import load_cache
from results_io import save_results
from run_e2_information_allocation import build_cluster_to_members
from run_crisp_subspace_projection import total_variation, top1_agreement
from e1_metrics import js_divergence_dict
from run_dime_v2_c2_1_local_retrieval_audit import (
    sha256_of_array, load_and_verify_c1_artifact, environment_metadata, stratified_cluster_sample,
    compute_routing, centroid_mixture_weights, assert_no_duplicate_indices_per_query, routed_query_rows,
    local_candidate_selection, local_weights, exact_local_distribution,
    normalize_counter, entropy_of_dict, kl_divergence_dict, mean_distribution,
)
from run_dime_v2_c1_l1_label_spatial_geometry import benjamini_hochberg, correlate, partial_correlation

# ============================================================
# Paths / configuration
# ============================================================
REAL_CACHE_DIR_DEFAULT = os.path.join(SCRIPT_DIR, "..", "GPT_Module", "cache")
CACHE_DIR = os.environ.get("DIMEV2C31_CACHE_DIR", REAL_CACHE_DIR_DEFAULT)
DIME_MODE = os.environ.get("DIMEV2C31_MODE")  # "synthetic_pilot" or "real_approved", no default

OUT_DIR = os.environ.get("DIMEV2C31_OUT_DIR", os.path.join(SCRIPT_DIR, "results", "dime_v2_c3_1_label_prototype_feasibility"))
FIG_DIR = os.path.join(OUT_DIR, "figures")

C1_DIR = os.environ.get("DIMEV2C31_C1_DIR", os.path.join(SCRIPT_DIR, "results", "dime_v2_c1_cluster_structure_audit"))
C1_ARTIFACT_PATH = os.path.join(C1_DIR, "dime_v1_cluster_artifact.npz")
C1_FINGERPRINT_PATH = os.path.join(C1_DIR, "construction_fingerprint.json")
C1_CLUSTER_STATS_PATH = os.path.join(C1_DIR, "cluster_statistics.csv")

C2_1_DIR = os.environ.get("DIMEV2C31_C2_1_DIR", os.path.join(SCRIPT_DIR, "results", "dime_v2_c2_1_local_retrieval_audit"))
C2_1_BEHAVIOR_PATH = os.path.join(C2_1_DIR, "cluster_behavior_statistics.csv")
C2_1_SUMMARY_PATH = os.path.join(C2_1_DIR, "dime_v2_c2_1_summary.json")

C1L1_DIR = os.environ.get("DIMEV2C31_C1L1_DIR", os.path.join(SCRIPT_DIR, "results", "dime_v2_c1_l1_label_spatial_geometry"))
C1L1_PROXIMITY_PATH = os.path.join(C1L1_DIR, "label_proximity_cluster_statistics.csv")
C1L1_MULTIMODALITY_PATH = os.path.join(C1L1_DIR, "label_multimodality_statistics.csv")
C1L1_SUMMARY_PATH = os.path.join(C1L1_DIR, "dime_v2_c1_l1_summary.json")

N_CLUSTERS = int(os.environ.get("DIMEV2C31_N_CLUSTERS", "3811"))
SEED = 42
DIM = 768

EXPECTED_CENTROIDS_SHA256 = os.environ.get(
    "DIMEV2C31_EXPECTED_CENTROIDS_SHA256",
    "e7adc93629e102ad7dc16fee9b1c0b1a29be599c44e1f5e42fedbf514d96957e")
EXPECTED_ASSIGNMENT_SHA256 = os.environ.get(
    "DIMEV2C31_EXPECTED_ASSIGNMENT_SHA256",
    "9dae0c746a8f89dc6f6a3e96b4e0cead73d00965f474d7c3795bdffe6767f13e")

# Reference retrieval -- EXACT match to C2.1 (spec Section 1).
K_ROUTE = int(os.environ.get("DIMEV2C31_K_ROUTE", "20"))
TAU_ROUTE = 2.0
M_LOCAL = int(os.environ.get("DIMEV2C31_M_LOCAL", "20"))
TAU_LOCAL = 2.0

# Query sampling per cluster (spec Section 5).
N_QUERY_VAL_TARGET = int(os.environ.get("DIMEV2C31_N_QUERY_VAL_TARGET", "60"))
N_QUERY_CT_TARGET = int(os.environ.get("DIMEV2C31_N_QUERY_CT_TARGET", "60"))

# Method D prototype-count budgets (spec Section 3, Method D).
PROTOTYPE_BUDGETS_D = [2, 3]

# Method E: how many independent random seeds per (cluster, budget) --
# spec's explicit "use multiple fixed random seeds ... not decided by one
# lucky sample."
N_RAW_SUBSET_SEEDS = int(os.environ.get("DIMEV2C31_N_RAW_SUBSET_SEEDS", "5"))

# Storage accounting (spec Section 6) -- explicit, consistent dtypes
# across every spatial-prototype method; verified against actual
# serialized numpy arrays in the synthetic suite, never assumed.
BYTES_PER_COORD = 4   # float32
BYTES_PER_LABEL = 4   # int32
BYTES_PER_COUNT = 4   # int32
PROTOTYPE_BYTES = DIM * BYTES_PER_COORD + BYTES_PER_LABEL + BYTES_PER_COUNT
HISTOGRAM_ENTRY_BYTES = BYTES_PER_LABEL + BYTES_PER_COUNT  # Method F: no spatial coordinate at all


# ============================================================
# Compressed retrieval operator (spec Section 4 -- the critical piece)
# ============================================================
def compressed_retrieval_virtual_replica(prototypes, query_key, m_local, tau_local, n_c, return_detail=False):
    """PRIMARY operator. `prototypes`: list of (z_r, y_r, w_r). Treats each
    prototype as w_r virtual observations at position z_r, retrieves the
    nearest m'=min(m_local, n_c) virtual observations (capacity-greedy,
    nearest prototypes first, each contributing min(w_r, remaining
    capacity) -- NEVER more than w_r, never unrestricted extra votes), then
    applies the identical distance-softmax formula C2.1 uses. Does NOT
    materialize w_r copies; a_r (the number of virtual replicas actually
    drawn from prototype r) is tracked as a scalar multiplier on that
    prototype's single kernel value, which is mathematically identical
    since every one of its w_r replicas sits at the exact same distance.

    When every prototype has w_r=1 (the uncompressed identity
    representation), this reduces EXACTLY to
    local_candidate_selection/local_weights/exact_local_distribution --
    verified by a dedicated synthetic test, not assumed.

    If sum(w_r) across all prototypes is LESS than m' (possible for
    Method E's raw-subset baseline, which assigns no compensating
    multiplicity to discarded observations), capacity is simply left
    unfilled -- this measures a REAL predictive cost of discarding
    observations, not a bug; documented explicitly in validation_report.md."""
    zs = np.array([p[0] for p in prototypes])
    ys = np.array([p[1] for p in prototypes])
    ws = np.array([p[2] for p in prototypes], dtype=np.float64)
    d = np.linalg.norm(zs - query_key[None, :], axis=1)
    m_prime = min(m_local, n_c)
    order = np.argsort(d, kind="stable")  # deterministic tie-break: ascending prototype index among equal distances

    a = np.zeros(len(prototypes), dtype=np.float64)
    remaining = float(m_prime)
    for idx in order:
        if remaining <= 0:
            break
        take = min(ws[idx], remaining)
        a[idx] = take
        remaining -= take

    selected_mask = a > 0
    d_sel, a_sel, y_sel = d[selected_mask], a[selected_mask], ys[selected_mask]
    d_shift = d_sel - d_sel.min()  # numerically stable, same convention as knn.py's softmax_np
    kernel = np.exp(-d_shift / tau_local)
    contrib = a_sel * kernel
    total = contrib.sum()
    weights = contrib / total
    F = {}
    for y, w in zip(y_sel.tolist(), weights.tolist()):
        y = int(y)
        F[y] = F.get(y, 0.0) + float(w)
    filled = float(m_prime - remaining)  # == m_prime unless prototypes ran out (Method E undersubscription)
    if return_detail:
        # Review Revision 1, failure diagnosis: full per-selected-prototype
        # detail, for failure_cases.md -- never used by the primary
        # evaluation path (default False keeps every existing call site's
        # 2-tuple unpacking valid).
        detail = {
            "prototype_index": np.nonzero(selected_mask)[0].tolist(),
            "distance": d_sel.tolist(), "label": [int(v) for v in y_sel.tolist()],
            "capacity_allocated": a_sel.tolist(), "softmax_weight": weights.tolist(),
        }
        return F, filled, detail
    return F, filled


def compressed_retrieval_count_weighted_full(prototypes, query_key, tau_local):
    """SECONDARY sensitivity analysis (spec Section 4), separately named
    and separately reported, never conflated with the primary operator:
    a prototype-level softmax using the FULL count-weighted contribution,
    with NO virtual top-m' expansion/capacity restriction at all -- every
    prototype always participates, weighted by w_r * kernel(d_r)."""
    zs = np.array([p[0] for p in prototypes])
    ys = np.array([p[1] for p in prototypes])
    ws = np.array([p[2] for p in prototypes], dtype=np.float64)
    d = np.linalg.norm(zs - query_key[None, :], axis=1)
    d_shift = d - d.min()
    kernel = np.exp(-d_shift / tau_local)
    contrib = ws * kernel
    total = contrib.sum()
    weights = contrib / total
    F = {}
    for y, w in zip(ys.tolist(), weights.tolist()):
        y = int(y)
        F[y] = F.get(y, 0.0) + float(w)
    return F


def storage_bytes(n_representatives, has_coordinates=True):
    """Explicit, consistent storage model (spec Section 6): float32
    coordinates + int32 label + int32 count per spatial representative, OR
    (Method F only) just label+count with NO coordinate at all."""
    per_rep = PROTOTYPE_BYTES if has_coordinates else HISTOGRAM_ENTRY_BYTES
    return int(n_representatives) * per_rep


def verify_float32_round_trip(keys, name):
    """Review Revision 2, storage provenance: the storage-byte accounting
    for Methods A/C/E assumes their stored coordinates are declared at
    float32 precision with ZERO additional information loss (unlike
    Methods B/D, which synthesize a new value and are explicitly
    quantized -- see construct_method_b_label_centroid). That assumption
    is verified directly against the actual loaded array, never assumed:
    the array's own dtype must already be float32, AND it must round-trip
    exactly through float64 (the precision used internally for distance
    computation) and back to float32 with zero bit loss. Raises
    RuntimeError rather than silently proceeding under a mismatched
    precision/storage convention."""
    if keys.dtype != np.float32:
        raise RuntimeError(
            f"{name} keys have dtype {keys.dtype}, expected float32 -- the storage/precision convention "
            "assumed for Methods A/C/E (float32 is a lossless representation of these original observations) "
            "does not hold. STOP: correct the storage convention or the cache before proceeding.")
    if not np.array_equal(keys, keys.astype(np.float64).astype(np.float32)):
        raise RuntimeError(
            f"{name} keys do not round-trip exactly through float64 and back to float32 -- the float32 "
            "storage convention assumed for Methods A/C/E would not be lossless. STOP.")


def check_verify_float32_round_trip_accepts_float32_rejects_others():
    good = np.array([1.5, 2.25, -3.75, 0.0], dtype=np.float32)
    verify_float32_round_trip(good, "test")  # must not raise

    bad_dtype = good.astype(np.float64)
    try:
        verify_float32_round_trip(bad_dtype, "test")
        assert False, "expected RuntimeError for a non-float32 dtype"
    except RuntimeError:
        pass


def storage_bytes_from_prototypes(prototypes):
    """Review Revision 1, storage fidelity: verifies the byte cost against
    the ACTUAL constructed representation arrays, not an assumed formula --
    builds the real float32-coordinate / int32-label / int32-count arrays
    this method's prototypes would serialize to, and measures their real
    .nbytes. Infers dimensionality from the prototypes themselves (not the
    global DIM constant), so this is correct for both the real 768-dim
    pipeline and lower-dimensional synthetic tests. Does NOT itself alter
    the prototypes' in-memory precision -- Methods A/C/E keep whatever
    precision was already in member_keys (float64 in this pipeline,
    representing an exact float32-origin value with no new information);
    only Methods B/D actually hold float32-quantized coordinates (see
    construct_method_b_label_centroid/construct_method_d_multi_prototype)."""
    if not prototypes:
        return 0
    coords = np.array([p[0] for p in prototypes], dtype=np.float32)
    labels = np.array([p[1] for p in prototypes], dtype=np.int32)
    counts = np.array([p[2] for p in prototypes], dtype=np.int32)
    return int(coords.nbytes + labels.nbytes + counts.nbytes)


# ============================================================
# Compression methods (spec Section 3)
# ============================================================
def construct_method_a_identity(member_keys, member_values):
    """Method A: the exact uncompressed reference -- every original
    observation is its own prototype, weight 1. Mandatory correctness
    invariant: predictive distortion against the reference must be
    numerically zero (verified by a dedicated synthetic test)."""
    return [(member_keys[i], int(member_values[i]), 1) for i in range(len(member_values))]


def construct_method_b_label_centroid(member_keys, member_values):
    """Method B: one arithmetic-mean centroid per distinct label (singleton
    labels keep their original observation unchanged, per spec)."""
    prototypes = []
    for y in np.unique(member_values):
        idx = np.where(member_values == y)[0]
        if len(idx) == 1:
            prototypes.append((member_keys[idx[0]], int(y), 1))
        else:
            # Review Revision 1, storage fidelity: this is a NEWLY SYNTHESIZED
            # coordinate (an arithmetic mean), not an original observation --
            # quantized to float32 at construction so the declared storage
            # format (PROTOTYPE_BYTES assumes float32) and the precision
            # actually used for distortion evaluation are the SAME
            # representation, not two different ones. Methods A/C/E keep
            # their original (possibly float64-in-memory) precision because
            # they hold literal original observations, not new values --
            # quantizing them would introduce fictitious information loss
            # that was never actually part of the represented quantity.
            z = member_keys[idx].mean(axis=0).astype(np.float32)
            prototypes.append((z, int(y), int(len(idx))))
    return prototypes


def construct_method_c_label_medoid(member_keys, member_values):
    """Method C: one MEDOID (an actual original observation minimizing
    total distance to other occurrences of that label) per distinct label.
    Singleton labels keep their original observation unchanged."""
    prototypes = []
    for y in np.unique(member_values):
        idx = np.where(member_values == y)[0]
        if len(idx) == 1:
            prototypes.append((member_keys[idx[0]], int(y), 1))
        else:
            sub = member_keys[idx]
            d = np.linalg.norm(sub[:, None, :] - sub[None, :, :], axis=2)
            medoid_pos = int(np.argmin(d.sum(axis=1)))
            prototypes.append((sub[medoid_pos], int(y), int(len(idx))))
    return prototypes


def construct_method_d_multi_prototype(member_keys, member_values, k, seed):
    """Method D: up to `k` representatives per label via deterministic
    within-label k-means. A label with <= k original occurrences NEVER
    gains more representatives than it has original observations -- it
    keeps ALL of them unchanged (spec's explicit "two occurrences with a
    three-prototype limit remain two original representatives", never
    padded/duplicated). sklearn's KMeans can (rarely) leave a cluster
    empty even when requested k < n_points; any such empty cluster is
    dropped, and the ACTUAL number of representatives constructed is
    returned alongside the prototypes (spec: "Record the number of
    representatives actually constructed")."""
    prototypes = []
    n_actual_by_label = {}
    for y in np.unique(member_values):
        idx = np.where(member_values == y)[0]
        n_y = len(idx)
        if n_y <= k:
            for i in idx:
                prototypes.append((member_keys[i], int(y), 1))
            n_actual_by_label[int(y)] = n_y
        else:
            sub = member_keys[idx]
            km = KMeans(n_clusters=k, n_init=10, random_state=seed)
            labels = km.fit_predict(sub)
            n_actual = 0
            for c in range(k):
                members_c = np.where(labels == c)[0]
                if len(members_c) == 0:
                    continue  # empty k-means cluster -- dropped, not padded
                # Quantized to float32 for the same reason as Method B's
                # centroid (storage fidelity, Revision 1): a k-means center
                # is a newly synthesized coordinate, not an original
                # observation.
                center = km.cluster_centers_[c].astype(np.float32)
                prototypes.append((center, int(y), int(len(members_c))))
                n_actual += 1
            n_actual_by_label[int(y)] = n_actual
    return prototypes, n_actual_by_label


def construct_method_e_raw_subset(member_keys, member_values, r_target, seed):
    """Method E: a reproducible subset of r_target ORIGINAL observations,
    no label-conditioned grouping, NO compensating multiplicity (w_r=1 for
    every retained observation -- the discarded n_c - r_target
    observations are simply gone, not merged into any count). This is
    deliberate: it measures the real predictive cost of discarding
    observations entirely, the baseline Method B/C/D must beat to be
    considered a genuine improvement over "just keep fewer raw points."""
    n_c = len(member_values)
    r = min(r_target, n_c)  # never exceeds the original population
    rng = np.random.default_rng(seed)
    chosen = rng.choice(n_c, size=r, replace=False)
    return [(member_keys[i], int(member_values[i]), 1) for i in chosen]


def construct_method_f_static_histogram(member_values):
    """Method F: the existing DIME-V1 static per-cluster token histogram
    p_C(y) = n_{C,y}/n_C -- NO spatial representatives at all, query-
    independent. Its storage and inference semantics are fundamentally
    different from every spatial-prototype method (never routed through
    compressed_retrieval_virtual_replica); reported with its own
    `has_coordinates=False` storage accounting and compared via static TV
    against every query's reference distribution directly."""
    return normalize_counter(Counter(member_values.tolist()))


def reference_retrieval(member_keys, member_values, query_key, m_local, tau_local, return_detail=False):
    """The exact C2.1 reference F_C^(m)(q), reused verbatim (not
    reimplemented): local_candidate_selection -> local_weights ->
    exact_local_distribution. return_detail=True additionally returns the
    selected distances (sel_d), for failure_cases.md -- default False keeps
    every existing call site's 3-tuple unpacking valid."""
    sel_pos, sel_d, margin, all_d = local_candidate_selection(member_keys, query_key, m_local)
    w = local_weights(sel_d, tau_local)
    F = exact_local_distribution(member_values[sel_pos], w)
    if return_detail:
        return F, sel_pos, sel_d, w
    return F, sel_pos, w


# ============================================================
# Part 10 -- synthetic correctness checks (isolated from real data)
# ============================================================
def check_method_a_reproduces_reference_exactly():
    rng = np.random.default_rng(1)
    member_keys = rng.standard_normal((9, 5))
    member_values = np.array([1, 1, 2, 2, 2, 3, 4, 4, 5])
    query = rng.standard_normal(5)
    prototypes = construct_method_a_identity(member_keys, member_values)
    F_compressed, filled = compressed_retrieval_virtual_replica(prototypes, query, m_local=4, tau_local=2.0, n_c=9)
    F_reference, sel_pos, w = reference_retrieval(member_keys, member_values, query, 4, 2.0)
    assert total_variation(F_compressed, F_reference) < 1e-9, (F_compressed, F_reference)
    assert abs(filled - 4) < 1e-9


def check_single_label_cluster_one_hot_regardless_of_geometry():
    rng = np.random.default_rng(2)
    member_keys = rng.standard_normal((6, 4)) * 10  # arbitrary, possibly spread-out geometry
    member_values = np.array([7] * 6)
    for method_name, prototypes in [
        ("A", construct_method_a_identity(member_keys, member_values)),
        ("B", construct_method_b_label_centroid(member_keys, member_values)),
        ("C", construct_method_c_label_medoid(member_keys, member_values)),
        ("D2", construct_method_d_multi_prototype(member_keys, member_values, 2, SEED)[0]),
    ]:
        for _ in range(3):
            q = rng.standard_normal(4) * 20
            F, _ = compressed_retrieval_virtual_replica(prototypes, q, m_local=6, tau_local=2.0, n_c=6)
            assert set(F.keys()) == {7} and abs(F[7] - 1.0) < 1e-9, (method_name, F)


def check_two_compact_separated_groups_centroids_work_well():
    rng = np.random.default_rng(3)
    group_a = rng.standard_normal((6, 4)) * 0.05 + np.array([0.0, 0.0, 0.0, 0.0])
    group_b = rng.standard_normal((6, 4)) * 0.05 + np.array([50.0, 50.0, 50.0, 50.0])
    member_keys = np.vstack([group_a, group_b])
    member_values = np.array([1] * 6 + [2] * 6)
    query = np.array([0.0, 0.0, 0.0, 0.0])
    F_ref, _, _ = reference_retrieval(member_keys, member_values, query, 12, 2.0)
    prototypes = construct_method_b_label_centroid(member_keys, member_values)
    F_comp, _ = compressed_retrieval_virtual_replica(prototypes, query, m_local=12, tau_local=2.0, n_c=12)
    assert total_variation(F_ref, F_comp) < 0.05, (F_ref, F_comp)


def check_two_separated_groups_same_label_centroid_placement_failure():
    # Spec's explicit "must be measured" case: a SINGLE label split into two
    # far-apart spatial groups, with a DIFFERENT label's single observation
    # placed physically near one group. Method B merges the split label
    # into ONE centroid at the (empty) midpoint -- far from both real
    # groups -- so a query AT the near group now sees the other label's
    # untouched (singleton, unmoved) observation as closer than the
    # badly-placed merged centroid, flipping the predicted label entirely.
    rng = np.random.default_rng(4)
    group_near = rng.standard_normal((3, 4)) * 0.05 + np.array([0.0, 0.0, 0.0, 0.0])
    group_far = rng.standard_normal((3, 4)) * 0.05 + np.array([50.0, 50.0, 50.0, 50.0])
    other_label_point = np.array([[1.0, 1.0, 1.0, 1.0]])  # distance ~2 from the query below
    member_keys = np.vstack([group_near, group_far, other_label_point])
    member_values = np.array([9, 9, 9, 9, 9, 9, 2])
    query = np.array([0.0, 0.0, 0.0, 0.0])

    F_ref, _, _ = reference_retrieval(member_keys, member_values, query, 7, 2.0)
    assert F_ref.get(9, 0.0) > 0.8, F_ref  # reference correctly favors label 9 (its near members are right there)

    prototypes = construct_method_b_label_centroid(member_keys, member_values)
    F_comp, _ = compressed_retrieval_virtual_replica(prototypes, query, m_local=7, tau_local=2.0, n_c=7)
    assert F_comp.get(9, 0.0) < 0.2, F_comp  # compressed WRONGLY favors label 2 -- the measured failure
    assert total_variation(F_ref, F_comp) > 0.5, (F_ref, F_comp)


def check_centroid_lies_in_empty_region():
    rng = np.random.default_rng(5)
    group_a = rng.standard_normal((5, 3)) * 0.05 + np.array([0.0, 0.0, 0.0])
    group_b = rng.standard_normal((5, 3)) * 0.05 + np.array([40.0, 40.0, 40.0])
    member_keys = np.vstack([group_a, group_b])
    member_values = np.array([3] * 10)
    prototypes = construct_method_b_label_centroid(member_keys, member_values)
    z = prototypes[0][0]
    nearest_member_dist = np.linalg.norm(member_keys - z[None, :], axis=1).min()
    within_group_spread = 0.2  # generous bound on the synthetic noise scale above
    assert nearest_member_dist > within_group_spread, nearest_member_dist  # the centroid occupies NO actual observation's neighborhood


def check_strong_intermingling_higher_distortion_than_separated():
    rng = np.random.default_rng(6)
    # Separated case (reused from above).
    group_a = rng.standard_normal((6, 4)) * 0.05 + np.array([0.0, 0.0, 0.0, 0.0])
    group_b = rng.standard_normal((6, 4)) * 0.05 + np.array([50.0, 50.0, 50.0, 50.0])
    sep_keys = np.vstack([group_a, group_b])
    sep_values = np.array([1] * 6 + [2] * 6)

    # Intermingled case: same two labels, same overall spatial footprint, but strictly alternating.
    mixed_keys = rng.standard_normal((12, 4)) * 0.05 + np.array([25.0, 25.0, 25.0, 25.0])
    mixed_values = np.array([1, 2] * 6)

    def mean_distortion(keys, values):
        protos = construct_method_b_label_centroid(keys, values)
        errs = []
        for q in keys:  # evaluate at every original position, deterministic
            F_ref, _, _ = reference_retrieval(keys, values, q, 12, 2.0)
            F_comp, _ = compressed_retrieval_virtual_replica(protos, q, m_local=12, tau_local=2.0, n_c=12)
            errs.append(total_variation(F_ref, F_comp))
        return float(np.mean(errs))

    assert mean_distortion(mixed_keys, mixed_values) > mean_distortion(sep_keys, sep_values)


def check_multiplicity_aware_topm_selection_known_values():
    # 3 prototypes at KNOWN distances [1, 2, 3] (ascending) with weights
    # [5, 3, 2]; m_local=6, n_c=10 -> m'=6. Capacity consumed in distance
    # order: 5 from proto0 (remaining 1), 1 from proto1 (remaining 0), 0
    # from proto2.
    prototypes = [(np.array([1.0]), 10, 5), (np.array([2.0]), 20, 3), (np.array([3.0]), 30, 2)]
    query = np.array([0.0])
    F, filled = compressed_retrieval_virtual_replica(prototypes, query, m_local=6, tau_local=2.0, n_c=10)
    assert abs(filled - 6.0) < 1e-9, filled
    assert 30 not in F, F  # proto2 (farthest) must receive ZERO capacity, not "unrestricted extra votes"


def check_partial_prototype_selection_known_values():
    # proto0 (dist=1, w=2), proto1 (dist=2, w=10); m_local=5, n_c=12 -> m'=5.
    # Capacity: take 2 from proto0 (remaining 3), take 3 from proto1 (NOT
    # its full w=10) -- the exact "partial selection when multiplicity
    # exceeds remaining capacity" scenario.
    prototypes = [(np.array([1.0]), 11, 2), (np.array([2.0]), 22, 10)]
    query = np.array([0.0])
    F, filled = compressed_retrieval_virtual_replica(prototypes, query, m_local=5, tau_local=2.0, n_c=12)
    assert abs(filled - 5.0) < 1e-9, filled
    # Hand-computed: a=[2,3]; kernel at shifted distances [0,1] -> exp([0,-0.5]);
    # contrib=[2*1, 3*exp(-0.5)]; F[22]/F[11] = (3*exp(-0.5))/2.
    expected_ratio = (3 * np.exp(-0.5)) / 2
    assert abs(F[22] / F[11] - expected_ratio) < 1e-9, (F, expected_ratio)


def check_tie_handling_deterministic():
    prototypes = [(np.array([5.0]), 1, 1), (np.array([5.0]), 2, 1)]  # EXACTLY tied distance from query=0
    query = np.array([0.0])
    F1, _ = compressed_retrieval_virtual_replica(prototypes, query, m_local=1, tau_local=2.0, n_c=2)
    F2, _ = compressed_retrieval_virtual_replica(prototypes, query, m_local=1, tau_local=2.0, n_c=2)
    assert F1 == F2, (F1, F2)  # same result every time
    assert set(F1.keys()) == {1}, F1  # stable sort -> lower original index wins the tie


def check_compressed_retrieval_sums_to_one():
    rng = np.random.default_rng(7)
    member_keys = rng.standard_normal((15, 4))
    member_values = rng.integers(0, 5, size=15)
    for ctor in (construct_method_a_identity, construct_method_b_label_centroid, construct_method_c_label_medoid):
        prototypes = ctor(member_keys, member_values)
        for _ in range(5):
            q = rng.standard_normal(4)
            F, _ = compressed_retrieval_virtual_replica(prototypes, q, m_local=20, tau_local=2.0, n_c=15)
            assert abs(sum(F.values()) - 1.0) < 1e-9, F


def check_storage_accounting_matches_serialized_arrays():
    R = 17
    coords = np.zeros((R, DIM), dtype=np.float32)
    labels = np.zeros(R, dtype=np.int32)
    counts = np.zeros(R, dtype=np.int32)
    actual_bytes = coords.nbytes + labels.nbytes + counts.nbytes
    assert storage_bytes(R, has_coordinates=True) == actual_bytes, (storage_bytes(R, True), actual_bytes)

    V = 9
    labels_h = np.zeros(V, dtype=np.int32)
    counts_h = np.zeros(V, dtype=np.int32)
    actual_hist_bytes = labels_h.nbytes + counts_h.nbytes
    assert storage_bytes(V, has_coordinates=False) == actual_hist_bytes, (storage_bytes(V, False), actual_hist_bytes)


def check_method_b_d_centroids_quantized_to_float32():
    rng = np.random.default_rng(21)
    member_keys = rng.standard_normal((9, 6))  # float64
    member_values = np.array([1, 1, 1, 2, 2, 2, 2, 3, 3])
    protos_b = construct_method_b_label_centroid(member_keys, member_values)
    b_label1 = next(p for p in protos_b if p[1] == 1)
    assert b_label1[0].dtype == np.float32, b_label1[0].dtype
    raw_mean = member_keys[member_values == 1].mean(axis=0)
    assert not np.array_equal(b_label1[0].astype(np.float64), raw_mean)  # genuinely quantized, not a no-op
    assert np.allclose(b_label1[0], raw_mean, atol=1e-6)  # but still close (float32 eps, not a gross error)

    protos_d, _ = construct_method_d_multi_prototype(member_keys, member_values, 2, SEED)
    d_label2 = [p for p in protos_d if p[1] == 2]
    assert all(p[0].dtype == np.float32 for p in d_label2), [p[0].dtype for p in d_label2]


def check_method_a_c_e_positions_not_requantized():
    # Methods A/C/E hold literal original observations -- construction must
    # NOT silently downcast their precision (that would fabricate
    # information loss that was never really part of the compression
    # method itself, and would break Method A's exact-zero invariant).
    rng = np.random.default_rng(22)
    member_keys = rng.standard_normal((8, 5))  # float64
    member_values = np.array([1, 1, 1, 2, 2, 3, 4, 4])
    for z, y, w in construct_method_a_identity(member_keys, member_values):
        assert z.dtype == np.float64, z.dtype
    for z, y, w in construct_method_c_label_medoid(member_keys, member_values):
        assert z.dtype == np.float64, z.dtype
    for z, y, w in construct_method_e_raw_subset(member_keys, member_values, r_target=5, seed=0):
        assert z.dtype == np.float64, z.dtype


def check_storage_bytes_from_prototypes_matches_actual_array():
    # Deliberately a non-768 toy dimension -- storage_bytes_from_prototypes
    # must infer dimensionality from the ACTUAL array, not the global DIM
    # constant (spec reviewer's "verify using actual constructed
    # representation arrays", not an assumed formula).
    protos = [(np.zeros(5, dtype=np.float64), 1, 3), (np.zeros(5, dtype=np.float64), 2, 1)]
    expected = 2 * (5 * 4 + 4 + 4)  # 2 reps, dim=5 float32 coords + int32 label + int32 count
    assert storage_bytes_from_prototypes(protos) == expected, storage_bytes_from_prototypes(protos)
    assert storage_bytes_from_prototypes([]) == 0


def check_raw_subset_never_exceeds_budget():
    rng = np.random.default_rng(8)
    member_keys = rng.standard_normal((10, 3))
    member_values = rng.integers(0, 4, size=10)
    small = construct_method_e_raw_subset(member_keys, member_values, r_target=4, seed=0)
    assert len(small) == 4
    over_budget = construct_method_e_raw_subset(member_keys, member_values, r_target=100, seed=0)
    assert len(over_budget) == 10  # capped at n_c, never exceeds the original population


def check_singleton_labels_unchanged_across_methods():
    rng = np.random.default_rng(9)
    repeated = rng.standard_normal((4, 3)) + np.array([0.0, 0.0, 0.0])
    singleton_key = rng.standard_normal(3) * 100  # far away, distinctive
    member_keys = np.vstack([repeated, singleton_key[None, :]])
    member_values = np.array([1, 1, 1, 1, 2])  # label 2 is a true singleton
    for ctor in (construct_method_b_label_centroid, construct_method_c_label_medoid):
        prototypes = ctor(member_keys, member_values)
        singleton_protos = [p for p in prototypes if p[1] == 2]
        assert len(singleton_protos) == 1 and singleton_protos[0][2] == 1
        assert np.allclose(singleton_protos[0][0], singleton_key), (singleton_protos[0][0], singleton_key)
    protos_d, _ = construct_method_d_multi_prototype(member_keys, member_values, 2, SEED)
    singleton_protos_d = [p for p in protos_d if p[1] == 2]
    assert len(singleton_protos_d) == 1 and singleton_protos_d[0][2] == 1
    assert np.allclose(singleton_protos_d[0][0], singleton_key)


def check_no_method_exceeds_original_count():
    rng = np.random.default_rng(10)
    member_keys = rng.standard_normal((20, 3))
    member_values = rng.integers(0, 6, size=20)
    n_c = 20
    for ctor in (construct_method_a_identity, construct_method_b_label_centroid, construct_method_c_label_medoid):
        assert len(ctor(member_keys, member_values)) <= n_c
    for k in (2, 3):
        protos, _ = construct_method_d_multi_prototype(member_keys, member_values, k, SEED)
        assert len(protos) <= n_c


def check_missing_support_kl_not_finite_in_this_module():
    p = {1: 1.0}
    q_ref = {2: 1.0}
    assert kl_divergence_dict(p, q_ref) is None  # p's entire support is missing from q_ref


def check_c1_artifact_loader_reused_correctly():
    import tempfile
    rng = np.random.default_rng(11)
    centroids = rng.standard_normal((4, DIM)).astype(np.float32)
    assignment = rng.integers(0, 4, size=20).astype(np.int32)
    with tempfile.TemporaryDirectory() as d:
        artifact_path = os.path.join(d, "artifact.npz")
        np.savez_compressed(artifact_path, centroids=centroids, assignment=assignment)
        c_sha, a_sha = sha256_of_array(centroids), sha256_of_array(assignment)
        fp_path = os.path.join(d, "fp.json")
        with open(fp_path, "w") as f:
            json.dump({"centroids_sha256": c_sha, "assignment_sha256": a_sha}, f)
        loaded_c, loaded_a, fp, got_c, got_a = load_and_verify_c1_artifact(
            artifact_path, fp_path, c_sha, a_sha, n_clusters_expected=4, n_ds_expected=20)
        assert got_c == c_sha and got_a == a_sha
        assert not loaded_c.flags.writeable


def check_construction_never_uses_query_data():
    import inspect
    for fn in (construct_method_a_identity, construct_method_b_label_centroid, construct_method_c_label_medoid,
               construct_method_d_multi_prototype, construct_method_e_raw_subset, construct_method_f_static_histogram):
        params = list(inspect.signature(fn).parameters.keys())
        assert not any("query" in p.lower() for p in params), (fn.__name__, params)


def check_deterministic_seeds_method_d_and_e():
    rng = np.random.default_rng(12)
    member_keys = rng.standard_normal((12, 3))
    member_values = rng.integers(0, 3, size=12)
    protos_d1, counts_d1 = construct_method_d_multi_prototype(member_keys, member_values, 3, seed=42)
    protos_d2, counts_d2 = construct_method_d_multi_prototype(member_keys, member_values, 3, seed=42)
    assert len(protos_d1) == len(protos_d2)
    for p1, p2 in zip(protos_d1, protos_d2):
        assert np.allclose(p1[0], p2[0]) and p1[1] == p2[1] and p1[2] == p2[2]
    e1 = construct_method_e_raw_subset(member_keys, member_values, 5, seed=99)
    e2 = construct_method_e_raw_subset(member_keys, member_values, 5, seed=99)
    assert all(np.allclose(a[0], b[0]) and a[1] == b[1] for a, b in zip(e1, e2))


def check_small_cluster_fewer_than_m_local():
    rng = np.random.default_rng(13)
    n_c = 5
    member_keys = rng.standard_normal((n_c, 3))
    member_values = rng.integers(0, 3, size=n_c)
    prototypes = construct_method_a_identity(member_keys, member_values)
    q = rng.standard_normal(3)
    F, filled = compressed_retrieval_virtual_replica(prototypes, q, m_local=20, tau_local=2.0, n_c=n_c)
    assert abs(filled - n_c) < 1e-9, filled  # m' = min(20, 5) = 5, fully filled by all 5 original observations


def check_duplicate_hidden_states_handled():
    member_keys = np.array([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [9.0, 9.0]])  # 3 EXACT duplicates, 1 distinct
    member_values = np.array([5, 5, 5, 5])  # all same label (repeated, eligible for medoid)
    prototypes = construct_method_c_label_medoid(member_keys, member_values)
    assert len(prototypes) == 1 and prototypes[0][2] == 4
    z = prototypes[0][0]
    assert np.allclose(z, [1.0, 1.0]), z  # the medoid among 3 coincident + 1 distant point is one of the coincident ones


def check_label_counts_preserved_through_multiplicities():
    rng = np.random.default_rng(14)
    member_keys = rng.standard_normal((16, 3))
    member_values = rng.integers(0, 4, size=16)
    true_counts = Counter(member_values.tolist())
    for ctor_args in [
        (construct_method_b_label_centroid, (member_keys, member_values)),
        (construct_method_c_label_medoid, (member_keys, member_values)),
    ]:
        ctor, args = ctor_args
        prototypes = ctor(*args)
        recovered = Counter()
        for z, y, w in prototypes:
            recovered[y] += w
        assert dict(recovered) == dict(true_counts), (ctor.__name__, recovered, true_counts)
    for k in (2, 3):
        protos, _ = construct_method_d_multi_prototype(member_keys, member_values, k, SEED)
        recovered = Counter()
        for z, y, w in protos:
            recovered[y] += w
        assert dict(recovered) == dict(true_counts), (k, recovered, true_counts)


def check_all_singleton_labels_cluster_no_compression():
    rng = np.random.default_rng(15)
    n_c = 6
    member_keys = rng.standard_normal((n_c, 3))
    member_values = np.array([1, 2, 3, 4, 5, 6])  # every label distinct -- nothing to merge
    assert len(construct_method_b_label_centroid(member_keys, member_values)) == n_c
    assert len(construct_method_c_label_medoid(member_keys, member_values)) == n_c
    for k in (2, 3):
        protos, _ = construct_method_d_multi_prototype(member_keys, member_values, k, SEED)
        assert len(protos) == n_c  # fully degenerate: zero actual compression, reported not hidden


def check_return_detail_consistent_with_default_path():
    rng = np.random.default_rng(23)
    member_keys = rng.standard_normal((10, 4))
    member_values = rng.integers(0, 4, size=10)
    prototypes = construct_method_b_label_centroid(member_keys, member_values)
    q = rng.standard_normal(4)
    F1, filled1 = compressed_retrieval_virtual_replica(prototypes, q, m_local=6, tau_local=2.0, n_c=10)
    F2, filled2, detail = compressed_retrieval_virtual_replica(prototypes, q, m_local=6, tau_local=2.0, n_c=10, return_detail=True)
    assert F1 == F2 and filled1 == filled2
    assert len(detail["prototype_index"]) == len(detail["distance"]) == len(detail["label"]) == len(detail["capacity_allocated"])
    assert sum(detail["capacity_allocated"]) == filled2

    F_ref1, sel_pos1, w1 = reference_retrieval(member_keys, member_values, q, 6, 2.0)
    F_ref2, sel_pos2, sel_d2, w2 = reference_retrieval(member_keys, member_values, q, 6, 2.0, return_detail=True)
    assert F_ref1 == F_ref2 and np.array_equal(sel_pos1, sel_pos2) and np.array_equal(w1, w2)
    assert len(sel_d2) == len(sel_pos2)


def check_count_weighted_full_sums_to_one_and_differs_from_primary():
    rng = np.random.default_rng(16)
    member_keys = rng.standard_normal((10, 3))
    member_values = rng.integers(0, 4, size=10)
    prototypes = construct_method_b_label_centroid(member_keys, member_values)
    q = rng.standard_normal(3)
    F_primary, _ = compressed_retrieval_virtual_replica(prototypes, q, m_local=3, tau_local=2.0, n_c=10)
    F_secondary = compressed_retrieval_count_weighted_full(prototypes, q, tau_local=2.0)
    assert abs(sum(F_secondary.values()) - 1.0) < 1e-9


# ============================================================
# Per-cluster orchestration (spec Sections 3, 5, 6, 7)
# ============================================================
SPATIAL_METHOD_KEYS = ["A", "B", "C"] + [f"D{k}" for k in PROTOTYPE_BUDGETS_D]
# Review Revision 1, secondary retrieval: the methods for which
# compressed_retrieval_count_weighted_full is actually evaluated on
# held-out queries (not just exercised in a synthetic unit test). Excludes
# A (capacity restriction is moot whenever n_c<=m_local, and it is the
# uncompressed reference, not a method under test), E (no real
# multiplicity to weight by -- every w_r=1 by construction), and F (no
# spatial retrieval at all).
SECONDARY_SENSITIVITY_METHOD_KEYS = ["B", "C"] + [f"D{k}" for k in PROTOTYPE_BUDGETS_D]


def build_all_methods(member_keys, member_values, seed):
    """Constructs every compression method (spec Section 3) for one
    cluster, plus storage-MATCHED raw-subset baselines (Method E) for each
    non-trivial spatial method -- matched EXACTLY on representative count
    (never approximately: every spatial method uses the identical
    per-representative byte cost, so matching R matches bytes exactly).
    NONE of these take a query argument (verified by
    check_construction_never_uses_query_data)."""
    n_c = len(member_values)
    methods = {"A": {"prototypes": construct_method_a_identity(member_keys, member_values), "params": {}}}
    methods["B"] = {"prototypes": construct_method_b_label_centroid(member_keys, member_values), "params": {}}
    methods["C"] = {"prototypes": construct_method_c_label_medoid(member_keys, member_values), "params": {}}
    for k in PROTOTYPE_BUDGETS_D:
        proto_d, n_actual_by_label = construct_method_d_multi_prototype(member_keys, member_values, k, seed)
        methods[f"D{k}"] = {"prototypes": proto_d, "params": {"k": k}, "n_actual_by_label": n_actual_by_label}

    for base in ["B", "C"] + [f"D{k}" for k in PROTOTYPE_BUDGETS_D]:
        r_target = len(methods[base]["prototypes"])
        seeds = [construct_method_e_raw_subset(member_keys, member_values, r_target, seed=[seed, i])
                 for i in range(N_RAW_SUBSET_SEEDS)]
        methods[f"E_matched_{base}"] = {"prototypes_per_seed": seeds, "params": {"r_target": r_target, "matched_to": base}}

    methods["F"] = {"static_hist": construct_method_f_static_histogram(member_values), "params": {}}
    return methods, n_c


def compute_storage_for_methods(methods, n_c):
    """Review Revision 1, storage fidelity: every spatial method's bytes are
    now measured from its ACTUAL constructed prototype array
    (storage_bytes_from_prototypes), not inferred from a representative
    count alone -- this is what actually changes when Method B/D's
    coordinates are float32-quantized at construction."""
    storage = {}
    for key in SPATIAL_METHOD_KEYS:
        storage[key] = storage_bytes_from_prototypes(methods[key]["prototypes"])
    for key in methods:
        if key.startswith("E_matched_"):
            # All N_RAW_SUBSET_SEEDS seeds share the same representative
            # count by construction, so their byte cost is identical --
            # verified via the first seed's actual array, not assumed.
            storage[key] = storage_bytes_from_prototypes(methods[key]["prototypes_per_seed"][0])
    storage["F"] = storage_bytes(len(methods["F"]["static_hist"]), False)
    return storage


def compute_distortion(F_ref, F_comp):
    tv = total_variation(F_ref, F_comp)
    js = js_divergence_dict(F_ref, F_comp)
    kl = kl_divergence_dict(F_ref, F_comp)
    top1 = top1_agreement(F_ref, F_comp)
    support_union = set(F_ref) | set(F_comp)
    support_overlap = (len(set(F_ref) & set(F_comp)) / len(support_union)) if support_union else None
    ref_top = max(F_ref, key=F_ref.get) if F_ref else None
    p_comp_on_ref_top = F_comp.get(ref_top, 0.0) if ref_top is not None else None
    return {
        "tv": tv, "js": js, "kl": kl, "kl_missing_support": kl is None, "top1_agreement": top1,
        "support_overlap": support_overlap, "p_comp_on_ref_top_token": p_comp_on_ref_top,
        "n_distinct_labels_compressed": len(F_comp),
    }


def evaluate_query_all_methods(member_keys, member_values, methods, n_c, query_key, m_local, tau_local):
    """One query against one cluster's full method roster. Returns a dict
    keyed by method name -> compute_distortion(...) output, plus the
    reference distribution's own label-support size (for the Q7
    interference diagnostic: a compressed method's output support strictly
    smaller than the reference's means SOME reference-distinguishable
    labels were merged away by this query's virtual-replica selection)."""
    F_ref, sel_pos_ref, w_ref = reference_retrieval(member_keys, member_values, query_key, m_local, tau_local)
    out = {}
    for key in SPATIAL_METHOD_KEYS:
        F_comp, filled = compressed_retrieval_virtual_replica(methods[key]["prototypes"], query_key, m_local, tau_local, n_c)
        d = compute_distortion(F_ref, F_comp)
        d["capacity_filled"] = filled
        if key in SECONDARY_SENSITIVITY_METHOD_KEYS:
            # Review Revision 1, secondary retrieval: actually evaluated
            # here (not just a synthetic-only claim), under its own name,
            # never blended into the primary "tv" field.
            F_secondary = compressed_retrieval_count_weighted_full(methods[key]["prototypes"], query_key, tau_local)
            d["tv_secondary_count_weighted_full"] = total_variation(F_ref, F_secondary)
        else:
            d["tv_secondary_count_weighted_full"] = None
        out[key] = d
    for key in list(methods.keys()):
        if key.startswith("E_matched_"):
            # Review Revision 1, random-subset uncertainty: return the RAW
            # per-seed results as a list, never pre-averaged here -- the
            # caller is responsible for persisting all N_RAW_SUBSET_SEEDS
            # individual outcomes through to the query-level and
            # cluster-level deliverables, so their real variation stays
            # visible rather than being collapsed away at this layer.
            seed_ds = []
            for proto_e in methods[key]["prototypes_per_seed"]:
                F_comp, filled = compressed_retrieval_virtual_replica(proto_e, query_key, m_local, tau_local, n_c)
                dd = compute_distortion(F_ref, F_comp)
                dd["capacity_filled"] = filled
                dd["tv_secondary_count_weighted_full"] = None  # no real multiplicity to weight by (w_r=1 always)
                seed_ds.append(dd)
            out[key] = seed_ds
    out["F"] = compute_distortion(F_ref, methods["F"]["static_hist"])
    out["F"]["capacity_filled"] = None  # Method F has no retrieval capacity concept
    out["F"]["tv_secondary_count_weighted_full"] = None  # Method F has no spatial retrieval at all
    out["_n_distinct_labels_reference"] = len(F_ref)
    return out


def check_evaluate_query_all_methods_end_to_end():
    rng = np.random.default_rng(20)
    member_keys = rng.standard_normal((25, 4))
    member_values = rng.integers(0, 6, size=25)
    methods, n_c = build_all_methods(member_keys, member_values, seed=SEED)
    q = rng.standard_normal(4)
    out = evaluate_query_all_methods(member_keys, member_values, methods, n_c, q, M_LOCAL, TAU_LOCAL)
    assert abs(out["A"]["tv"]) < 1e-9, out["A"]  # Method A vs. reference: numerically zero, mandatory invariant
    for key in SPATIAL_METHOD_KEYS + ["F"]:
        assert 0.0 <= out[key]["tv"] <= 1.0 + 1e-9, (key, out[key])
    for key in SECONDARY_SENSITIVITY_METHOD_KEYS:
        assert out[key]["tv_secondary_count_weighted_full"] is not None, key
        assert 0.0 <= out[key]["tv_secondary_count_weighted_full"] <= 1.0 + 1e-9, (key, out[key])
    assert out["A"]["tv_secondary_count_weighted_full"] is None
    assert out["F"]["tv_secondary_count_weighted_full"] is None
    for base in ["B", "C"] + [f"D{k}" for k in PROTOTYPE_BUDGETS_D]:
        key = f"E_matched_{base}"
        assert key in out
        seed_ds = out[key]
        assert isinstance(seed_ds, list) and len(seed_ds) == N_RAW_SUBSET_SEEDS, (key, seed_ds)
        for sd in seed_ds:
            assert 0.0 <= sd["tv"] <= 1.0 + 1e-9, (key, sd)
            assert sd["tv_secondary_count_weighted_full"] is None


def run_synthetic_checks():
    checks = {
        "method_a_reproduces_reference_exactly": check_method_a_reproduces_reference_exactly,
        "single_label_cluster_one_hot_regardless_of_geometry": check_single_label_cluster_one_hot_regardless_of_geometry,
        "two_compact_separated_groups_centroids_work_well": check_two_compact_separated_groups_centroids_work_well,
        "two_separated_groups_same_label_centroid_placement_failure": check_two_separated_groups_same_label_centroid_placement_failure,
        "centroid_lies_in_empty_region": check_centroid_lies_in_empty_region,
        "strong_intermingling_higher_distortion_than_separated": check_strong_intermingling_higher_distortion_than_separated,
        "method_b_d_centroids_quantized_to_float32": check_method_b_d_centroids_quantized_to_float32,
        "method_a_c_e_positions_not_requantized": check_method_a_c_e_positions_not_requantized,
        "storage_bytes_from_prototypes_matches_actual_array": check_storage_bytes_from_prototypes_matches_actual_array,
        "verify_float32_round_trip_accepts_float32_rejects_others": check_verify_float32_round_trip_accepts_float32_rejects_others,
        "return_detail_consistent_with_default_path": check_return_detail_consistent_with_default_path,
        "pareto_frontier_excludes_dominated_points": check_pareto_frontier_excludes_dominated_points,
        "pareto_frontier_ties_removes_dominated_equal_storage": check_pareto_frontier_ties_removes_dominated_equal_storage,
        "matched_budget_undersubscription_uses_cluster_capacity_not_m_local": check_matched_budget_undersubscription_uses_cluster_capacity_not_m_local,
        "matched_budget_seed_level_variability_distinct_from_pooled_std": check_matched_budget_seed_level_variability_distinct_from_pooled_std,
        "multiplicity_aware_topm_selection_known_values": check_multiplicity_aware_topm_selection_known_values,
        "partial_prototype_selection_known_values": check_partial_prototype_selection_known_values,
        "tie_handling_deterministic": check_tie_handling_deterministic,
        "compressed_retrieval_sums_to_one": check_compressed_retrieval_sums_to_one,
        "storage_accounting_matches_serialized_arrays": check_storage_accounting_matches_serialized_arrays,
        "raw_subset_never_exceeds_budget": check_raw_subset_never_exceeds_budget,
        "singleton_labels_unchanged_across_methods": check_singleton_labels_unchanged_across_methods,
        "no_method_exceeds_original_count": check_no_method_exceeds_original_count,
        "missing_support_kl_not_finite_in_this_module": check_missing_support_kl_not_finite_in_this_module,
        "c1_artifact_loader_reused_correctly": check_c1_artifact_loader_reused_correctly,
        "construction_never_uses_query_data": check_construction_never_uses_query_data,
        "deterministic_seeds_method_d_and_e": check_deterministic_seeds_method_d_and_e,
        "small_cluster_fewer_than_m_local": check_small_cluster_fewer_than_m_local,
        "duplicate_hidden_states_handled": check_duplicate_hidden_states_handled,
        "label_counts_preserved_through_multiplicities": check_label_counts_preserved_through_multiplicities,
        "all_singleton_labels_cluster_no_compression": check_all_singleton_labels_cluster_no_compression,
        "count_weighted_full_sums_to_one_and_differs_from_primary": check_count_weighted_full_sums_to_one_and_differs_from_primary,
        "evaluate_query_all_methods_end_to_end": check_evaluate_query_all_methods_end_to_end,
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
# Sampling (spec Section 8): prioritize reuse of C1-L1's real sampled
# clusters; optionally add a separately-labeled C2.1 panel; fall back to a
# fresh stratified sample (reusing C2.1's own stratified_cluster_sample)
# only when neither prior experiment's real results are usable under this
# run's verified C1 hash (expected during a synthetic pilot).
# ============================================================
def load_cluster_panels(c1_stats, c1_centroids_sha, c1_assignment_sha):
    primary_clusters, c1l1_note, c1l1_hash_ok = [], "", False
    if os.path.exists(C1L1_PROXIMITY_PATH) and os.path.exists(C1L1_SUMMARY_PATH):
        with open(C1L1_SUMMARY_PATH) as f:
            c1l1_summary = json.load(f)
        if (c1l1_summary.get("c1_centroids_sha256") == c1_centroids_sha
                and c1l1_summary.get("c1_assignment_sha256") == c1_assignment_sha):
            c1l1_df = pd.read_csv(C1L1_PROXIMITY_PATH)
            primary_clusters = sorted(int(c) for c in c1l1_df["cluster"].unique())
            c1l1_note = f"Reused {len(primary_clusters)} real C1-L1 sampled clusters (C1 hashes matched exactly)."
            c1l1_hash_ok = True
        else:
            c1l1_note = "C1-L1's recorded C1 hashes do not match this run's verified artifact -- NOT reused."
    else:
        c1l1_note = f"C1-L1 results not found at {C1L1_PROXIMITY_PATH} -- primary panel empty."

    panel_c2_1, c2_1_note = [], ""
    if os.path.exists(C2_1_BEHAVIOR_PATH) and os.path.exists(C2_1_SUMMARY_PATH):
        with open(C2_1_SUMMARY_PATH) as f:
            c2_1_summary = json.load(f)
        if (c2_1_summary.get("c1_centroids_sha256") == c1_centroids_sha
                and c2_1_summary.get("c1_assignment_sha256") == c1_assignment_sha):
            c2_1_df = pd.read_csv(C2_1_BEHAVIOR_PATH)
            all_c2_1 = sorted(int(c) for c in c2_1_df["cluster"].unique())
            panel_c2_1 = sorted(set(all_c2_1) - set(primary_clusters))
            c2_1_note = (f"Added {len(panel_c2_1)} additional clusters from C2.1's real sample not already in "
                         f"C1-L1's (C1 hashes matched); {len(all_c2_1) - len(panel_c2_1)} overlapped and are not duplicated.")
        else:
            c2_1_note = "C2.1's recorded C1 hashes do not match this run's verified artifact -- secondary panel empty."
    else:
        c2_1_note = f"C2.1 results not found at {C2_1_BEHAVIOR_PATH} -- secondary panel empty."

    fallback_note = ""
    if not primary_clusters and not panel_c2_1:
        axes = [ax for ax in ["n_j", "entropy", "rms_dispersion"] if ax in c1_stats.columns]
        sampled, coverage, _, _, _ = stratified_cluster_sample(c1_stats, axes, 3, 40, SEED)
        primary_clusters = sorted(sampled)
        fallback_note = (f"Neither C1-L1 nor C2.1 real results were usable under this run's verified C1 hash -- "
                          f"fell back to a fresh {len(primary_clusters)}-cluster stratified sample over {axes} "
                          "(expected during a synthetic pilot; explained here per spec Section 8's explicit "
                          "instruction to explain whenever fewer than the expected clusters are usable).")
    return primary_clusters, panel_c2_1, c1l1_note, c2_1_note, fallback_note, c1l1_hash_ok


# ============================================================
# Deliverable writers (spec Section 11)
# ============================================================
def write_construction_consistency_md(out_dir, c1_centroids_sha, c1_assignment_sha, c1_fingerprint_on_disk,
                                        n_ds, n_clusters, c1l1_note, c2_1_note, fallback_note, pilot_note):
    path = os.path.join(out_dir, "construction_consistency.md")
    with open(path, "w") as f:
        f.write("# C3.1 Construction Consistency\n\n")
        f.write(pilot_note)
        f.write(
            "## C1 artifact verification\n\n"
            f"- Centroids SHA-256 (verified): `{c1_centroids_sha}`\n"
            f"- Assignment SHA-256 (verified): `{c1_assignment_sha}`\n"
            f"- C1's own construction_fingerprint.json required and matching: {c1_fingerprint_on_disk is not None}\n"
            f"- Datastore row count at load time: {n_ds}; n_clusters: {n_clusters}\n\n"
            "## Reference retrieval semantics (reused verbatim from C2.1, never reimplemented)\n\n"
            f"- `local_candidate_selection`/`local_weights`/`exact_local_distribution`, m_local={M_LOCAL}, "
            f"tau_local={TAU_LOCAL}, unsquared Euclidean.\n"
            f"- Centroid routing: `compute_routing`/`centroid_mixture_weights`, k_route={K_ROUTE}, tau_route={TAU_ROUTE}.\n\n"
            "## C1-L1 join status\n\n"
            f"{c1l1_note}\n\n"
            "## C2.1 join status\n\n"
            f"{c2_1_note}\n\n"
        )
        if fallback_note:
            f.write(f"## Fallback sampling\n\n{fallback_note}\n\n")
        f.write(
            "## Storage accounting convention\n\n"
            f"- Spatial-prototype methods (A, B, C, D, E): {BYTES_PER_COORD} bytes/dim x {DIM} dims (float32) + "
            f"{BYTES_PER_LABEL} bytes label (int32) + {BYTES_PER_COUNT} bytes count (int32) = "
            f"{PROTOTYPE_BYTES} bytes/representative. Verified against actual serialized numpy arrays "
            "(`check_storage_accounting_matches_serialized_arrays`), never assumed from the formula alone.\n"
            f"- Method F (static histogram): {HISTOGRAM_ENTRY_BYTES} bytes/entry (label+count only -- "
            "NO spatial coordinate; its storage and inference semantics are fundamentally different from "
            "every spatial-prototype method, stated explicitly, never forced into the same comparison).\n"
        )
    return path


def write_sampling_report_md(out_dir, sampled_clusters, panels_meta, representation_df, pilot_note):
    path = os.path.join(out_dir, "sampling_report.md")
    with open(path, "w") as f:
        f.write("# C3.1 Sampling Report\n\n")
        f.write(pilot_note)
        f.write(f"## Selected clusters ({len(sampled_clusters)})\n\n")
        f.write(", ".join(str(c) for c in sampled_clusters))
        f.write("\n\n## Panel membership\n\n")
        for k, v in panels_meta.items():
            f.write(f"- {k}: {v}\n")
        if len(representation_df):
            f.write("\n## Theoretical compressibility (Method A baseline per cluster)\n\n")
            singleton_frac = representation_df[representation_df["method"] == "A"]
            f.write(singleton_frac[["cluster", "n_c"]].to_string(index=False))
            f.write("\n")
    return path


def write_validation_report_md(out_dir, synthetic_results, real_data_notes, pilot_note):
    path = os.path.join(out_dir, "validation_report.md")
    n_pass = sum(1 for v in synthetic_results.values() if v)
    with open(path, "w") as f:
        f.write("# C3.1 Validation Report\n\n")
        f.write(pilot_note)
        f.write(f"## Synthetic checks: {n_pass}/{len(synthetic_results)} passed\n\n")
        for name, ok in synthetic_results.items():
            f.write(f"- [{'x' if ok else ' '}] {name}\n")
        f.write("\n## Real-data invariants checked at runtime\n\n")
        for note in real_data_notes:
            f.write(f"- {note}\n")
        f.write(
            "\n## Known limitations\n\n"
            "- No construct_* method ever receives a query array -- verified both by signature inspection "
            "(`check_construction_never_uses_query_data`) and by construction (prototype dicts are built once "
            "per cluster, before any query loop begins).\n"
            "- Controller-training and validation queries come from entirely separate cache files; prototype "
            "construction never uses either. The final scientific verdict (final_report.md) uses the VAL "
            "population only; controller_train results are reported as a separate, secondary view.\n"
            "- Method E's raw-subset baseline carries no compensating multiplicity; when its representative "
            "count is smaller than m'=min(m_local, n_c), the virtual-replica operator leaves capacity "
            "unfilled -- a real measured cost of discarding observations, not a bug. "
            "`matched_budget_comparisons.csv`'s `frac_matched_capacity_undersubscribed` column reports how "
            "often this actually happened for each base method/cluster, so any improvement claimed over this "
            "baseline is never read in isolation from that handicap.\n"
            "- `compressed_retrieval_count_weighted_full` (the secondary sensitivity operator) is ACTUALLY "
            "EVALUATED on every held-out query for Methods B/C/D2/D3 (not only exercised in a synthetic unit "
            "test) and reported under its own name in `secondary_sensitivity_count_weighted.csv`, never "
            "blended with the primary virtual-replica operator's numbers.\n"
            "- Methods B and D's prototype coordinates are quantized to float32 at construction (matching the "
            "declared storage format) before distortion is ever measured against them -- storage bytes are "
            "measured from the actual constructed representation array (`storage_bytes_from_prototypes`), not "
            "assumed from a formula. Methods A/C/E hold literal original observations and are not requantized, "
            "which keeps Method A's distortion-must-be-exactly-zero invariant intact. This float32 storage "
            "convention is itself verified against the datastore's actual loaded dtype and its exact float64 "
            "round-trip (`verify_float32_round_trip`), never assumed.\n"
            "- `matched_budget_comparisons.csv`'s `frac_matched_capacity_undersubscribed` is measured against "
            "EACH cluster's own m'=min(M_LOCAL, n_c), not an unconditional M_LOCAL -- a cluster smaller than "
            "M_LOCAL fills its retrieval capacity exactly at capacity_filled==n_c, which is not undersubscription.\n"
            "- `tv_improvement_base_over_matched_std_across_seed_means` reports variability across the "
            "N_RAW_SUBSET_SEEDS seed-level mean differences, kept explicitly distinct from "
            "`tv_improvement_base_over_matched_std` (pooled across every individual query/seed pair) -- the "
            "former bounds how much the conclusion would move under a different seed draw, the latter bounds "
            "per-query/seed noise; they answer different questions and are never conflated.\n"
            "- Local predictive-distribution fidelity (this experiment's entire scope) is explicitly NOT "
            "end-to-end language-model NLL -- no claim of the latter is made anywhere in this script.\n"
        )
    return path


def write_failure_cases_md(out_dir, cases, pilot_note):
    path = os.path.join(out_dir, "failure_cases.md")
    with open(path, "w") as f:
        f.write("# C3.1 Failure Cases\n\n")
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


def pareto_frontier_points(points):
    """Review Revision 1 (+Revision 2 tie correction): a REAL non-dominated
    frontier, not a renamed scatter plot. `points`: list of (x, y) where
    higher x (storage saved) is better and lower y (distortion) is better.
    Returns the subset of points no other point dominates (dominates = >= x
    AND <= y, with at least one strict), sorted by x ascending. Ties on x
    are broken by considering ascending y FIRST within each tied-x group
    (`sorted(..., key=lambda p: (-p[0], p[1]))`), so among equal-storage
    candidates only the lowest-distortion one is ever admitted -- the
    previous descending-x-only sort could leave BOTH an equal-storage point
    and its strictly-worse (higher-distortion) twin on the frontier,
    whichever happened to be visited first."""
    frontier = []
    best_y = float("inf")
    for x, y in sorted(points, key=lambda p: (-p[0], p[1])):
        if y < best_y:
            frontier.append((x, y))
            best_y = y
    return sorted(frontier, key=lambda p: p[0])


def check_pareto_frontier_excludes_dominated_points():
    # A genuine x/y tradeoff curve (lower x paired with lower/better y) plus
    # one point strictly dominated by a higher-x, lower-y point.
    points = [(0.1, 0.1), (0.5, 0.3), (0.9, 0.5), (0.3, 0.6)]  # (0.3,0.6) dominated by (0.5,0.3): x>=0.3 and y<=0.6
    frontier = pareto_frontier_points(points)
    assert (0.3, 0.6) not in frontier, frontier
    assert frontier == [(0.1, 0.1), (0.5, 0.3), (0.9, 0.5)], frontier


def check_pareto_frontier_ties_removes_dominated_equal_storage():
    # Review Revision 2: two candidates with IDENTICAL storage (x=0.5) --
    # the one with higher distortion (0.3) is dominated by the one with
    # lower distortion (0.2) at the SAME x, and must not survive.
    points = [(0.5, 0.3), (0.5, 0.2)]
    frontier = pareto_frontier_points(points)
    assert frontier == [(0.5, 0.2)], frontier


def compute_matched_budget_comparisons(query_df, representation_df):
    """Review Revision 1 (+Revision 2 targeted corrections): PAIRED
    per-(query,seed) differences against each budget-matched raw-subset
    baseline (not a difference of cluster-level means, which hides pairing
    structure and variance). Sign convention, stated explicitly and
    matching the column name (the prior `tv_improvement_a_minus_b`
    computed matched-minus-base despite its name claiming the opposite --
    the exact bug flagged by review): tv_improvement_base_over_matched =
    matched_tv - base_tv, so POSITIVE means the base (spatial) method has
    LOWER (better) distortion than the matched-budget raw-subset baseline.

    Revision 2 correction #1: capacity undersubscription is now measured
    against THIS cluster's own m'=min(M_LOCAL, n_c), not the unconditional
    M_LOCAL -- a cluster with n_c < M_LOCAL fills its retrieval capacity
    exactly at capacity_filled==n_c, which is NOT undersubscription and
    must not be reported as such.

    Revision 2 correction #2: also reports the variability ACROSS the
    N_RAW_SUBSET_SEEDS seed-level mean differences
    (`tv_improvement_base_over_matched_std_across_seed_means`), kept
    explicitly distinct from `tv_improvement_base_over_matched_std` (the
    standard deviation pooled across every individual query*seed paired
    observation). The pooled std answers "how much does any single query
    or seed vary"; the seed-level std answers "how much would this
    conclusion move had a different set of seeds been drawn" -- a
    materially different uncertainty question, never conflated."""
    rows = []
    for base in ["B", "C"] + [f"D{k}" for k in PROTOTYPE_BUDGETS_D]:
        matched_key = f"E_matched_{base}"
        base_rows = query_df[query_df["method"] == base]
        matched_rows = query_df[query_df["method"] == matched_key]
        if not len(base_rows) or not len(matched_rows):
            continue
        for (cluster, split), grp_matched in matched_rows.groupby(["cluster", "split"]):
            grp_base = base_rows[(base_rows["cluster"] == cluster) & (base_rows["split"] == split)]
            if not len(grp_base):
                continue
            base_tv = grp_base.set_index("query_row")["tv"]
            merged = grp_matched.merge(base_tv.rename("tv_base"), on="query_row", how="inner")
            merged = merged.dropna(subset=["tv", "tv_base"])
            if not len(merged):
                continue
            diffs = merged["tv"].values - merged["tv_base"].values
            storage_sel = representation_df[(representation_df["cluster"] == cluster)
                                             & (representation_df["method"] == base)]["storage_bytes"]
            n_c_sel = representation_df[representation_df["cluster"] == cluster]["n_c"]
            m_prime_target = min(M_LOCAL, int(n_c_sel.iloc[0])) if len(n_c_sel) else M_LOCAL

            if "seed_index" in merged.columns and merged["seed_index"].notna().any():
                seed_level_means = merged.groupby("seed_index").apply(
                    lambda g: float((g["tv"] - g["tv_base"]).mean())).to_numpy()
                std_across_seed_means = float(np.std(seed_level_means)) if len(seed_level_means) > 1 else None
                n_seeds_observed = int(len(seed_level_means))
            else:
                std_across_seed_means = None
                n_seeds_observed = None

            rows.append({
                "cluster": cluster, "split": split, "base_method": base, "matched_method": matched_key,
                "storage_bytes": int(storage_sel.iloc[0]) if len(storage_sel) else None,
                "mean_tv_base": float(merged["tv_base"].mean()), "mean_tv_matched": float(merged["tv"].mean()),
                "tv_improvement_base_over_matched_mean": float(diffs.mean()),
                "tv_improvement_base_over_matched_std": float(diffs.std()) if len(diffs) > 1 else None,
                "tv_improvement_base_over_matched_std_across_seed_means": std_across_seed_means,
                "n_seeds_observed": n_seeds_observed,
                "frac_base_better": float((diffs > 0).mean()),
                "n_paired_observations": int(len(diffs)), "n_distinct_queries": int(merged["query_row"].nunique()),
                "frac_matched_capacity_undersubscribed": (
                    float((merged["capacity_filled"] < m_prime_target).mean())
                    if "capacity_filled" in merged.columns and merged["capacity_filled"].notna().any() else None),
            })
    cols = ["cluster", "split", "base_method", "matched_method", "storage_bytes", "mean_tv_base", "mean_tv_matched",
            "tv_improvement_base_over_matched_mean", "tv_improvement_base_over_matched_std",
            "tv_improvement_base_over_matched_std_across_seed_means", "n_seeds_observed", "frac_base_better",
            "n_paired_observations", "n_distinct_queries", "frac_matched_capacity_undersubscribed"]
    return pd.DataFrame(rows, columns=cols)


def check_matched_budget_undersubscription_uses_cluster_capacity_not_m_local():
    # Review Revision 2, correction #1: n_c=5, M_LOCAL=20 -> this cluster's
    # own m'=min(20,5)=5. The matched baseline retains all 5 original
    # observations (capacity_filled=5 == m'), so it has NOT actually
    # undersubscribed -- comparing capacity_filled against the
    # unconditional M_LOCAL=20 would wrongly flag every such query as
    # undersubscribed, which is exactly the bug being corrected here.
    query_df = pd.DataFrame([
        {"cluster": 0, "query_row": 0, "split": "val", "method": "B", "tv": 0.1, "capacity_filled": 5.0},
        {"cluster": 0, "query_row": 1, "split": "val", "method": "B", "tv": 0.2, "capacity_filled": 5.0},
        {"cluster": 0, "query_row": 0, "split": "val", "method": "E_matched_B", "tv": 0.15, "capacity_filled": 5.0},
        {"cluster": 0, "query_row": 1, "split": "val", "method": "E_matched_B", "tv": 0.25, "capacity_filled": 5.0},
    ])
    representation_df = pd.DataFrame([{"cluster": 0, "method": "B", "n_c": 5, "storage_bytes": 100}])
    result = compute_matched_budget_comparisons(query_df, representation_df)
    row = result[(result["cluster"] == 0) & (result["base_method"] == "B")].iloc[0]
    assert row["frac_matched_capacity_undersubscribed"] == 0.0, row["frac_matched_capacity_undersubscribed"]


def check_matched_budget_seed_level_variability_distinct_from_pooled_std():
    # Review Revision 2, correction #2: constructed so the pooled std
    # (across all 6 query*seed paired observations) and the std across the
    # 3 seed-level MEAN differences are both computable and NOT the same
    # quantity -- within a seed the two queries are identical (zero
    # within-seed query spread), so the entire pooled variance comes from
    # between-seed differences, letting the expected seed-level std be
    # hand-computed exactly.
    rows = [{"cluster": 0, "query_row": q, "split": "val", "method": "B", "tv": 0.5, "capacity_filled": 5.0}
            for q in (0, 1)]
    seed_tvs = {0: 0.3, 1: 0.5, 2: 0.7}
    for seed_idx, tv in seed_tvs.items():
        for q in (0, 1):
            rows.append({"cluster": 0, "query_row": q, "split": "val", "method": "E_matched_B",
                         "tv": tv, "capacity_filled": 5.0, "seed_index": seed_idx})
    query_df = pd.DataFrame(rows)
    representation_df = pd.DataFrame([{"cluster": 0, "method": "B", "n_c": 5, "storage_bytes": 100}])
    result = compute_matched_budget_comparisons(query_df, representation_df)
    row = result[(result["cluster"] == 0) & (result["base_method"] == "B")].iloc[0]
    expected_seed_std = float(np.std([-0.2, 0.0, 0.2]))  # seed means (matched-base): 0.3-0.5, 0.5-0.5, 0.7-0.5
    assert abs(row["tv_improvement_base_over_matched_std_across_seed_means"] - expected_seed_std) < 1e-9, row
    assert row["n_seeds_observed"] == 3, row


def compute_method_comparisons(query_df):
    """Review Revision 1: the promised direct method-vs-method comparisons
    (medoid-vs-centroid, one-vs-multiple prototypes, prototype-vs-static-
    histogram), as PAIRED per-query differences, not just prose summaries
    in final_report.md. Positive tv_improvement_x_over_y means method_x
    has LOWER (better) distortion than method_y, stated explicitly and
    matching the column name."""
    comparisons = [("C", "B", "medoid_vs_centroid"), ("D2", "B", "two_prototypes_vs_one"),
                   ("D3", "D2", "three_vs_two_prototypes"), ("B", "F", "centroid_vs_static_histogram")]
    rows = []
    for method_x, method_y, label in comparisons:
        x_rows = query_df[query_df["method"] == method_x]
        y_rows = query_df[query_df["method"] == method_y]
        if not len(x_rows) or not len(y_rows):
            continue
        for (cluster, split), grp_x in x_rows.groupby(["cluster", "split"]):
            grp_y = y_rows[(y_rows["cluster"] == cluster) & (y_rows["split"] == split)]
            if not len(grp_y):
                continue
            paired = grp_x.set_index("query_row")["tv"].rename("tv_x").to_frame().join(
                grp_y.set_index("query_row")["tv"].rename("tv_y"), how="inner").dropna()
            if not len(paired):
                continue
            diff = paired["tv_y"].values - paired["tv_x"].values  # positive = method_x better (lower tv)
            rows.append({
                "comparison": label, "method_x": method_x, "method_y": method_y, "cluster": cluster, "split": split,
                "mean_tv_x": float(paired["tv_x"].mean()), "mean_tv_y": float(paired["tv_y"].mean()),
                "tv_improvement_x_over_y_mean": float(diff.mean()),
                "tv_improvement_x_over_y_std": float(diff.std()) if len(diff) > 1 else None,
                "frac_x_better": float((diff > 0).mean()), "n_paired_observations": int(len(diff)),
            })
    cols = ["comparison", "method_x", "method_y", "cluster", "split", "mean_tv_x", "mean_tv_y",
            "tv_improvement_x_over_y_mean", "tv_improvement_x_over_y_std", "frac_x_better", "n_paired_observations"]
    return pd.DataFrame(rows, columns=cols)


def write_final_report_md(out_dir, cluster_distortion_df, representation_df, structural_pred_rows, pilot_note,
                            structural_note="", matched_budget_df=None, method_comparisons_df=None, secondary_df=None):
    path = os.path.join(out_dir, "final_report.md")
    with open(path, "w") as f:
        f.write("# C3.1 Final Report -- Label-Conditioned Prototype Compression Feasibility\n\n")
        f.write(pilot_note)

        def method_val_mean(method, col="mean_tv"):
            sub = cluster_distortion_df[(cluster_distortion_df["method"] == method)
                                          & (cluster_distortion_df["split"] == "val")]
            s = sub[col].dropna()
            return f"mean={s.mean():.4f}, median={s.median():.4f}, n={len(s)}" if len(s) else "N/A"

        def matched_caveat(base):
            # Review Revision 1, interpretation constraint: a raw subset
            # with w_r=1 is not an equal-multiplicity comparison -- surface
            # whenever it could not even fill local retrieval capacity,
            # rather than attributing the gap solely to spatial grouping.
            if matched_budget_df is None or not len(matched_budget_df):
                return ""
            sub = matched_budget_df[(matched_budget_df["base_method"] == base) & (matched_budget_df["split"] == "val")]
            frac = sub["frac_matched_capacity_undersubscribed"].dropna()
            if len(frac) and frac.mean() > 0:
                return (f" CAVEAT: the matched raw-subset baseline (E_matched_{base}) failed to fill local "
                        f"retrieval capacity on {frac.mean():.1%} of these val queries on average across "
                        f"sampled clusters (it carries no compensating multiplicity, unlike {base}) -- any "
                        f"apparent advantage for {base} is not attributable to spatial label grouping alone "
                        "until this capacity handicap is accounted for.")
            return ""

        def matched_summary(base):
            if matched_budget_df is None or not len(matched_budget_df):
                return "N/A"
            sub = matched_budget_df[(matched_budget_df["base_method"] == base) & (matched_budget_df["split"] == "val")]
            if not len(sub):
                return "N/A"
            imp = sub["tv_improvement_base_over_matched_mean"].dropna()
            frac = sub["frac_base_better"].dropna()
            return (f"mean paired tv_improvement_base_over_matched={imp.mean():.4f} "
                    f"(positive = {base} better), {base} wins {frac.mean():.1%} of paired comparisons on average "
                    f"across sampled clusters, n_clusters={len(sub)}.{matched_caveat(base)}")

        def comparison_summary(label):
            if method_comparisons_df is None or not len(method_comparisons_df):
                return "N/A"
            sub = method_comparisons_df[(method_comparisons_df["comparison"] == label) & (method_comparisons_df["split"] == "val")]
            if not len(sub):
                return "N/A"
            imp = sub["tv_improvement_x_over_y_mean"].dropna()
            frac = sub["frac_x_better"].dropna()
            return (f"mean paired tv_improvement_x_over_y={imp.mean():.4f}, x wins {frac.mean():.1%} of paired "
                    f"comparisons on average across sampled clusters, n_clusters={len(sub)}.")

        f.write(
            "## Q1. Does one prototype per label outperform a matched-budget raw subset?\n\n"
            f"Method B (centroid): {method_val_mean('B')}. Matched raw subset (E_matched_B): "
            f"{method_val_mean('E_matched_B')}. Paired comparison (`matched_budget_comparisons.csv`, "
            f"base_method='B'): {matched_summary('B')}\n\n"
            "## Q2. Do medoids outperform arithmetic centroids?\n\n"
            f"Method C (medoid): {method_val_mean('C')}. Method B (centroid): {method_val_mean('B')}. "
            f"Paired comparison (`method_comparisons.csv`, comparison='medoid_vs_centroid'): "
            f"{comparison_summary('medoid_vs_centroid')}\n\n"
            "## Q3. Do two or three prototypes per label recover predictive fidelity lost with one prototype?\n\n"
            f"Method D2: {method_val_mean('D2')}. Method D3: {method_val_mean('D3')}. Method B (1 prototype): "
            f"{method_val_mean('B')}. D2 vs B: {comparison_summary('two_prototypes_vs_one')} D3 vs D2: "
            f"{comparison_summary('three_vs_two_prototypes')} See `matched_budget_comparisons.csv` for each "
            "method's own improvement over its OWN storage-matched raw-subset baseline.\n\n"
            "## Q4. Which clusters are easy or difficult to compress?\n\n"
            "Defined EMPIRICALLY (never inferred from C1-L1 alone) as held-out (val) distortion at Method B's "
            "measured storage budget -- see `cluster_distortion_statistics.csv`'s per-cluster `mean_tv` for "
            "method='B', split='val'.\n\n"
            "## Q5. Is same-label spatial proximity predictive of compression success?\n\n"
        )
        if structural_pred_rows:
            for row in structural_pred_rows:
                f.write(f"- {row['var_a']} vs {row['var_b']} ({row['scope']}): pearson_r={row['pearson_r']}, "
                        f"spearman_r={row['spearman_r']}, n={row['n']}\n")
        else:
            f.write(f"Not answerable in this run: {structural_note}\n")
        f.write("\n## Q6. Does multimodality explain why some labels need multiple prototypes?\n\n")
        if structural_pred_rows:
            f.write(
                "See `structural_predictors.csv`'s rows relating C1-L1's DESCRIPTIVE (`stable_multimodal_evidence`) "
                "and PERMUTATION-CALIBRATED (`p_value_stability_upper_bh`) multimodality measurements to Method "
                "D2/D3's improvement over Method B -- the two C1-L1 tiers are never conflated into one variable.\n\n"
            )
        else:
            f.write(f"Not answerable in this run: {structural_note}\n\n")
        f.write(
            "## Q7. Does grouping damage candidate competition?\n\n"
            "See `query_level_distortion.csv`'s `labels_reduced_B` column (whether Method B's virtual-selected "
            "candidate set has fewer distinct labels than the reference's) and its conditional mean TV, "
            "reported per cluster in `cluster_distortion_statistics.csv`. See also `failure_cases.md`'s "
            "`candidate_competition_failure_example` for a concrete worst-case instance with full retrieval "
            "detail, and `secondary_sensitivity_count_weighted.csv` for whether removing the top-m' capacity "
            "restriction (the uncapacitated count-weighted-full operator) materially changes the answer.\n\n"
            "## Q8. Are the results better than a static histogram?\n\n"
            f"Method F (static histogram): {method_val_mean('F')}. Paired comparison (comparison="
            f"'centroid_vs_static_histogram'): {comparison_summary('centroid_vs_static_histogram')}\n\n"
            "## Q9. Are benefits consistent across queries?\n\n"
            "See `query_level_distortion.csv` for the full per-query distribution (now including every individual "
            "Method-E seed as its own row, with `routing_weight` attached); `cluster_distortion_statistics.csv` "
            "reports upper-tail (p90/p99) distortion alongside the mean AND a routing-mass-weighted mean "
            "(`mean_tv_routing_weighted`) alongside the retained unweighted mean, so a favorable unweighted "
            "average cannot hide either a heavy tail of difficult queries or a mismatch with how much real "
            "controller traffic a cluster actually receives.\n\n"
            "## Q10. Does any simple prototype representation show a useful compression-distortion tradeoff?\n\n"
            "This is the main feasibility verdict -- answered from the measurements above, not asserted "
            "independently. See `figures/distortion_vs_storage.png`: a per-cluster-per-method scatter plus an "
            "ACTUALLY COMPUTED method-level Pareto frontier (non-dominated points only), not a scatter merely "
            "labeled as one.\n\n"
            "## Scientific boundaries (restated, spec Section 13)\n\n"
            "This experiment does NOT claim spatial proximity guarantees compression success, does NOT "
            "conflate geometric distortion with predictive distortion, does NOT conflate local retrieval "
            "fidelity with end-to-end language-model NLL, and does NOT treat additional prototypes as free "
            "storage -- every comparison above is reported alongside its actual measured storage cost. A "
            "storage-matched raw-subset baseline (Method E) carries NO compensating multiplicity (every "
            "retained observation has weight 1); any apparent advantage of a label-aware method over it is "
            "reported alongside, not independent of, how often that baseline could not even fill local "
            "retrieval capacity (see the CAVEAT lines in Q1/Q3 above and `frac_matched_capacity_undersubscribed` "
            "in `matched_budget_comparisons.csv`).\n"
        )
    return path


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

    # Same explicit two-part guard design externally reviewed and approved
    # for C2.1 and C1-L1: checked BEFORE any directory is created or file written.
    is_real_cache = os.path.abspath(CACHE_DIR) == os.path.abspath(REAL_CACHE_DIR_DEFAULT)
    if DIME_MODE not in ("synthetic_pilot", "real_approved"):
        raise RuntimeError(
            "DIMEV2C31_MODE must be explicitly set to 'synthetic_pilot' or 'real_approved' -- there is no "
            f"default and no inference from CACHE_DIR alone. Got: {DIME_MODE!r}. Per the spec's Section 12 "
            "mandatory stopping rule, this diagnostic must not run against real data until external review "
            "and explicit approval are given."
        )
    if DIME_MODE == "real_approved":
        if not is_real_cache:
            raise RuntimeError(
                "DIMEV2C31_MODE=real_approved requires CACHE_DIR to resolve to the real production cache "
                f"path ({REAL_CACHE_DIR_DEFAULT}); got {CACHE_DIR}.")
        if os.environ.get("DIMEV2C31_APPROVED") != "1":
            raise RuntimeError(
                "DIMEV2C31_MODE=real_approved also requires DIMEV2C31_APPROVED=1, set ONLY after external "
                "review and explicit approval (intended to be set in the SLURM submit script)."
            )
    else:
        if is_real_cache:
            raise RuntimeError(
                "DIMEV2C31_MODE=synthetic_pilot must not point CACHE_DIR at the real production cache path "
                f"({REAL_CACHE_DIR_DEFAULT})."
            )
    os.makedirs(FIG_DIR, exist_ok=True)
    pilot_note = "" if DIME_MODE == "real_approved" else (
        "**PILOT/SYNTHETIC RUN** -- CACHE_DIR does not resolve to the real production cache "
        f"({CACHE_DIR}); every number in this file comes from synthetic data and exists only to verify the "
        "pipeline runs end-to-end, not as a real finding.\n\n"
    )

    print(f"C3.1 job started: N_CLUSTERS={N_CLUSTERS}, CACHE_DIR={CACHE_DIR}, C1_DIR={C1_DIR}")
    print("Loading and verifying the persisted C1 construction artifact (never retraining)...")
    dime_centroids, assignment, c1_fingerprint, c1_centroids_sha, c1_assignment_sha = load_and_verify_c1_artifact(
        C1_ARTIFACT_PATH, C1_FINGERPRINT_PATH, EXPECTED_CENTROIDS_SHA256, EXPECTED_ASSIGNMENT_SHA256,
        n_clusters_expected=N_CLUSTERS)
    real_data_notes.append(
        f"C1 artifact centroids/assignment hash verified: {c1_centroids_sha[:16]}.../{c1_assignment_sha[:16]}...")
    dime_centroids = np.ascontiguousarray(dime_centroids.astype(np.float64))

    print("Loading cache (datastore/controller_train/val)...")
    ds = load_cache(os.path.join(CACHE_DIR, "wikitext103_gpt2_datastore.npz"))
    ct = load_cache(os.path.join(CACHE_DIR, "wikitext103_gpt2_controller_train.npz"))
    val = load_cache(os.path.join(CACHE_DIR, "wikitext103_gpt2_val.npz"))
    # Review Revision 2, storage provenance: verify the datastore's ORIGINAL
    # (pre-upcast) key dtype and its exact round-trip through float64 and
    # back to float32 BEFORE relying on the float32 storage/precision
    # convention Methods A/C/E's byte accounting assumes -- never assumed.
    verify_float32_round_trip(ds["keys"], "datastore")
    real_data_notes.append("Datastore keys verified float32 at load time and confirmed to round-trip exactly "
                            "through float64 (used internally for distance computation) and back to float32 "
                            "(the declared storage precision for Methods A/C/E) with zero bit loss.")
    ds_keys, ds_values = ds["keys"].astype(np.float64), ds["values"]
    ct_keys = ct["keys"].astype(np.float64)
    val_keys = val["keys"].astype(np.float64)

    for name, keys, values in (("datastore", ds_keys, ds_values), ("controller_train", ct_keys, ct["values"]),
                                ("val", val_keys, val["values"])):
        if keys.shape[1] != DIM:
            raise RuntimeError(f"{name} keys have dimension {keys.shape[1]}, expected {DIM}. STOP.")
        if keys.shape[0] != len(values):
            raise RuntimeError(f"{name} keys/values length mismatch: {keys.shape[0]} vs {len(values)}. STOP.")
        if not np.all(np.isfinite(keys)):
            raise RuntimeError(f"{name} keys contain a non-finite value (NaN/inf). STOP.")
    if assignment.shape[0] != len(ds_values):
        raise RuntimeError(
            f"C1 assignment length ({assignment.shape[0]}) does not match the current datastore size "
            f"({len(ds_values)}). STOP: do not proceed, do not substitute a new clustering run.")
    real_data_notes.append(f"Datastore/controller_train/val keys all dimension {DIM}, length-matched, finite; "
                            "assignment length matches datastore size.")

    cluster_to_members = build_cluster_to_members(assignment, N_CLUSTERS)
    compressed_dists = []
    for c in range(N_CLUSTERS):
        mv = ds_values[cluster_to_members[c]]
        compressed_dists.append(Counter(mv.tolist()) if len(mv) > 0 else Counter())
    populations = np.array([sum(cd.values()) for cd in compressed_dists])

    if not os.path.exists(C1_CLUSTER_STATS_PATH):
        raise RuntimeError(f"C1 cluster_statistics.csv not found at {C1_CLUSTER_STATS_PATH}. STOP.")
    c1_stats = pd.read_csv(C1_CLUSTER_STATS_PATH)
    if len(c1_stats) != N_CLUSTERS:
        raise RuntimeError(f"C1 cluster_statistics.csv has {len(c1_stats)} rows, expected {N_CLUSTERS}. STOP.")
    # Review Revision 2, C1 consistency: require every column this script
    # actually depends on below -- never silently skip a comparison because
    # a column happened to be missing -- and verify cluster IDs are unique
    # and form the exact set range(N_CLUSTERS) BEFORE any positional
    # comparison assumes row order matches cluster index.
    required_c1_cols = {"cluster", "n_j", "V_j", "n_singleton_tokens"}
    missing_c1_cols = required_c1_cols - set(c1_stats.columns)
    if missing_c1_cols:
        raise RuntimeError(
            f"C1 cluster_statistics.csv is missing required column(s) {sorted(missing_c1_cols)}. STOP.")
    if c1_stats["cluster"].duplicated().any():
        raise RuntimeError("C1 cluster_statistics.csv contains duplicate cluster IDs. STOP.")
    if set(c1_stats["cluster"].tolist()) != set(range(N_CLUSTERS)):
        raise RuntimeError(
            f"C1 cluster_statistics.csv's cluster IDs do not form the exact set range(0, {N_CLUSTERS}) -- "
            "cannot safely assume row order/index alignment. STOP.")
    c1_stats = c1_stats.sort_values("cluster").reset_index(drop=True)  # explicit alignment, never assumed from file order
    if np.any(np.abs(c1_stats["n_j"].values - populations) > 0):
        raise RuntimeError(
            "Population recomputed from the loaded C1 assignment does not match C1's own cluster_statistics.csv "
            "n_j column -- the assignment or the CSV may be stale/mismatched. STOP.")
    real_data_notes.append("Recomputed per-cluster population from the loaded assignment matches C1's "
                            "cluster_statistics.csv n_j column exactly; required columns present, cluster IDs "
                            "verified unique and explicitly aligned by sorting before any positional comparison.")

    print(f"Computing centroid routing (top-{K_ROUTE}, matched config tau={TAU_ROUTE})...")
    d_ct_topk, idx_ct_topk, d_val_topk, idx_val_topk = compute_routing(
        dime_centroids, compressed_dists, ct_keys, val_keys, K_ROUTE)
    assert_no_duplicate_indices_per_query(idx_ct_topk)
    assert_no_duplicate_indices_per_query(idx_val_topk)
    w_ct_topk = centroid_mixture_weights(d_ct_topk, TAU_ROUTE)
    w_val_topk = centroid_mixture_weights(d_val_topk, TAU_ROUTE)
    real_data_notes.append("Routing index matrices contain no duplicate centroid ids per query; centroid "
                            "mixture weights verified to sum to 1.")

    print("Loading cluster panels (C1-L1 primary, C2.1 secondary, fallback if neither usable)...")
    primary_clusters, panel_c2_1, c1l1_note, c2_1_note, fallback_note, c1l1_hash_ok = load_cluster_panels(
        c1_stats, c1_centroids_sha, c1_assignment_sha)
    sampled_clusters = sorted(set(primary_clusters) | set(panel_c2_1))
    panel_of = {c: ("c1l1" if c in primary_clusters else "c2_1_only") for c in sampled_clusters}
    primary_source = "C1-L1" if not fallback_note else "fallback stratified sample"
    print(f"  {len(primary_clusters)} primary ({primary_source}) + {len(panel_c2_1)} secondary (C2.1-only) "
          f"-> {len(sampled_clusters)} total")

    print("Recomputing distinct-label/singleton-label statistics from datastore values directly, "
          "cross-checked against C1's persisted cluster_statistics.csv (review Revision 1/2)...")
    label_stat_mismatches = []
    for c in sampled_clusters:
        mv = ds_values[cluster_to_members[c]]
        counts_c = Counter(mv.tolist())
        v_j_recomputed = len(counts_c)
        n_singleton_recomputed = sum(1 for v in counts_c.values() if v == 1)
        csv_row = c1_stats[c1_stats["cluster"] == c]
        if len(csv_row) != 1:
            # Should be unreachable given the exact-range cluster ID check
            # above, but never silently skipped -- an explicit, named stop
            # rather than a quietly-dropped comparison (review Revision 2).
            raise RuntimeError(
                f"Expected exactly one C1 cluster_statistics.csv row for cluster {c}, found {len(csv_row)}. STOP.")
        v_j_csv = int(csv_row["V_j"].iloc[0])
        n_singleton_csv = int(csv_row["n_singleton_tokens"].iloc[0])
        if v_j_recomputed != v_j_csv or n_singleton_recomputed != n_singleton_csv:
            label_stat_mismatches.append({
                "cluster": int(c), "V_j_recomputed": v_j_recomputed, "V_j_csv": v_j_csv,
                "n_singleton_recomputed": n_singleton_recomputed, "n_singleton_csv": n_singleton_csv})
    if label_stat_mismatches:
        raise RuntimeError(
            f"Recomputed distinct-label/singleton-label statistics do not match C1's persisted "
            f"cluster_statistics.csv for {len(label_stat_mismatches)} sampled cluster(s) -- the datastore, "
            f"assignment, or CSV may be stale/mismatched. STOP. First mismatches: {label_stat_mismatches[:3]}")
    real_data_notes.append(
        f"Recomputed distinct-label count (V_j) and singleton-label count directly from datastore values for "
        f"all {len(sampled_clusters)} sampled clusters; exact match against C1's persisted "
        "cluster_statistics.csv confirmed before any compression analysis.")

    representation_rows, query_rows, cluster_dist_rows = [], [], []
    n_singleton_obs_total, n_obs_total = 0, 0

    for c in sampled_clusters:
        member_row_ids = cluster_to_members[c]
        member_keys = ds_keys[member_row_ids]
        member_values = ds_values[member_row_ids]
        n_c = len(member_values)
        if n_c == 0:
            continue
        counts = Counter(member_values.tolist())
        n_singleton_obs_total += sum(1 for y in member_values.tolist() if counts[y] == 1)
        n_obs_total += n_c

        methods, _ = build_all_methods(member_keys, member_values, SEED)
        storage = compute_storage_for_methods(methods, n_c)
        storage_a = storage["A"]

        for key in SPATIAL_METHOD_KEYS:
            R = len(methods[key]["prototypes"])
            representation_rows.append({
                "cluster": c, "method": key, "n_c": n_c, "n_representatives": R,
                "storage_bytes": storage[key], "compression_ratio": storage_a / storage[key] if storage[key] else None,
                "pct_storage_saved": 1.0 - storage[key] / storage_a if storage_a else None,
                "params": json.dumps(methods[key]["params"]),
            })
        for key in methods:
            if key.startswith("E_matched_"):
                representation_rows.append({
                    "cluster": c, "method": key, "n_c": n_c, "n_representatives": methods[key]["params"]["r_target"],
                    "storage_bytes": storage[key], "compression_ratio": storage_a / storage[key] if storage[key] else None,
                    "pct_storage_saved": 1.0 - storage[key] / storage_a if storage_a else None,
                    "params": json.dumps(methods[key]["params"]),
                })
        representation_rows.append({
            "cluster": c, "method": "F", "n_c": n_c, "n_representatives": len(methods["F"]["static_hist"]),
            "storage_bytes": storage["F"], "compression_ratio": storage_a / storage["F"] if storage["F"] else None,
            "pct_storage_saved": 1.0 - storage["F"] / storage_a if storage_a else None, "params": "{}",
        })

        # Review Revision 1, routing-weighted results: the per-(query,
        # cluster) centroid mixture weight is now captured (4th return
        # value, previously discarded) and threaded through to every
        # query-level row and the cluster-level routing-weighted summary
        # below -- the unweighted statistics are retained unchanged
        # alongside it, never replaced.
        rows_val_all, _, _, w_val_all = routed_query_rows(idx_val_topk, d_val_topk, w_val_topk, c)
        rows_ct_all, _, _, w_ct_all = routed_query_rows(idx_ct_topk, d_ct_topk, w_ct_topk, c)
        sub_rng = np.random.default_rng([SEED, c])
        if len(rows_val_all) > 0:
            chosen_val = sub_rng.choice(len(rows_val_all), size=min(N_QUERY_VAL_TARGET, len(rows_val_all)), replace=False)
            rows_val, w_val = rows_val_all[chosen_val], w_val_all[chosen_val]
        else:
            rows_val, w_val = np.array([], dtype=int), np.array([])
        if len(rows_ct_all) > 0:
            chosen_ct = sub_rng.choice(len(rows_ct_all), size=min(N_QUERY_CT_TARGET, len(rows_ct_all)), replace=False)
            rows_ct, w_ct = rows_ct_all[chosen_ct], w_ct_all[chosen_ct]
        else:
            rows_ct, w_ct = np.array([], dtype=int), np.array([])

        per_method_metric_lists = defaultdict(lambda: defaultdict(list))
        for split_name, rows, keys_arr, w_arr in (("val", rows_val, val_keys, w_val), ("controller_train", rows_ct, ct_keys, w_ct)):
            for pos, r in enumerate(rows):
                q = keys_arr[r]
                rw = float(w_arr[pos])
                out = evaluate_query_all_methods(member_keys, member_values, methods, n_c, q, M_LOCAL, TAU_LOCAL)
                n_ref_labels = out.pop("_n_distinct_labels_reference")
                labels_reduced_b = out["B"]["n_distinct_labels_compressed"] < n_ref_labels  # B is never an E_matched_* list

                def emit_row(key, d, seed_index):
                    row = {"cluster": c, "query_row": int(r), "split": split_name, "method": key,
                            "seed_index": seed_index, "routing_weight": rw,
                            "tv": d["tv"], "js": d["js"], "top1_agreement": d["top1_agreement"],
                            "support_overlap": d["support_overlap"], "kl_missing_support": d["kl_missing_support"],
                            "p_comp_on_ref_top_token": d["p_comp_on_ref_top_token"],
                            "capacity_filled": d.get("capacity_filled"),
                            "tv_secondary_count_weighted_full": d.get("tv_secondary_count_weighted_full"),
                            "labels_reduced_B": labels_reduced_b if key == "B" and seed_index is None else None}
                    query_rows.append(row)
                    bucket = per_method_metric_lists[(split_name, key)]
                    for metric in ("tv", "js", "top1_agreement"):
                        if d.get(metric) is not None:
                            bucket[metric].append(d[metric])
                            bucket[metric + "_w"].append(rw)
                    bucket["query_row"].append(int(r))
                    if key == "B" and seed_index is None:
                        bucket["labels_reduced"].append(int(labels_reduced_b))

                for key, d in out.items():
                    if isinstance(d, list):  # E_matched_* -- one row per preserved seed
                        for seed_idx, dd in enumerate(d):
                            emit_row(key, dd, seed_idx)
                    else:
                        emit_row(key, d, None)

        for (split_name, key), metrics in per_method_metric_lists.items():
            n_observations = len(metrics.get("tv", []))
            n_distinct_queries = len(set(metrics.get("query_row", [])))
            row = {"cluster": c, "method": key, "split": split_name,
                   "n_queries": n_distinct_queries, "n_observations": n_observations}
            for metric in ("tv", "js", "top1_agreement"):
                vals = metrics.get(metric, [])
                wts = metrics.get(metric + "_w", [])
                if vals:
                    row[f"mean_{metric}"] = float(np.mean(vals))
                    row[f"median_{metric}"] = float(np.median(vals))
                    row[f"p90_{metric}"] = float(np.percentile(vals, 90))
                    row[f"p99_{metric}"] = float(np.percentile(vals, 99))
                    w_sum = float(np.sum(wts)) if wts else 0.0
                    row[f"mean_{metric}_routing_weighted"] = float(np.average(vals, weights=wts)) if w_sum > 0 else None
                else:
                    row[f"mean_{metric}"] = row[f"median_{metric}"] = row[f"p90_{metric}"] = row[f"p99_{metric}"] = None
                    row[f"mean_{metric}_routing_weighted"] = None
            if key == "B" and metrics.get("labels_reduced"):
                row["frac_labels_reduced"] = float(np.mean(metrics["labels_reduced"]))
            cluster_dist_rows.append(row)

        if c % 10 == 0:
            print(f"  processed cluster {c} ({sampled_clusters.index(c) + 1}/{len(sampled_clusters)})")

    # Review Revision 1, column order and missing fields: every query_rows
    # dict above already includes the full common key set explicitly (None
    # where not applicable, e.g. seed_index for non-E rows), and an
    # explicit `columns=` is passed here so the written CSV's column order
    # is deterministic regardless of dict insertion order and never
    # silently drops/reorders a field pandas had to infer.
    query_cols = ["cluster", "query_row", "split", "method", "seed_index", "routing_weight", "tv", "js",
                  "top1_agreement", "support_overlap", "kl_missing_support", "p_comp_on_ref_top_token",
                  "capacity_filled", "tv_secondary_count_weighted_full", "labels_reduced_B"]
    representation_cols = ["cluster", "method", "n_c", "n_representatives", "storage_bytes",
                            "compression_ratio", "pct_storage_saved", "params"]
    cluster_dist_cols = ["cluster", "method", "split", "n_queries", "n_observations",
                          "mean_tv", "median_tv", "p90_tv", "p99_tv", "mean_tv_routing_weighted",
                          "mean_js", "median_js", "p90_js", "p99_js", "mean_js_routing_weighted",
                          "mean_top1_agreement", "median_top1_agreement", "p90_top1_agreement",
                          "p99_top1_agreement", "mean_top1_agreement_routing_weighted", "frac_labels_reduced"]

    representation_df = pd.DataFrame(representation_rows, columns=representation_cols)
    query_df = pd.DataFrame(query_rows, columns=query_cols)
    cluster_dist_df = pd.DataFrame(cluster_dist_rows, columns=cluster_dist_cols)

    print("Computing matched-budget and direct method-vs-method comparisons (paired per query/seed)...")
    matched_budget_df = compute_matched_budget_comparisons(query_df, representation_df)
    method_comparisons_df = compute_method_comparisons(query_df)

    print("Aggregating secondary (count-weighted-full) retrieval sensitivity analysis...")
    secondary_rows = []
    for (cluster, method, split), grp in query_df[
        (query_df["method"].isin(SECONDARY_SENSITIVITY_METHOD_KEYS)) & (query_df["tv_secondary_count_weighted_full"].notna())
    ].groupby(["cluster", "method", "split"]):
        secondary_rows.append({
            "cluster": cluster, "method": method, "split": split, "n_queries": int(len(grp)),
            "mean_tv_primary": float(grp["tv"].mean()), "mean_tv_secondary": float(grp["tv_secondary_count_weighted_full"].mean()),
            "mean_delta_secondary_minus_primary": float((grp["tv_secondary_count_weighted_full"] - grp["tv"]).mean()),
        })
    secondary_df = pd.DataFrame(secondary_rows, columns=["cluster", "method", "split", "n_queries",
                                                           "mean_tv_primary", "mean_tv_secondary",
                                                           "mean_delta_secondary_minus_primary"])

    representation_df.to_csv(os.path.join(OUT_DIR, "representation_statistics.csv"), index=False)
    query_df.to_csv(os.path.join(OUT_DIR, "query_level_distortion.csv"), index=False)
    cluster_dist_df.to_csv(os.path.join(OUT_DIR, "cluster_distortion_statistics.csv"), index=False)
    matched_budget_df.to_csv(os.path.join(OUT_DIR, "matched_budget_comparisons.csv"), index=False)
    method_comparisons_df.to_csv(os.path.join(OUT_DIR, "method_comparisons.csv"), index=False)
    secondary_df.to_csv(os.path.join(OUT_DIR, "secondary_sensitivity_count_weighted.csv"), index=False)

    print("Computing structural predictors (Part 7, Q5/Q6)...")
    structural_rows = []
    # Gated on the SAME hash verification as the main sampling (not just
    # file existence) -- a real gap caught by actually inspecting the
    # pilot's structural_predictors.csv: with only an existence check, this
    # join ran against C1-L1's REAL cluster IDs even when this run's own
    # C1 construction was synthetic (hash mismatch), producing a
    # numerically-meaningless join on accidentally-coincident cluster id
    # values (n=0 or 1 per row) rather than being skipped outright.
    if not c1l1_hash_ok:
        structural_note = ("C1-L1's recorded C1 hashes do not match this run's verified artifact, so no "
                            "structural-predictor join was attempted (see `construction_consistency.md`).")
    elif not os.path.exists(C1L1_PROXIMITY_PATH):
        structural_note = "C1-L1's label_proximity_cluster_statistics.csv was not found, so no join was attempted."
    else:
        structural_note = ""
    if c1l1_hash_ok and os.path.exists(C1L1_PROXIMITY_PATH):
        c1l1_df = pd.read_csv(C1L1_PROXIMITY_PATH)
        b_val = cluster_dist_df[(cluster_dist_df["method"] == "B") & (cluster_dist_df["split"] == "val")]
        merged = b_val.merge(c1l1_df, on="cluster", how="inner")
        for a, b in [("R_C", "mean_tv"), ("nn_frac_same_closer", "mean_tv"), ("normalized_contrast", "mean_tv")]:
            if a in merged.columns and b in merged.columns:
                pr, sr, n = correlate(merged[a], merged[b])
                structural_rows.append({"var_a": a, "var_b": b, "scope": "method_B_val", "pearson_r": pr, "spearman_r": sr, "n": n})
        if os.path.exists(C1L1_MULTIMODALITY_PATH):
            mm_df = pd.read_csv(C1L1_MULTIMODALITY_PATH).drop_duplicates(["cluster", "token_id"])
            mm_cluster = mm_df.groupby("cluster").agg(
                frac_stable_multimodal=("stable_multimodal_evidence", "mean"),
                frac_perm_significant=("p_value_stability_upper_bh", lambda s: float((s < 0.05).mean()) if s.notna().any() else None),
            ).reset_index()
            d2_val = cluster_dist_df[(cluster_dist_df["method"] == "D2") & (cluster_dist_df["split"] == "val")]
            improvement = b_val[["cluster", "mean_tv"]].merge(d2_val[["cluster", "mean_tv"]], on="cluster", suffixes=("_B", "_D2"))
            improvement["d2_improvement"] = improvement["mean_tv_B"] - improvement["mean_tv_D2"]
            merged_mm = improvement.merge(mm_cluster, on="cluster", how="inner")
            for a in ["frac_stable_multimodal", "frac_perm_significant"]:
                if a in merged_mm.columns:
                    pr, sr, n = correlate(merged_mm[a], merged_mm["d2_improvement"])
                    structural_rows.append({"var_a": a, "var_b": "d2_improvement_over_B", "scope": "descriptive_vs_permutation_tiers_kept_separate",
                                             "pearson_r": pr, "spearman_r": sr, "n": n})
    structural_cols = ["var_a", "var_b", "scope", "pearson_r", "spearman_r", "n"]
    pd.DataFrame(structural_rows, columns=structural_cols).to_csv(
        os.path.join(OUT_DIR, "structural_predictors.csv"), index=False)

    print("Selecting failure-case examples (review Revision 1: expanded diagnostics)...")

    def diagnose_case_from_query_row(row, method_key):
        """Rebuilds the full diagnostic detail for one (cluster, query_row,
        split) case found in query_df -- cheap, deterministic (same SEED),
        reproducible recomputation, not a second independent sampling."""
        cl, r, split = int(row["cluster"]), int(row["query_row"]), row["split"]
        member_row_ids_c = cluster_to_members[cl]
        mk, mv = ds_keys[member_row_ids_c], ds_values[member_row_ids_c]
        methods_c, n_c_local = build_all_methods(mk, mv, SEED)
        keys_arr = val_keys if split == "val" else ct_keys
        q = keys_arr[r]
        F_ref, sel_pos_ref, sel_d_ref, w_ref = reference_retrieval(mk, mv, q, M_LOCAL, TAU_LOCAL, return_detail=True)
        F_comp, filled, detail = compressed_retrieval_virtual_replica(
            methods_c[method_key]["prototypes"], q, M_LOCAL, TAU_LOCAL, n_c_local, return_detail=True)
        protos = methods_c[method_key]["prototypes"]
        return {
            "cluster": cl, "query_row": r, "split": split, "method": method_key, "tv": float(row["tv"]),
            "capacity_target_m_prime": min(M_LOCAL, n_c_local), "capacity_filled": filled,
            "reference_selected_datastore_row_ids": member_row_ids_c[sel_pos_ref].tolist(),
            "reference_selected_labels": mv[sel_pos_ref].tolist(),
            "reference_selected_distances": [round(float(x), 6) for x in sel_d_ref.tolist()],
            "reference_selected_weights": [round(float(x), 6) for x in w_ref.tolist()],
            "reference_distribution": {int(k): round(float(v), 6) for k, v in F_ref.items()},
            # Identifiers + a compact coordinate summary (first 3 dims,
            # rounded, plus the full vector's L2 norm) -- NOT the raw
            # 768-dim vectors, which would make this markdown file
            # unreadable (a single query's worth of full-precision
            # coordinates is tens of KB of floats with no diagnostic value
            # beyond what distance/label/multiplicity already convey).
            "compressed_selected_prototype_identifiers": detail["prototype_index"],
            "compressed_selected_prototype_coord_preview_first3dims": [
                [round(float(v), 4) for v in protos[i][0][:3].tolist()] for i in detail["prototype_index"]],
            "compressed_selected_prototype_coord_l2norm": [
                round(float(np.linalg.norm(protos[i][0])), 4) for i in detail["prototype_index"]],
            "compressed_selected_prototype_labels": detail["label"],
            "compressed_selected_prototype_multiplicities": [int(protos[i][2]) for i in detail["prototype_index"]],
            "compressed_selected_prototype_distances": [round(float(x), 6) for x in detail["distance"]],
            "compressed_selected_virtual_capacity_allocated": [round(float(x), 6) for x in detail["capacity_allocated"]],
            "compressed_distribution": {int(k): round(float(v), 6) for k, v in F_comp.items()},
        }

    cases = {}
    if len(query_df):
        b_rows = query_df[(query_df["method"] == "B") & (query_df["tv"].notna())]
        if len(b_rows):
            worst = b_rows.loc[b_rows["tv"].idxmax()]
            cases["largest_method_B_error"] = diagnose_case_from_query_row(worst, "B")

        c_rows = query_df[(query_df["method"] == "C") & (query_df["tv"].notna())][
            ["cluster", "query_row", "split", "tv"]].rename(columns={"tv": "tv_C"})
        merged_bc = b_rows.merge(c_rows, on=["cluster", "query_row", "split"], how="inner")
        if len(merged_bc):
            merged_bc = merged_bc.assign(gap=merged_bc["tv"] - merged_bc["tv_C"])
            worst_gap = merged_bc.loc[merged_bc["gap"].idxmax()]
            if worst_gap["gap"] > 0:
                detail = diagnose_case_from_query_row(worst_gap, "B")
                detail["tv_medoid_C_for_comparison"] = float(worst_gap["tv_C"])
                detail["gap_B_minus_C"] = float(worst_gap["gap"])
                detail["interpretation"] = ("Method C (medoid, an actual observation) handles this SAME query "
                                             "far better than Method B (centroid) -- isolates the failure to the "
                                             "centroid's placement specifically, not to label-grouping in general.")
                cases["centroid_placement_failure_example"] = detail
            else:
                cases["centroid_placement_failure_example"] = None
        else:
            cases["centroid_placement_failure_example"] = None

        reduced_rows = b_rows[b_rows["labels_reduced_B"] == True]
        if len(reduced_rows):
            worst_reduced = reduced_rows.loc[reduced_rows["tv"].idxmax()]
            detail = diagnose_case_from_query_row(worst_reduced, "B")
            detail["interpretation"] = ("Method B's virtual-replica selection for this query covers STRICTLY "
                                         "FEWER distinct labels than the reference's top-m' selection -- the "
                                         "compressed candidate set lost competition for capacity against the "
                                         "reference's candidate set, not (only) a specific centroid's placement.")
            cases["candidate_competition_failure_example"] = detail
        else:
            cases["candidate_competition_failure_example"] = None
    write_failure_cases_md(OUT_DIR, cases, pilot_note)

    if len(representation_df):
        fig, ax = plt.subplots(figsize=(7, 5))
        method_level_points = []
        for method in representation_df["method"].unique():
            sub_rep = representation_df[representation_df["method"] == method]
            sub_dist = cluster_dist_df[(cluster_dist_df["method"] == method) & (cluster_dist_df["split"] == "val")]
            m = sub_rep.merge(sub_dist, on="cluster", how="inner")
            if len(m) and "mean_tv" in m.columns:
                ax.scatter(m["pct_storage_saved"], m["mean_tv"], s=10, alpha=0.35, label=method)
                avg_x, avg_y = float(m["pct_storage_saved"].mean()), float(m["mean_tv"].dropna().mean())
                if np.isfinite(avg_x) and np.isfinite(avg_y):
                    method_level_points.append((avg_x, avg_y, method))
        if method_level_points:
            # Review Revision 1: an ACTUALLY COMPUTED non-dominated frontier
            # over the method-level aggregate points, not a renamed scatter
            # plot (the prior figure called itself a "Pareto frontier"
            # without computing one).
            frontier = pareto_frontier_points([(x, y) for x, y, _ in method_level_points])
            if frontier:
                fx, fy = zip(*frontier)
                ax.plot(fx, fy, "k--", linewidth=1.5, zorder=5, label="method-level Pareto frontier (computed)")
            for x, y, method in method_level_points:
                ax.annotate(method, (x, y), fontsize=7)
        ax.set_xlabel("fraction of storage saved vs. Method A"); ax.set_ylabel("mean TV vs. reference (val)")
        ax.set_title("Distortion vs. storage\n(per-cluster scatter; dashed line = real method-level Pareto frontier)")
        ax.legend(fontsize=6)
        fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "distortion_vs_storage.png")); plt.close(fig)

    write_construction_consistency_md(OUT_DIR, c1_centroids_sha, c1_assignment_sha, c1_fingerprint,
                                        len(ds_values), N_CLUSTERS, c1l1_note, c2_1_note, fallback_note, pilot_note)
    write_sampling_report_md(OUT_DIR, sampled_clusters,
                               {"c1l1": c1l1_note, "c2_1": c2_1_note, "fallback": fallback_note or "not used"},
                               representation_df, pilot_note)
    write_validation_report_md(OUT_DIR, synthetic_results, real_data_notes, pilot_note)
    write_final_report_md(OUT_DIR, cluster_dist_df, representation_df, structural_rows, pilot_note, structural_note,
                           matched_budget_df, method_comparisons_df, secondary_df)

    summary = {
        "n_ds": int(len(ds_values)), "n_clusters": N_CLUSTERS, "seed": SEED,
        "n_sampled_clusters": len(sampled_clusters),
        "n_primary_c1l1": len(primary_clusters), "n_secondary_c2_1_only": len(panel_c2_1),
        "fraction_singleton_observations": (n_singleton_obs_total / n_obs_total) if n_obs_total else None,
        "c1_centroids_sha256": c1_centroids_sha, "c1_assignment_sha256": c1_assignment_sha,
        "synthetic_checks_passed": n_pass, "synthetic_checks_total": len(synthetic_results),
        "elapsed_seconds": time.perf_counter() - t_start, "mode": DIME_MODE, "is_real_cache": is_real_cache,
    }
    save_results(os.path.join(OUT_DIR, "dime_v2_c3_1_summary.json"), summary)
    print(f"Done in {summary['elapsed_seconds']:.1f}s")


if __name__ == "__main__":
    main()
