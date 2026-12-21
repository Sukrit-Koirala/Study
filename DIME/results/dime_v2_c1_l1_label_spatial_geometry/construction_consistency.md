# C1-L1 Construction Consistency

## C1 artifact verification

- Loaded from: `/home/sukrit.koirala/ondemand/upload_me/Research/Study/DIME/results/dime_v2_c1_cluster_structure_audit/dime_v1_cluster_artifact.npz`
- Centroids SHA-256 (verified against externally supplied expected hash): `e7adc93629e102ad7dc16fee9b1c0b1a29be599c44e1f5e42fedbf514d96957e`
- Assignment SHA-256 (verified against externally supplied expected hash): `9dae0c746a8f89dc6f6a3e96b4e0cead73d00965f474d7c3795bdffe6767f13e`
- C1's own construction_fingerprint.json required and matching: True
- Datastore row count at load time: 381127; n_clusters: 3811

## Distance metric and permutation protocol

- Distance metric: unsquared Euclidean (`scipy.spatial.distance.pdist`, default metric), never squared.
- Permutations per evaluated cluster: 199, fixed recorded seed derived from `[SEED, cluster_id]` (deterministic and reproducible per cluster). The SAME permutation draws are reused for both the Part 4 cluster-level null and the Part 5 label-multimodality null -- never redrawn.
- The original pairwise distance matrix D is computed ONCE per cluster and reused for every permutation and every multimodality calculation -- never recomputed from ||h_i - h_j||.

## C2.1 join status (spec Part 7)

Cluster overlap diagnostic: 31 of this run's 68 sampled clusters also appear among C2.1's 67 evaluated clusters (computed independently of the hash check below; the original stratified sampling scope for C1-L1 was never adjusted to chase this overlap). Joined on 31 clusters (C1 artifact hashes matched exactly, per spec Part 7's requirement). 

## Source references

- `run_dime_v2_c2_1_local_retrieval_audit.py`'s `load_and_verify_c1_artifact`/`sha256_of_array` -- reused directly (imported), not duplicated.
- `run_e2_information_allocation.py`'s `build_cluster_to_members` -- reused for the assignment grouping (the same utility C1 and C2.1 use).
- `run_crisp_subspace_projection.py`'s `total_variation` -- reused where applicable.
