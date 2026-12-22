# C3.1 Construction Consistency

## C1 artifact verification

- Centroids SHA-256 (verified): `e7adc93629e102ad7dc16fee9b1c0b1a29be599c44e1f5e42fedbf514d96957e`
- Assignment SHA-256 (verified): `9dae0c746a8f89dc6f6a3e96b4e0cead73d00965f474d7c3795bdffe6767f13e`
- C1's own construction_fingerprint.json required and matching: True
- Datastore row count at load time: 381127; n_clusters: 3811

## Reference retrieval semantics (reused verbatim from C2.1, never reimplemented)

- `local_candidate_selection`/`local_weights`/`exact_local_distribution`, m_local=20, tau_local=2.0, unsquared Euclidean.
- Centroid routing: `compute_routing`/`centroid_mixture_weights`, k_route=20, tau_route=2.0.

## C1-L1 join status

Reused 68 real C1-L1 sampled clusters (C1 hashes matched exactly).

## C2.1 join status

Added 36 additional clusters from C2.1's real sample not already in C1-L1's (C1 hashes matched); 31 overlapped and are not duplicated.

## Storage accounting convention

- Spatial-prototype methods (A, B, C, D, E): 4 bytes/dim x 768 dims (float32) + 4 bytes label (int32) + 4 bytes count (int32) = 3080 bytes/representative. Verified against actual serialized numpy arrays (`check_storage_accounting_matches_serialized_arrays`), never assumed from the formula alone.
- Method F (static histogram): 8 bytes/entry (label+count only -- NO spatial coordinate; its storage and inference semantics are fundamentally different from every spatial-prototype method, stated explicitly, never forced into the same comparison).
