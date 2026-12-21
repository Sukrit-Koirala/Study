# C1-L1 Validation Report

## Synthetic checks: 29/29 passed

- [x] pair_accounting_invariant
- [x] same_diff_pair_count_identities
- [x] two_compact_groups_distinct_labels
- [x] labels_interspersed_unrelated_to_position
- [x] two_spatial_groups_same_label
- [x] one_label_single_compact_group
- [x] outlier_does_not_force_multimodal
- [x] single_label_cluster_degenerate
- [x] all_labels_singleton
- [x] label_repeated_exactly_twice
- [x] undefined_nearest_same_mixed_population
- [x] coincident_vectors
- [x] mst_zero_distance_edges_preserved
- [x] mst_all_coincident_still_degenerate
- [x] mst_mixed_duplicates_not_distorted
- [x] single_label_cluster_multimodality_not_skipped
- [x] pairwise_distance_symmetry_zero_diagonal
- [x] self_neighbor_exclusion
- [x] deterministic_permutation_fixed_seed
- [x] permutations_preserve_frequencies
- [x] mst_construction_known_values
- [x] permutation_pvalue_known_values
- [x] benjamini_hochberg_known_values
- [x] benjamini_hochberg_handles_none
- [x] benjamini_hochberg_handles_nan
- [x] partial_correlation_removes_confound
- [x] partial_correlation_rejects_self_conditioning
- [x] partial_correlation_undefined_for_near_self_conditioning
- [x] c1_artifact_loader_reused_correctly

## Real-data invariants checked at runtime

- C1 artifact centroids/assignment hash verified: e7adc93629e102ad.../9dae0c746a8f89dc...
- Datastore keys dimension 768, length-matched to values, finite, and assignment length matches datastore size (381127).
- Recomputed per-cluster population from the loaded assignment matches C1's cluster_statistics.csv n_j column exactly.

## Known limitations and confounding

- Pair-weighted same/different-label distance statistics (A1) implicitly up-weight frequent labels; a label-weighted alternative (`label_weighted_mean_same`) is reported alongside, never blended into the same column.
- Same-label pairs sharing an observation are NOT independent samples; cluster-level permutation (preserving the full within-cluster distance matrix and label multiset) is the principal unit of inference, not individual pairs.
- Single-label clusters are structurally degenerate for the cluster-level permutation null (every permutation is a no-op) -- flagged via `is_degenerate_single_label`, never silently assigned a p-value. Review point 1: this does NOT skip the descriptive multimodality analysis for that cluster's label(s) -- only the label-level permutation significance test is correspondingly undefined there, flagged via `permutation_undefined`, never silently omitted.
- Review point 4: three EXPLICITLY SEPARATE evidence tiers for multimodality, never collapsed: (1) `candidate_multimodal`, the spec's own predeclared descriptive flag per threshold; (2) `stable_multimodal_evidence`, that flag holding at >=2 of 4 thresholds, still descriptive; (3) `p_value_stability_upper`/`p_value_stability_upper_bh`, the actual permutation significance test on the stability statistic itself (count of agreeing thresholds), BH-adjusted across all eligible labels -- the ONLY tier that is a statistical significance claim. The old `null_rate < 0.5` per-threshold heuristic is retained as `descriptive_exceeds_null_rate_heuristic` and explicitly documented as NOT a significance claim.
- Multimodality eligibility (Category C, n_y>=8) itself depends on label frequency, which correlates with cluster population and entropy -- any Part 7 relationship between multimodality and structural covariates is confounded by this eligibility-selection effect, stated explicitly, not corrected away.
- A3's label-frequency-conditioned proximity statistics are POOLED across all analyzed clusters (not computed per single cluster per bin), since per-cluster per-bin sample sizes are typically too small -- this merging decision is stated here, per spec's explicit instruction to report it.
- BH-adjusted p-values (`p_value_*_bh` columns) are computed across all ANALYZED clusters' individual-cluster p-values; exploratory (unadjusted) and multiplicity-adjusted findings are reported as separate columns, never collapsed into one.
