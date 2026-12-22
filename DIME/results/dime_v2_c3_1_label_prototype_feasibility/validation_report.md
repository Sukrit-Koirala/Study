# C3.1 Validation Report

## Synthetic checks: 33/33 passed

- [x] method_a_reproduces_reference_exactly
- [x] single_label_cluster_one_hot_regardless_of_geometry
- [x] two_compact_separated_groups_centroids_work_well
- [x] two_separated_groups_same_label_centroid_placement_failure
- [x] centroid_lies_in_empty_region
- [x] strong_intermingling_higher_distortion_than_separated
- [x] method_b_d_centroids_quantized_to_float32
- [x] method_a_c_e_positions_not_requantized
- [x] storage_bytes_from_prototypes_matches_actual_array
- [x] verify_float32_round_trip_accepts_float32_rejects_others
- [x] return_detail_consistent_with_default_path
- [x] pareto_frontier_excludes_dominated_points
- [x] pareto_frontier_ties_removes_dominated_equal_storage
- [x] matched_budget_undersubscription_uses_cluster_capacity_not_m_local
- [x] matched_budget_seed_level_variability_distinct_from_pooled_std
- [x] multiplicity_aware_topm_selection_known_values
- [x] partial_prototype_selection_known_values
- [x] tie_handling_deterministic
- [x] compressed_retrieval_sums_to_one
- [x] storage_accounting_matches_serialized_arrays
- [x] raw_subset_never_exceeds_budget
- [x] singleton_labels_unchanged_across_methods
- [x] no_method_exceeds_original_count
- [x] missing_support_kl_not_finite_in_this_module
- [x] c1_artifact_loader_reused_correctly
- [x] construction_never_uses_query_data
- [x] deterministic_seeds_method_d_and_e
- [x] small_cluster_fewer_than_m_local
- [x] duplicate_hidden_states_handled
- [x] label_counts_preserved_through_multiplicities
- [x] all_singleton_labels_cluster_no_compression
- [x] count_weighted_full_sums_to_one_and_differs_from_primary
- [x] evaluate_query_all_methods_end_to_end

## Real-data invariants checked at runtime

- C1 artifact centroids/assignment hash verified: e7adc93629e102ad.../9dae0c746a8f89dc...
- Datastore keys verified float32 at load time and confirmed to round-trip exactly through float64 (used internally for distance computation) and back to float32 (the declared storage precision for Methods A/C/E) with zero bit loss.
- Datastore/controller_train/val keys all dimension 768, length-matched, finite; assignment length matches datastore size.
- Recomputed per-cluster population from the loaded assignment matches C1's cluster_statistics.csv n_j column exactly; required columns present, cluster IDs verified unique and explicitly aligned by sorting before any positional comparison.
- Routing index matrices contain no duplicate centroid ids per query; centroid mixture weights verified to sum to 1.
- Recomputed distinct-label count (V_j) and singleton-label count directly from datastore values for all 104 sampled clusters; exact match against C1's persisted cluster_statistics.csv confirmed before any compression analysis.

## Known limitations

- No construct_* method ever receives a query array -- verified both by signature inspection (`check_construction_never_uses_query_data`) and by construction (prototype dicts are built once per cluster, before any query loop begins).
- Controller-training and validation queries come from entirely separate cache files; prototype construction never uses either. The final scientific verdict (final_report.md) uses the VAL population only; controller_train results are reported as a separate, secondary view.
- Method E's raw-subset baseline carries no compensating multiplicity; when its representative count is smaller than m'=min(m_local, n_c), the virtual-replica operator leaves capacity unfilled -- a real measured cost of discarding observations, not a bug. `matched_budget_comparisons.csv`'s `frac_matched_capacity_undersubscribed` column reports how often this actually happened for each base method/cluster, so any improvement claimed over this baseline is never read in isolation from that handicap.
- `compressed_retrieval_count_weighted_full` (the secondary sensitivity operator) is ACTUALLY EVALUATED on every held-out query for Methods B/C/D2/D3 (not only exercised in a synthetic unit test) and reported under its own name in `secondary_sensitivity_count_weighted.csv`, never blended with the primary virtual-replica operator's numbers.
- Methods B and D's prototype coordinates are quantized to float32 at construction (matching the declared storage format) before distortion is ever measured against them -- storage bytes are measured from the actual constructed representation array (`storage_bytes_from_prototypes`), not assumed from a formula. Methods A/C/E hold literal original observations and are not requantized, which keeps Method A's distortion-must-be-exactly-zero invariant intact. This float32 storage convention is itself verified against the datastore's actual loaded dtype and its exact float64 round-trip (`verify_float32_round_trip`), never assumed.
- `matched_budget_comparisons.csv`'s `frac_matched_capacity_undersubscribed` is measured against EACH cluster's own m'=min(M_LOCAL, n_c), not an unconditional M_LOCAL -- a cluster smaller than M_LOCAL fills its retrieval capacity exactly at capacity_filled==n_c, which is not undersubscription.
- `tv_improvement_base_over_matched_std_across_seed_means` reports variability across the N_RAW_SUBSET_SEEDS seed-level mean differences, kept explicitly distinct from `tv_improvement_base_over_matched_std` (pooled across every individual query/seed pair) -- the former bounds how much the conclusion would move under a different seed draw, the latter bounds per-query/seed noise; they answer different questions and are never conflated.
- Local predictive-distribution fidelity (this experiment's entire scope) is explicitly NOT end-to-end language-model NLL -- no claim of the latter is made anywhere in this script.
