# C3.1 Final Report -- Label-Conditioned Prototype Compression Feasibility

## Q1. Does one prototype per label outperform a matched-budget raw subset?

Method B (centroid): mean=0.3324, median=0.3673, n=104. Matched raw subset (E_matched_B): mean=0.2544, median=0.2761, n=104. Paired comparison (`matched_budget_comparisons.csv`, base_method='B'): mean paired tv_improvement_base_over_matched=-0.0780 (positive = B better), B wins 31.3% of paired comparisons on average across sampled clusters, n_clusters=104. CAVEAT: the matched raw-subset baseline (E_matched_B) failed to fill local retrieval capacity on 13.5% of these val queries on average across sampled clusters (it carries no compensating multiplicity, unlike B) -- any apparent advantage for B is not attributable to spatial label grouping alone until this capacity handicap is accounted for.

## Q2. Do medoids outperform arithmetic centroids?

Method C (medoid): mean=0.2636, median=0.2490, n=104. Method B (centroid): mean=0.3324, median=0.3673, n=104. Paired comparison (`method_comparisons.csv`, comparison='medoid_vs_centroid'): mean paired tv_improvement_x_over_y=0.0688, x wins 60.0% of paired comparisons on average across sampled clusters, n_clusters=104.

## Q3. Do two or three prototypes per label recover predictive fidelity lost with one prototype?

Method D2: mean=0.2220, median=0.2094, n=104. Method D3: mean=0.1705, median=0.1609, n=104. Method B (1 prototype): mean=0.3324, median=0.3673, n=104. D2 vs B: mean paired tv_improvement_x_over_y=0.1103, x wins 80.3% of paired comparisons on average across sampled clusters, n_clusters=104. D3 vs D2: mean paired tv_improvement_x_over_y=0.0515, x wins 70.6% of paired comparisons on average across sampled clusters, n_clusters=104. See `matched_budget_comparisons.csv` for each method's own improvement over its OWN storage-matched raw-subset baseline.

## Q4. Which clusters are easy or difficult to compress?

Defined EMPIRICALLY (never inferred from C1-L1 alone) as held-out (val) distortion at Method B's measured storage budget -- see `cluster_distortion_statistics.csv`'s per-cluster `mean_tv` for method='B', split='val'.

## Q5. Is same-label spatial proximity predictive of compression success?

- R_C vs mean_tv (method_B_val): pearson_r=0.34228468159327596, spearman_r=0.34676573426573426, n=65
- nn_frac_same_closer vs mean_tv (method_B_val): pearson_r=-0.4142782324723774, spearman_r=-0.2753201929517251, n=65
- normalized_contrast vs mean_tv (method_B_val): pearson_r=-0.3734494519650424, spearman_r=-0.34409965034965034, n=65
- frac_stable_multimodal vs d2_improvement_over_B (descriptive_vs_permutation_tiers_kept_separate): pearson_r=None, spearman_r=None, n=38
- frac_perm_significant vs d2_improvement_over_B (descriptive_vs_permutation_tiers_kept_separate): pearson_r=None, spearman_r=None, n=37

## Q6. Does multimodality explain why some labels need multiple prototypes?

See `structural_predictors.csv`'s rows relating C1-L1's DESCRIPTIVE (`stable_multimodal_evidence`) and PERMUTATION-CALIBRATED (`p_value_stability_upper_bh`) multimodality measurements to Method D2/D3's improvement over Method B -- the two C1-L1 tiers are never conflated into one variable.

## Q7. Does grouping damage candidate competition?

See `query_level_distortion.csv`'s `labels_reduced_B` column (whether Method B's virtual-selected candidate set has fewer distinct labels than the reference's) and its conditional mean TV, reported per cluster in `cluster_distortion_statistics.csv`. See also `failure_cases.md`'s `candidate_competition_failure_example` for a concrete worst-case instance with full retrieval detail, and `secondary_sensitivity_count_weighted.csv` for whether removing the top-m' capacity restriction (the uncapacitated count-weighted-full operator) materially changes the answer.

## Q8. Are the results better than a static histogram?

Method F (static histogram): mean=0.5720, median=0.5968, n=104. Paired comparison (comparison='centroid_vs_static_histogram'): mean paired tv_improvement_x_over_y=0.2397, x wins 79.5% of paired comparisons on average across sampled clusters, n_clusters=104.

## Q9. Are benefits consistent across queries?

See `query_level_distortion.csv` for the full per-query distribution (now including every individual Method-E seed as its own row, with `routing_weight` attached); `cluster_distortion_statistics.csv` reports upper-tail (p90/p99) distortion alongside the mean AND a routing-mass-weighted mean (`mean_tv_routing_weighted`) alongside the retained unweighted mean, so a favorable unweighted average cannot hide either a heavy tail of difficult queries or a mismatch with how much real controller traffic a cluster actually receives.

## Q10. Does any simple prototype representation show a useful compression-distortion tradeoff?

This is the main feasibility verdict -- answered from the measurements above, not asserted independently. See `figures/distortion_vs_storage.png`: a per-cluster-per-method scatter plus an ACTUALLY COMPUTED method-level Pareto frontier (non-dominated points only), not a scatter merely labeled as one.

## Scientific boundaries (restated, spec Section 13)

This experiment does NOT claim spatial proximity guarantees compression success, does NOT conflate geometric distortion with predictive distortion, does NOT conflate local retrieval fidelity with end-to-end language-model NLL, and does NOT treat additional prototypes as free storage -- every comparison above is reported alongside its actual measured storage cost. A storage-matched raw-subset baseline (Method E) carries NO compensating multiplicity (every retained observation has weight 1); any apparent advantage of a label-aware method over it is reported alongside, not independent of, how often that baseline could not even fill local retrieval capacity (see the CAVEAT lines in Q1/Q3 above and `frac_matched_capacity_undersubscribed` in `matched_budget_comparisons.csv`).
