# C1-L1 Final Report -- Label-Conditioned Spatial Geometry and Multimodality

Sampled clusters: 68. Eligible (Category C, n_y>=8) label-level multimodality records: 75 distinct (cluster, token_id) pairs.

## Q1. Are same-label hidden states closer than different-label hidden states?

Pair-weighted R_C (mean_same/mean_diff): mean=0.8990, median=0.9282, n=65. Label-weighted mean same-label distance: mean=18.6855, median=19.3442, n=66. Nearest same-label-closer fraction (per-observation, A2): mean=0.2878, median=0.2182, n=65.

## Q2. Does the proximity advantage remain after preserving label counts under permutation?

Lower-tailed permutation p-value for mean_same (unadjusted): mean=0.1064, median=0.0050, n=65; clusters significant at alpha=0.05 after Benjamini-Hochberg correction: 39/65.

## Q3. How does same-label proximity vary with label frequency?

See `label_proximity_observation_summary.csv`'s `freq_bin` column for the pooled frequency-stratified same/different-closer fractions (merged across analyzed clusters -- per-cluster per-bin sample sizes are typically inadequate; see `validation_report.md`).

## Q4. What fraction of observations can actually be analyzed for same-label proximity?

Mean fraction of observations whose label is a cluster-local singleton (no same-label partner, A2 undefined): mean=0.5139, median=0.5135, n=67.

## Q5. How common are multiple spatial groups among adequately repeated labels?

Review point 6b: three EXPLICITLY SEPARATE tiers of evidence, never collapsed into one claim.

- **Descriptive** (candidate flag at >=1 threshold, spec's own predeclared convention, NOT significance evidence): 4 of 75 eligible labels.
- **Threshold-robust** (descriptive flag holds at >=2 of 4 thresholds, `stable_multimodal_evidence`, still descriptive, NOT a significance claim): 0 of 75.
- **Permutation-supported** (the ONLY tier with an actual significance test: `p_value_stability_upper`, permutation null on the stability statistic itself, BH-adjusted across all eligible labels; undefined/excluded for single-label-cluster labels where permutation is a no-op, see `permutation_undefined`): 0 of 74 testable labels significant at alpha=0.05 after Benjamini-Hochberg correction.

## Q6. How sensitive are those findings to graph threshold selection?

Mean number of (of 4) thresholds showing the candidate-multimodal pattern: mean=0.0533, median=0.0000, n=75. A value near 0 or 4 indicates a stable (descriptive) classification; a value near 2 indicates the classification flips depending on threshold choice -- see `qualitative_cases.md` for a specific example. This sensitivity measurement is itself descriptive, independent of whether the permutation-supported tier above finds significance.

## Q7. Does label-conditioned geometry add information beyond C1's entropy/repetition statistics?

- R_C vs entropy (all_sampled_clusters): pearson_r=-0.03870501152379848, spearman_r=-0.13260489510489512, n=65
- R_C vs entropy (stratified_only): pearson_r=-0.23852668837132848, spearman_r=-0.27335370936371217, n=60
- R_C vs entropy (partial_r_controlling_n_j_rms_dispersion): pearson_r=0.014012476332615858, spearman_r=None, n=65
- R_C vs n_j (all_sampled_clusters): pearson_r=0.07356494324989339, spearman_r=-0.014469787527392204, n=65
- R_C vs n_j (stratified_only): pearson_r=-0.07538922285224973, spearman_r=-0.09594086019717295, n=60
- R_C vs n_j (partial_r_controlling_entropy_rms_dispersion): pearson_r=-0.0716217004861451, spearman_r=None, n=65
- R_C vs rms_dispersion (all_sampled_clusters): pearson_r=-0.6232578489182267, spearman_r=-0.3974213286713287, n=65
- R_C vs rms_dispersion (stratified_only): pearson_r=-0.48499215950354946, spearman_r=-0.4275076410113921, n=60
- R_C vs rms_dispersion (partial_r_controlling_n_j_entropy): pearson_r=-0.618569162013393, spearman_r=None, n=65
- nn_frac_same_closer vs entropy (all_sampled_clusters): pearson_r=-0.5051289335838159, spearman_r=-0.3946321667013057, n=65
- nn_frac_same_closer vs entropy (stratified_only): pearson_r=-0.3764874129913293, spearman_r=-0.32400061515885714, n=60
- nn_frac_same_closer vs entropy (partial_r_controlling_n_j_rms_dispersion): pearson_r=-0.5738290114098593, spearman_r=None, n=65
- nn_frac_same_closer vs singleton_token_fraction (all_sampled_clusters): pearson_r=-0.14879282011307418, spearman_r=-0.13484153018349096, n=65
- nn_frac_same_closer vs singleton_token_fraction (stratified_only): pearson_r=-0.062189322828790486, spearman_r=-0.07250847671246995, n=60
- nn_frac_same_closer vs singleton_token_fraction (partial_r_controlling_n_j_entropy_rms_dispersion): pearson_r=0.2061077525937468, spearman_r=None, n=65
- label_weighted_mean_same vs rms_dispersion (all_sampled_clusters): pearson_r=0.6944059753995259, spearman_r=0.6690533347249766, n=66
- label_weighted_mean_same vs rms_dispersion (stratified_only): pearson_r=0.8503808130313429, spearman_r=0.6515698805223674, n=60
- label_weighted_mean_same vs rms_dispersion (partial_r_controlling_n_j_entropy): pearson_r=0.6722694066776703, spearman_r=None, n=66

Partial-correlation results are in `structural_relationships.csv`'s `partial_r_controlling_*` rows -- the scope name states the ACTUAL controls used for that row (review point 3: a control identical to the variable being correlated is dropped before fitting, so the controls used are not always the full n_j/entropy/rms_dispersion set).

## Q8. Does it help explain any C2.1 predictive behavior?

Cluster overlap diagnostic: 31 of this run's 68 sampled clusters also appear among C2.1's 67 evaluated clusters (computed independently of the hash check below; the original stratified sampling scope for C1-L1 was never adjusted to chase this overlap). Joined on 31 clusters (C1 artifact hashes matched exactly, per spec Part 7's requirement). 

- R_C vs mean_jaccard: pearson_r=-0.5645788115074344, spearman_r=-0.13891625615763545, n=29
- R_C vs frac_label_changing_pairs: pearson_r=0.8749993122683919, spearman_r=0.2189876962947408, n=29
- R_C vs mean_tv_weight_change: pearson_r=-0.5085411268510469, spearman_r=-0.011822660098522165, n=29
- R_C vs mean_tv_selection_change: pearson_r=0.31339979526038103, spearman_r=0.09113300492610836, n=29
- R_C vs mean_tv_total: pearson_r=-0.018755629220106547, spearman_r=-0.01822660098522167, n=29
- R_C vs I_C_val: pearson_r=-0.07459396291036029, spearman_r=-0.01773399014778325, n=29
- R_C vs mean_tv_vs_static: pearson_r=-0.18267107685550393, spearman_r=-0.13793103448275862, n=29
- nn_frac_same_closer vs mean_jaccard: pearson_r=0.6008663536553583, spearman_r=0.2783594059788728, n=29
- nn_frac_same_closer vs frac_label_changing_pairs: pearson_r=-0.7974918133445267, spearman_r=-0.46889497609282776, n=29
- nn_frac_same_closer vs mean_tv_weight_change: pearson_r=0.09856996909877545, spearman_r=-0.3709816508001615, n=29
- nn_frac_same_closer vs mean_tv_selection_change: pearson_r=-0.4561289385102236, spearman_r=-0.39413721200548363, n=29
- nn_frac_same_closer vs mean_tv_total: pearson_r=-0.2993084290399661, spearman_r=-0.3500431114123702, n=29
- nn_frac_same_closer vs I_C_val: pearson_r=-0.24836020225680677, spearman_r=-0.38354477443283624, n=29
- nn_frac_same_closer vs mean_tv_vs_static: pearson_r=-0.1958099646911687, spearman_r=-0.3249168641470206, n=29

## Q9. Which findings appear robust, and which remain uncertain?

Robust: the pair-accounting invariant, the permutation-null machinery's correct behavior on degenerate (single-label) clusters, and the threshold-sensitivity of the multimodality classification (directly measured, not assumed). Uncertain at this sample size: per-label multimodality calls for any single label (bounded by whatever `N_PERM` permutations and 4 thresholds this run used); Part 7/8 relationships are exploratory and NOT causal.

## Q10. What conclusions about compression are NOT justified by these results?

Same-label spatial proximity does NOT imply easy compression; multiple spatial groups do NOT necessarily imply difficult compression; cluster entropy does NOT determine the number of spatial groups; C2.1's query-dependent retrieval behavior is NOT explained solely by label geometry; no 2-D visualization was used as primary evidence anywhere in this script; a significant permutation result does NOT prove any particular compression architecture will perform well. C3 (distortion vs. storage) and C4 (which properties predict compression difficulty) remain separate, unexecuted investigations.
