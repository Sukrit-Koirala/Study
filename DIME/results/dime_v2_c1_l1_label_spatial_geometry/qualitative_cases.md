# C1-L1 Qualitative Cases

## same_label_closer_than_permutation_expects

- **cluster**: 93
- **mean_same**: 19.23556724098332
- **mean_diff**: 20.41569749840432
- **p_value_mean_same_lower**: 0.005
- **R_C**: 0.9421949577028539
- **reason**: smallest (most significant) lower-tailed permutation p-value for mean_same among analyzed clusters

## no_detectable_same_label_proximity_advantage

- **cluster**: 2304
- **mean_same**: 19.430263559256247
- **mean_diff**: 18.89408126358593
- **p_value_mean_same_lower**: 0.815
- **R_C**: 1.028378320606871
- **reason**: largest (least significant) lower-tailed permutation p-value for mean_same among analyzed clusters

## repeated_label_single_compact_group

- **cluster**: 157
- **token_id**: 318
- **n_y**: 9
- **mst_ratio**: 1.0440460280252613
- **reason**: never flagged candidate-multimodal at any threshold, lowest MST max/median ratio

## repeated_label_multiple_separated_groups

No qualifying example found in the sampled data.

## high_frequency_label_dispersion_check

- **cluster**: 3348
- **token_id**: 198
- **n_y**: 128
- **mst_ratio**: 2.948524948527847
- **stable_multimodal_evidence**: False
- **reason**: largest n_y among all Category-C-eligible labels analyzed

## multimodality_disappears_when_threshold_changes

- **cluster**: 2304
- **token_id**: 262
- **n_y**: 22
- **n_thresholds_candidate_multimodal**: 1
- **reason**: candidate-multimodal flag is TRUE at some but not all 4 predeclared thresholds

## similar_entropy_different_label_geometry

- **cluster_1**: 3323
- **entropy_1**: 2.902002313205604
- **R_C_1**: 0.3288998652638261
- **cluster_2**: 2827
- **entropy_2**: 2.961655948668486
- **R_C_2**: 0.9608618528252564
- **reason**: closest entropy pair (|diff|<0.3) with the largest R_C gap among analyzed clusters

