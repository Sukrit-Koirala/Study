# C3.1 Failure Cases

## largest_method_B_error

- **cluster**: 647
- **query_row**: 71807
- **split**: val
- **method**: B
- **tv**: 1.0
- **capacity_target_m_prime**: 20
- **capacity_filled**: 20.0
- **reference_selected_datastore_row_ids**: [279015, 143824, 66181, 150926, 176293, 12971, 313582, 40520, 153366, 267042, 274412, 352103, 276750, 273611, 300507, 267967, 377075, 63519, 300831, 225126]
- **reference_selected_labels**: [3131, 1862, 4257, 1637, 25176, 2137, 1989, 3022, 2099, 27259, 262, 584, 1624, 4476, 1438, 1811, 465, 9412, 8200, 27186]
- **reference_selected_distances**: [16.086299, 16.200476, 16.354529, 16.619936, 16.846457, 16.902265, 17.003705, 17.200506, 17.213394, 17.396984, 17.459519, 17.497986, 17.538947, 17.565898, 17.690832, 17.811258, 17.817168, 17.932691, 18.003438, 18.077524]
- **reference_selected_weights**: [0.086011, 0.081239, 0.075216, 0.065869, 0.058815, 0.057197, 0.054368, 0.049273, 0.048956, 0.044663, 0.043288, 0.042463, 0.041602, 0.041045, 0.03856, 0.036307, 0.036199, 0.034168, 0.03298, 0.031781]
- **reference_distribution**: {3131: 0.086011, 1862: 0.081239, 4257: 0.075216, 1637: 0.065869, 25176: 0.058815, 2137: 0.057197, 1989: 0.054368, 3022: 0.049273, 2099: 0.048956, 27259: 0.044663, 262: 0.043288, 584: 0.042463, 1624: 0.041602, 4476: 0.041045, 1438: 0.03856, 1811: 0.036307, 465: 0.036199, 9412: 0.034168, 8200: 0.03298, 27186: 0.031781}
- **compressed_selected_prototype_identifiers**: [0, 3]
- **compressed_selected_prototype_coord_preview_first3dims**: [[-0.062, 0.0972, -0.0673], [-0.086, 0.1347, -0.3193]]
- **compressed_selected_prototype_coord_l2norm**: [257.2218, 255.5004]
- **compressed_selected_prototype_labels**: [257, 286]
- **compressed_selected_prototype_multiplicities**: [18, 3]
- **compressed_selected_prototype_distances**: [15.817316, 15.697375]
- **compressed_selected_virtual_capacity_allocated**: [17.0, 3.0]
- **compressed_distribution**: {257: 0.842192, 286: 0.157808}

## centroid_placement_failure_example

- **cluster**: 1421
- **query_row**: 41642
- **split**: val
- **method**: B
- **tv**: 1.0
- **capacity_target_m_prime**: 20
- **capacity_filled**: 20.0
- **reference_selected_datastore_row_ids**: [309998, 349920, 277276, 245652, 212293, 18538, 301013, 241772, 161255, 183708, 46223, 365457, 105333, 56784, 335060, 208658, 225244, 263879, 183999, 5260]
- **reference_selected_labels**: [734, 465, 617, 1111, 1502, 1029, 11059, 530, 884, 10087, 3869, 4643, 1336, 503, 3831, 8501, 7445, 1502, 2520, 6133]
- **reference_selected_distances**: [20.614917, 20.762511, 21.06817, 21.074996, 21.272073, 21.326313, 21.420682, 21.441932, 21.488828, 21.536216, 21.690866, 21.810126, 21.941222, 22.047054, 22.06161, 22.218193, 22.328636, 22.345505, 22.426563, 22.468447]
- **reference_selected_weights**: [0.081533, 0.075733, 0.065, 0.064778, 0.0587, 0.057129, 0.054496, 0.05392, 0.05267, 0.051437, 0.04761, 0.044854, 0.042008, 0.039843, 0.039554, 0.036575, 0.03461, 0.03432, 0.032956, 0.032273]
- **reference_distribution**: {734: 0.081533, 465: 0.075733, 617: 0.065, 1111: 0.064778, 1502: 0.093019, 1029: 0.057129, 11059: 0.054496, 530: 0.05392, 884: 0.05267, 10087: 0.051437, 3869: 0.04761, 4643: 0.044854, 1336: 0.042008, 503: 0.039843, 3831: 0.039554, 8501: 0.036575, 7445: 0.03461, 2520: 0.032956, 6133: 0.032273}
- **compressed_selected_prototype_identifiers**: [1]
- **compressed_selected_prototype_coord_preview_first3dims**: [[0.0689, -0.1602, -0.3072]]
- **compressed_selected_prototype_coord_l2norm**: [264.4051]
- **compressed_selected_prototype_labels**: [262]
- **compressed_selected_prototype_multiplicities**: [21]
- **compressed_selected_prototype_distances**: [19.502149]
- **compressed_selected_virtual_capacity_allocated**: [20.0]
- **compressed_distribution**: {262: 1.0}
- **tv_medoid_C_for_comparison**: 0.07573298235704855
- **gap_B_minus_C**: 0.9242670176429515
- **interpretation**: Method C (medoid, an actual observation) handles this SAME query far better than Method B (centroid) -- isolates the failure to the centroid's placement specifically, not to label-grouping in general.

## candidate_competition_failure_example

- **cluster**: 647
- **query_row**: 71807
- **split**: val
- **method**: B
- **tv**: 1.0
- **capacity_target_m_prime**: 20
- **capacity_filled**: 20.0
- **reference_selected_datastore_row_ids**: [279015, 143824, 66181, 150926, 176293, 12971, 313582, 40520, 153366, 267042, 274412, 352103, 276750, 273611, 300507, 267967, 377075, 63519, 300831, 225126]
- **reference_selected_labels**: [3131, 1862, 4257, 1637, 25176, 2137, 1989, 3022, 2099, 27259, 262, 584, 1624, 4476, 1438, 1811, 465, 9412, 8200, 27186]
- **reference_selected_distances**: [16.086299, 16.200476, 16.354529, 16.619936, 16.846457, 16.902265, 17.003705, 17.200506, 17.213394, 17.396984, 17.459519, 17.497986, 17.538947, 17.565898, 17.690832, 17.811258, 17.817168, 17.932691, 18.003438, 18.077524]
- **reference_selected_weights**: [0.086011, 0.081239, 0.075216, 0.065869, 0.058815, 0.057197, 0.054368, 0.049273, 0.048956, 0.044663, 0.043288, 0.042463, 0.041602, 0.041045, 0.03856, 0.036307, 0.036199, 0.034168, 0.03298, 0.031781]
- **reference_distribution**: {3131: 0.086011, 1862: 0.081239, 4257: 0.075216, 1637: 0.065869, 25176: 0.058815, 2137: 0.057197, 1989: 0.054368, 3022: 0.049273, 2099: 0.048956, 27259: 0.044663, 262: 0.043288, 584: 0.042463, 1624: 0.041602, 4476: 0.041045, 1438: 0.03856, 1811: 0.036307, 465: 0.036199, 9412: 0.034168, 8200: 0.03298, 27186: 0.031781}
- **compressed_selected_prototype_identifiers**: [0, 3]
- **compressed_selected_prototype_coord_preview_first3dims**: [[-0.062, 0.0972, -0.0673], [-0.086, 0.1347, -0.3193]]
- **compressed_selected_prototype_coord_l2norm**: [257.2218, 255.5004]
- **compressed_selected_prototype_labels**: [257, 286]
- **compressed_selected_prototype_multiplicities**: [18, 3]
- **compressed_selected_prototype_distances**: [15.817316, 15.697375]
- **compressed_selected_virtual_capacity_allocated**: [17.0, 3.0]
- **compressed_distribution**: {257: 0.842192, 286: 0.157808}
- **interpretation**: Method B's virtual-replica selection for this query covers STRICTLY FEWER distinct labels than the reference's top-m' selection -- the compressed candidate set lost competition for capacity against the reference's candidate set, not (only) a specific centroid's placement.

