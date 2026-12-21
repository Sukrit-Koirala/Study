# C1-L1 Sampling Report

## Phase A -- full structural census (all clusters, reused from C1)

- n_clusters_total: 3811
- n_clusters_nonempty: 3811
- total_observations: 381127
- total_distinct_labels_summed_across_clusters: 230649
- total_singleton_token_labels: 192338
- total_repeated_ge2_labels: 38311
- observation_coverage_of_repeated_ge2_labels: 188789
- observation_coverage_estimate_ge8: 93554.0
- mean_population: 100.00708475465757
- mean_entropy: 3.3317288006431482
- mean_rms_dispersion: 15.835066868680688

## Phase B/C -- stratified cluster sample

- Stratification axes: ['n_j', 'entropy', 'obs_frac_ge_2', 'rms_dispersion', 'traffic_top20_val']
- Bins per axis: 3 (total possible cells: 243)
- Eligible (nonempty) clusters: 3811
- Occupied cells: 150; cells kept: 60 (cell_keep_prob=0.4)
- Clusters sampled via stratification: 60

## Unusual/extreme clusters (labeled separately, never selected on a C1-L1 outcome)

- cluster 13: max_repeated_label_prevalence
- cluster 15: min_repeated_label_prevalence
- cluster 3072: max_V_j
- cluster 647: max_population
- cluster 3323: max_dispersion
- cluster 3316: min_dispersion
- cluster 1598: max_traffic_top20_val
- cluster 3348: min_entropy_nonsingleton

## Per-cluster sampling mode and category counts

 cluster  n_j sampling_mode  inclusion_probability  n_distinct_labels  n_category_a_singleton  n_category_b_sparse  n_category_c_eligible is_degenerate_single_label
      13   27       unusual                    NaN                  1                       0                    0                      1                       True
      15   15       unusual                    NaN                 15                      15                    0                      0                      False
      93  125    stratified               0.013793                 54                      45                    8                      1                      False
     109   79    stratified               0.012121                 62                      53                    9                      0                      False
     157   83    stratified               0.066667                 62                      55                    5                      2                      False
     184  105    stratified               0.014286                 67                      50                   17                      0                      False
     298   90    stratified               0.008511                 30                      17                    9                      4                      False
     323  128    stratified               0.200000                 63                      60                    2                      1                      False
     354  128    stratified               0.033333                 75                      62                   10                      3                      False
     393  121    stratified               0.033333                100                      89                   10                      1                      False
     647  368       unusual                    NaN                229                     193                   33                      3                      False
     869   68    stratified               0.022222                 26                      21                    3                      2                      False
     915  142    stratified               0.028571                 69                      51                   16                      2                      False
    1027  252    stratified               0.004348                224                     203                   21                      0                      False
    1034  111    stratified               0.057143                 74                      57                   16                      1                      False
    1071   51    stratified               0.003101                 22                      19                    2                      1                      False
    1075   70    stratified               0.057143                 56                      48                    8                      0                      False
    1159   66    stratified               0.017391                 46                      34                   12                      0                      False
    1338   71    stratified               0.133333                 57                      48                    9                      0                      False
    1352  126    stratified               0.400000                 72                      46                   26                      0                      False
    1402  124    stratified               0.066667                 18                       7                    8                      3                      False
    1444  122    stratified               0.009302                109                     100                    9                      0                      False
    1461   69    stratified               0.200000                 35                      27                    6                      2                      False
    1499  198    stratified               0.004211                 93                      72                   16                      5                      False
    1512   59    stratified               0.019048                 33                      25                    8                      0                      False
    1598  316       unusual                    NaN                269                     240                   29                      0                      False
    1627   59    stratified               0.044444                 55                      51                    4                      0                      False
    1652   86    stratified               0.016000                 60                      52                    7                      1                      False
    1820  271    stratified               0.002685                242                     218                   24                      0                      False
    1882   36    stratified               0.133333                 20                      14                    5                      1                      False
    1896   24    stratified               0.012121                 16                      13                    3                      0                      False
    1960   99    stratified               0.030769                 77                      64                   13                      0                      False
    2066   52    stratified               0.400000                 45                      43                    2                      0                      False
    2114   79    stratified               0.050000                 31                       7                   24                      0                      False
    2140  128    stratified               0.400000                 52                      33                   15                      4                      False
    2266   81    stratified               0.006897                 23                      11                   10                      2                      False
    2272   75    stratified               0.003008                 69                      65                    4                      0                      False
    2275   62    stratified               0.400000                 29                      24                    4                      1                      False
    2304   95    stratified               0.400000                 68                      62                    5                      1                      False
    2375  138    stratified               0.010000                 83                      71                   10                      2                      False
    2400   96    stratified               0.030769                 75                      62                   13                      0                      False
    2592   52    stratified               0.133333                 29                      23                    5                      1                      False
    2689   74    stratified               0.100000                 48                      37                   11                      0                      False
    2813   69    stratified               0.133333                 37                      31                    4                      2                      False
    2827   85    stratified               0.200000                 43                      35                    7                      1                      False
    2912   87    stratified               0.007407                 78                      70                    8                      0                      False
    2918   53    stratified               0.013793                 12                       7                    3                      2                      False
    2981   93    stratified               0.020000                 81                      70                   11                      0                      False
    2987  101    stratified               0.066667                 38                      25                    9                      4                      False
    3004   92    stratified               0.011765                 63                      52                    9                      2                      False
    3013  111    stratified               0.009524                 93                      84                    9                      0                      False
    3026   28    stratified               0.007407                 16                      13                    2                      1                      False
    3072  312       unusual                    NaN                284                     259                   25                      0                      False
    3159   69    stratified               0.200000                 32                      28                    3                      1                      False
    3203   85    stratified               0.022222                 65                      53                   12                      0                      False
    3205  142    stratified               0.133333                 76                      64                    8                      4                      False
    3253   59    stratified               0.400000                 30                      20                    9                      1                      False
    3270  107    stratified               0.028571                 84                      69                   15                      0                      False
    3316    1       unusual                    NaN                  1                       1                    0                      0                        NaN
    3323   22       unusual                    NaN                 19                      16                    3                      0                      False
    3348  129       unusual                    NaN                  2                       1                    0                      1                      False
    3410  226    stratified               0.005000                148                     117                   28                      3                      False
    3446   65    stratified               0.400000                 59                      54                    5                      0                      False
    3449  122    stratified               0.133333                 98                      87                   10                      1                      False
    3528   39    stratified               0.012500                 31                      27                    4                      0                      False
    3579   87    stratified               0.007018                 42                      35                    3                      4                      False
    3745   77    stratified               0.033333                 31                      16                   13                      2                      False
    3798   30    stratified               0.400000                 14                       9                    4                      1                      False

Deliberately-included unusual clusters have no inclusion probability and must not be pooled into population-level estimates; `structural_relationships.csv` and `final_report.md` report a `stratified_only` scope for representativeness-sensitive claims, mirroring C2.1's precedent.
