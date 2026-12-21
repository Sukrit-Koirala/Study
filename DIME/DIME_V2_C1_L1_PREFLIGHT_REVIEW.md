# DIME-V2 Experiment C1-L1 — Preflight Review (Revision 1)

Audience: an external research assistant with no repository access. Revision 0 was reviewed and returned "REVISION REQUIRED" with 6 numbered points. This revision addresses each; it replaces Revision 0 in full.

**Hashing convention**: the file is pure LF (0 CRLF sequences found by direct byte inspection), so the raw-byte SHA-256 and the normalized-line-ending (`\r\n` → `\n`) SHA-256 are IDENTICAL for this file — both computed and confirmed equal, not assumed.

Full file (1,774 lines, 103,935 bytes): `DIME/run_dime_v2_c1_l1_label_spatial_geometry.py`. **SHA-256 (raw bytes = normalized)**: `994b8903bcc651bed90a20d0f5c0f694fc67a4bd27ef166ce8a94aea692de1f8`

## Change log (review point → corrected functions/fields)

| Point | Issue | Corrected functions | New/changed output fields |
|---|---|---|---|
| 1 | Single-label clusters silently skipped ALL multimodality analysis (not just the permutation test) | `analyze_cluster_label_geometry` (gating condition no longer requires `perm_draws` truthy), `label_multimodality_record` (descriptive analysis always runs; permutation null made optional) | `permutation_undefined` (new); multimodality records now exist for degenerate-cluster labels |
| 2 | MST silently dropped zero-distance (coincident-point) edges -- confirmed via TWO separate bugs, not one (see Part F) | `mst_stats` (rewritten twice: first attempt used explicit COO/CSR triplets, which did NOT fix it; second, correct fix adds a constant offset to every edge before building the graph and subtracts it back out of selected edges) | `MST_ZERO_OFFSET` constant; `ratio`/`degenerate_zero`/`cut_component_sizes` now correct for coincident/mixed-duplicate clusters |
| 3 | `partial_correlation` had no defense against a control being the same variable as `y`/`x`; the real call site in `main()` actually did this for several pairs | `partial_correlation` (exact-equality guard + residual-variance guard + returns actual `control_names` used), `main()`'s structural-relationships loop (filters controls by name before calling) | `partial_correlation` now returns a 3-tuple `(r, n, names_used)`; `structural_relationships.csv`'s `scope` column names the ACTUAL controls used per row, not a fixed label |
| 4 | Descriptive `null_rate < 0.5` heuristic had no real significance test behind it | `label_multimodality_record` (null distribution now estimated for the STABILITY STATISTIC itself via the same permutation draws), `main()` (BH correction across all eligible labels' stability p-values) | `p_value_stability_upper`, `p_value_stability_upper_bh`, `null_stability_mean` (new); `exceeds_null_rate` renamed `descriptive_exceeds_null_rate_heuristic` with explicit non-significance documentation |
| 5 | C2.1 cluster overlap was never reported independently of the hash check | `main()`'s C2.1-join block (overlap computed and reported BEFORE and REGARDLESS of the hash check; explicit underpowered flag at n<10) | `c2_1_join_note` now always states the raw overlap count; underpowered warning text |
| 6a | Eligible-label count used `token_id.nunique()` (undercounts when one token id is eligible in multiple clusters) | `write_final_report_md` (opening summary line) | now uses `drop_duplicates(['cluster','token_id'])`, consistent with every other count in the file |
| 6b | Final report didn't separate descriptive / threshold-robust / permutation-supported evidence | `write_final_report_md` (Q5/Q6 rewritten into 3 explicit tiers) | — |

**Two additional real bugs found and fixed while verifying the above by actually running the code** (not found by the external review, found by this session's own re-validation — see Part F for the full account): the FIRST attempted fix for point 2 did not work (confirmed empirically); `benjamini_hochberg` silently corrupted its entire output whenever fed a single `NaN` (as opposed to `None`) — exactly what the real pipeline produces once an undefined label-level p-value passes through a pandas column.

## A. Verified repository paths and source references

Unchanged from Revision 0 — see that revision's Part A for the full citation list (C1 artifact hashes, `load_and_verify_c1_artifact`/`sha256_of_array`/`environment_metadata`/`stratified_cluster_sample` imported from `run_dime_v2_c2_1_local_retrieval_audit.py`, `build_cluster_to_members` from `run_e2_information_allocation.py`, `total_variation` from `run_crisp_subspace_projection.py`).

## B. Every mathematical statistic computed (new/changed since Revision 0)

- **MST edge weights** (point 2): computed by adding a constant `MST_ZERO_OFFSET = 1e-6` to every candidate edge before building the graph (scipy's `minimum_spanning_tree`/`connected_components` treat a stored value of exactly 0 as "no edge" UNIVERSALLY — confirmed empirically to apply even to an explicit COO/CSR triplet-constructed graph, not just a dense-array conversion), then subtracting the offset back out of the selected edges' reported weights (snapped to exactly 0.0 within `1e-9`). Valid because every spanning tree of an n-node graph has exactly n-1 edges, so a uniform additive shift changes every candidate tree's total by the same amount — which tree is minimum is unchanged.
- **Label stability p-value** (point 4): for each eligible label, builds a `null_flags_matrix` (permutation draws × 4 thresholds) ONCE, reused for both the existing per-threshold descriptive `null_candidate_multimodal_rate` (column means) AND the new `p_value_stability_upper` (via `permutation_pvalue` on `null_flags_matrix.sum(axis=1)`, upper-tailed: more agreeing thresholds than a frequency-matched random relabeling would typically produce) — never computed twice.
- **Partial correlation self-guard** (point 3): an exact-equality check (`rtol=1e-9, atol=1e-12` — deliberately near machine precision, NOT meant to catch ordinary strong confounds) drops a control literally identical to `y` or `x`; a separate residual-variance check (`< 1e-6` relative) drops a control that nearly, but not exactly, determines `y` or `x`. Both thresholds were tuned by actually running the function against the existing "remove a real confound" test (which deliberately has a 1%-scale residual) to confirm it is NOT flagged, and a constructed near-duplicate case (1e-7-scale perturbation) to confirm it IS flagged — see Part F for the two wrong thresholds tried first.

## C. Sampling protocol

Unchanged from Revision 0, PLUS (point 5): `main()` now computes `overlap_ids = set(sampled_clusters) & set(c2_behavior['cluster'])` and reports its size in `c2_1_join_note` UNCONDITIONALLY — before, and independent of, the C1-hash check that gates whether the join is actually trusted. The C1-L1 stratified sample itself (`stratified_cluster_sample` over the 5 named axes) is never adjusted in response to this overlap; the note states this explicitly.

## D. Implementation details (changed since Revision 0)

- `analyze_cluster_label_geometry`: the multimodality block's gating condition changed from `if n_c >= 2 and len(cat_c) > 0 and perm_draws:` to `if n_c >= 2 and len(cat_c) > 0:` — `perm_draws` (possibly `[]` for a degenerate single-label cluster) is still passed through to `label_multimodality_record`, which now handles the empty case internally rather than the caller skipping the whole analysis.
- `write_final_report_md`: a single `mm_dedup = multimodality_df.drop_duplicates(['cluster','token_id'])` is computed once at the top and reused for the opening count, Q5's three tiers, and Q6 — never three different ad-hoc dedup calls that could drift apart.
- `main()`'s structural-relationships loop: `base_controls` is now a list of `(name, array)` pairs; for each `(a, b)` pair, `requested_controls` excludes any control whose NAME equals `a` or `b` before calling `partial_correlation` — this is a first line of defense on top of `partial_correlation`'s own internal value-based guard, so the reported `scope` string (`partial_r_controlling_<names>`) is correct even before the function-level guard would otherwise have caught it.

## E. Leakage prevention

Unchanged from Revision 0 (controller_train/val cache separation not applicable to this experiment, which uses only the datastore cache).

## F. Validation

**29 synthetic checks, 29/29 passed** (isolated from any real cache; run unconditionally before either half of the guard is checked). New since Revision 0: `mst_zero_distance_edges_preserved` (the reviewer's exact `[0,0,10,10]` example — edges `[0,0,10]`, total 10), `mst_all_coincident_still_degenerate`, `mst_mixed_duplicates_not_distorted` (2 coincident + 1 distant point — edges `{0,100}`, median 50, NOT `{100,100}`, median 100), `single_label_cluster_multimodality_not_skipped` (end-to-end through `analyze_cluster_label_geometry`, confirms a real multimodality record exists with `permutation_undefined=True` and a real descriptive classification), `partial_correlation_rejects_self_conditioning`, `partial_correlation_undefined_for_near_self_conditioning`, `benjamini_hochberg_handles_nan`.

**This revision's fixes themselves needed two rounds of correction, found by actually running the tests and the pilot, not by reasoning alone**:
1. The FIRST fix attempt for point 2 (building the graph via an explicit `csr_matrix((data, (row, col)), ...)` triplet constructor instead of `csr_matrix(dense_array)`) was based on a correct diagnosis of ONE cause (dense-conversion drops explicit zeros via `nonzero()`) but turned out not to be the actual mechanism — running `check_coincident_vectors` against it produced `n_edges: 0` for an all-coincident 3-point cluster, revealing that scipy's `minimum_spanning_tree`/`connected_components` treat a stored value of exactly 0 as "no edge" REGARDLESS of how the sparse matrix was built. Replaced with the offset-and-subtract workaround described in Part B, re-verified against all 4 MST tests.
2. The first threshold chosen for `partial_correlation`'s residual-variance guard (1% relative) broke the EXISTING `check_partial_correlation_removes_confound` test (a legitimate real-confound scenario with 1%-scale noise) by misclassifying it as near-self-conditioning. Tightened to `1e-6` relative (near-machine-precision collinearity only), and the new test's perturbation scale was corrected TWICE in response (1e-10 → found to be within `np.allclose`'s default tolerance, so it never reached the second guard at all; 1e-3 → found to be caught by the (at-the-time) 1% guard but not distinguishing it from the confound test's own scale; finally 1e-7, verified to sit strictly between the exact-equality guard's tolerance and the final residual threshold).
3. `benjamini_hochberg`'s existing `p is not None` filter does not catch `np.nan` (`nan is not None` evaluates `True`). Running the FULL pipeline (not just the unit test, which had never exercised a NaN input) on the synthetic pilot showed `p_value_stability_upper_bh` was `NaN` for every single eligible label, including the 17 that had a perfectly well-defined unadjusted p-value — traced to `np.minimum.accumulate` propagating the one real `NaN` (from the one degenerate-cluster label) through the entire reversed-cumulative-minimum computation. Fixed by filtering on `p is not None and np.isfinite(p)`; added `check_benjamini_hochberg_handles_nan`, which also cross-checks the result against re-running BH with the NaN entry removed entirely.

**End-to-end synthetic pilot, re-run after every fix above** (never real data; the same 30-cluster synthetic setup as Revision 0, rebuilt once after the harness's own scratch directory was cleared mid-session — rebuilding it reproduced byte-identical hashes, confirming the setup script itself is deterministic). Confirmed directly from the real output files, not assumed:
- Cluster 19 (a real degenerate single-label cluster in the sample) now has a multimodality record with `permutation_undefined=True`, `p_value_stability_upper=NaN`, and a real descriptive `n_thresholds_candidate_multimodal` value — point 1's fix confirmed end-to-end, not just at the unit-test level.
- `structural_relationships.csv`'s `scope` column now correctly varies per row, e.g. `("R_C","n_j")` → `partial_r_controlling_entropy_rms_dispersion` (excludes `n_j`), `("R_C","rms_dispersion")` → `partial_r_controlling_n_j_entropy` (excludes `rms_dispersion`) — point 3's fix confirmed to actually change behavior, not just pass a unit test.
- `p_value_stability_upper_bh` is now populated for all 17 testable labels (previously all 18, including the valid ones, were `NaN` due to the BH/NaN bug) with sensible values (e.g. the smallest raw p-value 0.032 adjusts to 0.548 across 17 comparisons).
- `final_report.md`'s Q5 now reports three explicitly separate counts ("2 of 18 eligible labels" descriptive, "0 of 18" threshold-robust, "0 of 17 testable labels" permutation-supported) instead of one conflated number.
- `c2_1_join_note` reports "2 of this run's 20 sampled clusters also appear among C2.1's 67 evaluated clusters" even though the hash check correctly fails for this synthetic-vs-real comparison and skips the actual join — point 5's overlap diagnostic confirmed to report independently of the join outcome.
- Re-verified all 4 guard configurations by direct execution after the full rewrite (not just once, at the start) — all four still raise before any directory is created; `results/` confirmed clean afterward.

## G. Estimated peak memory and runtime

Unchanged from Revision 0 (the fixes in this revision do not change the asymptotic cost of any phase): Phase A free; Phase B/C bounded to the 60+8-cluster stratified sample (sum(n_j^2) ≈ 5.38M vs. 52.1M for a full census), expected low tens of minutes at the real scale, no all-datastore pairwise matrix ever constructed.

## H. Known limitations and possible confounding

Unchanged from Revision 0, PLUS:
8. The MST zero-offset workaround (`MST_ZERO_OFFSET = 1e-6`) assumes no real (non-duplicate) pair of points in any single cluster has a true distance smaller than `1e-6` in the datastore's actual units — a reasonable assumption for 768-dimensional GPT-2 hidden states at the scales already observed in C1 (RMS dispersion typically tens to low hundreds), stated explicitly as an assumption rather than a proof.
9. The permutation-supported significance tier (point 4) is still bounded by whatever `N_PERM` (199 at real scale) permutations and the 4 predeclared thresholds this run uses — a label's exact p-value is itself subject to Monte Carlo noise at that permutation count, not an exact analytic value.

## I. Execution guard

Unchanged design from Revision 0 — re-verified by direct execution after this revision's full rewrite (Part F); all 4 configurations still behave correctly.

## J. Execution status

**C1-L1 PREFLIGHT COMPLETE — REAL-DATA EXPERIMENT NOT EXECUTED. AWAITING EXTERNAL REVIEW.**
