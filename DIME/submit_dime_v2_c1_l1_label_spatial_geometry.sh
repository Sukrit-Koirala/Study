#!/bin/bash
#SBATCH --job-name=dime_v2_c1_l1_label_spatial_geometry
#SBATCH --partition=gpuGeneral
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/home/sukrit.koirala/ondemand/upload_me/Research/Study/DIME/logs/dime_v2_c1_l1_label_spatial_geometry-%j.out
#SBATCH --error=/home/sukrit.koirala/ondemand/upload_me/Research/Study/DIME/logs/dime_v2_c1_l1_label_spatial_geometry-%j.err

# DIME-V2 Experiment C1-L1: Label-Conditioned Spatial Geometry and
# Multimodality Audit.
#
# Loads C1's PERSISTED cluster artifact (verified by SHA-256 against both
# the externally supplied expected hashes and the artifact's own
# construction_fingerprint.json) -- never retrains MiniBatchKMeans. Uses
# only the datastore cache (no ct/val queries needed -- this experiment is
# purely about hidden-state geometry and token labels, not retrieval).
#
# Phase A (full structural census over all 3,811 clusters) is read
# entirely from C1's own cluster_statistics.csv -- no new computation.
# Phase B/C (label-conditioned pairwise-distance statistics, a 199-
# permutation frequency-preserving null model, and connectivity/MST-based
# spatial multimodality of individual repeated labels) run on a stratified
# sample of 60 clusters (over n_j, entropy, repetition prevalence, RMS
# dispersion, and query-routing traffic) plus up to 8 deliberately unusual
# clusters -- per the preflight's own resource estimate (sum(n_j^2) over
# this sample ~5.4M vs. ~52M for a full 3,811-cluster census), bounded
# scope, not a silent reduction.
#
# Went through two external review rounds before this run was authorized:
#   - Revision 0 -> Revision 1 (6 points): single-label clusters no longer
#     skip descriptive multimodality analysis (only the naturally
#     undefined permutation significance test is skipped, flagged via
#     permutation_undefined); fixed a real MST bug where scipy's
#     minimum_spanning_tree/connected_components treat a stored value of
#     exactly 0 as "no edge" regardless of how the sparse matrix is built
#     (fixed with the standard offset-and-subtract workaround, verified
#     against the reviewer's own [0,0,10,10] coincident-point example);
#     fixed partial_correlation self-conditioning (a real bug where
#     structural-relationship pairs were controlling for the same variable
#     being correlated); added a real permutation-based significance test
#     on the multimodality stability statistic itself (BH-corrected across
#     all eligible labels), clearly separated from the pre-existing
#     descriptive heuristic; C2.1 cluster-overlap is now reported
#     unconditionally, independent of whether the C1-hash check passes;
#     fixed an eligible-label undercount and split the final report into
#     three explicit evidence tiers (descriptive / threshold-robust /
#     permutation-supported).
#   - Caught and fixed during this revision's own re-validation (not found
#     by external review): benjamini_hochberg's None-filter didn't catch
#     NaN, silently corrupting every adjusted p-value via
#     np.minimum.accumulate's NaN propagation once the real pipeline fed
#     it a pandas column containing one undefined (degenerate-cluster)
#     p-value.
#
# 29/29 synthetic correctness checks pass (isolated from any real cache,
# run unconditionally before either half of the execution guard is
# checked). The full pipeline was pilot-tested against synthetic data only
# after every fix above -- never against real data -- including
# re-verifying all 4 real-data-guard configurations raise correctly with
# zero filesystem trace.
#
# Execution guard: this script sets BOTH DIMEV2C1L1_MODE=real_approved and
# DIMEV2C1L1_APPROVED=1 below -- both are required unconditionally for the
# real-data pipeline to run at all (see run_dime_v2_c1_l1_label_spatial_geometry.py's
# module docstring / DIME_V2_C1_L1_PREFLIGHT_REVIEW.md Part I). A run that
# omits either, or that points DIMEV2C1L1_CACHE_DIR anywhere other than the
# real cache, is refused before any directory is created or any file written.
set -e
echo "DIME-V2 C1-L1 job started: $(date)"
echo "Node: $(hostname)"

BASE=/home/sukrit.koirala/ondemand/upload_me/Research/Study
cd $BASE/DIME

if [ -f "venv/bin/activate" ]; then
    source venv/bin/activate
elif [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
    conda activate region_tokenizer 2>/dev/null || conda activate base
elif [ -f "$HOME/miniconda3/bin/activate" ]; then
    source "$HOME/miniconda3/bin/activate"
    conda activate region_tokenizer 2>/dev/null || conda activate base
fi

python -c "import numpy, pandas, sklearn, scipy, matplotlib" 2>/dev/null || \
    pip install -r $BASE/GPT_Module/requirements.txt --quiet

echo "scikit-learn version actually used for this run:"
python -c "import sklearn; print(sklearn.__version__)"

# Required, unconditionally, for the real-data pipeline to run at all.
export DIMEV2C1L1_MODE=real_approved
export DIMEV2C1L1_APPROVED=1

python -u $BASE/DIME/run_dime_v2_c1_l1_label_spatial_geometry.py

echo "DIME-V2 C1-L1 job done: $(date)"
