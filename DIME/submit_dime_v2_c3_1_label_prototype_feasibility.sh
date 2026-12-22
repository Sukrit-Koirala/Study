#!/bin/bash
#SBATCH --job-name=dime_v2_c3_1_label_prototype_feasibility
#SBATCH --partition=gpuGeneral
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/home/sukrit.koirala/ondemand/upload_me/Research/Study/DIME/logs/dime_v2_c3_1_label_prototype_feasibility-%j.out
#SBATCH --error=/home/sukrit.koirala/ondemand/upload_me/Research/Study/DIME/logs/dime_v2_c3_1_label_prototype_feasibility-%j.err

# DIME-V2 Experiment C3.1: Label-Conditioned Prototype Compression --
# Predictive Distortion vs. Storage.
#
# Loads C1's PERSISTED cluster artifact (verified by SHA-256 against both
# the externally supplied expected hashes and the artifact's own
# construction_fingerprint.json) -- never retrains MiniBatchKMeans. Reuses
# C2.1's exact reference local-retrieval definitions and centroid-routing
# convention verbatim (imported, not reimplemented). Prioritizes C1-L1's
# real sampled cluster set for this experiment's own cluster sample.
#
# Compares 6 compression methods per sampled cluster (identity reference,
# one centroid/medoid per label, 2/3 k-means prototypes per label,
# storage-matched raw-subset baselines over 5 seeds, and the existing
# DIME-V1 static histogram) against C2.1's exact local retrieval formula,
# via a virtual-replica top-m' operator that reduces EXACTLY to the
# uncompressed reference whenever every prototype has weight 1.
#
# Went through two external review rounds before this run was authorized:
#   - Revision 0 -> Revision 1 (7 points): storage bytes for every spatial
#     method are now measured from the actual constructed float32/int32
#     representation array, not an assumed formula, and Methods B/D's
#     newly-synthesized coordinates are genuinely float32-quantized at
#     construction (Methods A/C/E, which hold literal original
#     observations, are deliberately left unrequantized); Method E's 5
#     seeds are preserved individually all the way through to
#     query_level_distortion.csv instead of being pre-averaged away, and
#     matched_budget_comparisons.csv's sign convention was corrected
#     (the prior field computed the right quantity under a name that
#     claimed the opposite sign); the secondary count-weighted-full
#     sensitivity operator is now actually evaluated against held-out
#     queries (not just a synthetic-only claim); the previously-discarded
#     centroid-routing weight is now threaded through to a routing-mass-
#     weighted summary alongside the retained unweighted one; failure_cases.md
#     gained full per-selected-prototype diagnostic detail across 3 named
#     cases; distinct-label/singleton-label counts are cross-checked
#     directly against datastore values, and the distortion-vs-storage
#     figure now overlays an actually-computed non-dominated Pareto
#     frontier instead of being labeled one without computing it.
#   - Revision 1 -> Revision 2 (5 targeted corrections, conditionally
#     approved core design): capacity-undersubscription is now measured
#     against each cluster's own m'=min(M_LOCAL, n_c), not an unconditional
#     M_LOCAL; the Pareto-frontier tie-break now keeps only the lowest-
#     distortion point among equal-storage candidates; the float32 storage
#     convention assumed for Methods A/C/E is now verified directly against
#     the datastore's actual loaded dtype and its exact float64 round-trip
#     before any accounting relies on it; C1 consistency checks now require
#     the expected columns, verify cluster IDs are unique and exactly
#     range(N_CLUSTERS), and never silently skip a missing-row/column
#     comparison; and matched_budget_comparisons.csv now reports the
#     variability ACROSS Method E's 5 seed-level mean differences,
#     explicitly distinct from the pre-existing pooled standard deviation.
#
# 33/33 synthetic correctness checks pass (isolated from any real cache,
# run unconditionally before either half of the execution guard is
# checked). The full pipeline was pilot-tested against synthetic data only
# after every fix above -- never against real data -- including
# re-verifying all 4 real-data-guard configurations raise correctly with
# zero filesystem trace. See DIME_V2_C3_1_PREFLIGHT_REVIEW.md (Revision 2
# Addendum) for the full verification record.
#
# Execution guard: this script sets BOTH DIMEV2C31_MODE=real_approved and
# DIMEV2C31_APPROVED=1 below -- both are required unconditionally for the
# real-data pipeline to run at all (see
# run_dime_v2_c3_1_label_prototype_feasibility.py's module docstring /
# DIME_V2_C3_1_PREFLIGHT_REVIEW.md). A run that omits either, or that
# points DIMEV2C31_CACHE_DIR anywhere other than the real cache, is
# refused before any directory is created or any file written.
set -e
echo "DIME-V2 C3.1 job started: $(date)"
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
export DIMEV2C31_MODE=real_approved
export DIMEV2C31_APPROVED=1

python -u $BASE/DIME/run_dime_v2_c3_1_label_prototype_feasibility.py

echo "DIME-V2 C3.1 job done: $(date)"
