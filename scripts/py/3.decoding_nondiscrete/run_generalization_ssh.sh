#!/usr/bin/env bash
# Six independent cross-lock workflows; run this script under nohup over SSH.
set -uo pipefail
cd "$(dirname "$0")" || exit 1
decoding_category="${PWD##*/}"
decoding_category="${decoding_category#3.decoding_}"
case "$decoding_category" in
    discrete|nondiscrete) ;;
    *) echo "ERROR: Place this script in a 3.decoding_discrete or 3.decoding_nondiscrete directory" >&2; exit 1 ;;
esac

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    echo "Usage: bash run_generalization_ssh.sh [--list] [family ...]"
    echo "Default: standard session_compare confidence_conditioned confidence_distance gateabs2 confidence_by_difficulty"
    echo "Each family runs every subject, then its matching group analysis. No Slurm is used."
    exit 0
fi

list_only=0
if [[ "${1:-}" == "--list" ]]; then
    list_only=1
    shift
fi
if [[ "$#" -eq 0 ]]; then
    set -- standard session_compare confidence_conditioned confidence_distance gateabs2 confidence_by_difficulty
fi

plans=()
for family in "$@"; do
    case "$family" in
        standard)
            plan='standard|5.0.single_subject_generalization_all.py|6.0.group_generalization_all_cluster.py|5.0|6.0|9' ;;
        session_compare)
            plan='session_compare|9.0.single_subject_generalization_session_compare.py|10.0.group_generalization_session_compare_cluster.py|9.0|10.0|18' ;;
        confidence_conditioned)
            plan='confidence_conditioned|13.0.single_subject_generalization_confidence_conditioned.py|14.0.group_generalization_confidence_conditioned_cluster.py|13.0|14.0|12' ;;
        confidence_distance)
            plan='confidence_distance|17.0.single_subject_generalization_confidence_distance.py|18.0.group_generalization_confidence_distance_cluster.py|17.0|18.0|12' ;;
        gateabs2)
            plan='gateabs2|21.0.single_subject_generalization_gateabs2.py|22.0.group_generalization_gateabs2_cluster.py|21.0|22.0|9' ;;
        confidence_by_difficulty)
            plan='confidence_by_difficulty|25.0.single_subject_generalization_confidence_by_difficulty.py|26.0.group_generalization_confidence_by_difficulty_cluster.py|25.0|26.0|27' ;;
        *) echo "ERROR: Unknown current workflow: $family" >&2; exit 2 ;;
    esac
    plans+=("$plan")
done

if [[ "$list_only" -eq 1 ]]; then
    for plan in "${plans[@]}"; do
        IFS='|' read -r family single group single_number group_number count <<< "$plan"
        echo "$family: $single_number -> $group_number; conditions=$count"
    done
    exit 0
fi

decoding_python="${DECODING_PYTHON:-/home/ChenQi_13/miniconda3/envs/decoding_env/bin/python}"
[[ -x "$decoding_python" ]] || { echo "ERROR: Python executable missing: $decoding_python" >&2; exit 1; }
for plan in "${plans[@]}"; do
    IFS='|' read -r family single group single_number group_number count <<< "$plan"
    for entry in "$single" "$group"; do
        [[ -f "$entry" ]] || { echo "ERROR: Missing entry: $PWD/$entry" >&2; exit 1; }
    done
done

subjects=()
shopt -s nullglob
for folder in "../../../data/clean_${decoding_category}"/sub*; do
    [[ -d "$folder" ]] || continue
    subject="${folder##*/}"
    [[ "$subject" =~ ^sub[0-9]+$ ]] && subjects+=("$subject")
done
[[ "${#subjects[@]}" -gt 0 ]] || { echo "ERROR: No subjects found under data/clean_${decoding_category}" >&2; exit 1; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

failed_stages=0
for plan in "${plans[@]}"; do
    IFS='|' read -r family single group single_number group_number count <<< "$plan"
    failed_subjects=0
    echo "[$(date '+%F %T')] WORKFLOW_START $family subjects=${#subjects[@]} conditions=$count"
    for subject in "${subjects[@]}"; do
        echo "[$(date '+%F %T')] START $family $subject"
        if "$decoding_python" -u "$single" --subject "$subject" --families "$family" --n-jobs 1; then
            echo "DONE $family $subject"
        else
            echo "FAILED $family $subject"
            failed_subjects=$((failed_subjects + 1))
        fi
    done
    if [[ "$failed_subjects" -gt 0 ]]; then
        echo "GROUP_SKIPPED $family failed_subjects=$failed_subjects; fix and rerun this family"
        failed_stages=$((failed_stages + 1))
    elif "$decoding_python" -u "$group" --families "$family" --n-jobs 1; then
        echo "GROUP_DONE $family"
    else
        echo "GROUP_FAILED $family"
        failed_stages=$((failed_stages + 1))
    fi
    echo "WORKFLOW_FINISHED $family subjects=${#subjects[@]} failed_subjects=$failed_subjects"
done
echo "FINISHED category=$decoding_category workflows=${#plans[@]} failed_stages=$failed_stages"
test "$failed_stages" -eq 0
