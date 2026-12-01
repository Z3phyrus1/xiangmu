"""Generate confidence_by_difficulty cross-lock tasks; do not reuse historical same-lock jobs."""
from pathlib import Path
from analysis_layout import PROFILES
import temporal_jobs

subjects = "auto"
families = ['confidence_by_difficulty']
run_tag = "crosslocks1"
n_jobs = 1

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[2]
CLEAN_EEG_ROOT = PROJECT_ROOT / "data" / "clean_nondiscrete"
template = SCRIPT_DIR / PROFILES['confidence_by_difficulty']["generalization_subject"]
scripts_folder = SCRIPT_DIR.parent / f"bash_cross_task_generalization_confidence_by_difficulty_{run_tag}_nondiscrete"
dependencies = temporal_jobs.cross_dependencies_for(SCRIPT_DIR)
discover_subjects = temporal_jobs.discover_subjects


def generate_subject_bundle(subject_list, target_dir=None, family_selection=None):
    return temporal_jobs.generate_cross_subject_bundle(subject_list, target_dir,
        families if family_selection is None else family_selection,
        profile='confidence_by_difficulty', script_dir=SCRIPT_DIR, jobs=n_jobs, tag=run_tag)


def main():
    chosen=discover_subjects(CLEAN_EEG_ROOT, subjects)
    output=generate_subject_bundle(chosen)
    print("Generated %d cross-lock Python/shell jobs: %s" % (len(chosen)*len(families),output))


if __name__ == "__main__":
    main()
