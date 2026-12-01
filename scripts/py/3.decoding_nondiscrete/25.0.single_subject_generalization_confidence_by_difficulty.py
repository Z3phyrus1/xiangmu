"""Cross-lock generalization for confidence_by_difficulty: S1->R1, S1->S2, R1->S2."""
from analysis_layout import CROSS_GENERALIZATION_FAMILIES
import temporal_cli

sub = "sub18"
families = ['confidence_by_difficulty']
n_jobs = 1


def main(argv=None):
    return temporal_cli.cross_main(argv, subject=sub, default_families=families,
        allowed_families=CROSS_GENERALIZATION_FAMILIES['confidence_by_difficulty'], jobs=n_jobs)


if __name__ == "__main__":
    raise SystemExit(main())
