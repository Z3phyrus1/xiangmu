"""Cross-lock generalization for all: S1->R1, S1->S2, R1->S2."""
from analysis_layout import CROSS_GENERALIZATION_FAMILIES
import temporal_cli

sub = "sub18"
families = ['standard']
n_jobs = 1


def main(argv=None):
    return temporal_cli.cross_main(argv, subject=sub, default_families=families,
        allowed_families=CROSS_GENERALIZATION_FAMILIES['all'], jobs=n_jobs)


if __name__ == "__main__":
    raise SystemExit(main())
