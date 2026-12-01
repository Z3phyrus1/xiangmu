"""Group cross-lock generalization for session_compare; training and test locks are distinct."""
from analysis_layout import CROSS_GENERALIZATION_FAMILIES
import cross_generalization_group


def main(argv=None):
    allowed=CROSS_GENERALIZATION_FAMILIES['session_compare']
    return cross_generalization_group.main(argv, default_families=list(allowed),
        allowed_families=allowed, summary_name='session_compare')


if __name__ == "__main__":
    raise SystemExit(main())
