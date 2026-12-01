"""Group cross-lock generalization for confidence_by_difficulty; training and test locks are distinct."""
from analysis_layout import CROSS_GENERALIZATION_FAMILIES
import cross_generalization_group


def main(argv=None):
    allowed=CROSS_GENERALIZATION_FAMILIES['confidence_by_difficulty']
    return cross_generalization_group.main(argv, default_families=list(allowed),
        allowed_families=allowed, summary_name='confidence_by_difficulty')


if __name__ == "__main__":
    raise SystemExit(main())
