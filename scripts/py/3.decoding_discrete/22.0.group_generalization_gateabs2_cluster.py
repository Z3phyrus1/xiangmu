"""Group cross-lock generalization for gateabs2; training and test locks are distinct."""
from analysis_layout import CROSS_GENERALIZATION_FAMILIES
import cross_generalization_group


def main(argv=None):
    allowed=CROSS_GENERALIZATION_FAMILIES['gateabs2']
    return cross_generalization_group.main(argv, default_families=list(allowed),
        allowed_families=allowed, summary_name='gateabs2')


if __name__ == "__main__":
    raise SystemExit(main())
