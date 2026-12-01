"""12.1: compare discrete/nondiscrete confidence sliding curves; run one category copy."""
import sys
from sliding_category_comparison import main as compare_main

# None selects all supported conditions; a string or list narrows the selection.
load_data = None
decode_type = None
direction = None
n_permutations = 5000


def main(argv=None):
    return compare_main('confidence', argv, default_locks=load_data,
        default_targets=decode_type, default_directions=direction,
        n_permutations=n_permutations)


if __name__ == '__main__':
    sys.exit(main())

