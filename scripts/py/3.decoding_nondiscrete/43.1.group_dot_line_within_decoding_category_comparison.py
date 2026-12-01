"""Four within-domain confidence curves: discrete versus nondiscrete."""
import sys
from sliding_category_comparison import main as compare_main

load_data = ('s1', 's2')
decode_type = ('w1',)
domain = ('dot', 'line')
n_permutations = 5000


def main(argv=None):
    return compare_main('dotline_within', argv, default_locks=load_data,
        default_targets=decode_type, default_domains=domain, n_permutations=n_permutations)


if __name__ == '__main__':
    sys.exit(main())
