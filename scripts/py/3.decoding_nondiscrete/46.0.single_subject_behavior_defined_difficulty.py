"""Decode hard/easy subsets defined by frozen pooled behavior tests."""
from behavior_difficulty import single_cli, DEFAULT_RULE

sub = 'sub18'
load_data = 's1'
decode_type = 'acc1'
definition = DEFAULT_RULE
n_jobs = 4

if __name__ == '__main__':
    single_cli(sub, load_data, decode_type, definition, n_jobs)
