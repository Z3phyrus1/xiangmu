"""Generate per-subject/lock/target Python and Slurm pairs, without submission."""
from behavior_difficulty import generate_jobs, DEFAULT_RULE

subjects = 'auto'
load_data = ('s1', 'r1', 's2')
decode_type = ('acc1', 'acc2', 'w1')
definition = DEFAULT_RULE
n_jobs = 4
run_tag = 'behavior1'
max_concurrent = 4

if __name__ == '__main__':
    generate_jobs(subjects, load_data, decode_type, definition, n_jobs, run_tag, max_concurrent)
