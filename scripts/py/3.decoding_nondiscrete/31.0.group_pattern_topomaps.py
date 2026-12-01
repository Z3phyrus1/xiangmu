"""Historical command forwarded to the current discrete sliding topomap entry.

Nondiscrete group topomap production is retired. Historical numerical files and
frozen deployment archives remain available for provenance.
"""
from pathlib import Path
import runpy
import sys


TARGET = Path(__file__).resolve().parent.parent / '3.decoding_discrete' / Path(__file__).name


def run_group_time_resolved_topomaps(*args, **kwargs):
    raise RuntimeError('Nondiscrete group topomaps are retired; use 3.decoding_discrete/31.0.group_pattern_topomaps.py')


def main():
    saved_path = list(sys.path)
    names = ('common_settings', 'utils', 'eeg_baseline', 'channel_attribution',
             'channel_attribution_cli', 'channel_attribution_group')
    previous = {name: sys.modules.pop(name, None) for name in names}
    sys.path.insert(0, str(TARGET.parent))
    try:
        print('[INFO] Historical topomap entry redirected to discrete analysis.')
        return runpy.run_path(str(TARGET))['main']()
    finally:
        sys.path[:] = saved_path
        for name, module in previous.items():
            sys.modules.pop(name, None)
            if module is not None:
                sys.modules[name] = module


if __name__ == '__main__':
    main()
