"""The retired category entry must forward only to the current discrete plotter."""
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

BASE = Path(__file__).resolve().parents[1]


def load_entry(category):
    folder = BASE / ('3.decoding_' + category)
    names = ('common_settings', 'utils', 'eeg_baseline')
    prior = {name: sys.modules.pop(name, None) for name in names}
    sys.path.insert(0, str(folder))
    try:
        spec = importlib.util.spec_from_file_location('topo_scope_' + category,
            folder / '31.0.group_pattern_topomaps.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.pop(0)
        for name, value in prior.items():
            sys.modules.pop(name, None)
            if value is not None:
                sys.modules[name] = value


class DiscreteTopomapScopeTests(unittest.TestCase):
    def test_retired_entry_routes_main_to_discrete(self):
        module = load_entry('nondiscrete')
        with patch.object(sys, 'argv', ['31.0', '--help']):
            with patch('runpy.run_path', return_value={'main': lambda: 42}) as run:
                self.assertEqual(module.main(), 42)
        self.assertEqual(run.call_args.args[0], str(BASE / '3.decoding_discrete/31.0.group_pattern_topomaps.py'))

    def test_retired_entry_cannot_write_group_maps_through_imported_function(self):
        module = load_entry('nondiscrete')
        with patch.object(module, 'discover_pattern_files', create=True) as discover:
            with self.assertRaisesRegex(RuntimeError, 'discrete'):
                module.run_group_time_resolved_topomaps('unused', 'patterns', 0, .1,
                    'unused', 'unused', legacy_discovery=True)
        discover.assert_not_called()


if __name__ == '__main__':
    unittest.main()
