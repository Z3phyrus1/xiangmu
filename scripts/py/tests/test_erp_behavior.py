"""Behavior masks must follow recorded trial identity, never epoch row guesses."""
from pathlib import Path
import sys
import tempfile
import unittest

import mne
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from erp_behavior import align_correct_trials, load_behavior


class BehaviorAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.raw_dir = self.root / "eeg"
        self.marker = self.raw_dir / "sub18" / "clr1" / "clr1_sess3-raw.vmrk"
        self.marker.parent.mkdir(parents=True)
        self.behavior = pd.DataFrame({
            "id": [18] * 4, "id_sess": ["18cl03"] * 4, "seq": [1] * 4,
            "acc1": [1, 0, 1, 0], "acc2": [0, 1, 1, 0],
            "r1": [0, 1, 1, 0], "r2": [1, 0, 1, 0],
        })
        codes = [(11, 17, 1, 22, 28, 2), (12, 18, 2, 21, 27, 1),
                 (11, 17, 2, 22, 28, 2), (12, 18, 1, 21, 27, 1)]
        lines = ["Brain Vision Data Exchange Marker File, Version 1.0",
                 "[Marker Infos]", "Mk1=New Segment,,1,1,0"]
        for trial, values in enumerate(codes):
            for offset, code in enumerate(values):
                position = 1001 + trial * 1000 + offset * 100
                lines.append("Mk{}=Stimulus,S {},{},1,0".format(
                    2 + trial * 6 + offset, code, position))
        self.marker.write_text("\n".join(lines), encoding="utf-8")
        self.events = {
            "S1": [[1000, 0, 11], [2000, 0, 12], [3000, 0, 11], [4000, 0, 12]],
            "S2": [[1300, 0, 22], [2300, 0, 21], [3300, 0, 22], [4300, 0, 21]],
        }

    def align(self, lock="S1", indices=None, behavior=None, events=None):
        chosen = np.asarray(self.events[lock] if events is None else events)
        if indices is not None:
            chosen = chosen[indices]
        epochs = mne.EpochsArray(np.zeros((len(chosen), 1, 3)),
                                mne.create_info(["Oz"], 1000, "eeg"),
                                events=chosen, baseline=None, verbose=False)
        task = "task1" if lock == "S1" else "task2"
        path = self.root / ("clean_epochs_{}_ICA_sub18_clr1_sess3-epo.fif".format(task))
        return align_correct_trials(epochs, path,
                                    self.behavior if behavior is None else behavior,
                                    self.raw_dir, "sub18", lock, 3)

    def test_each_stimulus_uses_its_own_accuracy(self):
        mask1, audit1 = self.align("S1")
        mask2, audit2 = self.align("S2")
        self.assertEqual(mask1.tolist(), [True, False, True, False])
        self.assertEqual(mask2.tolist(), [False, True, True, False])
        self.assertEqual(audit1.selected_accuracy.unique().tolist(), ["acc1"])
        self.assertEqual(audit2.selected_accuracy.unique().tolist(), ["acc2"])

    def test_sample_code_identity_maps_nontrivial_epoch_subset(self):
        mask, audit = self.align("S2", indices=[1, 3])
        self.assertEqual(mask.tolist(), [True, False])
        self.assertEqual(audit.trial_index.tolist(), [1, 3])
        self.assertEqual(audit.event_sample.tolist(), [2300, 4300])
        self.assertEqual(audit.epoch_index.tolist(), [0, 1])

    def test_reordered_behavior_response_sequence_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "response"):
            self.align(behavior=self.behavior.iloc[[1, 0, 2, 3]])

    def test_multiple_session_blocks_or_repetitions_are_rejected(self):
        for column, other in [("id_sess", "18xx03"), ("seq", 2)]:
            ambiguous = pd.concat([self.behavior, self.behavior.assign(**{column: other})])
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, "ambiguous"):
                self.align(behavior=ambiguous)

    def test_session_matching_does_not_include_session13(self):
        unrelated = self.behavior.assign(id_sess="18cl13")
        mask, _ = self.align(behavior=pd.concat([unrelated, self.behavior]))
        self.assertEqual(mask.tolist(), [True, False, True, False])

    def test_missing_marker_has_no_ordinal_fallback(self):
        self.marker.unlink()
        with self.assertRaisesRegex(ValueError, "marker"):
            self.align()

    def test_sample_off_by_one_and_wrong_code_are_rejected(self):
        for event in [[1001, 0, 11], [1000, 0, 12]]:
            with self.subTest(event=event), self.assertRaisesRegex(ValueError, "match"):
                self.align(events=[event])

    def test_invalid_offset_and_response_labels_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "binary"):
            self.align(behavior=self.behavior.assign(acc1=[1, 0, np.nan, 1]))
        original = self.marker.read_text(encoding="utf-8")
        self.marker.write_text(original.replace("S 17,", "S 18,"), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "offset"):
            self.align()

    def test_load_behavior_preserves_rows_and_validates_columns(self):
        path = self.root / "behavior.txt"
        self.behavior.to_csv(path, sep=";", index=False)
        pd.testing.assert_frame_equal(load_behavior(path), self.behavior)
        self.behavior.drop(columns="acc2").to_csv(path, sep=";", index=False)
        with self.assertRaisesRegex(ValueError, "acc2"):
            load_behavior(path)


if __name__ == "__main__":
    unittest.main()
