"""ERP cells must use high >= w1 and reject unaudited group polarity."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

REMOTE=Path(__file__).resolve().parents[1]/'3.decoding(remote)'
sys.path.insert(0,str(REMOTE))


def load(name):
    spec=importlib.util.spec_from_file_location('erp_polarity_'+name.split('.')[0],REMOTE/name)
    module=importlib.util.module_from_spec(spec)
    with patch.object(Path,'mkdir'):
        spec.loader.exec_module(module)
    return module


class ERPConfidencePolarityTests(unittest.TestCase):
    def test_saved_abs_and_threshold_reconstruct_high_with_equality(self):
        module=load('server_single_subject_erp_2x2_difficulty_confidence.py')
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder); subject=base/'sub1';subject.mkdir()
            np.savez_compressed(subject/'sub1_confidence_by_difficulty_scores.npz',
                abs1=[.5,1.,1.5],sub2_w1=1.,y_conf=[1,0,0],y_difficulty=[0,0,1],
                times_t1_resp=[0.],times_t2_stim=[0.])
            with patch.object(module,'LABEL_ROOT',base):
                data=module.load_label_npz('sub1')
            np.testing.assert_array_equal(data['y_conf'],[0,1,1])
            self.assertEqual(data['confidence_rule'],'abs1 >= sub2.w1')
            self.assertEqual(data['confidence_label_schema'],'confidence-high-ge-w1-v2')
            with np.load(subject/'sub1_confidence_by_difficulty_scores.npz') as original:
                np.testing.assert_array_equal(original['y_conf'],[1,0,0])

    def test_unknown_saved_label_direction_is_rejected(self):
        module=load('server_single_subject_erp_2x2_difficulty_confidence.py')
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder);(base/'sub1').mkdir()
            np.savez_compressed(base/'sub1/sub1_confidence_by_difficulty_scores.npz',
                y_conf=[0,1,0],y_difficulty=[0,0,1],times_t1_resp=[0.],times_t2_stim=[0.])
            with patch.object(module,'LABEL_ROOT',base):
                with self.assertRaisesRegex(ValueError,'polarity|direction|方向'):
                    module.load_label_npz('sub1')

    def test_group_excludes_old_cells_without_new_polarity_metadata(self):
        module=load('group_erp_2x2_permutation_f.py')
        with tempfile.TemporaryDirectory() as folder:
            files=[]
            for subject,versioned in [('sub1',True),('sub2',False)]:
                path=Path(folder)/subject/f'{subject}_erp_2x2_difficulty_confidence.npz'
                path.parent.mkdir()
                data={'subject':subject,'t1_resp_times':np.arange(3)/100}
                if versioned:
                    data.update(confidence_label_schema='confidence-high-ge-w1-v2',
                                confidence_rule='abs1 >= sub2.w1')
                for index,cell in enumerate(module.CELL_ORDER):
                    data.update({f't1_resp_{cell}_status':'ok',f't1_resp_{cell}_n':10,
                                 f't1_resp_{cell}_meanchan':np.full(3,float(index))})
                np.savez_compressed(path,**data);files.append(str(path))
            with patch.object(module,'find_input_files',return_value=files):
                group=module.load_lock_data('t1_resp')
            self.assertEqual(group['subjects'],['sub1'])
            self.assertEqual(len(group['skipped']),1)
            self.assertIn('confidence',group['skipped'][0]['reason'].lower())


if __name__=='__main__':
    unittest.main()
