"""R1 input alignment must preserve real trials and skip absent EEG."""
import contextlib
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import mne
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

class IdiAlignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec=importlib.util.spec_from_file_location("idi_alignment",str(ROOT/"32.0.server_single_subject_idi_c.py"))
        cls.module=importlib.util.module_from_spec(spec); spec.loader.exec_module(cls.module)

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name); self.eeg=self.root/"clean"; (self.eeg/"sub79").mkdir(parents=True)
        rows=[]
        for session in (1,2):
            for trial in range(6):
                for decision in (1,2):
                    rows.append(dict(id=79,session=session,id_sess="79_%d"%session,block=1,
                        trial=trial+1,decision=decision,task="motion",acc=(trial+decision)%2,s=.5))
        self.long=pd.DataFrame(rows)
        self.behavior=self.module.data_nu_to_wide_trials(self.long,79,[1,2])

    def save_epochs(self,session,ids):
        ids=np.array(ids,dtype=int)
        metadata=pd.DataFrame(dict(subject="sub79",session=session,lock="r1",trial_id=ids,
            n_trials=6,recording="rec",trial_key=["sub79:sess%d:rec:%d"%(session,i) for i in ids],
            s1b_schema="s1-common-mean-v2",s1b_applied=False,s1b_start_s=-1.2,s1b_end_s=0.,s1b_uV__Cz=0.))
        values=np.broadcast_to(ids[:,None,None]*1e-6,(len(ids),1,131)).copy()
        epochs=mne.EpochsArray(values,mne.create_info(["Cz"],100,"eeg"),metadata=metadata,tmin=-.5,verbose=False)
        path=self.eeg/"sub79"/("clean_epochs_response1_ICA_rec_sess%d-epo.fif"%session)
        epochs.save(str(path),overwrite=True,verbose=False)
        return path

    def test_bad_behavior_rows_keep_original_trial_ids(self):
        self.long.loc[(self.long.session==1)&(self.long.trial==2)&(self.long.decision==1),"acc"]=np.nan
        result=self.module.data_nu_to_wide_trials(self.long,79,[1,2])
        session=result[result.session==1]
        self.assertEqual(session._behavior_trial_id.tolist(),[0,2,3,4,5])
        self.assertEqual(session._behavior_n_trials.unique().tolist(),[6])

    def test_dropped_eeg_trials_and_absent_session_use_only_matched_rows(self):
        self.save_epochs(1,[0,2,5])
        with patch.object(self.module,"EEG_ROOT",self.eeg):
            epochs,aligned,audit=self.module.load_aligned_response1("sub79",self.behavior,
                crop_tmin=-.5,crop_tmax=.8,resample_hz=100)
        self.assertEqual(aligned.trial.tolist(),[1,3,6])
        self.assertEqual(aligned._epoch_trial_id.tolist(),[0,2,5])
        np.testing.assert_allclose(epochs.get_data()[:,0,0]*1e6,[0,2,5],atol=1e-5)
        self.assertEqual(audit["n_behavior_without_eeg"],9)
        self.assertEqual(audit["missing_sessions"],[2])

    def test_no_subject_eeg_returns_a_skip_instead_of_aborting(self):
        args=self.module.build_arg_parser().parse_args(["--subject","sub79"])
        path=self.root/"data_nu.txt"; self.long.to_csv(path,sep=";",index=False); args.behavior_path=str(path)
        with patch.multiple(self.module,EEG_ROOT=self.root/"absent",RESULT_ROOT=self.root/"results",FIGURE_ROOT=self.root/"figures"):
            result=self.module.run_subject(args)
        self.assertEqual(result["status"],"skipped")
        self.assertIn("EEG",result["reason"])
        status=list((self.root/"results").rglob("*run_status*.csv"))
        self.assertEqual(len(status),1)

    def test_invalid_behavior_does_not_shift_remaining_eeg_labels(self):
        self.long.loc[(self.long.session==1)&(self.long.trial==2)&(self.long.decision==1),"acc"]=np.nan
        behavior=self.module.data_nu_to_wide_trials(self.long,79,[1,2])
        self.save_epochs(1,[0,1,2,5])
        with patch.object(self.module,"EEG_ROOT",self.eeg):
            epochs,aligned,audit=self.module.load_aligned_response1("sub79",behavior)
        self.assertEqual(aligned.trial.tolist(),[1,3,6])
        self.assertEqual(len(epochs),3)
        self.assertEqual(audit["n_eeg_without_behavior"],1)

    def test_duplicate_trial_ids_are_errors_not_silent_missing_data(self):
        path=self.save_epochs(1,[0,2,5]); epochs=mne.read_epochs(str(path),preload=True,verbose=False)
        epochs.metadata.loc[1,"trial_id"]=0; epochs.save(str(path),overwrite=True,verbose=False)
        with patch.object(self.module,"EEG_ROOT",self.eeg),self.assertRaisesRegex(RuntimeError,"trial_id"):
            self.module.load_aligned_response1("sub79",self.behavior)

if __name__=="__main__":
    unittest.main()
