"""X2 DaLiA label integrity only; does not evaluate AUROC/AUPRC."""
import pathlib,pandas as pd,numpy as np
from verify import require
CLASS='EXPLORATORY_POST_G3'

def source_label_audit(root):
 p=pathlib.Path(root)/'outputs/T03/windows_dalia.csv'
 a=pd.read_csv(p,keep_default_na=False,low_memory=False)
 required={'ecg_valid','ppg_missing','err_bpm','y_error_gt5','subject'}
 require(required<=set(a.columns),'X01_X2_SOURCE_LABEL_COLUMNS_MISSING')
 valid=a.ecg_valid.astype(str).str.upper().eq('YES') & ~a.ppg_missing.astype(str).str.upper().eq('YES')
 err=pd.to_numeric(a.err_bpm,errors='coerce')
 labels=pd.to_numeric(a.y_error_gt5,errors='coerce')
 ready=valid&np.isfinite(err)
 require(np.isfinite(labels[ready]).all(),'X01_X2_SOURCE_LABEL_MISSING')
 match=(err[ready].to_numpy()>5).astype(int)
 frozen=labels[ready].to_numpy(dtype=int)
 mismatch=int(np.count_nonzero(match!=frozen))
 require(mismatch==0,'X01_X2_DALIA_FROZEN_LABEL_MISMATCH:'+str(mismatch))
 return pd.DataFrame([dict(dataset='PPG-DaLiA',arm='WELCH',score='COMBINED',n_subjects=int(a.loc[ready,'subject'].nunique()),n_ecg_valid_reported=int(ready.sum()),n_error_gt5=int(match.sum()),n_frozen_label_gt5=int(frozen.sum()),label_mismatch=mismatch,analysis_class=CLASS)])
