import tempfile,sys,json,pathlib
import numpy as np
import torch
from run_b import modules,cnn_path,read,num
root=pathlib.Path(sys.argv[1]);alg,features,cnn,locked=modules(root);torch.set_num_threads(2);cnn.seed_all(20261121)
with tempfile.TemporaryDirectory() as d:
 p=pathlib.Path(d)/'synthetic.pt';torch.save({'state_dict':cnn.DeepPPG().state_dict()},p)
 t=np.arange(640)/64;u=np.arange(320)/32;r={'signal':{'wrist':{'BVP':np.sin(2*np.pi*1.2*t),'ACC':np.column_stack([np.sin(u),np.cos(u),u*0+64])}}}
 h=cnn_path(r,2,alg,features,cnn,[p]*7,torch.device('cpu'));assert h.shape==(2,) and np.isfinite(h).all();print('SYNTHETIC_CNN_PASS windows=2 weights=7 (same synthetic checkpoint, not frozen)')
m=json.loads((root/'outputs/T03B/models_cnn_arm.json').read_text())['cnn_combined'];rows=[r for r in read(root/'outputs/T04/windows_galaxy_HEAD200.csv') if r['device']=='e4'][:20];assert len(rows)==20
s=locked.infer(m,[[num(r[k]) for k in m['features']] for r in rows]);assert np.allclose(s,[num(r['score_CNN_COMBINED']) for r in rows],rtol=0,atol=1e-6);print('HEAD200_SCORE_PASS 20/20 tolerance=1e-6');print('HEAD200_HR_CNN_NOT_TESTABLE: raw spectra and frozen weights absent')
