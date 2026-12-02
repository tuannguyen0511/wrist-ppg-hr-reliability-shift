import sys, tempfile, shutil, pathlib, pickle, hashlib, csv, os
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src/t03'))
from pipeline import main

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def fake_setup(target, label_offset=0):
    root=target/'NCHU_5090_A01';shared=target/'Shared_Data'
    (root/'plan').mkdir(parents=True);(root/'outputs/T02_HF3').mkdir(parents=True);(shared/'checksums').mkdir(parents=True)
    da=shared/'extracted/PPG-DaLiA_UCI495';da.mkdir(parents=True)
    source=os.environ.get('T03_FROZEN_PLAN_PATH','/mnt/data/02_Ke_hoach_v3_reframe_A.md')
    shutil.copyfile(source,root/'plan/02_Ke_hoach_v3_reframe_A.md')
    (root/'PROJECT_STATE.md').write_text('project_id: NCHU_5090_A01\ncurrent_gate: G1\nfrozen_protocol: FROZEN G1\nissued_orders: NCHU_5090_A01-T03\n')
    (root/'outputs/T02_HF3/derived_timeline.csv').write_text('device,signal,declared_fs_hz\ne4,BVP,64\ne4,ACC,32\ngalaxy,PPG,25\ngalaxy,ACC,25\n')
    fs=700;t=np.arange(60*fs)/fs
    rng=np.random.default_rng(20261120)
    for z in range(1,16):
        ecg=.0005*rng.standard_normal(len(t))
        for when in np.arange(.5,60,60/72):ecg+=1.7*np.exp(-.5*((t-when)/.015)**2)
        tb=np.arange(60*64)/64;ta=np.arange(60*32)/32
        # Some subjects have distorted frequency to produce error labels.
        signal_ppg=1.4 if z%3==0 else 1.2
        bvp=np.sin(2*np.pi*signal_ppg*tb)+.1*np.sin(4*np.pi*signal_ppg*tb)+.05*rng.standard_normal(len(tb))
        acc=np.column_stack((.02*np.sin(2*np.pi*1*ta),.03*np.cos(2*np.pi*1*ta),np.ones(len(ta))))*64
        acc+=.20*rng.standard_normal(acc.shape)
        label=np.full(27,72+label_offset)
        obj=dict(signal=dict(wrist=dict(BVP=bvp.reshape(-1,1),ACC=acc),chest=dict(ECG=ecg.reshape(-1,1))),label=label,activity=np.zeros(240))
        with (da/f'S{z}.pkl').open('wb') as f:pickle.dump(obj,f)
    with (shared/'checksums/PPG-DaLiA_UCI495_extracted_manifest.tsv').open('w',newline='') as f:
        wr=csv.writer(f,delimiter='\t');wr.writerow(['path','size_bytes','sha256'])
        for p in sorted(da.glob('*.pkl')):wr.writerow([p.name,p.stat().st_size,digest(p)])
    return root,shared

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as d:
        os.environ["HOME"]=d
        os.environ["T03_SYNTHETIC_DOWNLOAD_BASE"]=str(pathlib.Path(d)/"Downloads")
        root,shared=fake_setup(pathlib.Path(d),label_offset=20)
        sys.argv=['t03','--root',str(root),'--shared',str(shared)]
        rc=main();assert rc==20,rc
        assert (root/'outputs/T03/agreement.csv').exists()
        assert not (root/'outputs/T03/model_final.json').exists()
        assert 'STOP' in (root/'reports/NCHU_5090_A01-T03_REPORT.md').read_text()
        audit_path=root/'outputs/T03/FILE_OPEN_AUDIT.txt'
        first_audit_sha=digest(audit_path)
        rc_replay=main();assert rc_replay==20,rc_replay
        assert digest(audit_path)==first_audit_sha, 'AUDIT_CHANGED_ON_STOP_RESUME'
        print('T03_SYNTHETIC_STOP_GATE_PASS')
        print('T03_HF1_STOP_AUDIT_RESUME_SHA_PASS')
    with tempfile.TemporaryDirectory() as d:
        os.environ["HOME"]=d
        os.environ["T03_SYNTHETIC_DOWNLOAD_BASE"]=str(pathlib.Path(d)/"Downloads")
        root,shared=fake_setup(pathlib.Path(d),label_offset=0)
        sys.argv=['t03','--root',str(root),'--shared',str(shared)]
        rc=main();assert rc==0,rc
        assert (root/'outputs/T03/model_final.json').exists()
        assert (root/'outputs/T03/thresholds.json').exists()
        print('T03_SYNTHETIC_PASS_BRANCH_PASS')
        audit_path=root/'outputs/T03/FILE_OPEN_AUDIT.txt'
        first_audit_sha=digest(audit_path)
        rc2=main();assert rc2==0,rc2
        assert digest(audit_path)==first_audit_sha, 'AUDIT_CHANGED_ON_PASS_RESUME'
        print('T03_HF1_PASS_AUDIT_RESUME_SHA_PASS')
        print('T03_SYNTHETIC_RESUME_PASS')
