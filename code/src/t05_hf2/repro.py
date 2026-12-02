import pathlib,sys,subprocess,tempfile
release=pathlib.Path(__file__).resolve().parent;root=release.parents[1]
sys.path.insert(0,str(root/'src'))
from t05_hf2.main import verify,check,compare
from t05_hf2.generate import generate
verify(root)
subprocess.run([sys.executable,str(release/'run_all_t05_original.py')],check=True)
with tempfile.TemporaryDirectory() as tmp:
 d=generate(root,pathlib.Path(tmp)/'T05_HF2');check(d);compare(root/'outputs/T05_HF2',d)
print('T05_HF2_RUN_ALL_PASS')
