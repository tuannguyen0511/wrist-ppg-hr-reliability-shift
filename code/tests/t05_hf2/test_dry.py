import pathlib,tempfile,sys
from t05_hf2.generate import generate
from t05_hf2.main import check,compare
with tempfile.TemporaryDirectory() as t:
 a=generate(sys.argv[1],pathlib.Path(t)/'a',True);b=generate(sys.argv[1],pathlib.Path(t)/'b',True);check(a);compare(a,b)
