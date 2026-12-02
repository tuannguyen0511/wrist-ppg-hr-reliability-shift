"""Synthetic numerical, graph and guard tests. No real inputs or outcomes."""
import ast, copy, hashlib, json, os, sys, tempfile, types, unittest, zipfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy.stats import norm,laplace
import run_diag as d

class Layer:
    def __init__(self,name,weights):self.name=name;self.w=weights
    def get_weights(self):return self.w
class Model:
    def __init__(self,layers):self.layers=layers;self.weights=[a for l in layers for a in l.w]

def cfg():
    return {'layers':[{'class_name':'LSTM','config':{'name':f'lstm{i}','dropout':.1,'recurrent_dropout':0.},'inbound_nodes':[[['input',0,0,{'training':True}]]]} for i in range(2)]+[{'class_name':'Dropout','config':{'name':'dropout','rate':.2},'inbound_nodes':[]}]}

class Tests(unittest.TestCase):
    def test_all_weights_including_nontrainable(self):
        a=Model([Layer('bn',[np.ones(2,np.float32),np.zeros(2,np.float32)]),Layer('dense',[np.ones((2,2),np.float32)])]);b=copy.deepcopy(a);b.layers.reverse()
        self.assertEqual(d.weights_diff(a,b),(0.,3));b.layers[1].w[1][0]=.25
        self.assertEqual(d.weights_diff(a,b),(.25,3));b.layers.pop();self.assertRaises(d.IntegrityError,d.weights_diff,a,b)
    def test_graph_flags_and_clone_config(self):
        a=cfg();snapshot=copy.deepcopy(a);b=d.dropout_off_config(a)
        self.assertEqual(a,snapshot);self.assertEqual([v['dropout'] for v in d.lstm_flags(b).values()],[0.,0.]);self.assertTrue(all(v['training_arguments']==[True] for v in d.lstm_flags(b).values()));self.assertEqual(a['layers'][-1],b['layers'][-1])
        a['layers'][0]['inbound_nodes']=[{'args':[],'kwargs':{'training':True}}];self.assertEqual(d.lstm_flags(a)['lstm0']['training_arguments'],[True]);a['layers'][0]['inbound_nodes']=[];self.assertEqual(d.lstm_flags(a)['lstm0']['training_arguments'],[])
    def test_prior_refit_exact_upstream(self):
        p=Path(os.environ.get('DIAG_TEST_SOURCE',Path.cwd()/'.x06_tools/BeliefPPG_source.zip'))
        self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),'4ac90f9a31401bdae05e6329c086cffb8f8ac5aee25cd7eb5b80b13bd1e2bab1')
        with zipfile.ZipFile(p) as z:
            tree=ast.parse(z.read('beliefppg/model/prior_layer.py'));source=ast.parse(z.read('beliefppg/model/timedomain_backbone.py'))
        cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='PriorLayer');methods=[x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name in ('hr','_fit_distr','fit_layer')]
        self.assertEqual(len(methods),3)
        # Use actual upstream SciPy fit code with a float32 constant shim, not a TF runtime test.
        ns={'np':np,'norm':norm,'laplace':laplace,'tf':types.SimpleNamespace(constant=lambda x,dtype:np.asarray(x,dtype=dtype))}
        shim=ast.ClassDef(name='SyntheticPrior',bases=[],keywords=[],body=methods,decorator_list=[]);exec(compile(ast.fix_missing_locations(ast.Module(body=[shim],type_ignores=[])),'prior_layer_exact.py','exec'),ns)
        def fit(ys):
            o=ns['SyntheticPrior']();o.dim=8;o.min_hz=.5;o.max_hz=3.5;o.fit_layer(ys,distr='gauss');return o.transition_prior
        ys=[np.asarray(70+i+4*np.sin(np.arange(12)/3+i),np.float32) for i in range(12)]
        a=fit(ys);self.assertEqual(d.maxdiff(a,fit(ys)),0.);ys[0][3]+=10;self.assertGreater(d.maxdiff(a,fit(ys)),0.)
        lstm_calls=[x for x in ast.walk(source) if isinstance(x,ast.Call) and isinstance(x.func,ast.Call) and isinstance(x.func.func,ast.Name) and x.func.func.id=='LSTM']
        self.assertEqual(len(lstm_calls),2)
        for node in lstm_calls:
            self.assertEqual(next(k.value.value for k in node.keywords if k.arg=='training'),True);self.assertEqual(next(k.value.value for k in node.func.keywords if k.arg=='dropout'),.1)
        print('EXACT_UPSTREAM_PRIOR_REFIT_SYNTHETIC_PASS; LSTM_SOURCE_FLAGS_PASS',flush=True)
    def test_mc_summary_inclusive_and_sample_sd(self):
        a=np.stack([np.full((4,3),i,dtype=float) for i in range(10)]);r=np.array([[0,0,0],[9,9,9],[4,10,-1],[10,4,4]],float)
        s,f=d.mc_summary(a,r);self.assertEqual(f,{'HR_BELIEF':.75,'ENTROPY':.75,'STD':.75});self.assertAlmostEqual(s['STD']['P95'],np.std(np.arange(10),ddof=1));self.assertEqual(s['HR_BELIEF']['median'],s['HR_BELIEF']['max'])
        a[0,0,0]=np.nan;self.assertRaises(d.IntegrityError,d.mc_summary,a,r)
    def test_verdict_exact_and_boundaries(self):
        a={'weights':0.,'prior':0.};f={'HR_BELIEF':.70};self.assertEqual(d.verdict(a,True,f),(True,[]));self.assertEqual(d.verdict({'weights':1e-12,'prior':0},False,{'HR_BELIEF':.6999}),(False,['D1','D3','D5']));self.assertEqual(d.verdict(a,True,{'HR_BELIEF':.699999}),(False,['D5']))
        self.assertEqual(d.maxdiff([0],[d.TOL]),d.TOL);self.assertGreater(d.maxdiff([0],[d.TOL+1e-10]),d.TOL)
    def test_diff_shape_and_finite(self):
        self.assertEqual(d.variable_diff(np.ones((3,3)),np.zeros((3,3))),dict.fromkeys(d.VARIABLES,1.));self.assertRaises(d.IntegrityError,d.maxdiff,[0],[0,1]);self.assertRaises(d.IntegrityError,d.maxdiff,[0],[np.inf])
    def test_c0_source_lock(self):
        p=Path(os.environ.get('DIAG_TEST_C0',Path.cwd()/'src/x06/c0/run_c0.py'));self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),d.C0_SHA)
        t=ast.parse(p.read_bytes());fn=next(x for x in t.body if isinstance(x,ast.FunctionDef) and x.name=='preflight');names={x.func.attr if isinstance(x.func,ast.Attribute) else x.func.id for x in ast.walk(fn) if isinstance(x,ast.Call) and isinstance(x.func,(ast.Name,ast.Attribute))};self.assertTrue({'verify_g2c','verify_stage','verify_dalia','amendment','reference_s2','read_grid','env_gate'}<=names)
        # C0 preflight contains no inference or publication call.
        self.assertFalse({'compute','publish','gpu_infer_factory','bridge'}&names)
        t=ast.parse(Path(d.__file__).read_bytes());calls={x.func.attr for x in ast.walk(t) if isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute)};self.assertFalse({'save','save_weights','fit','publish','bridge','write_text','write_bytes','to_csv'}&calls)
        print('C0_PREFLIGHT_SOURCE_LOCK_PASS; NO_MODEL_SAVE_OR_BRIDGE_CALLS',flush=True)
    def test_preflight_stop(self):
        with patch.object(d,'preflight',side_effect=d.IntegrityError('synthetic')),patch.object(d,'diagnostic') as run,patch.object(d,'emit'):
            self.assertEqual(d.main(),41);run.assert_not_called()
    def test_stage_recheck_no_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            st=Path(tmp);p=st/'SHA256SUMS.txt';p.write_bytes(b'original');c=types.SimpleNamespace(verify_stage=lambda *x:None,amendment=lambda *x:None,G2C='h',OUT='inference/dalia_belief_bridge.csv');b1=types.SimpleNamespace(parse_sums=lambda p:{'a':'h'},verify_g2c=lambda *x:None);state=(c,b1,{'a':'h'},b'original')
            with patch.object(d,'ST',st),patch.object(d,'emit'):
                d.final_verify(state);self.assertEqual(p.read_bytes(),b'original');p.write_bytes(b'changed');self.assertRaises(d.IntegrityError,d.final_verify,state);self.assertEqual(p.read_bytes(),b'changed')
if __name__=='__main__':unittest.main(verbosity=2)
