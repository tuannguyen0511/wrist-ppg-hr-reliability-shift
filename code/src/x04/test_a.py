from run_a import *
root=P(sys.argv[1]);alg,locked=modules(root);model=json.loads((root/'outputs/T03/model_final.json').read_text())
with tempfile.TemporaryDirectory() as t:
 out=P(t);rows=[]
 for sid in ['S2','S3']:
  e=np.arange(420000)/700;b=np.arange(38400)/64;a=np.arange(19200)/32
  r=dict(subject=sid,label=np.repeat(np.arange(1,5),105000),signal=dict(chest=dict(ECG=np.exp(-((e%0.8-.4)/.025)**2)[:,None]),wrist=dict(BVP=np.sin(2*np.pi*1.25*b)[:,None],ACC=np.column_stack([np.sin(a),np.cos(a),64+np.sin(2*a)]))))
  p=out/(sid+'.pkl');p.write_bytes(pickle.dumps(r));rr=process(p,alg,locked,model);assert len(rr)==288;rows+=rr;p.unlink()
 write(out/'overlap_check.csv',[dict(wesad='S2',dalia='S1',status='NO_MATCH')]);passed,_=finish(out,rows);assert passed==2
print('SYNTHETIC_PASS')
