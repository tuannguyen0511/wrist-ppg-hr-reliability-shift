#!/usr/bin/env python3
"""Stdlib-only Windows launcher. No target inputs or model code executed here."""
import os
import sys
import subprocess
import uuid
from pathlib import Path
sys.dont_write_bytecode=True
import run_x07a as r


def child(cmd,env,cwd,log=None):
    p=subprocess.run([str(x) for x in cmd],cwd=str(cwd),env=env,
                     stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf-8',errors='replace')
    if log is not None:r.put_text(log,p.stdout)
    return p


def pip_install(py,args,env,cwd,log):
    p=child([py,'-s','-B','-m','pip','--isolated','--disable-pip-version-check','--no-input',
             '--require-virtualenv','install','--only-binary=:all:','--no-cache-dir',*args],env,cwd,log)
    if p.returncode:
        low=p.stdout.lower()
        if 'no matching distribution found' in low or 'could not find a version that satisfies' in low:
            r.fail('BINARY_WHEEL_UNAVAILABLE',str(log))
        r.fail('ENVIRONMENT_INSTALL_FAIL',str(log))


def main():
    root=Path.cwd().resolve();folder=Path(__file__).resolve().parent;token=uuid.uuid4().hex
    env=os.environ.copy()
    for k in ('PYTHONPATH','PYTHONHOME','PYTHONSTARTUP','PYTHONOPTIMIZE'):env.pop(k,None)
    env.update(r.THREAD_ENV);os.environ.update(r.THREAD_ENV)
    audit=r.OpenAudit(root,'LAUNCH');audit.install();audit_path=folder/f'launch_audit_{token}.txt'
    try:
        if folder!=root/r.PACKAGE_REL:r.fail('PROJECT_CONTEXT_MISMATCH','BLOCKED')
        r.project_check(root);r.output_guard(root);r.python_check();r.package_check(folder);r.preflight(root)
        print('LAUNCH_PREFLIGHT_PASS INPUT_SHA=6/6 PACKAGE_SHA=5/5',flush=True)
        tmp=folder/f'runtime_tmp_{token}';tmp.mkdir(exist_ok=False)
        env.update(TMP=str(tmp),TEMP=str(tmp),TMPDIR=str(tmp))
        v=root/'.venv_x07';py=v/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
        if not r.present(v):
            # venv and ensurepip are part of Python's standard runtime. The subprocess
            # receives no research input; all installed packages are wheels.
            p=child([sys.executable,'-s','-B','-m','venv',v],env,folder,folder/f'venv_{token}.log')
            if p.returncode:r.fail('VENV_CREATION_FAIL',str(folder/f'venv_{token}.log'))
            if not py.is_file():r.fail('PYTHON_3.11_UNAVAILABLE')
            pip_install(py,['-r',root/'configs/t03_requirements.lock'],env,v,folder/f'pip_{token}.log')
        elif not v.is_dir() or not py.is_file():r.fail('EXISTING_VENV_INVALID')
        code=('import sys; from pathlib import Path; sys.path.insert(0,sys.argv[1]); import run_x07a as r; '
              'assert Path(sys.prefix).resolve()==Path(sys.argv[2]).resolve(); r.versions(require_joblib=False)')
        p=child([py,'-s','-B','-c',code,folder,v],env,v,folder/f'env_pre_{token}.log')
        if p.returncode:
            for c in ('PYTHON_3.11_UNAVAILABLE','PYTHON_VERSION_MISMATCH','ENVIRONMENT_PACKAGE_MISSING','ENVIRONMENT_VERSION_MISMATCH'):
                if c in p.stdout:r.fail(c,str(folder/f'env_pre_{token}.log'))
            r.fail('ENVIRONMENT_CHECK_FAIL',str(folder/f'env_pre_{token}.log'))
        p=child([py,'-s','-B','-c','import importlib.metadata as m; print(m.version("joblib"))'],env,v)
        if p.returncode:
            # Only a genuinely missing joblib permits this extra installation.
            if 'PackageNotFoundError' not in p.stdout:r.fail('ENVIRONMENT_CHECK_FAIL')
            pip_install(py,['joblib'],env,v,folder/f'joblib_{token}.log')
        # Check exact versions and interpreter before tests, including an existing venv.
        code=('import sys; sys.path.insert(0,sys.argv[1]); import run_x07a as r; '
              'r.versions()')
        p=child([py,'-s','-B','-c',code,folder],env,v,folder/f'env_{token}.log')
        if p.returncode:
            for c in ('PYTHON_3.11_UNAVAILABLE','PYTHON_VERSION_MISMATCH','ENVIRONMENT_PACKAGE_MISSING','ENVIRONMENT_VERSION_MISMATCH'):
                if c in p.stdout:r.fail(c,str(folder/f'env_{token}.log'))
            r.fail('ENVIRONMENT_CHECK_FAIL',str(folder/f'env_{token}.log'))
        p=child([py,'-s','-B','-m','pip','--isolated','--disable-pip-version-check','check'],env,v,folder/f'pip_check_{token}.log')
        if p.returncode:r.fail('ENVIRONMENT_DEPENDENCY_CHECK_FAIL',str(folder/f'pip_check_{token}.log'))
        print('ENVIRONMENT_PASS=YES',flush=True)
        test_log=folder/f'tests_{token}.log';test_audit=folder/f'test_audit_{token}.txt'
        p=child([py,'-s','-B',folder/'test_x07a.py','--frozen-source',root/'src/t03/algorithms.py',
                 '--audit-output',test_audit],env,root,test_log)
        if p.returncode or not test_audit.is_file():r.fail('SYNTHETIC_TESTS_FAIL',str(test_log))
        print('SYNTHETIC_TESTS_PASS=YES LOG='+str(test_log),flush=True)
        # Check again immediately before delegating to the one-time runner.
        r.output_guard(root)
        if audit.blocked:r.fail('FILE_OPEN_BLOCKED')
        tests=test_audit.read_text(encoding='utf-8')
        with audit_path.open('x',encoding='utf-8',newline='\n') as f:f.write(audit.text()+tests)
        # Do not capture the runner; its gate and handoff are the terminal output.
        rc=subprocess.run([str(py),'-s','-B',str(folder/'run_x07a.py'),'--launch-audit',str(audit_path)],
                          cwd=str(root),env=env).returncode
        return rc
    except Exception as e:
        code=e.code if isinstance(e,r.Stop) else ('FILE_OPEN_BLOCKED' if isinstance(e,PermissionError) and str(e)=='FILE_OPEN_BLOCKED' else type(e).__name__)
        detail=e.detail if isinstance(e,r.Stop) else ''
        if folder==root/r.PACKAGE_REL and not r.present(audit_path):
            try:r.put_text(audit_path,audit.text())
            except Exception:pass
        if code=='PROJECT_CONTEXT_MISMATCH':print('PROJECT_CONTEXT_MISMATCH: BLOCKED',flush=True)
        r.print_handoff('STOP:'+code,DETAIL=detail,AUDIT=audit_path,RC=1)
        return 1

if __name__=='__main__':sys.exit(main())
