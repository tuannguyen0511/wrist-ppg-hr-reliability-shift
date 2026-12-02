#!/usr/bin/env python3
"""Use existing locked environment; do not install anything."""
import argparse, os, subprocess, sys
from pathlib import Path
sys.dont_write_bytecode=True
import run_x07b as r

def main():
    p=argparse.ArgumentParser();p.add_argument('--check-only',action='store_true');a=p.parse_args()
    root=Path.cwd().resolve();folder=root/r.PACKAGE
    try:
        r.project_guard(root);r.output_guard(root);r.package_check(root)
        r.need(Path(__file__).resolve().parent==folder,'PROJECT_CONTEXT_MISMATCH: BLOCKED')
        py=root/'.venv_x07'/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
        r.need(py.is_file(),'LOCKED_ENVIRONMENT_UNAVAILABLE')
        env=os.environ.copy();env.update(r.THREAD_ENV);env.pop('PYTHONPATH',None);env.pop('PYTHONHOME',None);env.pop('PYTHONOPTIMIZE',None)
        for name,args in [('PRECHECK',[str(py),str(folder/'run_x07b.py'),'--check-only']),('SYNTHETIC_TESTS',[str(py),str(folder/'test_x07b.py')])]:
            rc=subprocess.run(args,cwd=root,env=env).returncode
            if rc:print(f'{name}_STOP RC={rc}',flush=True);return rc
        if a.check_only:print('CHECK_ONLY_COMPLETE=YES OUTPUT_FOLDER_CREATED=NO WINDOW_TABLE_OPENED=NO RC=0',flush=True);return 0
        return subprocess.run([str(py),str(folder/'run_x07b.py')],cwd=root,env=env).returncode
    except Exception as e:
        print(f'PROJECT={r.PROJECT}, TASK={r.TASK}, STATUS=STOP:41\nLAUNCH_STOP={e}\nRC=41',flush=True);return 41
if __name__=='__main__':sys.exit(main())
