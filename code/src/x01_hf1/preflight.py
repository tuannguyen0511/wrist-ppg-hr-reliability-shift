#!/usr/bin/env python3
import pathlib,argparse,sys,traceback
from core import guard,preflight
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args()
 guard()
 try:preflight(pathlib.Path(a.root))
 except Exception as e:
  print('X01_HF1_PREFLIGHT_FAIL',type(e).__name__,str(e),flush=True)
  traceback.print_exc();sys.exit(21)
