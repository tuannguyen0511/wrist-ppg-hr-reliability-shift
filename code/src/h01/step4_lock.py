"""Lock the H01 results: SHA-256 of the gates, corrected tables and everything under corr_root."""
import json

from common_h01 import ROOT, OUT, check_lock, need, new_file, sha

check_lock()
for g in ('G1', 'G2', 'G3', 'G4'):
    need(json.loads((OUT / f'gate_{g}.json').read_text())['status'] == 'PASS', 'GATE_NOT_PASS ' + g)
files = [p for p in OUT.rglob('*') if p.is_file() and not p.relative_to(OUT).parts[0].startswith('calc_')
         and p.name != 'H01_LOCKS.json']
locks = {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(files)}
new_file('H01_LOCKS.json', json.dumps(locks, indent=1, sort_keys=True) + '\n')
print('H01_LOCKED_FILES', len(locks))
