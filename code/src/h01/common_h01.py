"""Addendum H shared helpers. Writes only under outputs/H01; never overwrites."""
import hashlib
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
SHARED = ROOT.parent / 'Shared_Data'
OUT = ROOT / 'outputs/H01'
NA = 'NOT_AVAILABLE'
ADDENDUM_SHA = 'f10f05a99a2c3ca83b3c66768241cd7b6c3712a2f059146ade6257688596d338'
IDS = [f'S{i}' for i in range(1, 16)]
sys.dont_write_bytecode = True


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def need(ok, why):
    if not ok:
        raise SystemExit('H01_STOP: ' + why)


def check_lock():
    need(sha(ROOT / 'plan/12_Addendum_H_acc_units.md') == ADDENDUM_SHA, 'ADDENDUM_HASH_CHANGED')


def check_frozen(*folders):
    for name in folders:
        base = ROOT / 'outputs' / name
        for line in (base / 'SHA256SUMS.txt').read_text('utf8').splitlines():
            if line.strip():
                h, rel = line.split(None, 1)
                need(sha(base / rel.strip().lstrip('*')) == h, f'FROZEN_HASH_FAIL {name}/{rel}')


def new_file(name, text):
    p = OUT / name
    need(not p.exists(), 'OUTPUT_EXISTS ' + str(p))
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(text.encode('utf8'))
    print('WROTE', p.relative_to(ROOT).as_posix(), sha(p), flush=True)
