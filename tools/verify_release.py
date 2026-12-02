#!/usr/bin/env python3
"""Read-only release integrity verifier (standard library)."""
import argparse
import csv
import hashlib
from pathlib import Path, PurePosixPath
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = 'MANIFEST_SHA256.txt'
PATTERNS = {
    'email-like': r'(?<![\w.+-])[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}',
    'drive-path': r'(?<![A-Za-z])[Cc]:[\\/]',
    'users-path': r'/Users/',
    'home-path': r'/home/',
    'mount-path': r'/mnt/',
    'appdata': r'AppData',
    'researcher-id': 'OR' + 'CID',
    'credential-word': 'pass' + 'word',
    'lexical-word': 'to' + 'ken',
    'key-word': 'api' + '_key',
    'restricted-upstream-reference': 'GalaxyPPG-' + 'Supplementary-Code',
}
# Known generic examples. Match file, exact line and category; any new path-like
# hit is a problem until reviewed. These classifications refer to frozen bytes.
GENERIC = {
    ('code/src/x06/a1gpu/start_gpu.sh',30,'mount-path'),
    ('code/src/x06/a1gpu_hf1/start_gpu_hf1.sh',30,'mount-path'),
    ('code/src/x06/b2/test_b2.py',10,'mount-path'),
    ('code/tests/t03/integration_synthetic.py',13,'mount-path'),
    ('code/tests/t03b/test_hf1_env_runner.py',14,'appdata'),
    ('code/src/x06/b1/test_b1.py',42,'drive-path'),
    ('code/src/x06/a3/test_a3.py',34,'email-like'),
    ('code/src/x06/a1gpu/README.txt',3,'credential-word'),
    ('code/src/t05/validate.py', 73, 'lexical-word'),
    ('code/src/x06/a3/test_a3.py', 48, 'lexical-word'),
    ('code/src/x06/a3/test_a3.py', 49, 'lexical-word'),
    ('code/src/x06/b2/run_b2.py', 62, 'lexical-word'),
    ('code/src/x06/b2/run_b2.py', 67, 'lexical-word'),
    ('code/src/x06/ca/README.txt', 34, 'lexical-word'),
    ('code/src/x06/ca_hf1/README.txt', 41, 'lexical-word'),
    ('code/src/x07/a/launch_x07a.py', 30, 'lexical-word'),
    ('code/src/x07/a/launch_x07a.py', 34, 'lexical-word'),
    ('code/src/x07/a/launch_x07a.py', 39, 'lexical-word'),
    ('code/src/x07/a/launch_x07a.py', 45, 'lexical-word'),
    ('code/src/x07/a/launch_x07a.py', 46, 'lexical-word'),
    ('code/src/x07/a/launch_x07a.py', 48, 'lexical-word'),
    ('code/src/x07/a/launch_x07a.py', 52, 'lexical-word'),
    ('code/src/x07/a/launch_x07a.py', 55, 'lexical-word'),
    ('code/src/x07/a/launch_x07a.py', 56, 'lexical-word'),
    ('code/src/x07/a/launch_x07a.py', 61, 'lexical-word'),
    ('code/src/x07/a/launch_x07a.py', 65, 'lexical-word'),
    ('code/src/x07/a/launch_x07a.py', 68, 'lexical-word'),
    ('code/src/x07/a/launch_x07a.py', 69, 'lexical-word'),
    ('code/src/x07/a/launch_x07a.py', 70, 'lexical-word'),
    ('code/src/x07/a/launch_x07a.py', 71, 'lexical-word'),
    ('code/src/x07/a/launch_x07a.py', 73, 'lexical-word'),
    ('code/src/x07/a/run_x07a.py', 67, 'lexical-word'),
    ('code/src/x07/b/README.txt', 77, 'lexical-word'),
    ('code/tests/t04_hf6/test_hf6.py', 17, 'lexical-word'),
    ('code/tests/t04_hf6/test_hf6.py', 20, 'lexical-word'),
    ('code/tests/t04_hf6/test_hf6.py', 22, 'lexical-word'),
}

def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def inventory():
    out = {}
    for p in sorted(ROOT.rglob('*')):
        n = p.relative_to(ROOT).as_posix()
        # Git's private metadata is not a release file. All other extras fail.
        if n == '.git' or n.startswith('.git/'):
            continue
        if p.is_symlink():
            raise ValueError('symlink not allowed: ' + n)
        if p.is_file():
            out[n] = p
        elif not p.is_dir():
            raise ValueError('non-regular path: ' + n)
    return out

def verify():
    actual = inventory()
    if MANIFEST not in actual:
        raise ValueError('manifest missing')
    raw = actual.pop(MANIFEST).read_bytes()
    if b'\r' in raw or not raw.endswith(b'\n'):
        raise ValueError('manifest must use LF and end with newline')
    expected = {}
    for line in raw.decode('utf-8').splitlines():
        m = re.fullmatch(r'([0-9a-f]{64})  (.+)', line)
        if not m:
            raise ValueError('malformed manifest line')
        sha, name = m.groups()
        p = PurePosixPath(name)
        if (p.is_absolute() or '\\' in name or ':' in name or '*' in name
                or p.as_posix() != name or any(k in ('.','..') for k in p.parts)
                or name == MANIFEST or not p.parts or p.parts[0] == '.git'
                or name in expected):
            raise ValueError('invalid or duplicate manifest path: '+name)
        expected[name] = sha
    if len({n.casefold() for n in expected}) != len(expected):
        raise ValueError('case-colliding manifest paths')
    failed = False
    for n, sha in sorted(expected.items()):
        p = actual.get(n)
        if p is None:
            print('MISSING:',n); failed = True
        elif digest(p) != sha:
            print('MISMATCH:',n); failed = True
        else:
            print('OK:',n)
    for n in sorted(set(actual)-set(expected)):
        print('UNLISTED:',n); failed = True
    print('MANIFEST_FILES='+str(len(expected)))
    print('VERIFY_RELEASE='+('FAIL' if failed else 'PASS'))
    return not failed

# Hash of the Director-authorized CSV outside the public tree. A changed
# exception file cannot silently widen the scope. Scan requires that CSV.
EXCEPTION_CSV_SHA = "496c74620f6fb060a93c4e161f04e5eded7fe56be4f6e56b0d3b69f98102d4ba"
EXCEPTION_KIND = 'restricted-upstream-reference'

def load_exceptions(path):
    if digest(path) != EXCEPTION_CSV_SHA:
        raise ValueError('authorized exception CSV hash mismatch')
    with path.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 7 or {r['id'] for r in rows} != {f'EXC-{i:02}' for i in range(1,8)}:
        raise ValueError('exception inventory mismatch')
    out = {}
    for r in rows:
        key = (r['file'], int(r['line']), r['sha256'], r['pattern_matched'])
        if key in out or key[-1] != EXCEPTION_KIND or not re.fullmatch('[0-9a-f]{64}', key[2]):
            raise ValueError('invalid exception row')
        out[key] = r['id']
    return out

def classify(name, line_number, kind, file_hash, exceptions):
    # Restricted pattern is checked first; not even the scanner is exempt.
    if kind == EXCEPTION_KIND:
        exc_id = exceptions.get((name, line_number, file_hash, kind))
        if exc_id is not None:
            return 'AUTHORIZED_EXCEPTION', exc_id
        return 'PROBLEM', 'outside exact approved file/line/hash'
    if name == 'tools/verify_release.py':
        return 'GENERIC', 'quoted scanner definition or generic classification example'
    if (name, line_number, kind) in GENERIC:
        return 'GENERIC', 'quoted generic example or code expression (reviewed)'
    return 'PROBLEM', 'unreviewed match'

def scan(exception_path):
    exceptions = load_exceptions(exception_path)
    count = problems = generic = authorized = 0
    seen = set()
    for name,p in inventory().items():
        try:
            lines = p.read_text(encoding='utf-8-sig').splitlines()
        except UnicodeError:
            print('PROBLEM',name,'non-text file; manual review required');problems+=1;continue
        file_hash = digest(p)
        for i,line in enumerate(lines,1):
            for kind,pat in PATTERNS.items():
                for m in re.finditer(pat,line,re.IGNORECASE):
                    count+=1
                    status,why = classify(name,i,kind,file_hash,exceptions)
                    if status == 'AUTHORIZED_EXCEPTION':
                        if why in seen:
                            status,why = 'PROBLEM','duplicate occurrence at approved position'
                        else:
                            seen.add(why)
                    problems += int(status == 'PROBLEM')
                    generic += int(status == 'GENERIC')
                    authorized += int(status == 'AUTHORIZED_EXCEPTION')
                    print(f'{status} {name}:{i}:{m.start()+1} {kind} | {why}')
    if seen != set(exceptions.values()):
        print('PROBLEM missing approved occurrences:', sorted(set(exceptions.values())-seen))
        problems += 1
    print(f'SCAN_HITS={count}')
    print(f'SCAN_GENERIC={generic}')
    print(f'SCAN_AUTHORIZED_EXCEPTIONS={authorized}')
    print(f'SCAN_PROBLEMS={problems}')
    print('FORBIDDEN_SCAN='+('REVIEW_REQUIRED' if problems else 'PASS'))
    return not problems

# Legacy metadata sentinels are assembled so the scanner does not treat its
# own definitions as unresolved release metadata. The workspace path marker
# is intentionally not a release metadata sentinel.
PLACEHOLDER_PATTERNS = {
    'copyright_holder': r'\[' + 'COPYRIGHT HOLDER' + r' - NOT PROVIDED\]',
    'repository_name': 'REPO_NAME_' + 'PLACEHOLDER',
    'release_tag': 'TAG_' + 'PLACEHOLDER' + r'|\[' + 'RELEASE TAG' + r' - NOT PROVIDED\]',
    'manuscript_title': r'\[' + 'MANUSCRIPT TITLE' + r' - NOT PROVIDED\]',
    'preprint_link': r'\[' + 'PREPRINT LINK' + r' - NOT PROVIDED\]',
    'doi': r'\[' + 'DOI' + r' - NOT PROVIDED\]',
}

def open_metadata(repo_name, remote_url, tag):
    opened = set()
    for name, path in inventory().items():
        if name.split('/', 1)[0] in {'code', 'results', 'figures_code'}:
            continue
        content = path.read_text(encoding='utf-8-sig')
        for key, pat in PLACEHOLDER_PATTERNS.items():
            if re.search(pat, content, re.IGNORECASE):
                opened.add(key)
    if not remote_url or any(re.search(PLACEHOLDER_PATTERNS['repository_name'], x, re.I) for x in (repo_name, remote_url)):
        opened.add('repository_name')
    if not tag or re.search(PLACEHOLDER_PATTERNS['release_tag'], tag, re.I):
        opened.add('release_tag')
    return sorted(opened)

def publication_gate(scan_ok, repo_name, remote_url, tag):
    opened = open_metadata(repo_name, remote_url, tag)
    print('OPEN PLACEHOLDERS: '+str(len(opened)))
    for key in opened:
        print('OPEN_METADATA='+key)
    return 2 if not scan_ok else (3 if opened else 0)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--scan',action='store_true',help='also scan release text; no writes')
    ap.add_argument('--exceptions', type=Path, default=ROOT.parent / 'checks' / 'AUTHORIZED_EXCEPTIONS.csv')
    ap.add_argument('--publication-check', action='store_true')
    ap.add_argument('--repo-name', default='')
    ap.add_argument('--remote-url', default='')
    ap.add_argument('--tag', default='')
    args=ap.parse_args()
    try:
        if not verify():return 1
        if args.publication_check:
            return publication_gate(scan(args.exceptions), args.repo_name, args.remote_url, args.tag)
        if args.scan and not scan(args.exceptions):return 2
    except (OSError,UnicodeError,ValueError) as exc:
        print('VERIFY_ERROR:',exc,file=sys.stderr);return 1
    return 0

if __name__=='__main__':
    sys.exit(main())
