"""H07-N0: read-only WildPPG schema inspection; no signal statistics except nonfinite counts."""
from __future__ import annotations

import gc
import hashlib
import itertools
import json
import logging
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import scipy
from scipy import io, sparse
from scipy.io.matlab import mat_struct

PROJ = Path(__file__).resolve().parents[2]
DATASET = 'WildPPG_polybox_NWTuyNojU7aya1y'
PLAN_SHA = '0d10d67ee9fbb69a2897cb4212a0d08f690ecd0a17bb1a8c6791f3e7e0269890'
PART = re.compile(r'^WildPPG_Part_(.+)\.mat$')
META = re.compile(r'fs|rate|freq|hz|unit|scale|gain|start|time0|version', re.I)
BLOCK_BYTES = 4 * 1024 * 1024


class Stop(RuntimeError):
    """Only fixed, non-signal error codes are logged."""


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def discover(shared, expected):
    folder = shared / 'raw' / DATASET / 'data'
    manifest = shared / 'checksums' / (DATASET + '.sha256')
    files = sorted(p for p in folder.glob('WildPPG_Part_*.mat') if p.is_file())
    if len(files) != expected:
        raise Stop('UNEXPECTED_MAT_FILE_COUNT')
    hashes = {}
    # GNU sha256sum format, including optional binary marker; accept Windows separators.
    for line in manifest.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        m = re.fullmatch(r'([0-9a-fA-F]{64})[ \t]+\*?(.+)', line)
        if not m:
            raise Stop('UNSUPPORTED_CHECKSUM_FORMAT')
        name = m.group(2).replace('\\', '/').rsplit('/', 1)[-1]
        if not PART.fullmatch(name):
            continue  # archive entry is never opened
        if name in hashes:
            raise Stop('DUPLICATE_MAT_CHECKSUM_ENTRY')
        hashes[name] = m.group(1).lower()
    if set(hashes) != {p.name for p in files}:
        raise Stop('MAT_CHECKSUM_FILE_SET_MISMATCH')
    for p in files:
        if p.is_symlink() or p.resolve().parent != folder.resolve():
            raise Stop('UNEXPECTED_MAT_FILE_LINK')
    return files, hashes


def escape(s):
    # JSON-pointer-style path segments; keep dots and underscores as given.
    return str(s).replace('~', '~0').replace('/', '~1')


def join(path, field):
    return path + '/' + escape(field)


def index_path(path, index):
    return join(path, '[' + ','.join(str(i + 1) for i in index) + ']')


def number(v):
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.integer, int)):
        return int(v)
    if np.iscomplexobj(v):
        return {'real': number(v.real), 'imag': number(v.imag)}
    v = float(v)
    if not math.isfinite(v):
        return 'NaN' if math.isnan(v) else ('+Inf' if v > 0 else '-Inf')
    return v


def record(out, path, dtype, shape, nf=None, matlab_class=None, storage_shape=None):
    if path in out:
        raise Stop('DUPLICATE_LOGICAL_LEAF_PATH')
    r = {'path': path, 'dtype': str(dtype), 'shape': list(shape),
         'elements': math.prod(shape), 'nonfinite_count': nf}
    if matlab_class:
        r['matlab_class'] = matlab_class
    if storage_shape is not None:
        r['storage_shape'] = list(storage_shape)
    out[path] = r
    return r


def text_metadata(r, values):
    # Total length limit across the leaf, not per array element.
    if sum(len(s) for s in values) <= 200:
        r['metadata_value'] = values[0] if len(values) == 1 else values


def array_leaf(out, path, field, a, matlab_class=None):
    a = np.asarray(a)
    if a.dtype.kind in 'biufc':
        nf = 0
        # Avoid a full-size boolean temporary for large v5 arrays.
        with np.nditer(a, flags=['external_loop', 'buffered', 'zerosize_ok'],
                       op_flags=['readonly'], buffersize=262144) as it:
            for block in it:
                nf += int(np.count_nonzero(~np.isfinite(block)))
        r = record(out, path, a.dtype, a.shape, nf, matlab_class)
        if a.size <= 4 and META.search(field):
            r['metadata_value'] = [number(v) for v in a.ravel(order='F')]
    elif a.dtype.kind in 'US':
        r = record(out, path, a.dtype, a.shape, matlab_class=matlab_class or 'char')
        # Avoid conversion of long strings to Python objects.
        if a.size <= 200:
            vals = [v.decode('utf-8', errors='replace') if isinstance(v, bytes)
                    else str(v) for v in a.ravel(order='F')]
            text_metadata(r, vals)
    else:
        raise Stop('UNSUPPORTED_MAT_LEAF_DTYPE')


def walk_v5(out, path, field, obj, matlab_class=None):
    if isinstance(obj, mat_struct):
        if not obj._fieldnames:
            record(out, path, 'empty_struct', (), matlab_class='struct')
        for key in obj._fieldnames or []:
            walk_v5(out, join(path, key), key, getattr(obj, key))
    elif sparse.issparse(obj):
        a = obj.tocoo(copy=False)
        if not a.has_canonical_format:
            a = a.copy()
            a.sum_duplicates()
        r = record(out, path, a.dtype, a.shape,
                   int(np.count_nonzero(~np.isfinite(a.data))), matlab_class or 'sparse')
        if math.prod(a.shape) <= 4 and META.search(field):
            r['metadata_value'] = [number(v) for v in a.toarray().ravel(order='F')]
    elif isinstance(obj, np.ndarray) and obj.dtype.names:
        for key in obj.dtype.names:
            walk_v5(out, join(path, key), key, obj[key])
    elif isinstance(obj, np.ndarray) and obj.dtype.kind == 'O':
        if not obj.size:
            record(out, path, obj.dtype, obj.shape, matlab_class=matlab_class or 'cell')
        else:
            for idx in np.ndindex(obj.shape):
                walk_v5(out, index_path(path, idx), '', obj[idx])
    else:
        array_leaf(out, path, field, obj, matlab_class)


def scan_v5(path):
    # Per order: whosmat before loadmat. Squeezed leaf shapes are reported;
    # whosmat preserves original top-level dimensions and MATLAB class.
    variables = io.whosmat(path, appendmat=False)
    data = io.loadmat(path, appendmat=False, squeeze_me=True, struct_as_record=False)
    out = {}
    try:
        for name, shape, cls in variables:
            walk_v5(out, '/' + escape(name), name, data[name], cls)
        return {'format': 'MAT v5 family (v5/v6/v7 through v7.2; exact writer version not identifiable)',
                'top_level': [{'name': n, 'shape': list(s), 'matlab_class': c}
                              for n, s, c in variables], 'leaves': out}
    finally:
        data.clear()


def blocks(shape, itemsize):
    """Bounded rectangular hyperslabs; never materialize a full large HDF5 array."""
    if not shape:
        yield ()
        return
    if not math.prod(shape):
        return
    budget = BLOCK_BYTES // (itemsize if itemsize > 0 else 1)
    budget = budget if budget > 0 else 1
    widths = [1] * len(shape)
    for i in range(len(shape) - 1, -1, -1):
        w = shape[i] if shape[i] <= budget else budget
        widths[i] = w
        budget = budget // w
        budget = budget if budget > 0 else 1
    for start in itertools.product(*(range(0, n, w) for n, w in zip(shape, widths))):
        yield tuple(slice(s, s+w if s+w <= n else n) for s, w, n in zip(start, widths, shape))


def attr_class(obj):
    v = obj.attrs.get('MATLAB_class')
    if isinstance(v, (bytes, np.bytes_)):
        return v.decode('ascii', errors='replace')
    return str(v) if isinstance(v, str) else None


def logical_shape(ds, cls):
    return tuple(reversed(ds.shape)) if cls else ds.shape


def child(group, name):
    if isinstance(group.get(name, getlink=True), h5py.ExternalLink):
        raise Stop('EXTERNAL_HDF5_LINK_FORBIDDEN')
    return group[name]


def hdf_leaf(out, path, field, ds, cls):
    shape = logical_shape(ds, cls)
    dtype = ds.dtype
    if ds.is_virtual or ds.external:
        raise Stop('EXTERNAL_HDF5_STORAGE_FORBIDDEN')
    if ds.attrs.get('MATLAB_empty', 0):
        # MATLAB empty arrays encode dimensions rather than signal samples.
        if ds.size > 32:
            raise Stop('INVALID_MATLAB_EMPTY_DIMENSIONS')
        dims = np.asarray(ds[()]).ravel()
        if dims.dtype.kind not in 'iu' or len(dims) > 32 or not len(dims):
            raise Stop('INVALID_MATLAB_EMPTY_DIMENSIONS')
        dims = tuple(int(v) for v in dims)
        if any(v < 0 for v in dims) or math.prod(dims) != 0:
            raise Stop('INVALID_MATLAB_EMPTY_DIMENSIONS')
        record(out, path, dtype, dims, 0 if cls not in ('char','cell','struct') else None,
               cls, ds.shape)
        return
    if cls == 'char':
        r = record(out, path, dtype, shape, matlab_class=cls, storage_shape=ds.shape)
        if ds.size <= 200:
            a = np.asarray(ds[()])
            if dtype.kind in 'iu':
                # MATLAB char stores UTF-16 code units in reversed HDF5 dimensions.
                s = a.astype('<u2').ravel(order='C').tobytes().decode('utf-16-le', errors='replace')
                text_metadata(r, [s])
            elif dtype.kind in 'US':
                text_metadata(r, [v.decode('utf-8', errors='replace') if isinstance(v, bytes) else str(v)
                                  for v in a.ravel()])
            else:
                raise Stop('UNSUPPORTED_MATLAB_CHAR_ENCODING')
        return
    if h5py.check_string_dtype(dtype) is not None:
        r = record(out, path, dtype, shape, matlab_class=cls, storage_shape=ds.shape)
        if ds.size <= 200:
            vals = np.asarray(ds.asstr(errors='replace')[()]).ravel().tolist()
            text_metadata(r, vals)
        return
    complex_fields = dtype.names and set(dtype.names) == {'real', 'imag'} and all(
        dtype.fields[k][0].kind in 'iuf' for k in ('real', 'imag'))
    if dtype.kind not in 'biufc' and not complex_fields:
        raise Stop('UNSUPPORTED_HDF5_LEAF_DTYPE')
    count = 0
    allowed = ds.size <= 4 and bool(META.search(field))
    values = []
    for sel in blocks(ds.shape, dtype.itemsize):
        a = np.asarray(ds[sel])
        if complex_fields:
            mask = np.isfinite(a['real']) & np.isfinite(a['imag'])
        else:
            mask = np.isfinite(a)
        count += int(np.count_nonzero(~mask))
        if allowed:
            if complex_fields:
                values.extend({'real': number(v['real']), 'imag': number(v['imag'])} for v in a.ravel())
            else:
                values.extend(number(v) for v in a.ravel())
    r = record(out, path, dtype, shape, count, cls, ds.shape)
    if allowed:
        r['metadata_value'] = values


def walk_hdf(out, path, field, obj, ancestors, parent_class=None):
    addr = h5py.h5o.get_info(obj.id).addr
    if addr in ancestors:
        raise Stop('CYCLIC_HDF5_REFERENCE')
    branch = ancestors | {addr}
    cls = attr_class(obj)
    if isinstance(obj, h5py.Group):
        if not len(obj):
            record(out, path, 'empty_group', (), matlab_class=cls or 'group')
        for name in obj:
            walk_hdf(out, join(path, name), name, child(obj, name), branch, cls)
        return
    if obj.is_virtual or obj.external:
        raise Stop('EXTERNAL_HDF5_STORAGE_FORBIDDEN')
    ref_type = h5py.check_dtype(ref=obj.dtype)
    if ref_type is not None:
        if ref_type is not h5py.Reference:
            raise Stop('UNSUPPORTED_HDF5_REGION_REFERENCE')
        if not obj.size:
            record(out, path, obj.dtype, logical_shape(obj, cls), matlab_class=cls or 'reference', storage_shape=obj.shape)
            return
        # Scalar struct field reference is transparent; cells retain indices.
        unwrap = obj.size == 1 and parent_class == 'struct' and cls != 'cell'
        for idx in np.ndindex(obj.shape):
            ref = obj[idx]
            logical_idx = tuple(reversed(idx)) if (cls or parent_class == 'struct') else idx
            p = path if unwrap else index_path(path, logical_idx)
            if not ref:
                record(out, p, 'null_reference', (), matlab_class=cls or 'reference')
            else:
                walk_hdf(out, p, field if parent_class == 'struct' and cls != 'cell' else '', obj.file[ref], branch)
        return
    hdf_leaf(out, path, field, obj, cls)


def scan_hdf(path):
    out = {}
    with h5py.File(path, 'r') as f:
        top = []
        for name in f:
            # MATLAB reference storage is walked through logical references, not duplicated.
            if name in ('#refs#', '#subsystem#'):
                continue
            obj = child(f, name)
            cls = attr_class(obj)
            top.append({'name': name, 'matlab_class': cls,
                        'shape': list(logical_shape(obj, cls)) if isinstance(obj, h5py.Dataset) else None})
            walk_hdf(out, '/' + escape(name), name, obj, set())
    return {'format': 'MAT v7.3 (HDF5)', 'top_level': top, 'leaves': out}


def scan(path):
    return scan_hdf(path) if h5py.is_hdf5(path) else scan_v5(path)


def presence(files):
    result = {}
    for location, names in [('wrist', ['ppg_g', 'accel_x', 'accel_y', 'accel_z']), ('sternum', ['ecg'])]:
        for field in names:
            matches = {}
            for p in files:
                paths = []
                for leaf, info in p['leaves'].items():
                    parts = leaf.casefold().split('/')
                    if location in parts and field in parts and parts.index(location) < parts.index(field) and info['elements'] > 0 and info['nonfinite_count'] is not None:
                        paths.append(leaf)
                matches[p['participant']] = paths
            result[location + '/' + field] = {'participants_with_literal_path': sum(bool(v) for v in matches.values()),
                                               'participants_total': len(files), 'matches': matches}
    return result


def md(s):
    return str(s).replace('|', '\\|').replace('\r', ' ').replace('\n', ' ')


def write_summary(path, files, found):
    paths = sorted({k for f in files for k in f['leaves']})
    with path.open('x', encoding='utf-8', newline='\n') as f:
        f.write('# H07-N0 WildPPG schema\n\nTASK_STATUS=COMPLETE\n\n')
        f.write(f'Files read: {len(files)}/{len(files)}.\n\n')
        f.write('MAT formats: ' + '; '.join(sorted({p['format'] for p in files})) + '.\n\n')
        f.write('Field presence uses literal, case-insensitive path segments only; Director must map the fields. No exclusion applied.\n\n')
        for field, r in found.items():
            f.write(f'- {field}: {r["participants_with_literal_path"]}/{r["participants_total"]} participants.\n')
        f.write('\nShapes: v5-family leaves after squeeze; HDF5 MATLAB arrays in logical dimension order when MATLAB_class is present. Scalar = `()`.\n\n')
        f.write('| Leaf path | ' + ' | '.join(md(p['participant']) for p in files) + ' |\n')
        f.write('|---|' + '---|' * len(files) + '\n')
        for leaf in paths:
            shapes = [str(tuple(p['leaves'][leaf]['shape'])) if leaf in p['leaves'] else 'missing' for p in files]
            f.write('| ' + md(leaf) + ' | ' + ' | '.join(shapes) + ' |\n')


def write_json(path, payload):
    with path.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(payload, f, indent=2, ensure_ascii=True, allow_nan=False)
        f.write('\n')


def run(proj=PROJ, expected=16):
    start = now()
    out = proj / 'outputs' / 'H07_N' / 'N0'
    if out.exists() or out.is_symlink():
        print('TASK_STATUS=STOPPED ERROR=OUTPUT_DIRECTORY_ALREADY_EXISTS', flush=True)
        raise Stop('OUTPUT_DIRECTORY_ALREADY_EXISTS')
    shared = proj.parent / 'Shared_Data'
    logdir = proj / 'logs'
    logdir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger('h07_n0')
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handler = logging.FileHandler(logdir / ('h07_n0_' + datetime.now().strftime('%Y%m%d') + '.log'), encoding='utf-8')
    handler.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
    logger.addHandler(handler)

    def report(msg):
        logger.info(msg)
        print(msg, flush=True)

    try:
        report('PROJECT=NCHU_5090_A01 TASK=H07-N0')
        files, hashes = discover(shared, expected)
        checked = []
        # All hashes must pass before any MAT schema is opened.
        for i, p in enumerate(files, 1):
            h = digest(p)
            if h != hashes[p.name]:
                raise Stop('MAT_SHA256_MISMATCH')
            checked.append({'file': p.name, 'sha256': h})
            report(f'SHA256_PASS={i}/{expected} {p.name}')
        out.mkdir(parents=True, exist_ok=False)
        results = []
        for i, p in enumerate(files, 1):
            entry = scan(p)
            entry.update(file=p.name, participant=PART.fullmatch(p.name).group(1))
            results.append(entry)
            gc.collect()
            report(f'SCHEMA_READ={i}/{expected} {p.name} FORMAT={entry["format"]} LEAVES={len(entry["leaves"])}')
        found = presence(results)
        write_json(out / 'schema.json', {'files': results, 'literal_field_presence': found})
        write_summary(out / 'schema_summary.md', results, found)
        write_json(out / 'run_info.json', {
            'task_status': 'COMPLETE', 'files_read': len(results), 'expected_files': expected,
            'start_utc': start, 'end_utc': now(), 'python': sys.version,
            'packages': {'numpy': np.__version__, 'scipy': scipy.__version__, 'h5py': h5py.__version__},
            'hdf5_library': h5py.version.hdf5_version, 'isolated_mode': bool(sys.flags.isolated),
            'governing_addendum_sha256': PLAN_SHA, 'script_sha256': digest(Path(__file__)),
            'checked_mat_hashes': checked,
            'notes': ['MAT v5-family leaf dimensions reflect squeeze_me=True.',
                      'HDF5 nonfinite counts require bounded reads of numeric hyperslabs.',
                      'HDF5 internal reference storage traversed by logical references; not separately duplicated.',
                      'Only literal field presence assessed; Director maps fields.']})
        report('TASK_STATUS=COMPLETE')
        report(f'FILES_READ={len(results)}/{expected}')
        for fmt in sorted({p['format'] for p in results}):
            report(f'MAT_FORMAT={fmt}')
        for field, r in found.items():
            report(f'LITERAL_FIELD={field} PRESENT={r["participants_with_literal_path"]}/{expected}')
        report('H07_N0_COMPLETE')
    except Exception as exc:
        # No library exception text or tracebacks: they can include data values.
        report('TASK_STATUS=STOPPED ERROR=' + (str(exc) if isinstance(exc, Stop) else type(exc).__name__))
        raise
    finally:
        logger.removeHandler(handler)
        handler.close()


if __name__ == '__main__':
    if not sys.flags.isolated or len(sys.argv) != 1:
        print('TASK_STATUS=STOPPED ERROR=REQUIRES_PYTHON_I_AND_NO_ARGUMENTS')
        sys.exit(2)
    try:
        run()
    except Exception:
        sys.exit(1)
