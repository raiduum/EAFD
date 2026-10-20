"""Read-only reuse of an explicitly pinned, algorithm-identical whole-factor catalog."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _read(path, expected=None):
    path = Path(path)
    if path.is_symlink():
        raise ValueError('Catalog cache may not use symlink files')
    before = path.stat(); raw = path.read_bytes(); after = path.stat()
    if (before.st_ino,before.st_size,before.st_mtime_ns) != (after.st_ino,after.st_size,after.st_mtime_ns):
        raise ValueError('Catalog cache input changed while reading')
    ref = {'path':str(path.resolve()),'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}
    if expected and any(ref[k] != expected[k] for k in ('sha256','bytes')):
        raise ValueError('Catalog cache raw pin differs: '+str(path))
    return raw,ref


def load_verified_catalog_cache(bundle, config):
    """Return (catalog, receipt), or (None, None) when no reuse was requested.

    The caller still performs its ordinary whole-bundle verification and writes
    the returned catalog and receipt exclusively into the fresh output root.
    No old run or source file is written, removed, or recomputed here.
    """
    spec = config.get('catalog_cache')
    if spec is None:
        return None,None
    old = Path(spec['run_root']).resolve()
    refs = {}
    loaded = {}
    for name,key in [('run_binding.json','run_binding_ref'),('catalog.json','catalog_ref')]:
        expected = spec[key]
        declared = Path(expected['path'])
        if not declared.is_absolute():
            declared = old/declared
        if declared.resolve() != old/name:
            raise ValueError('Catalog cache reference does not name the fixed old-run file')
        raw,refs[key] = _read(old/name,expected)
        loaded[name] = json.loads(raw)
    binding,catalog = loaded['run_binding.json'],loaded['catalog.json']
    if binding.get('schema') != 'eafd.production019.binding.v1':
        raise ValueError('Catalog cache run binding schema differs')
    _,bundle_ref = _read(Path(bundle).resolve()/'manifest.json',binding['bundle_manifest_ref'])
    if Path(binding['bundle']).resolve() != Path(bundle).resolve():
        raise ValueError('Catalog cache belongs to a different source bundle path')
    expected_code = {k:v for k,v in binding['code_pins'].items()
                     if k.startswith('vendor014/') and k.endswith('.py')}
    current_paths = {str(p.relative_to(HERE)):p for p in (HERE/'vendor014').rglob('*.py')}
    if not current_paths or set(current_paths) != set(expected_code):
        raise ValueError('Catalog cache vendor014 code inventory differs')
    actual_code = {k:_read(p,expected_code[k])[1] for k,p in sorted(current_paths.items())}
    if (config.get('size') != 2048 or binding['config'].get('size') != 2048
            or config.get('max_source_cross_factor_overlap') is not None
            or binding['config'].get('max_source_cross_factor_overlap') is not None):
        raise ValueError('Catalog cache size/overlap policy differs')
    if (catalog.get('schema') != 'eafd.whole_factor_catalog.v2'
            or catalog.get('bundle_manifest_sha256') != bundle_ref['sha256']
            or catalog.get('size') != 2048 or catalog.get('component_subselection') is not False
            or catalog.get('max_source_cross_factor_overlap') is not None
            or catalog.get('source_companion_policy') != 'whole_component_overlap_closure'):
        raise ValueError('Catalog cache whole-component contract differs')
    eligible = {f:[] for f in 'CFGD'}
    identities = set()
    for row in catalog['rows']:
        pair = (row['key'],row['factor'])
        if pair in identities or row['factor'] not in eligible:
            raise ValueError('Catalog cache duplicate or unknown factor row')
        identities.add(pair)
        if not row['eligibility_issues']:
            eligible[row['factor']].append(row['key'])
    if (catalog['eligible'] != eligible
            or catalog['counts'] != {f:len(v) for f,v in eligible.items()}):
        raise ValueError('Catalog cache eligible rows/counts disagree')
    receipt = {'schema':'eafd.production019.verified_catalog_cache.v1','status':'PASS',
               'source_run_root':str(old),**refs,'bundle_manifest_ref':bundle_ref,
               'verified_vendor014_code_refs':actual_code,
               'max_source_cross_factor_overlap':None,
               'source_companion_policy':'whole_component_overlap_closure',
               'scope':'Pinned catalog JSON reuse only; no prior generated sample reuse; whole-bundle verification remains the caller responsibility.'}
    return catalog,receipt
