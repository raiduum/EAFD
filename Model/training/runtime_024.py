"""Small immutable artifact helpers for the new Transformer runtime."""
import hashlib
import json
import os
from pathlib import Path
from datetime import datetime, timezone

def utc():
    return datetime.now(timezone.utc).isoformat()

def raw_ref(path):
    path=Path(path).resolve(); a=path.stat(); h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    z=path.stat()
    if (a.st_ino,a.st_size,a.st_mtime_ns)!=(z.st_ino,z.st_size,z.st_mtime_ns):
        raise ValueError('ARTIFACT_CHANGED_DURING_READ')
    return dict(path=str(path),sha256=h.hexdigest(),bytes=z.st_size)

def read_bound(ref):
    if raw_ref(ref['path'])!=ref: raise ValueError('RAW_REF_MISMATCH:'+ref['path'])
    return json.loads(Path(ref['path']).read_text())

def publish(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    b=(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode()
    with path.open('xb') as f:f.write(b);f.flush();os.fsync(f.fileno())
    return raw_ref(path)

def canonical_sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
