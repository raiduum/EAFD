from __future__ import annotations
import hashlib
import json
from pathlib import Path
import sys
import pytest
import numpy as np
CODE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE));sys.path.insert(0,str(CODE/'vendor014'))
import d_fine_cache024 as M


def ref(path):
 raw=path.read_bytes();return {'path':str(path.resolve()),'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}


def control(tmp_path):
 p=tmp_path/'manifest.json'
 p.write_text(json.dumps({'schema':'eafd.D_fine_cache024.manifest.v1',
   'status':'PASS_PRECOMPUTED_FINE_CACHE_EXACT_PARITY',
   'cache_module_sha256':M.runtime()['cache_module_sha256'],'artifacts':{}}))
 return {'D_fine_cache024':{'manifest':ref(p),'fallback_on_cache_miss':True}}


@pytest.fixture(autouse=True)
def reset():
 M.uninstall();yield;M.uninstall()


def test_install_uninstall_original_and_absent_control(tmp_path):
 original=M.P._find_D_fine
 c=control(tmp_path);M.install(c);assert M.is_installed()
 M.uninstall();assert M.P._find_D_fine is original
 M.install(c);M.install({});assert M.P._find_D_fine is original


@pytest.mark.parametrize('mutate',[
 lambda c:c['D_fine_cache024'].update(fallback_on_cache_miss=False),
 lambda c:c['D_fine_cache024']['manifest'].update(path='relative.json'),
 lambda c:c['D_fine_cache024']['manifest'].update(sha256='x'*64),
 lambda c:c['D_fine_cache024']['manifest'].update(bytes=True),
 lambda c:c['D_fine_cache024'].update(unknown=True)])
def test_reject_unknown_or_unpinned_control(tmp_path,mutate):
 c=control(tmp_path);mutate(c)
 with pytest.raises(ValueError):M.install(c)
 assert not M.is_installed()


def test_raw_payload_tamper_rejected(tmp_path):
 c=control(tmp_path);Path(c['D_fine_cache024']['manifest']['path']).write_text('{}')
 with pytest.raises(ValueError,match='SHA256'):M.install(c)


def test_absent_donor_uses_original_without_touching_rng(tmp_path,monkeypatch):
 called=[]
 def original(asset,occupied,circle,rng,config):
  called.append((asset,rng.bit_generator.state));return 'original'
 monkeypatch.setattr(M,'_ORIGINAL',original);monkeypatch.setattr(M.P,'_find_D_fine',original)
 M.install(control(tmp_path));rng=np.random.default_rng(812)
 state=json.dumps(rng.bit_generator.state)
 asset={'factor':'D','donor_id':'missing','mask':np.ones((2,2),bool)}
 assert M.P._find_D_fine(asset,np.zeros((16,16),bool),np.ones((16,16),bool),rng,{})=='original'
 assert len(called)==1 and json.dumps(rng.bit_generator.state)==state
 M.uninstall()
