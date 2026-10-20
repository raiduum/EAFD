import json
from pathlib import Path
import pytest
import catalog_cache_019 as cache


def setup_cache(tmp_path,monkeypatch):
    code=tmp_path/'code';(code/'vendor014').mkdir(parents=True)
    py=code/'vendor014/catalog.py';py.write_text('# frozen catalog\n')
    monkeypatch.setattr(cache,'HERE',code)
    bundle=tmp_path/'bundle';bundle.mkdir();(bundle/'manifest.json').write_text('{}')
    old=tmp_path/'old';old.mkdir()
    bref=cache._read(bundle/'manifest.json')[1]
    binding={'schema':'eafd.production019.binding.v1','bundle':str(bundle),'bundle_manifest_ref':bref,
             'config':{'size':2048},'code_pins':{'vendor014/catalog.py':cache._read(py)[1]}}
    catalog={'schema':'eafd.whole_factor_catalog.v2','bundle_manifest_sha256':bref['sha256'],
             'size':2048,'component_subselection':False,'max_source_cross_factor_overlap':None,
             'source_companion_policy':'whole_component_overlap_closure',
             'rows':[{'key':'Frozen/source','factor':f,'eligibility_issues':[]} for f in 'CFGD'],
             'eligible':{f:['Frozen/source'] for f in 'CFGD'},'counts':{f:1 for f in 'CFGD'}}
    (old/'run_binding.json').write_text(json.dumps(binding));(old/'catalog.json').write_text(json.dumps(catalog))
    config={'size':2048,'catalog_cache':{'run_root':str(old),'catalog_ref':cache._read(old/'catalog.json')[1],
                                       'run_binding_ref':cache._read(old/'run_binding.json')[1]}}
    return bundle,old,code,config,catalog


def test_verified_catalog_is_returned_without_rewriting_old(tmp_path,monkeypatch):
    bundle,old,code,config,expected=setup_cache(tmp_path,monkeypatch)
    pins={p.name:p.read_bytes() for p in old.iterdir()}
    result,receipt=cache.load_verified_catalog_cache(bundle,config)
    assert result==expected and receipt['status']=='PASS'
    assert pins=={p.name:p.read_bytes() for p in old.iterdir()}


@pytest.mark.parametrize('change',['code','catalog','bundle','path'])
def test_changed_or_unbound_cache_fails_closed(tmp_path,monkeypatch,change):
    bundle,old,code,config,expected=setup_cache(tmp_path,monkeypatch)
    if change=='code':(code/'vendor014/catalog.py').write_text('# changed\n')
    elif change=='catalog':(old/'catalog.json').write_text('{}')
    elif change=='bundle':(bundle/'manifest.json').write_text('{"changed":true}')
    else:config['catalog_cache']['catalog_ref']['path']=str(old/'other.json')
    with pytest.raises(ValueError):cache.load_verified_catalog_cache(bundle,config)


def test_no_cache_requested_is_noop():
    assert cache.load_verified_catalog_cache(Path('/not-accessed'),{})==(None,None)
