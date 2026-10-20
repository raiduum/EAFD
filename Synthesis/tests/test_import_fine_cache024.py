import copy
import importlib.util
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location('importer024', Path(__file__).parents[1]/'import_completed020.py')
imp = importlib.util.module_from_spec(spec); spec.loader.exec_module(imp)


def control():
    return {'manifest': {'path':'/verified/cache/manifest.json','sha256':'a'*64,'bytes':123},
            'fallback_on_cache_miss': True}


def test_only_pinned_cache_control_excluded_and_inputs_preserved():
    old={'size':2048,'positive_count':20000,'placement':{'max_attempts':128}}
    new=copy.deepcopy(old);new['D_fine_cache024']=control()
    assert imp.config_equivalence(old,new)['all_other_config_values_identical']
    assert new['D_fine_cache024']==control()
    new['placement']['max_attempts']=64
    with pytest.raises(ValueError): imp.config_equivalence(old,new)


@pytest.mark.parametrize('key,value', [('path','relative.json'),('sha256','bad'),('bytes',True),('bytes',0)])
def test_malformed_manifest_rejected(key,value):
    fine=control();fine['manifest'][key]=value
    with pytest.raises(ValueError):imp.semantic_config({'D_fine_cache024':fine})


def test_unknown_settings_and_disabled_fallback_rejected():
    fine=control();fine['fallback_on_cache_miss']=False
    with pytest.raises(ValueError):imp.semantic_config({'D_fine_cache024':fine})
    fine=control();fine['resize']=True
    with pytest.raises(ValueError):imp.semantic_config({'D_fine_cache024':fine})
