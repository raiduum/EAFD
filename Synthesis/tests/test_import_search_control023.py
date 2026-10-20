import copy
import importlib.util
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location('importer023', Path(__file__).parents[1] / 'import_completed020.py')
imp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(imp)


def fixture():
    return {'size': 2048, 'positive_count': 20000, 'negative_count': 2000,
            'placement': {'max_attempts': 128, 'D_boundary_band_px': 64},
            'performance020': {'exact_cuda': True}}


def test_only_explicit_search_boolean_can_change():
    old = fixture(); new = copy.deepcopy(old)
    new['placement']['coarse_cfg_fallback023'] = True
    receipt = imp.config_equivalence(old, new)
    assert receipt['new_coarse_CFG_search'] is True
    assert receipt['new_sample_layout_identity_to_previous_search_is_not_claimed'] is True
    assert 'coarse_cfg_fallback023' in new['placement']  # comparison must not mutate authority
    assert 'coarse_cfg_fallback023' not in old['placement']


@pytest.mark.parametrize('key,value', [('size', 1024), ('positive_count', 20001),
                                    ('negative_count', 1999)])
def test_other_contract_changes_rejected(key, value):
    old = fixture(); new = copy.deepcopy(old)
    new['placement']['coarse_cfg_fallback023'] = True
    new[key] = value
    with pytest.raises(ValueError): imp.config_equivalence(old, new)


@pytest.mark.parametrize('key,value', [('max_attempts', 256), ('D_boundary_band_px', 96),
                                    ('new_unknown_flag', True)])
def test_other_placement_changes_rejected(key, value):
    old = fixture(); new = copy.deepcopy(old)
    new['placement'].update(coarse_cfg_fallback023=True)
    new['placement'][key] = value
    with pytest.raises(ValueError): imp.config_equivalence(old, new)


@pytest.mark.parametrize('value', ['true', 1, None, {}, []])
def test_search_control_requires_boolean(value):
    old = fixture(); new = copy.deepcopy(old)
    new['placement']['coarse_cfg_fallback023'] = value
    with pytest.raises(ValueError): imp.config_equivalence(old, new)
