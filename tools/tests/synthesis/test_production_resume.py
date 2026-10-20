"""Crash-window regression tests using tiny local artifacts, no model or server."""
import json
import os
from pathlib import Path
from unittest.mock import Mock

import pytest
import run_production as driver


def renamed_fixture(tmp_path):
    root = tmp_path/'run'; root.mkdir()
    (root/'samples').mkdir(); (root/'completed').mkdir()
    sid = 'negative_000000'
    attempt = root/'attempts'/sid/'attempt_0001'; attempt.mkdir(parents=True)
    source = attempt/'candidate'/'samples'/sid; source.mkdir(parents=True)
    (source/'image.png').write_bytes(b'tiny image bytes; auditor is injected')
    refs = {'image.png':driver.file_ref(source/'image.png',source)}
    identity = {'id':sid,'image_class':0,'index':0,'attempt':1,'seed':29,'force_C':None}
    scores = {'factor_scores':dict(C=0,F=0,G=0,D=0),'weighted_sum':0}
    driver.write_new(source/'metadata.json',{'id':sid,'artifact_refs':refs,'scores':scores})
    candidate = {**identity,'status':'RENDERED_CANDIDATE_PENDING_ADMISSION',
                 'attempt_root':str(attempt),'candidate_dir':str(source),'sample_dir':str(source),
                 'metadata_ref':driver.file_ref(source/'metadata.json'),'artifact_refs':refs,
                 'scores':scores,'C_requested':False,'factor_pixels':dict(C=0,F=0,G=0,D=0),
                 'RGB_pixel_sha256':'stub-decoded-pixel-hash'}
    driver.write_new(attempt/'attempt_binding.json',identity)
    driver.write_new(attempt/'built_candidate.json',{**identity,'scores':scores})
    driver.write_new(attempt/'rendered_candidate.json',candidate)
    target = root/'samples'/sid
    os.rename(source,target)  # Inject failure immediately after the real atomic move.
    return root,attempt,target


def test_rename_before_publication_recovers_only_after_independent_audit(tmp_path):
    root,attempt,target = renamed_fixture(tmp_path)
    before = {p.name:p.read_bytes() for p in target.iterdir()}
    audit = Mock(return_value={'status':'PASS'})
    driver.recover_renamed_publications(root,tmp_path/'bundle',{},audit,object())
    publication = json.loads((attempt/'publication.json').read_text())
    assert publication['sample_dir'] == str(target)
    assert publication['metadata_ref'] == driver.file_ref(target/'metadata.json',root)
    assert before == {p.name:p.read_bytes() for p in target.iterdir()}
    audit.assert_called_once()
    driver.recover_renamed_publications(root,tmp_path/'bundle',{},audit,None)
    audit.assert_called_once()  # Existing publication is left for the normal audit path.


@pytest.mark.parametrize('kind',['raw_changed','unbound','audit_failed'])
def test_renamed_recovery_refuses_unverified_artifacts(tmp_path,kind):
    root,attempt,target = renamed_fixture(tmp_path)
    if kind == 'raw_changed':
        (target/'image.png').write_bytes(b'changed')
    elif kind == 'unbound':
        (attempt/'rendered_candidate.json').unlink()
    audit = Mock(return_value={'status':'FAIL' if kind == 'audit_failed' else 'PASS'})
    with pytest.raises(ValueError):
        driver.recover_renamed_publications(root,tmp_path/'bundle',{},audit,None)
    assert not (attempt/'publication.json').exists()
    assert target.is_dir()
    if kind != 'audit_failed':
        audit.assert_not_called()


def closure_fixture(tmp_path):
    driver.write_new(tmp_path/'run_binding.json',{'fixed':'binding'})
    return {'positive':0,'negative':1},[{'id':'negative_000000','RGB_pixel_sha256':'abc'}]


def test_manifest_before_completion_crash_and_completed_reentry(tmp_path,monkeypatch):
    counts,rows = closure_fixture(tmp_path)
    original = driver.write_new
    def interrupted(path,value):
        if Path(path).name == 'completion.json':
            raise OSError('Injected interruption after manifest commit')
        original(path,value)
    with monkeypatch.context() as patch:
        patch.setattr(driver,'write_new',interrupted)
        with pytest.raises(OSError):driver.finalize_receipts(tmp_path,counts,rows,1,2.)
    manifest_bytes = (tmp_path/'manifest.json').read_bytes()
    driver.finalize_receipts(tmp_path,counts,rows,1,3.)
    completion_bytes = (tmp_path/'completion.json').read_bytes()
    driver.finalize_receipts(tmp_path,counts,rows,1,999.)
    assert manifest_bytes == (tmp_path/'manifest.json').read_bytes()
    assert completion_bytes == (tmp_path/'completion.json').read_bytes()


@pytest.mark.parametrize('name',['manifest.json','completion.json'])
def test_existing_conflicting_closure_is_never_replaced(tmp_path,name):
    counts,rows = closure_fixture(tmp_path)
    driver.finalize_receipts(tmp_path,counts,rows,1,2.)
    path=tmp_path/name
    altered=json.loads(path.read_text());altered['status']='UNEXPECTED'
    path.write_text(json.dumps(altered));before=path.read_bytes()
    with pytest.raises(ValueError):driver.finalize_receipts(tmp_path,counts,rows,1,3.)
    assert path.read_bytes() == before
