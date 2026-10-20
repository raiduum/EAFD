"""Offline probability decisions alongside the same selected model's masks.

This module only validates detached probability records and writes HTML/JSON.
It does not fit, infer, alter a threshold, or modify source masks or images.
"""
from __future__ import annotations

from collections import Counter
import json
import math
import os
from pathlib import Path
import re
from urllib.parse import quote

SCHEMA = 'eafd.native22k.probability_predictions.v1'
GALLERY_SCHEMA = 'eafd.native22k.heldout_probability_gallery.v1'
HEAD_NAMES = ('C_score_conditional', 'F_score_conditional', 'G_score_conditional',
              'D_score_conditional', 'weighted_sum', 'joint_linear', 'joint_quadratic')
FACTORS = ('C', 'F', 'G', 'D')
THRESHOLD = 0.5


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value, low=0, high=1):
    return type(value) in (int, float) and math.isfinite(value) and low <= value <= high


def _json(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
            .replace('&', '\\u0026').replace('<', '\\u003c').replace('>', '\\u003e')
            .replace('\u2028', '\\u2028').replace('\u2029', '\\u2029'))


def _link(path, output):
    return '/'.join(quote(part, safe='') for part in Path(os.path.relpath(path, output)).parts)


def _reference(value):
    _require(isinstance(value, dict) and isinstance(value.get('path'), str)
             and value['path'] and isinstance(value.get('sha256'), str)
             and re.fullmatch('[0-9a-f]{64}', value['sha256']) is not None
             and type(value.get('bytes')) is int and value['bytes'] > 0,
             'EXACT_SELECTED_CHECKPOINT_REFERENCE_REQUIRED')
    return {key: value[key] for key in ('path', 'sha256', 'bytes')}


CSS = r"""
:root{color-scheme:dark;font-family:system-ui,-apple-system,sans-serif;background:#111821;color:#eaf0f8}*{box-sizing:border-box}body{margin:0}header,main{max-width:1600px;margin:auto;padding:20px}h1{font-size:25px;margin:0 0 12px}h2{font-size:17px}p{color:#c3cedd;line-height:1.65}a{color:#9ed0ff}button,input,select{font:inherit;background:#253448;color:inherit;border:1px solid #59708e;border-radius:7px;padding:8px}button{cursor:pointer}button:disabled{opacity:.4;cursor:default}.toolbar,.summary{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin:15px 0}.toolbar label{display:flex;gap:6px;align-items:center}.summary .stat{background:#202e40;padding:12px;border:1px solid #3b4d65;border-radius:8px;min-width:125px}.stat strong{display:block;font-size:21px}.muted{color:#a9bad0;font-size:13px}.tablewrap{overflow:auto;border:1px solid #3b4d65;border-radius:8px}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px}th,td{padding:10px;border-bottom:1px solid #34465e;text-align:right;vertical-align:top}th{background:#233348}td:first-child,th:first-child{text-align:left}th button{border:0;padding:0;background:none;font-weight:bold}.thumbs{display:flex;gap:7px}.thumbs a{width:90px;text-align:center;text-decoration:none;font-size:11px}.thumbs img{display:block;width:90px;height:90px;object-fit:contain;background:#06090d;border-radius:4px;margin-bottom:3px}.positive{color:#ffc28c}.negative{color:#9ccaff}.correct{color:#95e9b0}.error{color:#ffadad}.badge{font-weight:700}.prob{font-size:18px;font-weight:700;font-variant-numeric:tabular-nums}.bar{height:5px;background:#4b627f;width:100%;margin-top:7px;border-radius:5px;overflow:hidden}.bar span{height:100%;display:block;background:#8dbeef}.id a{font-family:ui-monospace,monospace}.details td{white-space:normal;text-align:left;background:#172332}details{margin:10px 0;padding:10px;background:#1b293b;border-radius:7px}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.5 ui-monospace,monospace}.heads{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:6px}.empty{text-align:center;padding:35px;color:#a9bad0}#resultCount{min-width:150px}noscript{display:block;padding:20px;color:#ffadad}@media(max-width:700px){header,main{padding:12px}h1{font-size:21px}.thumbs a,.thumbs img{width:64px}.thumbs img{height:64px}.toolbar{gap:8px}.summary .stat{min-width:110px;padding:9px}td,th{padding:8px}}
"""


JS = r"""
'use strict';
const gallery=JSON.parse(document.getElementById('probability-data').textContent);
const rows=gallery.samples, $=id=>document.getElementById(id), threshold=gallery.decision_threshold;
const label=n=>n===1?'양성':'음성';
const resultName={TP:'정분류 · 양성',TN:'정분류 · 음성',FP:'오분류 · 위양성',FN:'오분류 · 위음성'};
const percent=v=>(v*100).toFixed(2)+'%';
const element=(tag,value,cls)=>{const e=document.createElement(tag);if(value!==undefined)e.textContent=value;if(cls)e.className=cls;return e;};
let page=0, filtered=[], timer, sortKey='primary_probability', descending=true;
function metric(title,value,extra){const s=element('div',undefined,'stat');s.append(element('span',title),element('strong',value));if(extra)s.append(element('span',extra,'muted'));$('summary').append(s);}
const counts=gallery.counts;
metric('GT 데이터 라벨',counts.truth_positive+' 양성',counts.truth_negative+' 음성');
metric('모델 판정',counts.predicted_positive+' 양성',counts.predicted_negative+' 음성');
metric('정분류 / 전체',counts.correct+' / '+counts.total,percent(counts.correct/counts.total));
metric('위양성 FP',String(counts.FP),'실제 음성 → 모델 양성');
metric('위음성 FN',String(counts.FN),'실제 양성 → 모델 음성');
$('metadata').textContent=JSON.stringify(gallery.metadata,null,2);
$('checkpoint').textContent=gallery.selected_checkpoint_ref.path+' · SHA256 '+gallery.selected_checkpoint_ref.sha256;
function filters(reset=true){const search=$('search').value.toLowerCase().trim(), truth=$('truth').value,pred=$('prediction').value,state=$('result').value;
 filtered=rows.filter(r=>r.sample_id.toLowerCase().includes(search)&&(truth==='all'||String(r.class_label)===truth)&&(pred==='all'||String(r.predicted_label)===pred)&&(state==='all'||(state==='error'?!r.correct:state==='correct'?r.correct:r.result===state)));
 filtered.sort((a,b)=>{const av=a[sortKey],bv=b[sortKey];const diff=typeof av==='number'?av-bv:String(av).localeCompare(String(bv));return (descending?-diff:diff)||a.sample_id.localeCompare(b.sample_id);});
 if(reset)page=0;render();
}
function picture(row,field,title){const a=element('a');a.href=row[field];a.target='_blank';a.rel='noopener';const img=new Image();img.src=row[field];img.alt=row.sample_id+' '+title;img.loading='lazy';img.decoding='async';a.append(img,element('span',title));return a;}
function render(){const size=Number($('pageSize').value),pages=Math.max(1,Math.ceil(filtered.length/size));page=Math.max(0,Math.min(page,pages-1));
 $('resultCount').textContent=filtered.length.toLocaleString()+' / '+rows.length.toLocaleString()+'장';$('pageLabel').textContent=(page+1)+' / '+pages+' 페이지';$('previous').disabled=page===0;$('next').disabled=page+1>=pages;
 const fragment=document.createDocumentFragment();
 filtered.slice(page*size,(page+1)*size).forEach(r=>{const tr=element('tr');const id=element('td',undefined,'id');const link=element('a',r.sample_id);link.href=r.mask_viewer;link.target='_blank';link.rel='noopener';id.append(link);tr.append(id);
  tr.append(element('td',label(r.class_label),r.class_label?'positive':'negative'));
  tr.append(element('td',label(r.predicted_label),r.predicted_label?'positive badge':'negative badge'));
  const probability=element('td');probability.append(element('span',percent(r.primary_probability),'prob'));const bar=element('div',undefined,'bar'),fill=element('span');fill.style.width=percent(r.primary_probability);bar.append(fill);probability.append(bar);tr.append(probability);
  tr.append(element('td',resultName[r.result],r.correct?'correct':'error'));
  for(const f of ['C','F','G','D'])tr.append(element('td',r.factor_scores[f].toFixed(4)));
  tr.append(element('td',r.weighted_sum.toFixed(4)));
  const pics=element('td'),images=element('div',undefined,'thumbs');images.append(picture(r,'original_preview','원본'),picture(r,'prediction_preview','모델 마스크'),picture(r,'target_preview','GT 마스크'));pics.append(images);tr.append(pics);fragment.append(tr);
  const extra=element('tr',undefined,'details'),cell=element('td');cell.colSpan=11;const detail=element('details'),summary=element('summary','7개 확률과 출처 보기'),heads=element('div',undefined,'heads');
  for(const name of gallery.head_names)heads.append(element('div',name+': '+percent(r.probabilities[name])));
  detail.append(summary,heads,element('p','공개 판정은 weighted_sum 확률 ≥ '+threshold+' 기준입니다. 다른 확률은 별도 참고값이며 이 표의 판정을 바꾸지 않습니다.','muted'),element('pre',JSON.stringify({sample_id:r.sample_id,GT_data_label:r.class_label,model_probability:r.primary_probability,model_decision:r.predicted_label,source_metadata_ref:r.source_metadata_ref},null,2)));cell.append(detail);extra.append(cell);fragment.append(extra);
 });
 if(!filtered.length){const tr=element('tr'),td=element('td','검색 결과가 없습니다.','empty');td.colSpan=11;tr.append(td);fragment.append(tr);}
 $('rows').replaceChildren(fragment);
}
for(const id of ['truth','prediction','result'])$(id).addEventListener('change',()=>filters());
$('search').addEventListener('input',()=>{clearTimeout(timer);timer=setTimeout(()=>filters(),100);});
$('pageSize').addEventListener('change',()=>{page=0;render();});
$('previous').onclick=()=>{page--;render();};$('next').onclick=()=>{page++;render();};
$('sort').onchange=()=>{const parts=$('sort').value.split(':');sortKey=parts[0];descending=parts[1]==='desc';filters();};
document.querySelectorAll('[data-sort]').forEach(button=>button.onclick=()=>{const key=button.dataset.sort;descending=sortKey===key?!descending:key!=='sample_id';sortKey=key;$('sort').value=key+':'+(descending?'desc':'asc');filters();});
filters();
"""


BODY = """
<header><h1>검증 이미지의 초기동해 확률과 모델 판정</h1>
<p><strong>모델 판정은 weighted_sum 확률이 0.5 이상이면 양성, 미만이면 음성입니다.</strong>
GT는 합성 데이터의 정답 라벨이며, 모델 판정과 별도로 표시합니다. 아래 마스크는 확률 계산과 동일한 선택 체크포인트의 예측입니다.</p>
<p class="muted">확률 변환은 학습 이미지 19,800장으로만 학습하고, 아래 검증 2,200장은 다시 적합하지 않습니다.
이 값은 현재 합성 데이터 구성에서의 양성 확률이며 실제 현장 확률로 보정한 결과는 아닙니다. 검증 이미지는 CNN 체크포인트 선택에도 사용되었고 원본 제공자가 학습·검증에 겹칠 수 있습니다.</p>
<div id="summary" class="summary"></div><p id="checkpoint" class="muted"></p>
<div class="toolbar"><input id="search" type="search" placeholder="이미지 이름 검색" aria-label="이미지 이름 검색">
<label>GT <select id="truth"><option value="all">전체</option><option value="1">양성</option><option value="0">음성</option></select></label>
<label>모델 <select id="prediction"><option value="all">전체</option><option value="1">양성</option><option value="0">음성</option></select></label>
<label>결과 <select id="result"><option value="all">전체</option><option value="error">오분류 전체</option><option value="FP">위양성 FP</option><option value="FN">위음성 FN</option><option value="correct">정분류 전체</option><option value="TP">정분류 양성 TP</option><option value="TN">정분류 음성 TN</option></select></label>
<label>정렬 <select id="sort"><option value="primary_probability:desc">확률 높은 순</option><option value="primary_probability:asc">확률 낮은 순</option><option value="sample_id:asc">이름 순</option><option value="sample_id:desc">이름 역순</option><option value="class_label:asc">GT 음성 먼저</option><option value="class_label:desc">GT 양성 먼저</option><option value="predicted_label:asc">모델 음성 먼저</option><option value="predicted_label:desc">모델 양성 먼저</option></select></label>
<span id="resultCount"></span></div></header>
<main><div class="tablewrap"><table><thead><tr><th><button data-sort="sample_id">이미지 ↕</button></th><th><button data-sort="class_label">GT 라벨 ↕</button></th><th><button data-sort="predicted_label">모델 판정 ↕</button></th><th><button data-sort="primary_probability">양성 확률 ↕</button></th><th>분류 결과</th><th>C 점수</th><th>F 점수</th><th>G 점수</th><th>D 점수</th><th>가중합 점수</th><th>같은 체크포인트의 이미지·마스크</th></tr></thead><tbody id="rows"></tbody></table></div>
<div class="toolbar"><button id="previous">← 이전</button><span id="pageLabel"></span><button id="next">다음 →</button><label>페이지당 <select id="pageSize"><option value="25">25장</option><option value="50" selected>50장</option><option value="100">100장</option><option value="2200">전체</option></select></label></div>
<details><summary>확률 변환·검증 실행 정보</summary><pre id="metadata"></pre></details>
<noscript>확률 목록을 표시하려면 JavaScript를 활성화해주세요. 동일한 전체 기록은 probability_gallery.json에 저장되어 있습니다.</noscript></main>
"""


def build_probability_gallery(output_root, validation_predictions, metadata, mask_gallery_root):
    """Write an offline index and machine-readable gallery, return index Path.

    Accepts the complete validation prediction JSON document (preferred) or its
    sample list. A checkpoint reference is required in that document or metadata.
    The selected-checkpoint mask gallery must already exist; it is only read.
    """
    output, mask_root = Path(output_root).resolve(), Path(mask_gallery_root).resolve()
    _require(isinstance(metadata, dict), 'GALLERY_METADATA_DICTIONARY_REQUIRED')
    _require(metadata.get('public_primary', 'weighted_sum') == 'weighted_sum'
             and metadata.get('decision_threshold', THRESHOLD) == THRESHOLD,
             'FIXED_WEIGHTED_SUM_HALF_THRESHOLD_REQUIRED')
    document = validation_predictions if isinstance(validation_predictions, dict) else None
    if document is not None:
        _require(document.get('schema') == SCHEMA and document.get('split') == 'validation'
                 and document.get('public_primary') == 'weighted_sum'
                 and document.get('head_names') == list(HEAD_NAMES), 'VALIDATION_PROBABILITY_DOCUMENT_REQUIRED')
        rows = document.get('samples')
    else:
        rows = validation_predictions
    _require(isinstance(rows, list) and rows, 'NONEMPTY_VALIDATION_PREDICTIONS_REQUIRED')
    checkpoint = _reference((document or {}).get('selected_checkpoint_ref', metadata.get('selected_checkpoint_ref')))
    if 'selected_checkpoint_ref' in metadata:
        _require(_reference(metadata['selected_checkpoint_ref']) == checkpoint, 'METADATA_CHECKPOINT_DIFFERS')
    if document is not None:
        _require(type(document.get('images')) is int and document['images'] == len(rows), 'PREDICTION_DOCUMENT_COUNT_DIFFERS')
    _require(mask_root.is_dir() and (mask_root / 'viewer.html').is_file(), 'SELECTED_CHECKPOINT_MASK_GALLERY_REQUIRED')
    mask_receipt = mask_root / 'export_completed.json'
    _require(mask_receipt.is_file(), 'MASK_EXPORT_COMPLETION_RECEIPT_REQUIRED')
    receipt = json.loads(mask_receipt.read_text(encoding='utf-8'))
    _require(receipt.get('status') == 'PASS_NATIVE2048_HELDOUT_VALIDATION_MASK_EXPORT'
             and receipt.get('export_completed') is True
             and _reference(receipt.get('checkpoint_ref')) == checkpoint,
             'PROBABILITY_AND_MASK_SELECTED_CHECKPOINT_DIFFER')
    output.mkdir(parents=True, exist_ok=True)
    identifiers, samples, counts = set(), [], Counter()
    for source in rows:
        _require(isinstance(source, dict), 'PREDICTION_SAMPLE_DICTIONARY_REQUIRED')
        sid = source.get('sample_id')
        _require(isinstance(sid, str) and re.fullmatch(r'(positive|negative)_[0-9]{6}', sid)
                 and sid not in identifiers, 'UNIQUE_SAFE_VALIDATION_SAMPLE_ID_REQUIRED')
        identifiers.add(sid)
        truth = source.get('class_label')
        _require(type(truth) is int and truth in (0, 1)
                 and sid.startswith('positive_') == bool(truth), 'GROUND_TRUTH_LABEL_DIFFERS_FROM_SAMPLE_ID')
        heads, scores = source.get('probabilities'), source.get('factor_scores')
        _require(isinstance(heads, dict) and set(heads) == set(HEAD_NAMES)
                 and all(_number(value) for value in heads.values()), 'FINITE_ALL_SEVEN_PROBABILITIES_REQUIRED')
        probability = source.get('primary_probability')
        _require(_number(probability) and probability == heads['weighted_sum']
                 and source.get('initial_frost_probability') == probability,
                 'PUBLIC_WEIGHTED_SUM_PROBABILITY_MUST_MATCH')
        _require(isinstance(scores, dict) and set(scores) == set(FACTORS)
                 and all(_number(value) for value in scores.values()), 'FOUR_FINITE_FACTOR_SCORES_REQUIRED')
        _require(_number(source.get('weighted_sum'), 0, 10.7814700475588)
                 and _number(source.get('normalized_weighted_sum')), 'FINITE_FACTOR_SUM_SCORES_REQUIRED')
        _reference(source.get('source_metadata_ref'))
        prediction = int(probability >= THRESHOLD)
        result = ('T' if prediction == truth else 'F') + ('P' if prediction else 'N')
        counts['total'] += 1
        counts['truth_positive' if truth else 'truth_negative'] += 1
        counts['predicted_positive' if prediction else 'predicted_negative'] += 1
        counts['correct' if prediction == truth else 'incorrect'] += 1
        counts[result] += 1
        sample = {key: source[key] for key in ('sample_id', 'class_label', 'probabilities',
                  'primary_probability', 'initial_frost_probability', 'factor_scores', 'weighted_sum',
                  'normalized_weighted_sum', 'source_metadata_ref')}
        sample.update(predicted_label=prediction, correct=prediction == truth, result=result)
        for name, field in (('original.jpg', 'original_preview'), ('prediction_preview.jpg', 'prediction_preview'),
                            ('target_preview.jpg', 'target_preview')):
            path = mask_root / 'samples' / sid / name
            _require(path.is_file(), 'SAME_CHECKPOINT_PREVIEW_MISSING:' + str(path))
            sample[field] = _link(path, output)
        sample['mask_viewer'] = _link(mask_root / 'viewer.html', output) + '?id=' + quote(sid, safe='')
        samples.append(sample)
    for key in ('total', 'truth_positive', 'truth_negative', 'predicted_positive', 'predicted_negative',
                'correct', 'incorrect', 'TP', 'TN', 'FP', 'FN'):
        counts[key] += 0
    _require(receipt.get('images') == len(samples), 'MASK_AND_PROBABILITY_TOTAL_COUNT_DIFFERS')
    if document is not None:
        declared = document.get('class_counts', {})
        _require(declared.get('total') == len(samples) and declared.get('class0') == counts['truth_negative']
                 and declared.get('class1') == counts['truth_positive'], 'PREDICTION_DOCUMENT_CLASS_COUNTS_DIFFER')
    gallery = {'schema': GALLERY_SCHEMA, 'public_primary': 'weighted_sum', 'head_names': list(HEAD_NAMES),
               'decision_threshold': THRESHOLD, 'positive_decision': 'primary_probability >= 0.5',
               'GT_is_model_decision': False, 'counts': dict(counts), 'selected_checkpoint_ref': checkpoint,
               'mask_gallery_root': str(mask_root), 'metadata': dict(metadata), 'samples': samples}
    _require(not (output / 'probability_gallery.json').exists() and not (output / 'index.html').exists(),
             'FRESH_PROBABILITY_GALLERY_FILES_REQUIRED')
    with (output / 'probability_gallery.json').open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(gallery, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    html = ('<!doctype html><html lang="ko"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>검증 확률·모델 판정</title><style>' + CSS + '</style>' + BODY
            + '<script type="application/json" id="probability-data">' + _json(gallery)
            + '</script><script>' + JS + '</script></html>\n')
    with (output / 'index.html').open('x', encoding='utf-8') as stream:
        stream.write(html)
    return output / 'index.html'
