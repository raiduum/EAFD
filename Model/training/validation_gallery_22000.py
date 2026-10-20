"""Build an offline held-out mask gallery using only the Python standard library.

The machine membership PNGs remain independent, lossless 0..15 bit fields.
Per-sample script sidecars embed those PNGs as data URLs so file:// browsers can
read their pixels without cross-origin canvas exceptions. No inference occurs.
"""
from pathlib import Path, PurePosixPath
import base64
import json
import re

COLORS = [[255, 45, 60], [255, 165, 30], [30, 205, 115], [35, 125, 255]]
FACTORS = ["C", "F", "G", "D"]


def _json(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            .replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))


CSS = r"""
:root{color-scheme:dark;font-family:system-ui,-apple-system,sans-serif;background:#121720;color:#edf1f7}*{box-sizing:border-box}body{margin:0}header,main{max-width:1500px;margin:auto;padding:20px}header{border-bottom:1px solid #354052}h1{font-size:24px;margin:0 0 9px}p{line-height:1.6;color:#bec9da;margin:8px 0}a{color:#8fc6ff}button,input,select{font:inherit}button,select,input[type=search]{background:#243044;color:inherit;border:1px solid #50617c;border-radius:7px;padding:9px 12px}button,a{touch-action:manipulation}button{cursor:pointer}button:disabled{opacity:.4;cursor:default}.toolbar{display:flex;gap:12px;flex-wrap:wrap;align-items:center;margin:12px 0}.toolbar label{display:flex;align-items:center;gap:6px}.muted{color:#aab6c9;font-size:13px}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:15px}.card{display:block;overflow:hidden;background:#202a39;border:1px solid #3b4b63;border-radius:9px;text-decoration:none;color:inherit}.card img{display:block;width:100%;aspect-ratio:1;object-fit:contain;background:#080a0d}.card .caption{padding:11px;overflow-wrap:anywhere}.tag{font-size:12px;color:#b4c5dd;margin-top:5px}.stage{background:#050607;overflow:auto;border:1px solid #39495f;border-radius:9px;min-height:250px;text-align:center}.stage canvas{display:block;width:100%;height:auto;max-width:2048px;margin:auto}.stage.native canvas{width:auto;max-width:none;margin:0}#error{color:#ffb9ac;white-space:pre-wrap}#status{min-height:20px}.legend{display:flex;gap:16px;flex-wrap:wrap}.swatch{display:inline-block;width:14px;height:14px;border-radius:3px;vertical-align:middle;margin-right:5px}.panels{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin-top:20px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:8px;border-bottom:1px solid #39495f;text-align:right}td:first-child,th:first-child{text-align:left}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.55 ui-monospace,monospace;color:#c1cee0}details{padding:12px;background:#1c2533;border-radius:7px}.links{display:flex;gap:14px;flex-wrap:wrap;margin:14px 0}.links a{font-size:14px}.empty{padding:35px;color:#b9c4d6}@media(max-width:760px){header,main{padding:14px}.panels{grid-template-columns:1fr}.grid{grid-template-columns:repeat(2,minmax(0,1fr))}.toolbar{gap:9px}h1{font-size:20px}}
"""

COMMON_JS = r"""
'use strict';
const gallery=window.EAFD_GALLERY, entries=gallery.entries;
const factors=['C','F','G','D'], colors=gallery.display.factor_colors;
const $=id=>document.getElementById(id);
const asset=(entry,name)=>entry.relative_dir.split('/').map(encodeURIComponent).join('/')+'/'+encodeURIComponent(name);
const label=entry=>entry.image_class===1?'양성':'음성';
const number=value=>typeof value==='number'&&Number.isFinite(value)?value.toFixed(4):'—';
function textElement(tag,value,cls){const el=document.createElement(tag);el.textContent=value;if(cls)el.className=cls;return el;}
"""

INDEX_JS = r"""
const grid=$('grid');let timer;
function render(){const query=$('search').value.toLowerCase().trim(), cls=$('class').value;
 const visible=entries.filter(e=>(cls==='all'||String(e.image_class)===cls)&&e.id.toLowerCase().includes(query));
 $('count').textContent=visible.length.toLocaleString()+' / '+entries.length.toLocaleString()+'장';
 const fragment=document.createDocumentFragment();
 visible.forEach(entry=>{const card=document.createElement('a');card.className='card';card.href='viewer.html?id='+encodeURIComponent(entry.id);
  const image=new Image();image.src=asset(entry,'original.jpg');image.loading='lazy';image.decoding='async';image.alt=entry.id+' 원본 미리보기';
  const caption=textElement('div',entry.id,'caption');caption.append(textElement('div',label(entry),'tag'));
  card.append(image,caption);fragment.append(card);});
 grid.replaceChildren(fragment);if(!visible.length)grid.append(textElement('div','검색 결과가 없습니다.','empty'));
}
$('search').addEventListener('input',()=>{clearTimeout(timer);timer=setTimeout(render,120);});$('class').addEventListener('change',render);
$('summary').textContent='양성 '+entries.filter(e=>e.image_class===1).length.toLocaleString()+'장 · 음성 '+entries.filter(e=>e.image_class===0).length.toLocaleString()+'장';
render();
"""

VIEWER_JS = r"""
let position=0, generation=0, current=null, original=null, codes={}, rawCache=null;
const canvas=$('canvas'),context=canvas.getContext('2d');
window.EAFD_MASK_DATA=Object.create(null);
function loadImage(source){return new Promise((resolve,reject)=>{const image=new Image();image.onload=()=>resolve(image);image.onerror=()=>reject(new Error('이미지를 읽지 못했습니다: '+source));image.src=source;});}
function loadMasks(entry){return new Promise((resolve,reject)=>{const script=document.createElement('script');script.src=asset(entry,'viewer_masks.js');
 script.onload=()=>{const data=window.EAFD_MASK_DATA[entry.id];delete window.EAFD_MASK_DATA[entry.id];script.remove();data?resolve(data):reject(new Error('마스크 표시 데이터가 없습니다.'));};
 script.onerror=()=>{script.remove();reject(new Error('마스크 표시 파일을 읽지 못했습니다: '+entry.id));};document.head.append(script);});}
function readCodes(image){const scratch=document.createElement('canvas');scratch.width=image.naturalWidth;scratch.height=image.naturalHeight;
 const ctx=scratch.getContext('2d',{willReadFrequently:true});ctx.imageSmoothingEnabled=false;ctx.drawImage(image,0,0);
 const pixels=ctx.getImageData(0,0,scratch.width,scratch.height).data,values=new Uint8Array(scratch.width*scratch.height);
 for(let i=0;i<values.length;i++){const offset=i*4,value=pixels[offset];if(value>15||pixels[offset+1]!==value||pixels[offset+2]!==value)throw new Error('마스크 비트 인코딩이 0..15 grayscale 형식이 아닙니다.');values[i]=value;}
 return {values,width:scratch.width,height:scratch.height};}
function render(){if(!original||!current)return;const mode=document.querySelector('input[name=mode]:checked').value;
 const selected=factors.reduce((sum,f,i)=>sum+($('factor'+i).checked?(1<<i):0),0),alpha=Number($('alpha').value);
 context.imageSmoothingEnabled=false;context.clearRect(0,0,canvas.width,canvas.height);context.drawImage(original,0,0,canvas.width,canvas.height);
 if(mode!=='original'&&codes[mode]){const mask=codes[mode],layer=document.createElement('canvas');layer.width=mask.width;layer.height=mask.height;
  const ctx=layer.getContext('2d'),image=ctx.createImageData(mask.width,mask.height),palette=Array.from({length:16},(_,code)=>{const active=colors.filter((_,i)=>(code&(1<<i))!==0);return active.length?[0,1,2].map(c=>Math.round(active.reduce((s,color)=>s+color[c],0)/active.length)):[0,0,0];});
  for(let i=0;i<mask.values.length;i++){const code=mask.values[i]&selected;if(!code)continue;const offset=i*4,color=palette[code];image.data[offset]=color[0];image.data[offset+1]=color[1];image.data[offset+2]=color[2];image.data[offset+3]=Math.round(255*alpha);}
  ctx.putImageData(image,0,0);context.drawImage(layer,0,0,canvas.width,canvas.height);}
 $('alphaValue').textContent=Math.round(alpha*100)+'%';$('status').textContent=current.id+' · '+label(current)+' · '+(mode==='target'?'GT':mode==='prediction'?'예측':'원본')+' · 마스크 '+canvas.width+'×'+canvas.height;
}
function fillTables(entry){const mask=entry.mask_metrics||entry.metrics||{}, reference=entry.reference_scores||{}, predicted=entry.predicted_scores||{};
 $('metrics').replaceChildren();$('scores').replaceChildren();
 factors.forEach((factor,index)=>{const row=document.createElement('tr'),m=mask[factor]||{};row.append(textElement('td',factor));['iou','dice','precision','recall'].forEach(key=>row.append(textElement('td',number(m[key]))));$('metrics').append(row);});
 [...factors,'normalized_weighted_sum'].forEach((factor,index)=>{const row=document.createElement('tr');row.append(textElement('td',factor==='normalized_weighted_sum'?'종합 (정규화)':factor));row.append(textElement('td',number(reference[factor]??reference[index])));row.append(textElement('td',number(predicted[factor]??predicted[index])));$('scores').append(row);});
 $('details').textContent=JSON.stringify(entry,null,2);
}
async function show(index){position=(index+entries.length)%entries.length;const token=++generation,entry=entries[position];current=null;original=null;codes={};context.clearRect(0,0,canvas.width,canvas.height);$('error').textContent='';$('status').textContent='불러오는 중…';
 const url=new URL(location.href);url.searchParams.set('id',entry.id);try{history.replaceState(null,'',url.href);}catch(error){/* Some file:// browser policies forbid history changes. */}$('title').textContent=entry.id+' · '+label(entry);$('ordinal').textContent=(position+1)+' / '+entries.length;
 fillTables(entry);$('links').replaceChildren();[['target_membership.png','GT 비트 마스크'],['prediction_membership.png','예측 비트 마스크'],['metrics.json','개별 수치 JSON']].forEach(([name,title])=>{const a=document.createElement('a');a.href=asset(entry,name);a.textContent=title;a.target='_blank';a.rel='noopener';$('links').append(a);});
 if(entry.has_prediction_overlay){const a=document.createElement('a');a.href=asset(entry,'prediction_overlay.png');a.textContent='2048 예측 오버레이 PNG';a.target='_blank';a.rel='noopener';$('links').append(a);}
 try{const [photo,data]=await Promise.all([loadImage(asset(entry,'original.jpg')),loadMasks(entry)]);const [target,prediction]=await Promise.all([loadImage(data.target),loadImage(data.prediction)]);
  if(token!==generation)return;const a=readCodes(target),b=readCodes(prediction);if(a.width!==b.width||a.height!==b.height)throw new Error('GT와 예측 마스크의 해상도가 다릅니다.');if(photo.naturalWidth*a.height!==photo.naturalHeight*a.width)throw new Error('원본 미리보기와 마스크의 종횡비가 다릅니다.');
  current=entry;original=photo;codes={target:a,prediction:b};canvas.width=a.width;canvas.height=a.height;render();
 }catch(error){if(token===generation){$('error').textContent=String(error.message||error);$('status').textContent='표시 실패 — 개별 파일 링크를 확인해주세요.';}}
}
$('prev').onclick=()=>show(position-1);$('next').onclick=()=>show(position+1);$('native').onclick=()=>{$('stage').classList.toggle('native');$('native').textContent=$('stage').classList.contains('native')?'화면에 맞춤':'실제 픽셀 크기';};
$('alpha').addEventListener('input',render);document.querySelectorAll('input[name=mode],.factor').forEach(el=>el.addEventListener('change',render));
document.addEventListener('keydown',event=>{if(['INPUT','SELECT','TEXTAREA'].includes(document.activeElement.tagName))return;if(event.key==='ArrowLeft')show(position-1);if(event.key==='ArrowRight')show(position+1);});
$('metadata').textContent=JSON.stringify(gallery.metadata,null,2);
const requested=new URLSearchParams(location.search).get('id'),found=entries.findIndex(e=>e.id===requested);
if(entries.length)show(found<0?0:found);else{$('status').textContent='표시할 이미지가 없습니다.';$('prev').disabled=$('next').disabled=true;}
"""


def _page(title, body, script):
    return ('<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>' + title + '</title><style>' + CSS + '</style>' + body
            + '<script src="gallery_data.js"></script><script>' + COMMON_JS + script + '</script></html>\n')


def build_gallery(output_root, entries, metadata):
    """Write index.html, viewer.html, manifest.json and offline script sidecars.

    Each entry has id, integer image_class (0/1), relative_dir, and optional
    mask_metrics, reference_scores and predicted_scores dictionaries. The two
    grayscale membership PNGs and original.jpg must already exist in that dir.
    Returns the Path to index.html. Existing machine images are never modified.
    """
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    normalized = []
    identifiers = set()
    for source in entries:
        entry = dict(source)
        sid = entry.get('id')
        if not isinstance(sid, str) or re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,159}', sid) is None or '..' in sid or sid in identifiers:
            raise ValueError('UNIQUE_SAFE_SAMPLE_ID_REQUIRED')
        identifiers.add(sid)
        relative = entry.get('relative_dir', 'samples/' + sid)
        path = PurePosixPath(relative)
        if not isinstance(relative, str) or path.is_absolute() or not path.parts or any(p in ('.', '..') for p in path.parts) or '\\' in relative or ':' in relative:
            raise ValueError('SAFE_RELATIVE_SAMPLE_DIRECTORY_REQUIRED')
        if type(entry.get('image_class')) is not int or entry['image_class'] not in (0, 1):
            raise ValueError('INTEGER_BINARY_IMAGE_CLASS_REQUIRED')
        entry['relative_dir'] = path.as_posix()
        sample = output / path
        for name in ('original.jpg', 'target_membership.png', 'prediction_membership.png'):
            if not (sample / name).is_file():
                raise ValueError('GALLERY_ASSET_MISSING:' + str(sample / name))
        entry['has_prediction_overlay'] = (sample / 'prediction_overlay.png').is_file()
        normalized.append(entry)
    manifest = {'schema': 'eafd.native2048.heldout_mask_gallery.v1', 'entries': normalized, 'metadata': metadata,
                'display': {'factor_order': FACTORS, 'factor_colors': COLORS, 'alpha': .55,
                            'membership_bits': {'C': 1, 'F': 2, 'G': 4, 'D': 8},
                            'overlap_color': 'mean of enabled factor colors; independent source bits preserved',
                            'preview': 'original.jpg is a display preview; machine masks retain native pixels'}}
    encoded = _json(manifest)
    # One small, lazily loaded sidecar per sample avoids loading all native masks.
    for entry in normalized:
        sample = output / entry['relative_dir']
        payload = {key: 'data:image/png;base64,' + base64.b64encode((sample / name).read_bytes()).decode('ascii')
                   for key, name in (('target', 'target_membership.png'), ('prediction', 'prediction_membership.png'))}
        (sample / 'viewer_masks.js').write_text('window.EAFD_MASK_DATA[' + _json(entry['id']) + ']=' + _json(payload) + ';\n', encoding='utf-8')
    (output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    (output / 'gallery_data.js').write_text('window.EAFD_GALLERY=' + encoded + ';\n', encoding='utf-8')
    index = '<header><h1>검증 이미지 마스크</h1><p>GT와 예측을 원본 위에서 비교합니다. 각 요인을 독립적으로 켜고 끌 수 있으며, 겹친 마스크도 보존됩니다.</p><p id="summary"></p><div class="toolbar"><input id="search" type="search" placeholder="이미지 이름 검색" aria-label="이미지 이름 검색"><select id="class" aria-label="클래스 필터"><option value="all">전체</option><option value="1">양성</option><option value="0">음성</option></select><span id="count" class="muted"></span></div></header><main><div id="grid" class="grid"></div></main>'
    legends = ''.join('<label><input class="factor" id="factor' + str(i) + '" type="checkbox" checked><span class="swatch" style="background:rgb(' + ','.join(map(str, color)) + ')"></span>' + factor + '</label>' for i, (factor, color) in enumerate(zip(FACTORS, COLORS)))
    viewer = '<header><a href="index.html">← 전체 목록</a><h1 id="title">마스크 비교</h1><div class="toolbar"><button id="prev">← 이전</button><span id="ordinal"></span><button id="next">다음 →</button><button id="native">실제 픽셀 크기</button></div><div class="toolbar"><label><input type="radio" name="mode" value="original">원본</label><label><input type="radio" name="mode" value="target">GT</label><label><input type="radio" name="mode" value="prediction" checked>예측</label><label>투명도 <input id="alpha" type="range" min="0" max="0.9" step="0.05" value="0.55"><span id="alphaValue">55%</span></label></div><div class="legend">' + legends + '</div><p class="muted">C 빨강 · F 주황 · G 초록 · D 파랑. 겹친 영역은 켜진 요인의 혼합색으로 표시합니다. 원본은 미리보기이며 마스크는 원래 해상도로 읽습니다.</p><p id="status" aria-live="polite"></p><p id="error" role="alert"></p></header><main><div id="stage" class="stage"><canvas id="canvas"></canvas></div><div id="links" class="links"></div><div class="panels"><section><h2>요인별 마스크 일치도</h2><table><thead><tr><th>요인</th><th>IoU</th><th>Dice</th><th>Precision</th><th>Recall</th></tr></thead><tbody id="metrics"></tbody></table></section><section><h2>요인별 점수</h2><table><thead><tr><th>요인</th><th>기준</th><th>예측</th></tr></thead><tbody id="scores"></tbody></table></section></div><p class="muted">이 수치는 합성 데이터의 기준 마스크와 예측의 일치도입니다.</p><details><summary>개별 기록</summary><pre id="details"></pre></details><details><summary>검증 실행 정보</summary><pre id="metadata"></pre></details></main>'
    (output / 'index.html').write_text(_page('검증 마스크 목록', index, INDEX_JS), encoding='utf-8')
    (output / 'viewer.html').write_text(_page('검증 마스크 비교', viewer, VIEWER_JS), encoding='utf-8')
    return output / 'index.html'
