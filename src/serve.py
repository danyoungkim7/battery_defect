"""배터리 외관 검사 추론 서버 (FastAPI).

실행:
    uvicorn serve:app --app-dir src --port 8000
    → 브라우저에서 http://localhost:8000  (사진 업로드 화면)
    → http://localhost:8000/docs           (API 문서, 자동 생성)

다른 모델로 실행 (예: 집 PC에 EXP 08 가중치가 없을 때 동작 확인):
    PowerShell:  $env:BATTERY_MODEL = 'roi_unet_224_bce_dice'; uvicorn serve:app --app-dir src

배터리 판정 정책 (configs/recheck_policy.yaml):
    기본 three_way: 두 번째로 높은 사진 점수 s2로 OK(< 39.5px) / REVIEW(39.5~158px, 작업자 재검) / NG(>= 158px)
    기존 규칙으로 되돌리기:  $env:BATTERY_POLICY = 'binary'  (사진 중 하나라도 79px 이상이면 NG)
    three_way일 때도 응답의 binary_decision에 기존 규칙 판정을 같이 돌려준다 (두 규칙 비교용)

API
    GET  /health    서버·모델 상태
    POST /inspect   같은 배터리의 사진 1장 이상 → 배터리 OK/REVIEW/NG, 판정 이유, 사진별 점수·결함 위치·처리 시간
    GET  /stats     지금까지 검사 기록 요약 (OK/REVIEW/NG 수와 비율, 처리 시간) — 간단한 모니터링
"""

import base64
import csv
import os
import threading
import uuid
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse

from inspector import PROJECT_ROOT, BatteryInspector, draw_overlay

LOG_PATH = PROJECT_ROOT / 'logs' / 'inspections.csv'
LOG_FIELDS = ['time', 'request_id', 'battery_decision', 'binary_decision', 'policy', 'n_images', 'n_ng_images',
              'max_score', 'second_score', 'total_ms', 'model', 'threshold']
MAX_IMAGES = 60

app = FastAPI(title='Battery Exterior Inspection', version='1.1',
              description='원통형 배터리 외관 결함 검사: 자동 ROI → 분할 모델 → 결함 덩어리 면적 → '
                          '배터리 3단 판정(OK / REVIEW 작업자 재검 / NG)')
inspector = BatteryInspector(model_name=os.environ.get('BATTERY_MODEL'), policy=os.environ.get('BATTERY_POLICY'))
_log_lock = threading.Lock()


def decode_image(data: bytes):
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, '이미지 파일을 읽을 수 없습니다')
    return image


def to_base64_jpg(image):
    ok, buf = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf).decode() if ok else None


def write_log(row):
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _log_lock:
        if LOG_PATH.exists():
            with LOG_PATH.open(encoding='utf-8') as f:
                header = f.readline().strip().split(',')
            if header != LOG_FIELDS:  # 이전 버전(OK/NG만 있던) 기록은 이름을 바꿔 보관
                LOG_PATH.rename(LOG_PATH.with_name(f'inspections_before_{datetime.now():%Y%m%d_%H%M%S}.csv'))
        new = not LOG_PATH.exists()
        with LOG_PATH.open('a', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)


@app.get('/health')
def health():
    policy = inspector.policy
    return {'status': 'ok', 'model': inspector.model_name, 'device': str(inspector.device),
            'input_size_hw': list(inspector.size),
            'image_rule': f'{inspector.score_key} >= {inspector.threshold:g} → 사진 NG',
            'policy': policy.name, 'rule': policy.describe(),
            'review_band_px': list(policy.review_band) if policy.name == 'three_way' else None,
            'cost_assumption': inspector.cost}


@app.post('/inspect')
async def inspect(files: list[UploadFile] = File(..., description='같은 배터리의 사진들 (여러 각도)'),
                  overlay: bool = Query(True, description='결함 위치 이미지(base64 JPEG)를 함께 돌려줄지')):
    if not files:
        raise HTTPException(400, '사진을 1장 이상 올려 주세요')
    if len(files) > MAX_IMAGES:
        raise HTTPException(400, f'한 번에 {MAX_IMAGES}장까지 올릴 수 있습니다')

    images = [decode_image(await f.read()) for f in files]
    result, probs = inspector.inspect_battery(images)
    for f, r, image, p in zip(files, result['images'], images, probs):
        r['filename'] = f.filename
        if overlay and p is not None:
            r['overlay_jpg_base64'] = to_base64_jpg(draw_overlay(image, p, r))

    request_id = uuid.uuid4().hex[:12]
    scores = [r['score'] for r in result['images'] if 'score' in r]
    total_ms = sum(r.get('timing_ms', {}).get('total', 0) for r in result['images'])
    write_log({'time': datetime.now().isoformat(timespec='seconds'), 'request_id': request_id,
               'battery_decision': result['battery_decision'],
               'binary_decision': result.get('binary_decision', result['battery_decision']),
               'policy': result['policy'], 'n_images': len(images),
               'n_ng_images': sum(r['decision'] != 'OK' for r in result['images']),
               'max_score': max(scores) if scores else '',
               'second_score': '' if result.get('second_score') is None else result['second_score'],
               'total_ms': round(total_ms, 1),
               'model': inspector.model_name, 'threshold': inspector.threshold})
    return {'request_id': request_id, 'model': inspector.model_name, **result,
            'total_ms': round(total_ms, 1)}


@app.get('/stats')
def stats(recent: int = 20):
    if not LOG_PATH.exists():
        return {'batteries': 0}
    with LOG_PATH.open(encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    ms = [float(r['total_ms']) / max(1, int(r['n_images'])) for r in rows]
    if not rows:
        return {'batteries': 0}
    count = {d: sum(r['battery_decision'] == d for r in rows) for d in ('OK', 'REVIEW', 'NG')}
    return {'batteries': len(rows), 'ok': count['OK'], 'review': count['REVIEW'], 'ng': count['NG'],
            'ng_rate': round(count['NG'] / len(rows), 4),
            'review_rate': round(count['REVIEW'] / len(rows), 4),
            # 3단 판정과 기존 규칙이 다르게 나온 배터리 비율 (운영 중 두 규칙 비교)
            'differs_from_binary_rate': round(sum(r.get('binary_decision') not in (None, '', r['battery_decision'])
                                                  for r in rows) / len(rows), 4),
            'ms_per_image_mean': round(float(np.mean(ms)), 1) if ms else None,
            'ms_per_image_p95': round(float(np.percentile(ms, 95)), 1) if ms else None,
            'recent': rows[-recent:][::-1]}


@app.get('/', response_class=HTMLResponse)
def index():
    return INDEX_HTML


INDEX_HTML = """<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><title>배터리 외관 검사</title>
<style>
 body{font-family:'Malgun Gothic',sans-serif;margin:24px;color:#222;max-width:1200px}
 h1{font-size:22px;margin:0 0 4px} .sub{color:#666;font-size:13px;margin-bottom:16px}
 .box{border:1px solid #ddd;border-radius:8px;padding:14px;margin-bottom:14px}
 button{padding:8px 18px;font-size:14px;cursor:pointer}
 .verdict{font-size:28px;font-weight:bold;margin:6px 0} .NG{color:#c62828} .OK{color:#2e7d32} .REVIEW{color:#e65100}
 .grid{display:flex;flex-wrap:wrap;gap:10px} .card{border:1px solid #eee;border-radius:6px;padding:6px;font-size:12px;width:200px}
 .card img{width:100%} table{border-collapse:collapse;font-size:13px} td,th{border:1px solid #ddd;padding:4px 8px}
</style></head><body>
<h1>원통형 배터리 외관 검사</h1>
<div class="sub" id="info"></div>
<div class="box">
 <b>같은 배터리의 사진</b>을 2장 이상 고르세요 (여러 각도). 배터리는 OK / REVIEW(작업자 재검) / NG로 판정합니다.<br><span id="rule" class="sub"></span><br>
 <input type="file" id="files" accept="image/*" multiple> <button onclick="run()">검사</button>
</div>
<div class="box" id="result" style="display:none"></div>
<div class="box"><b>검사 기록</b> <span id="stats"></span><div id="recent"></div></div>
<script>
async function info(){const h=await (await fetch('/health')).json();
 document.getElementById('info').textContent=`모델 ${h.model} | ${h.device} | 판정 정책: ${h.policy}`;
 document.getElementById('rule').textContent=h.rule;}
async function stats(){const s=await (await fetch('/stats?recent=10')).json();
 if(!s.batteries){document.getElementById('stats').textContent='아직 없음';return;}
 document.getElementById('stats').textContent=` — 배터리 ${s.batteries}개, NG ${s.ng}개 (${(s.ng_rate*100).toFixed(1)}%), 재검 ${s.review}개 (${(s.review_rate*100).toFixed(1)}%), 사진 1장 평균 ${s.ms_per_image_mean}ms (p95 ${s.ms_per_image_p95}ms)`;
 document.getElementById('recent').innerHTML='<table><tr><th>시각</th><th>판정</th><th>기존 규칙</th><th>사진</th><th>NG 사진</th><th>최대 점수</th><th>두 번째 점수</th><th>처리 ms</th></tr>'+
  s.recent.map(r=>`<tr><td>${r.time}</td><td class="${r.battery_decision}">${r.battery_decision}</td><td>${r.binary_decision}</td><td>${r.n_images}</td><td>${r.n_ng_images}</td><td>${r.max_score}</td><td>${r.second_score}</td><td>${r.total_ms}</td></tr>`).join('')+'</table>';}
async function run(){const fs=document.getElementById('files').files; if(!fs.length){alert('사진을 고르세요');return;}
 const fd=new FormData(); for(const f of fs) fd.append('files',f);
 const el=document.getElementById('result'); el.style.display='block'; el.innerHTML='검사 중...';
 const r=await fetch('/inspect',{method:'POST',body:fd}); const j=await r.json();
 if(!r.ok){el.textContent=JSON.stringify(j);return;}
 const label={OK:'OK',NG:'NG',REVIEW:'REVIEW (작업자 재검)'}[j.battery_decision]||j.battery_decision;
 el.innerHTML=`<div class="verdict ${j.battery_decision}">배터리 판정: ${label}</div><div>${j.decision_reason}</div>`+
  `<div class="sub">${j.rule}${j.binary_decision?` | 기존 규칙이면 ${j.binary_decision}`:''} | 처리 ${j.total_ms}ms</div><br><div class="grid">`+
  j.images.map(i=>`<div class="card">${i.overlay_jpg_base64?`<img src="data:image/jpeg;base64,${i.overlay_jpg_base64}">`:''}
   <div><b class="${i.decision}">${i.decision}</b> ${i.filename}</div><div>최대 결함 덩어리 ${i.score??'-'}px / 기준 ${i.threshold??'-'}</div>
   <div>최대 확률 ${i.max_prob??'-'} | ${i.timing_ms?i.timing_ms.total+'ms':''}</div></div>`).join('')+'</div>';
 stats();}
info(); stats();
</script></body></html>"""
