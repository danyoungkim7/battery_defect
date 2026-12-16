"""PyTorch 모델 → ONNX 변환, 변환 전후 정확도·속도 비교.

왜: 양산 라인의 검사 PC는 GPU가 없거나 PyTorch를 설치하기 어려운 경우가 많다.
    ONNX Runtime은 가볍고 C++/C# 등에서도 쓸 수 있어 배포에 자주 쓰인다.
    변환 후에도 "같은 판정"이 나오는지와 "얼마나 빨라지는지"를 숫자로 확인한다.

사용 예:
    python src/export_onnx.py                                   # 최종 모델(EXP 08), Validation 전체로 비교
    python src/export_onnx.py --model roi_unet_224_bce_dice --limit 40   # 동작 확인용

결과:
    checkpoints/<모델>/model.onnx
    reports/<모델>/onnx/comparison.json, comparison.md, per_image.csv

비교 방법
  - 정확도: 같은 ROI 입력에 대해 두 모델의 확률맵 차이(최대·평균), 판정 점수(최대 결함 덩어리) 차이,
            사진 OK/NG 판정과 배터리 OK/NG 판정이 몇 개나 달라지는지.
  - 속도: 모델 추론만 (전처리·후처리 제외), 사진 1장(batch 1), 예열 후 반복 측정의 중앙값·p95.
          PyTorch CPU / ONNX Runtime CPU, GPU가 있으면 PyTorch CUDA / ONNX Runtime CUDA도.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from dataset import to_hw  # noqa: E402
from models import load_trained_model  # noqa: E402
from roi_dataset import BatteryROIDataset, get_battery_bbox  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from score_images import image_scores  # noqa: E402


def export(model, path, size_hw):
    h, w = size_hw
    dummy = torch.zeros(1, 3, h, w)
    torch.onnx.export(model, dummy, str(path), input_names=['image'], output_names=['logits'],
                      dynamic_axes={'image': {0: 'batch'}, 'logits': {0: 'batch'}},
                      opset_version=17, dynamo=False)


def bench(fn, x, n_warmup=10, n_runs=50, sync=None):
    for _ in range(n_warmup):
        fn(x)
    if sync:
        sync()
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn(x)
        if sync:
            sync()
        times.append((time.perf_counter() - t0) * 1000)
    return {'median_ms': round(float(np.median(times)), 2), 'p95_ms': round(float(np.percentile(times, 95)), 2)}


def main():
    import onnxruntime as ort

    parser = argparse.ArgumentParser()
    parser.add_argument('--decision', default='configs/final_decision.yaml')
    parser.add_argument('--model', help='판정 파일의 모델 대신 (동작 확인용)')
    parser.add_argument('--split', default='validation', choices=['validation'])
    parser.add_argument('--version', default='_v2')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--runs', type=int, default=50)
    args = parser.parse_args()

    decision = yaml.safe_load((PROJECT_ROOT / args.decision).read_text(encoding='utf-8'))
    name = args.model or decision['model']
    score_key, threshold = decision['decision']['score'], float(decision['decision']['threshold'])

    ckpt_dir = PROJECT_ROOT / 'checkpoints' / name
    cfg_path = ckpt_dir / 'config.yaml'
    data_cfg = yaml.safe_load(cfg_path.read_text(encoding='utf-8'))['data'] if cfg_path.exists() else {}
    size, padding = data_cfg.get('size', 224), data_cfg.get('padding', 0.05)
    size_hw = to_hw(size)

    out_dir = PROJECT_ROOT / 'reports' / name / ('onnx_limit' if args.limit else 'onnx')
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) 변환 (CPU에서)
    model_cpu = load_trained_model(ckpt_dir, torch.device('cpu')).eval()
    onnx_path = ckpt_dir / 'model.onnx'
    export(model_cpu, onnx_path, size_hw)
    import onnx
    onnx.checker.check_model(str(onnx_path))
    print(f'변환 완료: {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB)')

    sess_cpu = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])

    # 2) 정확도: 같은 ROI 입력에 대해 확률맵·점수·판정 비교 (CPU끼리)
    df = pd.read_csv(PROJECT_ROOT / 'data/processed/splits' / f'{args.split}{args.version}.csv', keep_default_na=False)
    if args.limit:
        df = df.groupby('is_normal', group_keys=False).head(args.limit // 2).reset_index(drop=True)
    ds = BatteryROIDataset(df, PROJECT_ROOT / 'data/raw/selected/images', PROJECT_ROOT / 'data/processed/labels',
                           size=size, padding=padding)
    rows = []
    with torch.inference_mode():
        for i in range(len(ds)):
            x, _ = ds[i]
            x = x.unsqueeze(0)
            # 서버·평가와 같이 원본 ROI 크기로 되돌린 뒤 점수를 낸다 (기준 79px이 원본 해상도 기준이므로)
            label = json.loads((PROJECT_ROOT / 'data/processed/labels' / (Path(df.image_name[i]).stem + '.json')).read_text(encoding='utf-8'))
            x1, y1, x2, y2 = get_battery_bbox(label, padding=padding)
            up = lambda logit: F.interpolate(torch.sigmoid(torch.as_tensor(logit)), size=(y2 - y1, x2 - x1),
                                             mode='bilinear', align_corners=False)[0, 0].numpy()
            p_t = up(model_cpu(x))
            p_o = up(sess_cpu.run(None, {'image': x.numpy()})[0])
            s_t, s_o = image_scores(p_t)[score_key], image_scores(p_o)[score_key]
            rows.append({'image_name': df.image_name[i], 'battery_group': df.battery_group[i],
                         'is_normal': str(df.is_normal[i]) == 'True',
                         'prob_max_abs_diff': float(np.abs(p_t - p_o).max()),
                         'prob_mean_abs_diff': float(np.abs(p_t - p_o).mean()),
                         'score_torch': s_t, 'score_onnx': s_o,
                         'ng_torch': s_t >= threshold, 'ng_onnx': s_o >= threshold})
            if (i + 1) % 100 == 0:
                print(f'정확도 비교 {i + 1}/{len(ds)}', flush=True)
    per = pd.DataFrame(rows)
    per.to_csv(out_dir / 'per_image.csv', index=False)
    bat = per.groupby('battery_group')[['ng_torch', 'ng_onnx']].any()
    accuracy = {
        'images': len(per),
        'prob_max_abs_diff': float(per.prob_max_abs_diff.max()),
        'prob_mean_abs_diff': float(per.prob_mean_abs_diff.mean()),
        'score_changed_images': int((per.score_torch != per.score_onnx).sum()),
        'score_max_abs_diff_px': int((per.score_torch - per.score_onnx).abs().max()),
        'image_decision_changed': int((per.ng_torch != per.ng_onnx).sum()),
        'battery_decision_changed': int((bat.ng_torch != bat.ng_onnx).sum()),
        'batteries': len(bat),
    }

    # 3) 속도: 모델 추론만, batch 1
    h, w = size_hw
    x = np.random.default_rng(0).random((1, 3, h, w), dtype=np.float32)
    xt = torch.from_numpy(x)
    speed = {}
    torch.set_num_threads(max(1, torch.get_num_threads()))
    with torch.inference_mode():
        speed['pytorch_cpu'] = bench(lambda a: model_cpu(a), xt, n_runs=args.runs)
    speed['onnxruntime_cpu'] = bench(lambda a: sess_cpu.run(None, {'image': a}), x, n_runs=args.runs)

    if torch.cuda.is_available():
        dev = torch.device('cuda')
        model_gpu = load_trained_model(ckpt_dir, dev).eval()
        xg = xt.to(dev)
        with torch.inference_mode():
            speed['pytorch_cuda'] = bench(lambda a: model_gpu(a), xg, n_runs=args.runs, sync=torch.cuda.synchronize)
            with torch.autocast('cuda', dtype=torch.float16):
                speed['pytorch_cuda_fp16'] = bench(lambda a: model_gpu(a), xg, n_runs=args.runs,
                                                   sync=torch.cuda.synchronize)
    if 'CUDAExecutionProvider' in ort.get_available_providers():
        try:
            sess_gpu = ort.InferenceSession(str(onnx_path), providers=['CUDAExecutionProvider'])
            speed['onnxruntime_cuda'] = bench(lambda a: sess_gpu.run(None, {'image': a}), x, n_runs=args.runs)
        except Exception as e:  # CUDA 라이브러리 버전이 안 맞으면 건너뛴다
            speed['onnxruntime_cuda'] = f'실패: {e.__class__.__name__}'

    env = {'torch': torch.__version__, 'onnxruntime': ort.__version__, 'cpu_threads': torch.get_num_threads(),
           'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           'input_size_hw': [h, w], 'onnx_mb': round(onnx_path.stat().st_size / 1e6, 1)}
    result = {'model': name, 'split': f'{args.split}{args.version}', 'accuracy': accuracy, 'speed': speed, 'env': env}
    (out_dir / 'comparison.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')

    base = speed['pytorch_cpu']['median_ms']
    md = [f'# ONNX 변환 전후 비교 — {name}' + (' (동작 확인용 일부)' if args.limit else ''), '',
          f"- 환경: torch {env['torch']}, onnxruntime {env['onnxruntime']}, CPU 스레드 {env['cpu_threads']}, GPU {env['gpu']}",
          f"- 입력 {h}x{w}, ONNX 파일 {env['onnx_mb']} MB", '',
          '## 정확도 (같은 ROI 입력, CPU)', '',
          f"- 사진 {accuracy['images']}장, 배터리 {accuracy['batteries']}개",
          f"- 확률 차이: 최대 {accuracy['prob_max_abs_diff']:.2e}, 평균 {accuracy['prob_mean_abs_diff']:.2e}",
          f"- 판정 점수가 달라진 사진: {accuracy['score_changed_images']}장 (최대 차이 {accuracy['score_max_abs_diff_px']}px)",
          f"- **사진 판정이 바뀐 수: {accuracy['image_decision_changed']}장, 배터리 판정이 바뀐 수: {accuracy['battery_decision_changed']}개**", '',
          '## 속도 (모델 추론만, 사진 1장)', '', '| 실행 방식 | 중앙값 ms | p95 ms | PyTorch CPU 대비 |', '|---|---|---|---|']
    for k, v in speed.items():
        if isinstance(v, dict):
            md.append(f"| {k} | {v['median_ms']} | {v['p95_ms']} | {base / v['median_ms']:.2f}배 |")
        else:
            md.append(f'| {k} | {v} | | |')
    (out_dir / 'comparison.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print('\n'.join(md))
    print('\n저장:', out_dir)


if __name__ == '__main__':
    main()
