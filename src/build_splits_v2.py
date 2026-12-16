"""splits v2: 한 번도 쓰지 않은 정상 배터리를 배터리 단위로 보강한다.

배경 (PROGRESS.md "발견 사항" 참고)
- v1의 정상 사진 1000장은 배터리 27개에서 나왔고, 모든 사진이 정상인 배터리는 2개뿐이었다.
- AIHub 공식 Validation(VS/VL)에 모든 사진이 정상인 배터리 236개(ID 921~1156)가 있고,
  이 배터리들은 v1에 한 번도 쓰이지 않았다.

규칙
- v1의 3000장과 그 분할은 그대로 둔다 (기존 실험과 비교 가능하게).
- 새 정상 배터리는 배터리 단위로 train / validation / test = 60 / 20 / 20 에 배정한다.
  촬영일(2023.10.09 / 10.10)별로 나눠서 배정해 각 분할에 두 촬영일이 고르게 들어가게 한다.
- 배터리마다 사진을 IMAGES_PER_BATTERY장 고른다. 사진 번호가 촬영 각도 순서이므로
  번호 순으로 정렬한 뒤 같은 간격으로 뽑아 여러 각도가 들어가게 한다.

단계
1. 라벨만으로 분할 CSV를 만든다 (VL 라벨 zip만 있으면 된다).
2. VS 이미지 zip이 있으면, 고른 사진만 zip에서 꺼낸다 (전체 압축 해제 안 함).

사용 예:
    python src/build_splits_v2.py              # 1단계 + (zip이 있으면) 2단계
    python src/build_splits_v2.py --labels-only
"""

import argparse
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / 'data/raw'
IMAGE_DIR = RAW_DIR / 'selected/images'
LABEL_DIR = PROJECT_ROOT / 'data/processed/labels'
SPLIT_DIR = PROJECT_ROOT / 'data/processed/splits'

SEED = 42
IMAGES_PER_BATTERY = 6
RATIOS = {'Train': 0.6, 'Validation': 0.2, 'Test': 0.2}
SPLIT_FILES = {'Train': 'train', 'Validation': 'validation', 'Test': 'test'}


def find_zip(pattern):
    hits = sorted(RAW_DIR.glob(f'**/{pattern}'))
    return hits[0] if hits else None


def read_vl_labels(vl_zip):
    """VL 라벨 zip에서 모든 라벨을 읽는다. {이미지 stem: (zip 내부 경로, 라벨 dict)}"""
    labels = {}
    with zipfile.ZipFile(vl_zip) as z:
        for name in z.namelist():
            if name.endswith('.json'):
                labels[Path(name).stem] = (name, json.loads(z.read(name).decode('utf-8')))
    return labels


def all_normal_batteries(labels, exclude_ids):
    """모든 사진이 정상인 배터리 → 사진 stem 목록 (v1에 쓰인 배터리는 제외)."""
    by_battery = {}
    for stem, (_, d) in labels.items():
        info = d['data_info']
        if (info['type'], info['form']) != ('cell', 'cylindrical'):
            continue
        b = int(info['battery_ids'])
        by_battery.setdefault(b, []).append((stem, d))

    result = {}
    for b, items in by_battery.items():
        if b in exclude_ids:
            continue
        if all(d['image_info']['is_normal'] for _, d in items):
            result[b] = sorted(items, key=lambda x: x[0])
    return result


def pick_images(items, k):
    idx = np.linspace(0, len(items) - 1, k).round().astype(int)
    return [items[i] for i in sorted(set(idx))]


def assign_splits(batteries, dates):
    """촬영일별로 배터리를 섞어서 60/20/20으로 배정한다."""
    rng = np.random.default_rng(SEED)
    assignment = {}
    for date in sorted(set(dates.values())):
        ids = sorted(b for b in batteries if dates[b] == date)
        ids = list(rng.permutation(ids))
        n_train = round(len(ids) * RATIOS['Train'])
        n_val = round(len(ids) * RATIOS['Validation'])
        for i, b in enumerate(ids):
            assignment[int(b)] = ('Train' if i < n_train
                                  else 'Validation' if i < n_train + n_val
                                  else 'Test')
    return assignment


def make_row(stem, d, split):
    info, img = d['data_info'], d['image_info']
    b = int(info['battery_ids'])
    total = int(img['width']) * int(img['height'])
    return {
        'image_name': f'{stem}.png',
        'image_entry': f'/{stem}.png',
        'label_entry': f'/{stem}.json',
        'battery_id': b,
        'form': info['form'],
        'type': info['type'],
        'is_normal': True,
        'category': 'Normal',
        'defect_types': 'None',
        'defect_count': 0,
        'swelling': bool(d['swelling']['swelling']),
        'battery_group': f"{info['type']}_{info['form']}_{b}",
        'total_pixels': total,
        'defect_pixels': 0,
        'defect_ratio': 0.0,
        'defect_ratio_pct': 0.0,
        'split': split,
        'source': 'aihub_vs_normal',
        'capture_date': info['date'],
    }


def extract_images(vs_zip, image_names):
    """VS zip에서 필요한 사진만 꺼낸다."""
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    wanted = set(image_names)
    todo = {n for n in wanted if not (IMAGE_DIR / n).exists()}
    print(f'이미지: 필요 {len(wanted)}장, 이미 있음 {len(wanted) - len(todo)}장, 꺼낼 것 {len(todo)}장')
    if not todo:
        return 0

    with zipfile.ZipFile(vs_zip) as z:
        members = {Path(m).name: m for m in z.namelist() if Path(m).name in todo}
        missing = todo - set(members)
        for i, (name, member) in enumerate(sorted(members.items()), 1):
            with z.open(member) as src, open(IMAGE_DIR / name, 'wb') as dst:
                shutil.copyfileobj(src, dst)
            if i % 200 == 0:
                print(f'  {i}/{len(members)}', flush=True)
    if missing:
        print(f'경고: zip에 없는 사진 {len(missing)}장 (예: {sorted(missing)[:3]})')
    return len(members)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--labels-only', action='store_true',
                        help='분할 CSV와 라벨만 만들고 이미지는 꺼내지 않는다')
    args = parser.parse_args()

    v1 = pd.read_csv(SPLIT_DIR / 'all_splits.csv', keep_default_na=False)
    v1_ids = set(v1['battery_id'].astype(int))

    vl_zip = find_zip('VL_Exterior_Img_Datasets_label.zip')
    if vl_zip is None:
        raise SystemExit('VL_Exterior_Img_Datasets_label.zip을 data/raw 아래에서 찾지 못했습니다.')
    labels = read_vl_labels(vl_zip)

    normals = all_normal_batteries(labels, exclude_ids=v1_ids)
    dates = {b: items[0][1]['data_info']['date'] for b, items in normals.items()}
    assignment = assign_splits(list(normals), dates)
    print(f'새 정상 배터리 {len(normals)}개, 촬영일: {pd.Series(dates).value_counts().to_dict()}')

    rows = []
    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    for b, items in sorted(normals.items()):
        for stem, d in pick_images(items, IMAGES_PER_BATTERY):
            rows.append(make_row(stem, d, assignment[b]))
            (LABEL_DIR / f'{stem}.json').write_text(
                json.dumps(d, ensure_ascii=False), encoding='utf-8')
    new = pd.DataFrame(rows)

    v1 = v1.assign(source='selected_3000', capture_date='')
    v2 = pd.concat([v1, new], ignore_index=True)

    # 검증: 배터리가 두 분할 이상에 들어가지 않는다 / 이미지 이름 중복 없음
    leaks = v2.groupby('battery_group')['split'].nunique()
    assert (leaks == 1).all(), f'분할 간 겹치는 배터리: {list(leaks[leaks > 1].index)}'
    assert v2['image_name'].is_unique, '중복 이미지 이름'

    v2.to_csv(SPLIT_DIR / 'all_splits_v2.csv', index=False)
    for split, fname in SPLIT_FILES.items():
        v2[v2['split'] == split].to_csv(SPLIT_DIR / f'{fname}_v2.csv', index=False)

    is_normal = v2['is_normal'].astype(str) == 'True'
    battery_kind = (v2.assign(normal=is_normal)
                      .groupby(['split', 'battery_group'])['normal']
                      .agg(lambda s: 'all_normal' if s.all() else ('mixed' if s.any() else 'all_defect')))
    summary = pd.concat({
        'images': v2.groupby('split').size(),
        'normal_images': v2[is_normal].groupby('split').size(),
        'defect_images': v2[~is_normal].groupby('split').size(),
        'all_normal_batteries': battery_kind[battery_kind == 'all_normal'].groupby('split').size(),
        'mixed_batteries': battery_kind[battery_kind == 'mixed'].groupby('split').size(),
        'all_defect_batteries': battery_kind[battery_kind == 'all_defect'].groupby('split').size(),
    }, axis=1).reindex(list(SPLIT_FILES)).fillna(0).astype(int)
    summary.to_csv(SPLIT_DIR / 'split_summary_v2.csv')
    print(summary.to_string())
    print('분할 간 겹치는 배터리: 0개 (검증 통과)')

    if args.labels_only:
        return
    vs_zip = find_zip('VS_Exterior_Img_Datasets_images.zip')
    if vs_zip is None:
        print('VS 이미지 zip이 아직 없습니다. 다운로드가 끝나면 이 스크립트를 다시 실행하세요.')
        return
    try:
        extract_images(vs_zip, new['image_name'].tolist())
    except zipfile.BadZipFile:
        print('VS zip을 열 수 없습니다. 다운로드가 끝나지 않았을 수 있습니다.')


if __name__ == '__main__':
    main()
