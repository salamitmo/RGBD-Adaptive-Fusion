import csv
from pathlib import Path
import h5py
import numpy as np

DATA = Path('data/randomized_dataset')
OUT = Path('results/randomized')

def check(row):
    errors = []
    def require(condition, message):
        if not condition:
            errors.append(message)
    with h5py.File(DATA / row['scene'] / '0.hdf5', 'r') as f:
        rgb = f['colors'][()]
        depth = np.squeeze(f['depth'][()])
        category = np.squeeze(f['category_id_segmaps'][()])
        instance = np.squeeze(f['instance_segmaps'][()])
    require(rgb.shape == (480, 640, 3), 'Unexpected RGB shape')
    require(depth.shape == category.shape == instance.shape == (480, 640), 'Unexpected map shape')
    if depth.shape != category.shape or instance.shape != category.shape:
        return errors
    target = int(row['category_id'])
    require(target in (1, 2, 3, 4), 'Invalid target category')
    require(set(np.unique(category)).issubset({0, 1, 2, 3, 4, 5}), 'Unexpected category IDs')
    mask = category == target
    visible = int(mask.sum())
    full = int(row['full_area'])
    require(visible == int(row['visible_area']), 'Visible area mismatch')
    require(0 < visible <= full <= category.size, 'Invalid areas')
    if full > 0:
        require(abs(100 * (1 - visible / full) - float(row['occlusion_percent'])) <= 0.02, 'Occlusion mismatch')
    if visible:
        y, x = np.where(mask)
        bbox = (int(x.min()), int(y.min()), int(x.max()-x.min()+1), int(y.max()-y.min()+1))
        expected = tuple(int(row[k]) for k in ('bbox_x','bbox_y','bbox_width','bbox_height'))
        require(bbox == expected, 'Bounding box mismatch')
        require(bool(np.all(np.isfinite(depth[mask]) & (depth[mask] > 0))), 'Invalid target depth')
        ids = np.unique(instance[mask])
        require(len(ids) == 1 and ids[0] > 0, 'Invalid target instance ID')
    return errors

def main():
    with (DATA / 'metadata.csv').open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit('No metadata rows found.')
    OUT.mkdir(parents=True, exist_ok=True)
    report = []
    seen = set()
    for row in rows:
        scene = row['scene']
        try:
            errors = check(row)
        except Exception as exc:
            errors = [str(exc)]
        if scene in seen:
            errors.append('Duplicate metadata scene')
        seen.add(scene)
        report.append({'scene':scene,'status':'FAIL' if errors else 'PASS','details':'; '.join(errors)})
    for folder in sorted(DATA.glob('scene_*')):
        if folder.is_dir() and folder.name not in seen:
            report.append({'scene':folder.name,'status':'FAIL','details':'Scene missing from metadata'})
    with (OUT / 'validation_report.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['scene','status','details'])
        writer.writeheader(); writer.writerows(report)
    for row in report:
        print(row['scene'], row['status'], row['details'])
    passed = sum(r['status']=='PASS' for r in report)
    print(f'Passed: {passed}/{len(report)}')
    print('Saved:', OUT / 'validation_report.csv')
    return int(passed != len(report))

if __name__ == '__main__':
    raise SystemExit(main())
