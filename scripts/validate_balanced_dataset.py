import argparse
import csv
from collections import Counter
from pathlib import Path
import h5py
import numpy as np

CLASSES = {1:'SPHERE', 2:'CUBE', 3:'CYLINDER', 4:'CONE'}
GROUPS = {'light':(0,25), 'moderate':(25,50), 'heavy':(50,75), 'severe':(75,95)}

def read_rows(root):
    with (root/'metadata.csv').open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def validate(root, out, per_group=25):
    rows = read_rows(root)
    report, seen, counts = [], set(), Counter()
    for r in rows:
        scene = r['scene']
        errors = []
        try:
            if scene in seen or not scene.startswith('scene_') or not scene[6:].isdigit():
                raise ValueError('Duplicate or invalid scene ID')
            seen.add(scene)
            cid, group = int(r['category_id']), r['occlusion_group']
            if CLASSES[cid] != r['shape']:
                raise ValueError('Class mapping mismatch')
            lo, hi = GROUPS[group]
            counts[cid,group] += 1
            with h5py.File(root/scene/'0.hdf5','r') as f:
                rgb = f['colors'][()]
                depth, mask, inst, full = [f[k][()].squeeze() for k in ('depth','category_id_segmaps','instance_segmaps','full_target_mask')]
            if rgb.shape != (480,640,3) or rgb.dtype != np.uint8:
                raise ValueError('Invalid RGB shape or dtype')
            if any(a.shape != (480,640) for a in (depth,mask,inst,full)):
                raise ValueError('Invalid spatial dimensions')
            if not np.isin(mask,[0,cid,5]).all() or not np.isin(full,[0,1]).all():
                raise ValueError('Invalid mask labels')
            target = mask == cid
            full = full.astype(bool)
            va, fa = int(target.sum()), int(full.sum())
            if not 20 <= va <= fa or np.any(target & ~full):
                raise ValueError('Invalid visible/full mask relationship')
            if (va,fa) != (int(r['visible_area']),int(r['full_area'])):
                raise ValueError('Mask area mismatch')
            occ = 100*(1-va/fa)
            if not lo <= occ < hi or not np.isclose(occ,float(r['occlusion_percent']),rtol=0,atol=1e-6):
                raise ValueError('Occlusion mismatch')
            y,x = np.where(target)
            box = [int(x.min()),int(y.min()),int(x.max()-x.min()+1),int(y.max()-y.min()+1)]
            if box != [int(r[k]) for k in ('bbox_x','bbox_y','bbox_width','bbox_height')]:
                raise ValueError('Bounding box mismatch')
            if not np.all(np.isfinite(depth[target]) & (depth[target]>0)):
                raise ValueError('Invalid target depth')
            ids = np.unique(inst[target])
            if len(ids)!=1 or ids[0]<=0:
                raise ValueError('Invalid target instance')
        except (ValueError, KeyError, OSError, TypeError, OverflowError) as e:
            errors.append(str(e))
        report.append({'scene':scene,'status':'FAIL' if errors else 'PASS','errors':'; '.join(errors)})
    extra = {p.name for p in root.glob('scene_*') if p.is_dir()} - seen
    for s in sorted(extra):
        report.append({'scene':s,'status':'FAIL','errors':'Missing metadata'})
    balanced = all(counts[c,g]==per_group for c in CLASSES for g in GROUPS) and len(rows)==16*per_group
    out.mkdir(parents=True,exist_ok=True)
    with (out/'validation_report.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['scene','status','errors']); w.writeheader(); w.writerows(report)
    with (out/'balance_summary.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['shape','occlusion_group','count','expected'])
        for c in CLASSES:
            for g in GROUPS: w.writerow([CLASSES[c],g,counts[c,g],per_group])
    passed=sum(r['status']=='PASS' for r in report)
    print(f'Passed: {passed}/{len(report)}; balanced: {balanced}')
    for r in report:
        if r['status']=='FAIL': print(r)
    return balanced and passed==len(report)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,default=Path('data/balanced_dataset')); p.add_argument('--out',type=Path,default=Path('results/balanced')); p.add_argument('--per-group',type=int,default=25)
    a=p.parse_args(); raise SystemExit(0 if validate(a.data,a.out,a.per_group) else 1)
