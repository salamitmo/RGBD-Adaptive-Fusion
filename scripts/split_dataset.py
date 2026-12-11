import argparse
import csv
import random
from collections import defaultdict, Counter
from pathlib import Path
from validate_balanced_dataset import read_rows, CLASSES, GROUPS

def split(root,out,seed=42):
    rows=read_rows(root)
    groups=defaultdict(list)
    for r in rows: groups[int(r['category_id']),r['occlusion_group']].append(r)
    keys=[(c,g) for c in CLASSES for g in GROUPS]
    if set(groups)!=set(keys) or any(len(groups[k])!=25 for k in keys) or len({r['scene'] for r in rows})!=400:
        raise ValueError('Expected 400 unique scenes, 25 per stratum')
    rng=random.Random(seed)
    manifest=[]
    # Four rotating allocations yield exactly 280/60/60.
    allocations=[(18,3,4),(18,4,3),(17,4,4),(17,4,4)]
    # 18+18+17+17=70; 3+4+4+4=15; 4+3+4+4=15
    for k in keys:
        c,g=k
        items=sorted(groups[k],key=lambda r:r['scene']); rng.shuffle(items)
        n,v,t=allocations[((c-1)+list(GROUPS).index(g))%4]
        for name,part in [('train',items[:n]),('val',items[n:n+v]),('test',items[n+v:])]:
            manifest.extend(dict(r,split=name) for r in part)
    out.mkdir(parents=True,exist_ok=True)
    with (out/'split_manifest.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])+['split']); w.writeheader(); w.writerows(manifest)
    counts=Counter(r['split'] for r in manifest)
    assert counts=={'train':280,'val':60,'test':60}
    with (out/'split_summary.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['shape','occlusion_group','train','val','test'])
        for c,g in keys:
            n=Counter(r['split'] for r in manifest if int(r['category_id'])==c and r['occlusion_group']==g)
            w.writerow([CLASSES[c],g,n['train'],n['val'],n['test']])
    print(dict(counts))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,default=Path('data/balanced_dataset')); p.add_argument('--out',type=Path,default=Path('results/balanced')); p.add_argument('--seed',type=int,default=42)
    a=p.parse_args(); split(a.data,a.out,a.seed)
