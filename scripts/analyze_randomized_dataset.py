import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DATA = Path('data/randomized_dataset/metadata.csv')
OUT = Path('results/randomized')

def save(name, xlabel, ylabel, title):
    plt.xlabel(xlabel); plt.ylabel(ylabel); plt.title(title)
    plt.tight_layout(); plt.savefig(OUT / name, dpi=180); plt.close()

def main():
    with DATA.open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit('No metadata rows found.')
    OUT.mkdir(parents=True, exist_ok=True)
    occ = np.array([float(r['occlusion_percent']) for r in rows])
    shapes = np.array([r['shape'] for r in rows])
    full = np.array([int(r['full_area']) for r in rows])
    visible = np.array([int(r['visible_area']) for r in rows])
    if not np.all(np.isfinite(occ) & (occ >= 0) & (occ <= 100)):
        raise SystemExit('Invalid occlusion values.')
    classes = sorted(set(shapes))
    bins = [0,25,50,75,100]
    counts, _ = np.histogram(occ, bins=bins)
    plt.figure(); plt.bar(['0-25','25-50','50-75','75-100'], counts)
    save('occlusion_distribution.png','Occlusion (%)','Scene count','Occlusion distribution')
    plt.figure(); plt.bar(classes,[int(np.sum(shapes==c)) for c in classes])
    save('class_distribution.png','Target class','Scene count','Class distribution')
    plt.figure(); plt.bar(classes,[float(np.mean(occ[shapes==c])) for c in classes]); plt.ylim(0,100)
    save('mean_occlusion_by_class.png','Target class','Mean occlusion (%)','Mean occlusion by class')
    plt.figure(); plt.scatter(full,visible,alpha=.7); limit=max(full.max(),visible.max()); plt.plot([0,limit],[0,limit],'--',label='No occlusion'); plt.legend()
    save('visible_vs_full_area.png','Full area (pixels)','Visible area (pixels)','Visible vs full area')
    summary = [('scene_count',len(rows)),('mean_occlusion_percent',float(occ.mean())),('median_occlusion_percent',float(np.median(occ))),('min_occlusion_percent',float(occ.min())),('max_occlusion_percent',float(occ.max()))]
    summary += [(f'bin_{a}_{b}_count',int(n)) for a,b,n in zip(bins[:-1],bins[1:],counts)]
    for c in classes:
        summary += [(f'{c}_count',int(np.sum(shapes==c))),(f'{c}_mean_occlusion_percent',float(np.mean(occ[shapes==c])))]
    with (OUT / 'occlusion_summary.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f); writer.writerow(['metric','value']); writer.writerows(summary)
    print(f'Analyzed {len(rows)} scenes. Mean occlusion: {occ.mean():.2f}%')
    print('Saved results to', OUT)

if __name__ == '__main__':
    main()
