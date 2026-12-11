import argparse
import csv
import json
from pathlib import Path
from collections import Counter
import h5py
import numpy as np
from PIL import Image
from validate_balanced_dataset import CLASSES, read_rows

def export(root,manifest,out):
    with manifest.open(newline='',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    original={r['scene']:r for r in read_rows(root)}
    if len(rows)!=400 or len({r['scene'] for r in rows})!=400 or set(original)!={r['scene'] for r in rows} or Counter(r['split'] for r in rows)!={'train':280,'val':60,'test':60}:
        raise ValueError('Invalid split manifest')
    for r in rows:
        if any(r[k]!=v for k,v in original[r['scene']].items()): raise ValueError('Manifest metadata mismatch')
    if out.exists() and any(out.iterdir()): raise ValueError('Output not empty; rename previous export first')
    categories=[{'id':k,'name':v.lower(),'supercategory':'shape'} for k,v in CLASSES.items()]
    docs={s:{'info':{'description':'Synthetic RGB-D occlusion detection'},'licenses':[],'images':[],'annotations':[],'categories':categories} for s in ('train','val','test')}
    for s in docs:
        for folder in ('rgb','depth','annotations'): (out/s/folder).mkdir(parents=True,exist_ok=True)
    for i,r in enumerate(sorted(rows,key=lambda x:x['scene']),1):
        scene,s=r['scene'],r['split']; cid=int(r['category_id'])
        with h5py.File(root/scene/'0.hdf5','r') as f:
            rgb=f['colors'][()]; depth=f['depth'][()].squeeze(); mask=f['category_id_segmaps'][()].squeeze()==cid
        if rgb.shape!=(480,640,3) or rgb.dtype!=np.uint8 or depth.shape!=(480,640) or mask.shape!=(480,640): raise ValueError(f'Bad dimensions: {scene}')
        # Preserve raw depth in meters and its invalid/background values.
        rgb_name=f'rgb/{scene}.png'; depth_name=f'depth/{scene}.npy'
        Image.fromarray(rgb).save(out/s/rgb_name)
        np.save(out/s/depth_name,depth.astype(np.float32),allow_pickle=False)
        y,x=np.where(mask)
        box=[int(x.min()),int(y.min()),int(x.max()-x.min()+1),int(y.max()-y.min()+1)]
        if box!=[int(r[k]) for k in ('bbox_x','bbox_y','bbox_width','bbox_height')] or len(x)!=int(r['visible_area']): raise ValueError(f'Annotation mismatch: {scene}')
        docs[s]['images'].append({'id':i,'file_name':rgb_name,'depth_file_name':depth_name,'width':640,'height':480,'scene':scene})
        # COCO bbox-only detection; area is bbox area for bbox evaluation.
        docs[s]['annotations'].append({'id':i,'image_id':i,'category_id':cid,'bbox':box,'area':box[2]*box[3],'iscrowd':0,'visible_area':len(x),'occlusion_percent':float(r['occlusion_percent']),'occlusion_group':r['occlusion_group']})
    for s,doc in docs.items():
        with (out/s/'annotations'/'instances.json').open('w',encoding='utf-8') as f: json.dump(doc,f,indent=2)
        print(s,len(doc['images']),len(doc['annotations']))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,default=Path('data/balanced_dataset')); p.add_argument('--manifest',type=Path,default=Path('results/balanced/split_manifest.csv')); p.add_argument('--out',type=Path,default=Path('data/coco_balanced'))
    a=p.parse_args(); export(a.data,a.manifest,a.out)
