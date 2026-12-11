"""Build matched YOLO datasets, preserving each COCO instance as one row."""
import hashlib
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'downloads/zerowaste-f-final/splits_final_deblurred'
OUT = ROOT / 'zerowaste_baseline'
OUT.mkdir(exist_ok=True)
MAPPING = {1:0, 2:1, 3:2, 4:0}
NAMES = ['plastic','cardboard','metal']

def stitch(parts):
    """Join closed component walks using retraced nearest-vertex bridges.

    YOLO has one outline per instance. The bridge is traversed in both
    directions, preserving component boundaries but potentially adding a
    thin rasterized line. Original COCO annotations remain authoritative.
    """
    loops=[]
    for raw in parts:
        a=np.asarray(raw,dtype=float).reshape(-1,2)
        if np.array_equal(a[0],a[-1]): a=a[:-1]
        # Some source components are closed two-vertex line fragments.
        # Retain them inside the same instance instead of inventing area.
        assert len(a)>=2
        loops.append(a)
    walk=loops.pop(0)
    while loops:
        best=None
        for k,loop in enumerate(loops):
            dist=((walk[:,None,:]-loop[None,:,:])**2).sum(axis=2)
            i,j=np.unravel_index(dist.argmin(),dist.shape)
            candidate=(float(dist[i,j]),k,int(i),int(j))
            if best is None or candidate<best: best=candidate
        _,k,i,j=best
        loop=loops.pop(k)
        excursion=np.concatenate((loop[j:],loop[:j+1]))
        walk=np.concatenate((walk[:i+1],excursion,walk[i:i+1],walk[i+1:]))
    return walk

def raster(parts,w,h):
    im=Image.new('1',(w,h))
    draw=ImageDraw.Draw(im)
    for p in parts: draw.polygon([tuple(v) for v in p],fill=1)
    return np.asarray(im,dtype=bool)

report={'classes':NAMES,'source':'ZeroWaste-f','image_preprocessing':'PIL RGB JPEG quality95, proportional longest-side resize to640; model letterboxes to640x640','splits':{},'multipart_checks':[]}
review_images=[]
for split in ('train','val'):
    data=json.loads((SOURCE/split/'labels.json').read_text())
    annotations=defaultdict(list)
    for a in data['annotations']: annotations[a['image_id']].append(a)
    for sub in ('images','labels_detect','labels_segment'):
        (OUT/sub/split).mkdir(parents=True,exist_ok=True)
    counts=Counter(); multipart=0; empty=0
    manifest=[]
    for index,image in enumerate(data['images']):
        name=Path(image['file_name']).stem+'.jpg'
        with Image.open(SOURCE/split/'data'/image['file_name']) as im:
            assert im.size==(image['width'],image['height'])
            im=im.convert('RGB'); im.thumbnail((640,640))
            resized_size=im.size
            im.save(OUT/'images'/split/name,quality=95)
        det,seg=[],[]
        for ann in annotations[image['id']]:
            assert not ann.get('iscrowd')
            cls=MAPPING[ann['category_id']]
            poly=stitch(ann['segmentation'])
            norm=poly/np.array([image['width'],image['height']])
            assert np.isfinite(norm).all() and (norm>=0).all() and (norm<=1).all()
      
            low=norm.min(axis=0); high=norm.max(axis=0)
            assert (high>low).all()
            box=np.concatenate(((low+high)/2,high-low))
            seg.append(str(cls)+' '+' '.join(f'{v:.8f}' for v in norm.ravel()))
            det.append(str(cls)+' '+' '.join(f'{v:.8f}' for v in box))
            counts[NAMES[cls]]+=1
            if len(ann['segmentation'])>1:
                multipart+=1
                scale=np.array(resized_size)/np.array([image['width'],image['height']])
                originals=[np.asarray(p).reshape(-1,2)*scale for p in ann['segmentation']]
                a=raster(originals,*resized_size); b=raster([poly*scale],*resized_size)
                union=(a|b).sum(); iou=float((a&b).sum()/union) if union else 1.0
                report['multipart_checks'].append({'split':split,'image':name,'annotation_id':ann['id'],'parts':len(originals),'raster_iou':iou,'added_pixels':int((b&~a).sum())})
                if len(review_images)<6: review_images.append((split,name,originals,poly*scale))
        empty+=not bool(seg)
        for task,lines in [('detect',det),('segment',seg)]:
            path=OUT/f'labels_{task}'/split/Path(name).with_suffix('.txt')
            path.write_text('\n'.join(lines)+ ('\n' if lines else ''))
            assert len(path.read_text().splitlines())==len(annotations[image['id']])
        manifest.append({'image':name,'source_image':image['file_name'],'instances':len(seg)})
        if (index+1)%500==0: print(split,index+1,flush=True)
    report['splits'][split]={'images':len(data['images']),'instances':sum(counts.values()),'class_counts':dict(counts),'multipart_instances':multipart,'background_images':empty}
    (OUT/f'{split}_manifest.json').write_text(json.dumps(manifest,indent=2))

report['multipart_min_iou']=min(r['raster_iou'] for r in report['multipart_checks'])
report['multipart_mean_iou']=sum(r['raster_iou'] for r in report['multipart_checks'])/len(report['multipart_checks'])
(OUT/'conversion_audit.json').write_text(json.dumps(report,indent=2))
(OUT/'README.md').write_text('''# ZeroWaste matched baseline data

Only original training and validation splits are included. Original test images are not processed here. No lab images included yet. Classes: 0 plastic (rigid plus soft), 1 cardboard, 2 metal. Original images, source polygons and splits are unchanged.

Both tasks share image bytes and one row per source object. Boxes are calculated from segmentation extents, not the slightly different original COCO boxes. Source background convention is retained, including paper. Background-only images retained.

YOLO single-polygon format approximates disconnected components using retraced nearest-vertex bridges. This retains one object per row, but may introduce thin artificial connections. Every multipart instance was raster-compared against the original component union at prepared image resolution; conversion_audit.json records IoU and added pixels. Original COCO polygons remain the authoritative reference. This is a representation limitation, not a newly annotated object boundary. Geometry checks do not constitute a complete visual annotation audit.

Images resized proportionally to longest side640 and encoded as JPEG quality95. Training letterboxes them to640x640. Full source resolution remains in the original download. Train/validation membership is the published membership; temporal near-duplicate audit has not been completed. Do not infer a causal effect of overlap from this comparison alone.

Source https://github.com/dbash/zerowaste and https://zenodo.org/records/6412647 . Dataset CC BY-NC 4.0; retain original attribution and terms. Training code/environment are recorded separately. This is a public-data baseline, not the final combined lab/public study.
''')
# Contact sheet of original multipart masks (red) and converted outlines (cyan).
canvas=Image.new('RGB',(1280,3*240),'white'); draw=ImageDraw.Draw(canvas)
for idx,(split,name,parts,poly) in enumerate(review_images):
    with Image.open(OUT/'images'/split/name) as im:
        im=im.copy(); d=ImageDraw.Draw(im)
        for p in parts: d.line([tuple(v) for v in np.vstack([p,p[0]])],fill='red',width=3)
        d.line([tuple(v) for v in np.vstack([poly,poly[0]])],fill='cyan',width=1)
        im.thumbnail((630,210)); x=(idx%2)*640; y=(idx//2)*240
        canvas.paste(im,(x,y+25)); draw.text((x+5,y+5),f'{split}/{name}',fill='black')
canvas.save(ROOT/'ZeroWaste_Multipart_Review.jpg')
archive=ROOT/'ZeroWaste_Baseline_TrainVal.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in OUT.rglob('*'):
        if p.is_file(): z.write(p,p.relative_to(OUT))
with zipfile.ZipFile(archive) as z: assert z.testzip() is None
(ROOT/'ZeroWaste_Baseline_TrainVal.sha256').write_text(hashlib.sha256(archive.read_bytes()).hexdigest()+'  '+archive.name+'\n')
print(json.dumps({'splits':report['splits'],'multipart_min_iou':report['multipart_min_iou'],'multipart_mean_iou':report['multipart_mean_iou'],'zip_MB':round(archive.stat().st_size/1e6,1)},indent=2),flush=True)

# Notebook reuses the successful pilot environment and persists runs to Drive.
cells=[]
def md(s): cells.append({'cell_type':'markdown','metadata':{},'source':s.splitlines(True)})
def code(s): cells.append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':s.splitlines(True)})
md('# ZeroWaste detection and segmentation baseline\nPublic-data baseline before adding lab images. Original 3002 training and 572 validation images. Three material classes. Run on T4 GPU. No test-set evaluation. 50-epoch maximum per model, patience10. Review conversion_audit.json and multipart preview before interpreting results. Keep the two model runs separate to accommodate session availability. Drive stores checkpoints; its quota must have enough space. Do not report these as final combined-dataset experiments.')
code('%pip install ultralytics==8.4.208\n')
code('from google.colab import drive, files\ndrive.mount("/content/drive")\nfrom pathlib import Path\nimport torch, ultralytics, json, platform, subprocess, zipfile, shutil, os\nassert torch.cuda.is_available(), "Select a GPU runtime."\nRUN_ROOT=Path("/content/drive/MyDrive/Ayodele_Waste_Experiments/zerowaste_baseline_v1")\nRUN_ROOT.mkdir(parents=True,exist_ok=True)\nenvironment={"torch":torch.__version__,"ultralytics":ultralytics.__version__,"python":platform.python_version(),"gpu":torch.cuda.get_device_name(0)}\n(RUN_ROOT/"environment.json").write_text(json.dumps(environment,indent=2))\n(RUN_ROOT/"requirements.txt").write_text(subprocess.check_output(["pip","freeze"],text=True))\nprint(environment)\n')
code('archive=Path("/content/drive/MyDrive/ZeroWaste_Baseline_TrainVal.zip")\nif not archive.exists():\n    print("Upload ZeroWaste_Baseline_TrainVal.zip")\n    uploaded=files.upload()\n    assert "ZeroWaste_Baseline_TrainVal.zip" in uploaded\n    shutil.copy2("ZeroWaste_Baseline_TrainVal.zip",archive)\nwith zipfile.ZipFile(archive) as z:\n    z.extractall("/content/zerowaste_baseline")\nROOT=Path("/content/zerowaste_baseline")\naudit=json.loads((ROOT/"conversion_audit.json").read_text())\nprint(audit["splits"])\nprint("Multipart mask minimum IoU:",audit["multipart_min_iou"])\nshutil.copy2(ROOT/"conversion_audit.json",RUN_ROOT/"conversion_audit.json")\nfor task in ("detect","segment"):\n    taskroot=ROOT/task\n    taskroot.mkdir(exist_ok=True)\n    for link,source in [(taskroot/"images",ROOT/"images"),(taskroot/"labels",ROOT/f"labels_{task}")]:\n        if not link.exists(): link.symlink_to(source,target_is_directory=True)\n    (taskroot/"data.yaml").write_text(f"path: {taskroot}\\ntrain: images/train\\nval: images/val\\nnames:\\n  0: plastic\\n  1: cardboard\\n  2: metal\\n")\n')
code('from ultralytics import YOLO\nCOMMON=dict(epochs=50,imgsz=640,batch=8,device=0,workers=2,seed=42,deterministic=True,optimizer="AdamW",lr0=0.001,patience=10,amp=True,plots=True,save=True,save_period=5,project=str(RUN_ROOT),exist_ok=False)\n(RUN_ROOT/"planned_settings.json").write_text(json.dumps(COMMON,indent=2))\n')
md('## Detection run\nRun this cell once. Results and checkpoints are saved to Google Drive. Do not rerun a fresh run over an existing experiment directory.')
code('assert not (RUN_ROOT/"detect").exists(), "Detection run exists. Resume it or choose a new experiment directory."\ndetector=YOLO("yolov8s.pt")\ndetector.train(data=str(ROOT/"detect/data.yaml"),name="detect",**COMMON)\n')
md('## Segmentation run\nRun after detection completes, or in a new GPU session after rerunning setup cells. Detection checkpoint is not the starting point for segmentation.')
code('assert not (RUN_ROOT/"segment").exists(), "Segmentation run exists. Resume it or choose a new experiment directory."\nsegmenter=YOLO("yolov8s-seg.pt")\nsegmenter.train(data=str(ROOT/"segment/data.yaml"),name="segment",**COMMON)\n')
md('## If a session disconnects\nRerun installation, Drive mounting, dataset setup and COMMON settings. Then use a new code cell with:\n```python\nmodel = YOLO(str(RUN_ROOT / "detect/weights/last.pt"))\nmodel.train(resume=True)\n```\nUse segment/weights/last.pt for segmentation. Resume requires the same dataset paths. Check that last.pt exists; save_period5 checkpoints provide additional recovery points. Do not change settings during a resumed run. Free GPU availability is not guaranteed.')
code('summary=Path("/content/Baseline_Logs")\nsummary.mkdir(exist_ok=True)\nfor task in ("detect","segment"):\n    if (RUN_ROOT/task).exists():\n        for src in (RUN_ROOT/task).rglob("*"):\n            if src.is_file() and src.suffix!=".pt":\n                dst=summary/task/src.relative_to(RUN_ROOT/task)\n                dst.parent.mkdir(parents=True,exist_ok=True)\n                shutil.copy2(src,dst)\nfor src in RUN_ROOT.glob("*.*"):\n    if src.is_file(): shutil.copy2(src,summary/src.name)\nshutil.make_archive("/content/ZeroWaste_Baseline_Logs","zip",summary)\nfiles.download("/content/ZeroWaste_Baseline_Logs.zip")\nprint("Model weights remain in Google Drive:",RUN_ROOT)\n')
notebook={'cells':cells,'metadata':{'colab':{'name':'ZeroWaste_Baseline_GPU.ipynb'},'kernelspec':{'display_name':'Python 3','name':'python3'},'accelerator':'GPU'},'nbformat':4,'nbformat_minor':5}
for c in cells:
    if c['cell_type']=='code' and not ''.join(c['source']).startswith('%'): compile(''.join(c['source']),'notebook','exec')
(ROOT/'ZeroWaste_Baseline_GPU.ipynb').write_text(json.dumps(notebook,indent=2))
print('Notebook syntax checked; training has not run.',flush=True)
