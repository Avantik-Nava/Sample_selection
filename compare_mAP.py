#!/usr/bin/env python3
"""Run inference once, save to disk, then compute mAP for subsets."""
import os, sys, csv, pickle, xml.etree.ElementTree as ET
import cv2, numpy as np, torch
from loguru import logger
from tqdm import tqdm
from yolox.data import ValTransform
from yolox.exp import get_exp
from yolox.utils import configure_module, get_model_info, postprocess

YOUR_CLASSES = ("person","dock_open","truck","dock_closed","forklift","box_in_hand","pallet_load","no_truck")

def compute_iou(box1, box2):
    x1=np.maximum(box1[:,0:1],box2[:,0:1].T); y1=np.maximum(box1[:,1:2],box2[:,1:2].T)
    x2=np.minimum(box1[:,2:3],box2[:,2:3].T); y2=np.minimum(box1[:,3:4],box2[:,3:4].T)
    inter=np.maximum(x2-x1,0)*np.maximum(y2-y1,0)
    a1=(box1[:,2]-box1[:,0])*(box1[:,3]-box1[:,1]); a2=(box2[:,2]-box2[:,0])*(box2[:,3]-box2[:,1])
    return inter/np.maximum(a1[:,None]+a2[None,:]-inter,1e-6)

def compute_ap(rec, prec):
    mrec=np.concatenate(([0.],rec,[1.])); mpre=np.concatenate(([0.],prec,[0.]))
    for i in range(mpre.size-1,0,-1): mpre[i-1]=np.maximum(mpre[i-1],mpre[i])
    i=np.where(mrec[1:]!=mrec[:-1])[0]; return np.sum((mrec[i+1]-mrec[i])*mpre[i+1])

def load_ann(ids, annopath):
    ann={}
    for img_id in ids:
        p=annopath.format(img_id)
        if not os.path.exists(p): ann[img_id]=[]; continue
        tree=ET.parse(p)
        ann[img_id]=[{"name":o.find("name").text,"bbox":[float(o.find("bndbox").find(x).text) for x in("xmin","ymin","xmax","ymax")],"difficult":int(o.find("difficult").text)} for o in tree.findall("object")]
    return ann

def eval_subset(ids, dets, ann, nc):
    r={}
    for c in range(nc):
        cn=YOUR_CLASSES[c]
        cd=sorted([{"img_id":i,**d} for i in ids for d in dets.get(i,[]) if d["cls"]==c], key=lambda x:-x["score"])
        gb=[{"img_id":i,"bbox":o["bbox"],"difficult":o["difficult"],"detected":False} for i in ids for o in ann.get(i,[]) if o["name"]==cn]
        npos=sum(1 for g in gb if not g["difficult"])
        if npos==0 or not cd: r[c]={"ap":0.,"npos":npos,"ndets":len(cd)}; continue
        tp=np.zeros(len(cd)); fp=np.zeros(len(cd))
        for di,d in enumerate(cd):
            ig=[g for g in gb if g["img_id"]==d["img_id"]]
            if not ig: fp[di]=1.; continue
            db=np.array(d["bbox"]).reshape(1,4); gbs=np.array([g["bbox"] for g in ig])
            ious=compute_iou(db,gbs)[0]; mi=np.argmax(ious)
            if np.max(ious)>=.5 and not ig[mi]["difficult"]:
                if not ig[mi]["detected"]: tp[di]=1.; ig[mi]["detected"]=True
                else: fp[di]=1.
            else: fp[di]=1.
        rec=np.cumsum(tp)/npos; prec=np.cumsum(tp)/np.maximum(np.cumsum(tp)+np.cumsum(fp),1e-6)
        r[c]={"ap":compute_ap(rec,prec),"npos":npos,"ndets":len(cd)}
    aps=[v["ap"] for v in r.values()]; return np.mean(aps),r

@torch.no_grad()
def main():
    configure_module()
    base=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cache_path=os.path.join(base,"Sample_selection","output","reports","inference_cache.pkl")
    os.makedirs(os.path.dirname(cache_path),exist_ok=True)
    
    if os.path.exists(cache_path):
        logger.info("Loading cached inference results...")
        with open(cache_path,"rb") as f: all_dets,all_val_ids=pickle.load(f)
    else:
        exp=get_exp("exps/example/yolox_voc/yolox_voc_s.py",None)
        exp.test_conf=0.01; exp.nmsthre=0.65; exp.test_size=(640,640)
        dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model=exp.get_model(); model.to(dev); model.eval()
        ckpt=torch.load("weights/best_ckpt.pth",map_location=dev,weights_only=False)
        model.load_state_dict(ckpt["model"])
        
        vf=os.path.join(base,"datasets","VOCdevkit","VOC2012","ImageSets","Main","valid.txt")
        with open(vf) as f: all_val_ids=[l.strip() for l in f if l.strip()]
        img_dir=os.path.join(base,"datasets","VOCdevkit","VOC2012","JPEGImages")
        preproc=ValTransform(legacy=False); nc=exp.num_classes
        all_dets={}
        
        logger.info(f"Running inference on {len(all_val_ids)} images...")
        save_every = 50
        for bi in tqdm(range(0,len(all_val_ids),8),desc="Inference"):
            bids=all_val_ids[bi:bi+8]; bi2,bs,vid=[],[],[]
            for iid in bids:
                im=cv2.imread(os.path.join(img_dir,f"{iid}.jpg"))
                if im is None: continue
                h,w=im.shape[:2]
                if max(h,w)>4096: s=4096/max(h,w); im=cv2.resize(im,(int(w*s),int(h*s))); h,w=im.shape[:2]
                bs.append((h,w)); im2,_=preproc(im,None,exp.test_size); bi2.append(im2); vid.append(iid)
            if not bi2: continue
            ts=torch.from_numpy(np.stack(bi2)).float().to(dev)
            with torch.no_grad(): outs=model(ts); outs=postprocess(outs,nc,exp.test_conf,exp.nmsthre)
            for li,iid in enumerate(vid):
                h,w=bs[li]; o=outs[li]
                if o is None or o.shape[0]==0: all_dets[iid]=[]; continue
                o=o.cpu().numpy(); sc=min(exp.test_size[0]/float(h),exp.test_size[1]/float(w)); o[:,:4]/=sc
                scores=o[:,4]*o[:,5]
                all_dets[iid]=[{"bbox":o[i,:4].tolist(),"score":float(scores[i]),"cls":int(o[i,6])} for i in range(len(o))]
            batch_num = bi // 8
            if batch_num % save_every == 0 and batch_num > 0:
                with open(cache_path,"wb") as f: pickle.dump((all_dets,all_val_ids),f)
                logger.info(f"Saved intermediate cache at batch {batch_num}/{len(all_val_ids)//8}")
        
        with open(cache_path,"wb") as f: pickle.dump((all_dets,all_val_ids),f)
        logger.info(f"Saved inference cache to {cache_path}")
    
    # Load annotations
    ann_path=os.path.join(base,"datasets","VOCdevkit","VOC2012","Annotations","{}.xml")
    ann=load_ann(all_val_ids,ann_path)
    
    # Load subsets
    sel_dir=os.path.join(base,"Sample_selection","output","selections")
    subsets={"BASELINE (all 5179)":all_val_ids}
    for t in["density","uncertainty","diversity","stratified","hybrid","ensemble"]:
        cp=os.path.join(sel_dir,f"{t}_selected.csv")
        if os.path.exists(cp):
            with open(cp) as f: subsets[t.upper()]=[str(r["img_id"]).strip() for r in csv.DictReader(f)]
    
    # Compute and print
    print("\n"+"="*105)
    print("mAP COMPARISON (mAP@0.5, IoU=0.5)")
    print("="*105)
    hdr=f"{'Technique':<25}{'Images':>7}{'mAP':>8}"
    for c in YOUR_CLASSES: hdr+=f" {c[:8]:>9}"
    print(hdr); print("-"*105)
    
    base_map=0; results={}
    for name,ids in subsets.items():
        mAP,pc=eval_subset(ids,all_dets,ann,len(YOUR_CLASSES))
        results[name]={"mAP":mAP,"pc":pc,"n":len(ids)}
        if "BASELINE" in name: base_map=mAP
        diff=mAP-base_map; ds=f"{'+' if diff>=0 else ''}{diff*100:.2f}%" if "BASELINE" not in name else ""
        row=f"{name:<25}{len(ids):>7}{mAP*100:>7.2f}%"
        for c in range(len(YOUR_CLASSES)): row+=f" {pc[c]['ap']*100:>8.1f}%"
        if ds: row+=f"  {ds}"
        print(row)
    
    print("="*105)
    print("\nINTERPRETATION:")
    print("  LOWER mAP = HARD images (best for retraining -> improves model)")
    print("  HIGHER mAP = EASY images (less useful for retraining)")
    tech={k:v for k,v in results.items() if "BASELINE" not in k}
    if tech:
        hardest=min(tech,key=lambda x:tech[x]["mAP"])
        easiest=max(tech,key=lambda x:tech[x]["mAP"])
        print(f"\n  Best for retraining: {hardest} (mAP={tech[hardest]['mAP']*100:.2f}%)")
        print(f"  Least useful: {easiest} (mAP={tech[easiest]['mAP']*100:.2f}%)")
    print("="*105)
    
    # Save CSV
    rd=os.path.join(base,"Sample_selection","output","reports"); os.makedirs(rd,exist_ok=True)
    with open(os.path.join(rd,"mAP_comparison.csv"),"w",newline="") as f:
        w=csv.writer(f); w.writerow(["Technique","Images","mAP@0.5"]+[f"AP_{c}" for c in YOUR_CLASSES])
        for n,r in results.items(): w.writerow([n,r["n"],f"{r['mAP']:.4f}"]+[f"{r['pc'][c]['ap']:.4f}" for c in range(len(YOUR_CLASSES))])
    print(f"\nSaved to {os.path.join(rd,'mAP_comparison.csv')}")

if __name__=="__main__": main()
