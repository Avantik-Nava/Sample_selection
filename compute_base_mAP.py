#!/usr/bin/env python3
"""
Compute Base mAP on VOC2012 Validation Set - FIXED VERSION
"""

import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import torch
from loguru import logger
from tqdm import tqdm

from yolox.data import ValTransform
from yolox.exp import get_exp
from yolox.utils import (
    configure_module,
    fuse_model,
    get_model_info,
    postprocess,
    setup_logger,
)

# YOUR 8 CUSTOM CLASSES
YOUR_CLASSES = (
    "person",       # 0
    "dock_open",    # 1
    "truck",        # 2
    "dock_closed",  # 3
    "forklift",     # 4
    "box_in_hand",  # 5
    "pallet_load",  # 6
    "no_truck",     # 7
)


def load_voc_annotations(imageset_file, annopath):
    """Load image IDs and ground truth annotations."""
    with open(imageset_file, "r") as f:
        image_ids = [line.strip() for line in f.readlines() if line.strip()]

    annotations = {}
    for img_id in image_ids:
        xml_path = annopath.format(img_id)
        if not os.path.exists(xml_path):
            annotations[img_id] = []
            continue
        tree = ET.parse(xml_path)
        objs = []
        for obj in tree.findall("object"):
            name = obj.find("name").text
            bbox = obj.find("bndbox")
            xmin = float(bbox.find("xmin").text)
            ymin = float(bbox.find("ymin").text)
            xmax = float(bbox.find("xmax").text)
            ymax = float(bbox.find("ymax").text)
            difficult = int(obj.find("difficult").text)
            objs.append({
                "name": name,
                "bbox": [xmin, ymin, xmax, ymax],
                "difficult": difficult,
            })
        annotations[img_id] = objs
    return image_ids, annotations


def compute_iou(box1, box2):
    """Compute IoU between two sets of boxes."""
    x1 = np.maximum(box1[:, 0:1], box2[:, 0:1].T)
    y1 = np.maximum(box1[:, 1:2], box2[:, 1:2].T)
    x2 = np.minimum(box1[:, 2:3], box2[:, 2:3].T)
    y2 = np.minimum(box1[:, 3:4], box2[:, 3:4].T)
    inter = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)
    area1 = (box1[:, 2] - box1[:, 0]) * (box1[:, 3] - box1[:, 1])
    area2 = (box2[:, 2] - box2[:, 0]) * (box2[:, 3] - box2[:, 1])
    union = area1[:, None] + area2[None, :] - inter
    return inter / np.maximum(union, 1e-6)


def compute_ap(rec, prec):
    """Compute AP using VOC12 interpolated method."""
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
    i = np.where(mrec[1:] != mrec[:-1])[0]
    ap = np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])
    return ap


@torch.no_grad()
def main():
    configure_module()
    
    # Paths
    exp_file = "exps/example/yolox_voc/yolox_voc_s.py"
    ckpt_path = "weights/best_ckpt.pth"
    
    # Load experiment
    exp = get_exp(exp_file, None)
    exp.test_conf = 0.01
    exp.nmsthre = 0.65
    exp.test_size = (640, 640)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load model
    model = exp.get_model()
    logger.info(f"Model: {get_model_info(model, exp.test_size)}")
    model.to(device)
    model.eval()
    
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    logger.info(f"Loaded checkpoint: {ckpt_path}")
    
    # Load VOC2012 validation data
    voc_root = "datasets/VOCdevkit"
    imageset_file = os.path.join(voc_root, "VOC2012", "ImageSets", "Main", "valid.txt")
    annopath = os.path.join(voc_root, "VOC2012", "Annotations", "{}.xml")
    img_dir = os.path.join(voc_root, "VOC2012", "JPEGImages")
    
    image_ids, gt_annotations = load_voc_annotations(imageset_file, annopath)
    logger.info(f"Loaded {len(image_ids)} images from VOC2012 validation set")
    
    # Run inference
    preproc = ValTransform(legacy=False)
    num_classes = exp.num_classes
    
    all_dets = []
    image_results = {}
    
    logger.info("Running inference on validation set...")
    batch_size = 8
    num_batches = (len(image_ids) + batch_size - 1) // batch_size
    
    for batch_idx in tqdm(range(num_batches), desc="Inference"):
        start_idx = batch_idx * batch_size
        end_idx = min(start_idx + batch_size, len(image_ids))
        batch_ids = image_ids[start_idx:end_idx]
        
        batch_imgs = []
        batch_orig_sizes = []
        
        for img_id in batch_ids:
            img_path = os.path.join(img_dir, f"{img_id}.jpg")
            img = cv2.imread(img_path)
            if img is None:
                batch_imgs.append(None)
                batch_orig_sizes.append((0, 0))
                continue
            h, w = img.shape[:2]
            max_dim = 4096
            if max(h, w) > max_dim:
                scale = max_dim / max(h, w)
                img = cv2.resize(img, (int(w * scale), int(h * scale)))
                h, w = img.shape[:2]
            batch_orig_sizes.append((h, w))
            img_processed, _ = preproc(img, None, exp.test_size)
            batch_imgs.append(img_processed)
        
        valid_indices = [i for i, img in enumerate(batch_imgs) if img is not None]
        if not valid_indices:
            continue
        
        valid_imgs = torch.from_numpy(np.stack([batch_imgs[i] for i in valid_indices])).float().to(device)
        
        with torch.no_grad():
            outputs = model(valid_imgs)
            outputs = postprocess(outputs, num_classes, exp.test_conf, exp.nmsthre)
        
        for local_idx, valid_i in enumerate(valid_indices):
            img_id = batch_ids[valid_i]
            h, w = batch_orig_sizes[valid_i]
            output = outputs[local_idx]
            
            if output is None or output.shape[0] == 0:
                image_results[img_id] = []
                continue
            
            output = output.cpu().numpy()
            scale = min(exp.test_size[0] / float(h), exp.test_size[1] / float(w))
            output[:, :4] /= scale
            
            bboxes = output[:, 0:4]
            obj_conf = output[:, 4]
            cls_conf = output[:, 5]
            cls_ids = output[:, 6].astype(int)
            scores = obj_conf * cls_conf
            
            dets = []
            for i in range(len(output)):
                dets.append({
                    "img_id": img_id,
                    "bbox": bboxes[i].tolist(),
                    "score": float(scores[i]),
                    "cls": int(cls_ids[i]),
                })
            
            image_results[img_id] = dets
            all_dets.extend(dets)
    
    # ============================================================
    # COMPUTE mAP
    # ============================================================
    logger.info("\n" + "=" * 60)
    logger.info("COMPUTING mAP ON VOC2012 VALIDATION SET")
    logger.info("=" * 60)
    
    ap_per_class = {}
    
    for cls_id in range(num_classes):
        cls_name = YOUR_CLASSES[cls_id] if cls_id < len(YOUR_CLASSES) else f"class_{cls_id}"
        
        # Get all detections for this class
        cls_dets = [d for d in all_dets if d["cls"] == cls_id]
        
        if len(cls_dets) == 0:
            logger.info(f"  Class {cls_id} ({cls_name}): No detections, AP = 0.0000")
            ap_per_class[cls_id] = 0.0
            continue
        
        # Sort by score descending
        cls_dets.sort(key=lambda x: -x["score"])
        
        # Get all GT boxes for this class
        gt_boxes = []
        for img_id in image_ids:
            for obj in gt_annotations.get(img_id, []):
                if obj["name"] == cls_name:
                    gt_boxes.append({
                        "img_id": img_id,
                        "bbox": obj["bbox"],
                        "difficult": obj["difficult"],
                        "detected": False
                    })
        
        npos = sum(1 for g in gt_boxes if not g["difficult"])
        
        if npos == 0:
            logger.info(f"  Class {cls_id} ({cls_name}): No GT objects, AP = 0.0000")
            ap_per_class[cls_id] = 0.0
            continue
        
        # Compute TP/FP
        tp = np.zeros(len(cls_dets))
        fp = np.zeros(len(cls_dets))
        
        for d, det in enumerate(cls_dets):
            # Find GT boxes for this image
            img_gt = [g for g in gt_boxes if g["img_id"] == det["img_id"]]
            
            if len(img_gt) == 0:
                fp[d] = 1.0
                continue
            
            # Compute IoU with all GT boxes
            det_box = np.array(det["bbox"]).reshape(1, 4)
            gt_bboxes = np.array([g["bbox"] for g in img_gt])
            
            ious = compute_iou(det_box, gt_bboxes)[0]
            iou_max = np.max(ious)
            iou_idx = np.argmax(ious)
            
            if iou_max >= 0.5:
                if not img_gt[iou_idx]["difficult"]:
                    if not img_gt[iou_idx]["detected"]:
                        tp[d] = 1.0
                        img_gt[iou_idx]["detected"] = True
                    else:
                        fp[d] = 1.0
                else:
                    fp[d] = 1.0
            else:
                fp[d] = 1.0
        
        fp_cumsum = np.cumsum(fp)
        tp_cumsum = np.cumsum(tp)
        rec = tp_cumsum / float(npos)
        prec = tp_cumsum / np.maximum(tp_cumsum + fp_cumsum, np.finfo(np.float64).eps)
        ap = compute_ap(rec, prec)
        ap_per_class[cls_id] = ap
        
        logger.info(f"  Class {cls_id} ({cls_name}): AP = {ap:.4f} (GT: {npos}, Dets: {len(cls_dets)})")
    
    # Calculate mAP
    valid_aps = [ap for ap in ap_per_class.values() if ap > 0]
    mAP = np.mean(list(ap_per_class.values()))
    
    logger.info(f"\n{'='*60}")
    logger.info(f"RESULTS:")
    logger.info(f"  mAP@0.5 = {mAP:.4f} ({mAP*100:.2f}%)")
    logger.info(f"{'='*60}")
    
    return mAP


if __name__ == "__main__":
    mAP = main()
