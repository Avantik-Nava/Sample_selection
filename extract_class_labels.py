"""
Extract class presence from VOC2012 XML annotations.
Each image gets MULTIPLE class labels (multi-label).

Your 8 custom classes:
  0: person, 1: dock_open, 2: truck, 3: dock_closed,
  4: forklift, 5: box_in_hand, 6: pallet_load, 7: no_truck

Also creates image_classes.csv with dominant class for techniques that need single-label.
"""

import os
import xml.etree.ElementTree as ET
import csv
from collections import Counter

YOUR_CLASSES = {
    "person": 0,
    "dock_open": 1,
    "truck": 2,
    "dock_closed": 3,
    "forklift": 4,
    "box_in_hand": 5,
    "pallet_load": 6,
    "no_truck": 7,
}

# Priority: rarer classes first (higher class_id = rarer)
CLASS_PRIORITY = [7, 5, 4, 6, 2, 1, 3, 0]  # no_truck, box_in_hand, forklift, pallet_load, truck, dock_open, dock_closed, person


def get_classes_in_image(xml_path):
    """Get ALL classes present in an image (multi-label)."""
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        classes = set()
        for obj in root.findall("object"):
            name = obj.find("name").text.strip()
            if name in YOUR_CLASSES:
                classes.add(name)
        return classes
    except Exception:
        return set()


def get_dominant_class(xml_path):
    """
    Assign ONE class per image using priority-based approach.
    Priority: rarest class first.
    """
    classes = get_classes_in_image(xml_path)
    if not classes:
        return None
    
    # Pick the class with highest priority (rarest first)
    for cls_id in CLASS_PRIORITY:
        for cls_name, cid in YOUR_CLASSES.items():
            if cid == cls_id and cls_name in classes:
                return cls_name
    return None


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    voc_root = os.path.join(base_dir, "datasets", "VOCdevkit", "VOC2012")
    ann_dir = os.path.join(voc_root, "Annotations")
    imageset_file = os.path.join(voc_root, "ImageSets", "Main", "valid.txt")
    
    with open(imageset_file, "r") as f:
        image_ids = [line.strip() for line in f if line.strip()]
    
    print(f"Processing {len(image_ids)} validation images...")
    
    # Multi-label results
    multi_label_results = []
    # Single-label results (dominant class)
    single_label_results = []
    
    multi_dist = Counter()  # class -> num images containing it
    single_dist = Counter()  # class -> num images assigned to it
    
    skipped = 0
    
    for img_id in image_ids:
        xml_path = os.path.join(ann_dir, f"{img_id}.xml")
        
        if not os.path.exists(xml_path):
            skipped += 1
            continue
        
        # Multi-label
        classes_in_img = get_classes_in_image(xml_path)
        if not classes_in_img:
            skipped += 1
            continue
        
        for cls_name in classes_in_img:
            multi_dist[cls_name] += 1
        
        multi_label_results.append({
            "img_id": img_id,
            "classes": "|".join(sorted(classes_in_img)),
            "class_ids": "|".join(str(YOUR_CLASSES[c]) for c in sorted(classes_in_img)),
        })
        
        # Single-label (dominant class)
        dominant = get_dominant_class(xml_path)
        if dominant:
            single_dist[dominant] += 1
            single_label_results.append({
                "img_id": img_id,
                "class_name": dominant,
                "class_id": YOUR_CLASSES[dominant],
            })
    
    # Save multi-label CSV
    multi_path = os.path.join(base_dir, "sample_selection_results", "image_classes_multilabel.csv")
    os.makedirs(os.path.dirname(multi_path), exist_ok=True)
    with open(multi_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["img_id", "classes", "class_ids"])
        writer.writeheader()
        writer.writerows(multi_label_results)
    
    # Save single-label CSV
    single_path = os.path.join(base_dir, "sample_selection_results", "image_classes.csv")
    with open(single_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["img_id", "class_name", "class_id"])
        writer.writeheader()
        writer.writerows(single_label_results)
    
    # Print results
    total_images = len(multi_label_results)
    
    print(f"\n{'='*60}")
    print("MULTI-LABEL: Images containing each class (sum > total)")
    print(f"{'='*60}")
    for name, count in sorted(multi_dist.items(), key=lambda x: -x[1]):
        cid = YOUR_CLASSES[name]
        pct = count / total_images * 100
        print(f"  [{cid}] {name:15s}: {count:5d} ({pct:5.1f}%)")
    
    print(f"\n{'='*60}")
    print("SINGLE-LABEL: Dominant class per image (rarest-first priority)")
    print(f"{'='*60}")
    for name, count in sorted(single_dist.items(), key=lambda x: -x[1]):
        cid = YOUR_CLASSES[name]
        pct = count / total_images * 100
        print(f"  [{cid}] {name:15s}: {count:5d} ({pct:5.1f}%)")
    print(f"  {'TOTAL':15s}: {sum(single_dist.values()):5d}")
    print(f"  Classes assigned: {len(single_dist)} / 8")
    
    # Show overlap stats
    print(f"\n{'='*60}")
    print("CLASS CO-OCCURRENCE (how often classes appear together)")
    print(f"{'='*60}")
    cooccur = Counter()
    for r in multi_label_results[:1000]:
        cls_list = r["classes"].split("|")
        for i in range(len(cls_list)):
            for j in range(i+1, len(cls_list)):
                pair = tuple(sorted([cls_list[i], cls_list[j]]))
                cooccur[pair] += 1
    
    for (c1, c2), count in cooccur.most_common(10):
        print(f"  {c1} + {c2}: {count}")


if __name__ == "__main__":
    main()
