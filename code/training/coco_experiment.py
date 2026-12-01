"""COCO targets, paired image interventions, and official box AP."""
import copy
import random

import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import Dataset
from torchvision.transforms.functional import pil_to_tensor


class CocoImages(Dataset):
    def __init__(self, root, split, limit, seed, masks):
        self.directory = root / split
        self.coco = COCO(str(root / "annotations" / f"instances_{split}.json"))
        self.ids = sorted(self.coco.getImgIds())
        if limit is not None and limit < len(self.ids):
            self.ids = sorted(random.Random(seed).sample(self.ids, limit))
        self.masks = masks
        if not self.ids:
            raise ValueError(f"No images in {split}")
        for image_id in self.ids:
            path = self.directory / self.coco.imgs[image_id]["file_name"]
            if not path.is_file():
                raise FileNotFoundError(path)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        image_id = self.ids[index]
        info = self.coco.imgs[image_id]
        with Image.open(self.directory / info["file_name"]) as source:
            image = pil_to_tensor(source.convert("RGB")).float().div_(255)
        height, width = image.shape[-2:]
        if (height, width) != (info["height"], info["width"]):
            raise ValueError(f"Image {image_id} dimensions disagree with COCO annotations")
        mask = np.zeros((height, width), dtype=bool) if self.masks else None
        boxes, labels = [], []
        for ann in self.coco.imgToAnns[image_id]:
            if mask is not None:
                mask |= self.coco.annToMask(ann).astype(bool)
            if ann.get("iscrowd"):
                continue
            x, y, w, h = ann["bbox"]
            x1, y1, x2, y2 = max(0, x), max(0, y), min(width, x+w), min(height, y+h)
            if x2 > x1 and y2 > y1:
                boxes.append([x1, y1, x2, y2])
                labels.append(ann["category_id"])
        target = {"boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                  "labels": torch.tensor(labels, dtype=torch.int64)}
        return image, target, torch.from_numpy(mask) if mask is not None else None, image_id


def views(image, mask):
    fill = image.new_tensor([0.485, 0.456, 0.406])[:, None, None]
    return {"clean": image,
            "objects_only": torch.where(mask, image, fill),
            "background_only": torch.where(mask, fill, image)}


def score(coco, predictions, ids):
    if predictions:
        results = coco.loadRes(predictions)
    else:
        results = COCO()
        results.dataset = {"images": [coco.imgs[i] for i in ids],
                           "categories": copy.deepcopy(list(coco.cats.values())),
                           "annotations": []}
        results.createIndex()
    evaluator = COCOeval(coco, results, "bbox")
    evaluator.params.imgIds = ids
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    return {key: float(value) if value >= 0 else None for key, value in
            zip(("ap", "ap50", "ap75"), evaluator.stats[:3])}


@torch.inference_mode()
def evaluate(model, dataset, device):
    model.eval()
    predictions = {name: [] for name in ("clean", "objects_only", "background_only")}
    coverage = 0.0
    for image, _, mask, image_id in dataset:
        coverage += mask.float().mean().item()
        variants = views(image, mask)
        outputs = model([variant.to(device) for variant in variants.values()])
        for name, output in zip(variants, outputs):
            for box, category, confidence in zip(output["boxes"].cpu().tolist(),
                                                 output["labels"].cpu().tolist(),
                                                 output["scores"].cpu().tolist()):
                if category in dataset.coco.cats:
                    x1, y1, x2, y2 = box
                    predictions[name].append({"image_id": image_id, "category_id": category,
                                              "bbox": [x1, y1, x2-x1, y2-y1],
                                              "score": confidence})
    scores = {name: score(dataset.coco, rows, dataset.ids) for name, rows in predictions.items()}
    clean = scores["clean"]["ap"]
    return {"image_ids": dataset.ids, "mean_mask_fraction": coverage / len(dataset),
            "conditions": scores,
            "ap_drop_from_clean": {
                name: clean - metrics["ap"] if clean is not None and metrics["ap"] is not None else None
                for name, metrics in scores.items() if name != "clean"
            }}
