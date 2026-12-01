"""Export the same three COCO image views used during evaluation."""
import sys
from pathlib import Path

from torchvision.transforms.functional import to_pil_image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "training"))

from coco_experiment import CocoImages, views


def main():
    dataset = CocoImages(ROOT / "data" / "coco", "val2017", None, 42, masks=True)
    output = ROOT / "demo" / "static" / "generated"
    output.mkdir(parents=True, exist_ok=True)
    for image_id in (21167, 98520, 134322):
        image, _, mask, _ = dataset[dataset.ids.index(image_id)]
        for name, variant in views(image, mask).items():
            to_pil_image(variant).save(output / f"{image_id}_{name}.png")
    print(f"Exported nine PNGs to {output}")


if __name__ == "__main__":
    main()
