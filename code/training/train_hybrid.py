"""Train and evaluate a detector under paired COCO masking interventions."""
import argparse
import json
import math
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_320_fpn,
)

from coco_experiment import CocoImages, evaluate, views


WEIGHTS = FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.COCO_V1


def build_model(initialization):
    # Pretrained and scratch runs must share the same normalization architecture.
    model = fasterrcnn_mobilenet_v3_large_320_fpn(
        weights=None,
        weights_backbone=None,
        num_classes=91,
    )
    if initialization == "pretrained":
        model.load_state_dict(WEIGHTS.get_state_dict(progress=True, check_hash=True))
    return model


def collate(samples):
    return tuple(zip(*samples))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "evaluate", "train"])
    parser.add_argument("--data", type=Path, default=Path("data/coco"))
    parser.add_argument("--out", type=Path, default=Path("runs/baseline"))
    parser.add_argument("--init", choices=["pretrained", "scratch"], default="pretrained")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--val-limit", type=int)
    parser.add_argument("--context-drop", type=float, default=0)
    parser.add_argument("--lr", type=float, default=0.001)
    args = parser.parse_args()
    if (not 0 <= args.context_drop <= 1 or min(args.batch_size, args.epochs) < 1
            or args.workers < 0 or not math.isfinite(args.lr) or args.lr <= 0
            or any(n is not None and n < 1 for n in [args.train_limit, args.val_limit])):
        parser.error("Use positive limits, epochs, batch size and LR, and a context-drop rate in [0,1].")
    if args.checkpoint and args.action != "evaluate":
        parser.error("--checkpoint is only supported for evaluation.")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    val = CocoImages(args.data, "val2017", args.val_limit, args.seed, masks=True)
    if args.action == "check":
        for index in range(len(val)):
            image, _, mask, _ = val[index]
            views(image, mask)
        print(f"Decoded and masked {len(val)} validation images.")
        return

    initialization = args.init
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        initialization = checkpoint["initialization"]
    model = build_model("scratch" if args.checkpoint else initialization).to(device)
    if args.checkpoint:
        model.load_state_dict(checkpoint["model"])
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    if args.action == "train":
        train = CocoImages(args.data, "train2017", args.train_limit, args.seed,
                           masks=args.context_drop > 0)
        loader = DataLoader(train, batch_size=args.batch_size, shuffle=True,
                            num_workers=args.workers, collate_fn=collate)
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                                    weight_decay=0.0005)
        for epoch in range(1, args.epochs + 1):
            model.train()
            total = 0.0
            for step, (images, targets, masks, _) in enumerate(loader, 1):
                images = [views(im, mask)["objects_only"] if rng.random() < args.context_drop
                          else im for im, mask in zip(images, masks)]
                optimizer.zero_grad()
                losses = model([image.to(device) for image in images],
                               [{k: v.to(device) for k, v in target.items()} for target in targets])
                loss = sum(losses.values())
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite loss at epoch {epoch}, step {step}: {losses}")
                loss.backward()
                optimizer.step()
                total += loss.item()
                if step % 100 == 0:
                    print(f"Epoch {epoch} step {step}/{len(loader)} loss={loss.item():.4f}", flush=True)
            print(f"Epoch {epoch} mean training loss={total / len(loader):.4f}", flush=True)
            torch.save({"model": model.state_dict(), "initialization": initialization, "epoch": epoch},
                       args.out / f"epoch-{epoch:03}.pt")
    report = evaluate(model, val, device)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(f"Wrote {args.out / 'metrics.json'}")


if __name__ == "__main__":
    main()
