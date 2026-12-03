"""Flask showcase for saved results and live object detection."""
import base64
import json
import random
import sys
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from threading import Lock
from time import perf_counter

from flask import Flask, abort, jsonify, render_template, request

app = Flask(__name__)
ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "runs"
COCO_DIR = ROOT / "data" / "coco"
CONFIDENCE_THRESHOLD = 0.5
MAX_DETECTIONS = 10
INFERENCE_LOCK = Lock()
RUNS = ("handoff-baseline", "pretrained-pilot", "clean-pilot", "masked-pilot",
        "pretrained-full", "clean-full", "masked-full")
VIEWS = {"clean": "Original", "objects_only": "Objects-only",
         "background_only": "Background-only"}
EXAMPLES = (21167, 98520, 134322)


def load_metrics(run):
    return json.loads((RUNS_DIR / run / "metrics.json").read_text())


@lru_cache(maxsize=1)
def live_detector():
    import torch
    from torchvision.models.detection import (
        FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
        fasterrcnn_mobilenet_v3_large_320_fpn,
    )

    weights = FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.COCO_V1
    checkpoint = ROOT / "data" / "torch" / "hub" / "checkpoints" / weights.url.rsplit("/", 1)[-1]
    model = fasterrcnn_mobilenet_v3_large_320_fpn(
        weights=None, weights_backbone=None, num_classes=len(weights.meta["categories"])
    )
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.eval(), weights.meta["categories"]


@lru_cache(maxsize=1)
def live_dataset():
    # Share the same dataset and masking implementation as the experiment CLI.
    sys.path.insert(0, str(ROOT / "code" / "training"))
    from coco_experiment import CocoImages, views

    dataset = CocoImages(COCO_DIR, "val2017", None, 42, masks=True)
    return dataset, {image_id: index for index, image_id in enumerate(dataset.ids)}, views


def image_url(image):
    from torchvision.transforms.functional import to_pil_image

    buffer = BytesIO()
    to_pil_image(image).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def detect(variants):
    import torch

    with INFERENCE_LOCK, torch.inference_mode():
        model, categories = live_detector()
        start = perf_counter()
        predictions = model(list(variants.values()))
        elapsed = perf_counter() - start
    return {
        name: detection_rows(prediction, categories, *image.shape[-2:])
        for (name, image), prediction in zip(variants.items(), predictions)
    }, elapsed


def detection_rows(prediction, categories, height, width):
    detections = []
    ranked = prediction["scores"].argsort(descending=True)[:MAX_DETECTIONS]
    for index in ranked.tolist():
        confidence = prediction["scores"][index].item()
        if confidence < CONFIDENCE_THRESHOLD:
            break
        x1, y1, x2, y2 = prediction["boxes"][index].tolist()
        label = categories[prediction["labels"][index].item()]
        detections.append({
            "label": label,
            "confidence": confidence,
            "left": 100 * x1 / width,
            "top": 100 * y1 / height,
            "width": 100 * (x2 - x1) / width,
            "height": 100 * (y2 - y1) / height,
        })
    return detections


@app.route("/live", methods=["GET", "POST"])
def live():
    image_id = None
    cards = []
    elapsed = None
    try:
        dataset, indices, make_views = live_dataset()
        if request.method == "POST":
            image_id = request.form.get("image_id", type=int)
            if image_id is None:
                abort(400)
            if image_id not in indices:
                abort(404)
        else:
            previous = request.args.get("previous", type=int)
            choices = [image_id for image_id in dataset.ids if image_id != previous]
            image_id = random.choice(choices or dataset.ids)

        image, _, mask, _ = dataset[indices[image_id]]
        variants = make_views(image, mask)
        cards = [
            {"name": name, "label": VIEWS[name], "image": image_url(variant)}
            for name, variant in variants.items()
        ]
        if request.method == "POST":
            detections, elapsed = detect(variants)
            for card in cards:
                card["detections"] = detections[card["name"]]
    except (ImportError, OSError, RuntimeError, ValueError):
        app.logger.exception("Live demo failed for COCO image %s", image_id)
        return render_template("live.html", image_id=image_id, cards=cards,
                               error="The demo could not load the image or run detection. Check the local data and model files."), 503

    return render_template("live.html", image_id=image_id, cards=cards, elapsed=elapsed,
                           threshold=CONFIDENCE_THRESHOLD, limit=MAX_DETECTIONS)


@app.route("/")
def index():
    results = {}
    for run in RUNS:
        try:
            data = load_metrics(run)
            if not isinstance(data["conditions"], dict) or not isinstance(data["image_ids"], list):
                raise ValueError("Invalid metrics")
            results[run] = data
        except FileNotFoundError:
            results[run] = {"status": "Pending"}
        except (OSError, ValueError, KeyError, TypeError):
            results[run] = {"status": "Unable to load metrics"}
    pilot_ids = [results[run].get("image_ids") for run in RUNS[1:4]]
    matched = all(pilot_ids) and pilot_ids[0] == pilot_ids[1] == pilot_ids[2]
    generated = Path(app.static_folder) / "generated"
    examples = [i for i in EXAMPLES if all((generated / f"{i}_{view}.png").is_file()
                                           for view in VIEWS)]
    return render_template("index.html", results=results, views=VIEWS,
                           examples=examples, matched=matched)


@app.route("/results/<run_name>")
def get_results(run_name):
    if run_name not in RUNS:
        abort(404)
    try:
        return jsonify(load_metrics(run_name))
    except FileNotFoundError:
        abort(404)
    except (OSError, ValueError):
        return jsonify(error="Unable to load metrics"), 500


@app.route("/about")
def about():
    return render_template("methods.html", run_names=RUNS)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
