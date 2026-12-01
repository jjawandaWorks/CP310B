# CP310B training and demo handoff

## Prompt to give the smaller coding model

> Work in the existing CP310B checkout. Read TRAINING_HANDOFF.md and follow its steps in order. Use the downloaded COCO 2017 files and the existing TorchVision Faster R-CNN checkpoint. Verify the training data before launching jobs. Run the small training and checkpoint reload checks first. Then run the pretrained baseline and the two matched fine-tuning runs. Build a simple Flask and HTML frontend to showcase the measured results and three example image views. Follow the frontend acceptance checks below. Keep a short progress log with commands, output paths, failures, and the next action. Report only measured results and label small runs as pilots. Leave datasets, environments, and checkpoints out of Git.

## 1. Pick up the existing workspace

Run commands from the CP310B repository root on the same machine. The smaller model is the coding assistant for this work. The computer vision model it trains is TorchVision Faster R-CNN MobileNetV3-Large 320 FPN, initialized with the official `COCO_V1` weights. [TorchVision checkpoint documentation](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.detection.fasterrcnn_mobilenet_v3_large_320_fpn.html)

- `.venv/` holds the installed PyTorch, TorchVision, and pycocotools dependencies. If missing, create it with Python 3.9–3.13 and install `requirements.txt`.
- `data/coco/val2017/` and `data/coco/annotations/instances_{train,val}2017.json` are already extracted.
- `data/torch/hub/checkpoints/` contains the downloaded and hash-checked pretrained weights.
- `runs/handoff-baseline/metrics.json` contains a successful eight-image test using the real pretrained checkpoint and COCO validation annotations. Its clean AP was 0.324. Treat every number from this run as a pipeline check.
- The full `train2017` archive download was launched. Check its status before doing anything that writes to the same archive. Expect about 18 GiB for the archive and allow about 40 GiB free for retained archives and extracted images. [Official COCO dataset](https://cocodataset.org/#download)
- `code/training/train_hybrid.py` is the runnable detector entry point. The architecture and metric sketches elsewhere in the repository are historical proposals.

```bash
source .venv/bin/activate
export TORCH_HOME="$PWD/data/torch"
git status --short
tail -c 500 data/coco/train-download.log
ls -lh data/coco/archives
find data/coco/train2017 -name '*.jpg' | wc -l
```

Expect 118,287 training JPEGs. If the count is lower, check whether the download or extraction process is active. If it exited, inspect its log and run `bash scripts/download_coco.sh train` again. The script resumes the partial archive. On another machine, copy the ignored assets or run the downloader there. Keep the original archive and folder layout.

## 2. Verify a real training step and checkpoint reload

```bash
python code/training/train_hybrid.py check --val-limit 8
python code/training/train_hybrid.py train --train-limit 8 --val-limit 8 \
  --epochs 1 --batch-size 2 --context-drop 1 --out runs/train-smoke
python code/training/train_hybrid.py evaluate --val-limit 8 \
  --checkpoint runs/train-smoke/epoch-001.pt --out runs/reload-smoke
```

Expect four optimizer steps, a finite epoch mean loss, `epoch-001.pt`, and `metrics.json` from both commands. The two metrics files should agree on the image IDs and scores up to floating-point tolerance. If the output directory already exists, pick a fresh one. Keep failed logs for diagnosis.

## 3. Run the experiments

Use a CUDA machine when available. The CLI selects CUDA automatically and falls back to CPU. The Mac CPU is suitable for smoke tests and pilots. Measure the pilot time before choosing a full run. If memory runs out, reduce batch size and use the same settings for both fine-tuning runs.

Run the matched pilot first. One run uses original images. The other trains on a mix of original and object-only views, with background masking sampled independently per image presentation.

```bash
python code/training/train_hybrid.py evaluate --seed 42 --val-limit 100 \
  --out runs/pretrained-pilot
python code/training/train_hybrid.py train --seed 42 --train-limit 512 \
  --val-limit 100 --epochs 1 --batch-size 2 --out runs/clean-pilot
python code/training/train_hybrid.py train --seed 42 --train-limit 512 \
  --val-limit 100 --epochs 1 --batch-size 2 --context-drop 0.5 --out runs/masked-pilot
```

For the full experiment, use fresh output folders named `pretrained-full`, `clean-full`, and `masked-full`. Remove both limits and set `--epochs 5` on the training commands. Keep seed, batch size, learning rate, and training budget matched. Start with the default learning rate of 0.001. If compute is limited, showcase the pilot with its image counts displayed. A separate scratch comparison is available with `--init scratch` and will generally need a larger training budget. Record any setting changes in the results.

Each run writes `config.json` and `metrics.json`. Training writes one model checkpoint per epoch. Evaluation scores the final checkpoint by default. To score another epoch, run the evaluation command with `--checkpoint` and a new output directory. These are model checkpoints for evaluation. The CLI does not yet resume optimizer state.

### What to report

- Compare clean, objects-only, and background-only COCO box AP on identical validation IDs. Report AP@[.50:.95], AP50, AP75, and the signed AP difference from clean. The JSON stores scores on a 0–1 scale. If the UI multiplies by 100, label changes as AP points.
- Objects-only retains pixels covered by any annotated instance mask. Background-only replaces those pixels with a fixed color. Both views preserve image size and original annotation coordinates.
- A drop after removing background is evidence that altering the surroundings affected detection on this benchmark. A drop after removing object pixels measures sensitivity to that intervention. Mask shapes, missing annotations, changed pixel area, and artificial edges can influence the scores. Background-only AP measures predictions against original object annotations. It is not a scene classification score.
- Training loss and small-pilot AP can fluctuate. Report the observed changes, including a null or negative result. The experiment concerns this detector and these masking conditions.

## 4. Build a simple Flask and HTML frontend

Use Flask, Jinja templates, plain HTML, and a small CSS file. Skip React, JavaScript build tools, databases, and live model inference. Create `demo/app.py`, `demo/templates/index.html`, `demo/static/style.css`, and `demo/requirements.txt` for Flask. Pin the Flask version tested. Keep the Flask app read-only. Resolve local run and static paths from the project root and use a fixed allowlist of run folders.

Put the following on a single page.

1. **Research question.** One paragraph on what the model sees in the three conditions.
2. **Results table.** One row per measured run and condition. Show AP, AP50, AP75, change from clean, validation count, and whether the run is a smoke test, pilot, or full run. Use the actual metrics JSON. Show unavailable values as “Unavailable” and pending runs as “Pending.” Use image ID lists to check that runs are comparable before presenting them side by side.
3. **Example views.** Choose two or three COCO validation IDs. Use `CocoImages` and `views()` from `code/training/coco_experiment.py` to export clean, objects-only, and background-only PNGs ahead of time. Write a small exporter and keep the generated images under an ignored static subfolder such as `demo/static/generated/`. Show the image ID and view labels with each example. Preserve the original aspect ratios. If publishing the demo, verify each example image's license and attribution in the COCO metadata.
4. **Methods and limitations.** Name the model, weights, dataset split, and masking approach. Add the interpretation caveats above and link to COCO and TorchVision.

The metrics page should load even before training finishes. Handle missing results files with clear text and handle malformed JSON with an error message for that run. Use standard table headers and readable alt text. The results should fit a laptop screen and still be readable on a narrow window.

### Frontend acceptance checks

- Launch from the repository root with `python -m flask --app demo/app run --host 127.0.0.1` after installing the demo requirements.
- Use the Flask test client to verify that GET / returns 200 with the actual handoff baseline, includes all three view labels, and handles an absent run.
- Open the page, verify the visible result values against the JSON, and confirm the PNG examples load. Document the launch and export commands in the README.
- Leave the final report with the run folders, commands, metrics files, demo URL, and any experiment still pending. Keep model weights, raw data, and generated assets out of Git.
