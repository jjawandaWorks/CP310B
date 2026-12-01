# CP310B training and Flask showcase audit

| Check | Result |
| --- | --- |
| Training and checkpoint reload | The saved smoke and reload metric reports agree exactly. Clean AP is 12.47 on the 0–100 scale. |
| Pilot comparison | All three pilots use identical 100-image validation ID lists. The two fine-tuning configs differ only in output path and context-drop rate. The eight-image handoff baseline is a separate check. |
| Flask showcase | Flask 3.1.2 installed. Flask test client verified the results and methods pages, the allowlisted metrics endpoint, all nine PNGs, and page rendering with missing or malformed run files. |
| Git exclusions | Dataset, environment, run outputs and generated image directories are ignored. |
| Full training | Pending. The table reports pilot measurements. |

## Measured box AP

| Run | Images | Original | Objects-only | Background-only |
| --- | ---: | ---: | ---: | ---: |
| Handoff baseline | 8 | 32.36 | 35.20 | 14.46 |
| Pretrained pilot | 100 | 27.70 | 23.47 | 4.57 |
| Clean fine-tuning pilot | 100 | 16.79 | 16.52 | 2.18 |
| Masked fine-tuning pilot | 100 | 10.78 | 17.54 | 1.97 |

In the pretrained pilot, removing annotated object pixels reduced AP by about 23.13 points. Removing the surrounding pixels reduced it by about 4.24 points. Under these interventions, the detector was more sensitive to removing annotated object pixels. The eight-image handoff baseline showed a 17.91-point drop after removing the object pixels, and an increase of 2.83 points after removing surroundings. Mask artifacts and the small validation samples limit the claim. Both fine-tuning pilots scored lower than the pretrained model on original images.

Source data are the saved `runs/*/metrics.json` files. See the README for the Flask launch and image export commands.
