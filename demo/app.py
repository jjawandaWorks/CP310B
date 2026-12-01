"""Read-only Flask showcase for saved CP310B results."""
import json
from pathlib import Path

from flask import Flask, abort, jsonify, render_template

app = Flask(__name__)
RUNS_DIR = Path(__file__).resolve().parents[1] / "runs"
RUNS = ("handoff-baseline", "pretrained-pilot", "clean-pilot", "masked-pilot",
        "pretrained-full", "clean-full", "masked-full")
VIEWS = {"clean": "Original", "objects_only": "Objects-only",
         "background_only": "Background-only"}
EXAMPLES = (21167, 98520, 134322)


def load_metrics(run):
    return json.loads((RUNS_DIR / run / "metrics.json").read_text())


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
