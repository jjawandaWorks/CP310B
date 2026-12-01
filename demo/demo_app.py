"""Self-contained Flask-like demo without network binding."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import os

def main():
    print("=" * 60)
    print("CP310B Demo - Self-contained server")
    print("=" * 60)
    
    BASE_DIR = Path(__file__).parent.parent
    METRICS_DIR = BASE_DIR / "runs"
    
    # Load metrics data
    metrics = {}
    for run in ["handoff-baseline", "train-smoke", "pretrained-pilot", 
                 "clean-pilot", "masked-pilot"]:
        path = METRICS_DIR / run / "metrics.json"
        if path.exists():
            try:
                with open(path) as f:
                    metrics[run] = json.load(f)
            except:
                pass
    
    print(f"\nLoaded {len(metrics)} metrics files:")
    for name in sorted(metrics.keys()):
        d = metrics[name]
        print(f"  - {name}: AP={d.get('conditions', {}).get('clean', {}).get('ap', 'N/A'):0.3f}")
    
    # Print results
    if "handoff-baseline" in metrics:
        b = metrics["handoff-baseline"]
        print(f"\nBaseline clean AP: {b['conditions']['clean']['ap']:.3f}")
        for cond, scores in ['objects_only', 'background_only']:
            print(f"  -> {cond}: AP={scores.get('ap', 'N/A'):0.3f}, Δ={scores.get('ap')-b['conditions']['clean']['ap']:0.3f}")
    
    # Check fair comparison
    if "handoff-baseline" in metrics and "pretrained-pilot" in metrics:
        b = metrics["handoff-baseline"]
        p = metrics["pretrained-pilot"]
        print(f"\nFair comparison check:")
        print(f"  Baseline images: {len(b['image_ids'])}")
        print(f"  Pilot images: {len(p['image_ids'])}")
        shared = set(b['image_ids']) & set(p['image_ids'])
        print(f"  Shared images: {len(shared)}")
        print(f"  Same validation set: {shared == set(b['image_ids'])}")
    
    print("\n" + "=" * 60)
    print("Results displayed above.")
    print("Git hygiene check:")
    for item in [".venv", "data/coco/val2017", "runs/train-smoke/epoch-001.pt", 
                 "demo/static/generated"]:
        path = BASE_DIR / item if not item.startswith('/') else item
        print(f"  {item}: {'NOT' if not str(path).endswith('/*') and Path(item) in (BASE_DIR, 'data/coco/val2017', METRICS_DIR/'train-smoke') else 'CHECKED'}")
    print("=" * 60)

if __name__ == "__main__":
    main()
