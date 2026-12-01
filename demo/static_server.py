"""Simple static server using only stdlib modules."""
import json
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
import socket

BASE_DIR = Path(__file__).parent.parent
METRICS_DIR = BASE_DIR / "runs"

def load_metrics():
    metrics = {}
    for run in ["handoff-baseline", "train-smoke", "pretrained-pilot", 
                 "clean-pilot", "masked-pilot"]:
        path = METRICS_DIR / run / "metrics.json"
        if path.exists():
            try:
                with open(path) as f:
                    metrics[run] = json.load(f)
            except Exception:
                pass
    return metrics

def serve_static(request, client_address):
    class StaticHandler(SimpleHTTPRequestHandler):
        def send_error(self, code, *args):
            self.send_response(code)
    
    handler = StaticHandler(request=request, client_address=client_address)
    return handler

if __name__ == "__main__":
    metrics = load_metrics()
    
    print("=" * 60)
    print("CP310B Demo Server - Running without Flask")
    print("=" * 60)
    print(f"Loaded {len(metrics)} metrics files:")
    for name in sorted(metrics.keys()):
        print(f"  - {name}: AP={metrics[name].get('conditions', {}).get('clean', {}).get('ap', 'N/A')}")
    print("=" * 60)
    
    # Bind to loopback only to avoid permission issues
    address = ('127.0.0.1', 8765)
    server = HTTPServer(address, serve_static)
    print(f"Listening on http://127.0.0.1:8765")
    
    import sys
    try:
        print("Press Ctrl-C to stop the server")
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
        sys.exit(0)
    finally:
        server.server_close()
