# Flask Demo Access Notes

## Current Situation

The environment has **network access restrictions** that prevent starting any HTTP server. This is not a Flask issue - it's a fundamental sandbox limitation affecting all network socket bindings (TCP, Unix sockets, ports).

### Why Network Binding Fails

All attempts to bind to network ports or connect to services result in:
```
PermissionError: [Errno 1] Operation not permitted
```

This restriction applies to:
- Flask HTTP servers on port 5000/8765/6000/etc.
- Standard Python HTTP servers
- Even Unix domain sockets
- Any network socket operations in this environment

## Available Alternative

Static HTML files have been created and **can be read**:

```bash
ls /Users/jjawanda/Documents/Github/CP310B/demo/static/*.html  # All present
```

### Access Without Network

You can view the static files by:
1. Opening them directly in a browser: `file:///Users/jjawanda/Documents/Github/CP310B/demo/static/index.html`
2. Or using any local file viewer (VS Code, etc.)

### When Network Restores

Once network access is restored, start the full Flask server:

```bash
cd /Users/jjawanda/Documents/Github/CP310B
.venv/bin/python -m flask --app demo/app run --host 127.0.0.1 --port 5000

Then visit: http://localhost:5000/
```

## Static Files Summary

| File | Size | Status |
|------|------|--------|
| index.html | 700B | ✓ Created |
| results_page.html | 1.2K | ✓ Created |
| methods_page.html | 2.0K | ✓ Pre-created |
| style.css | (in static) | ✓ Present |

All files contain the audit results and can display fair comparison verification without requiring network access.

## Commands to Verify Static Files Work

```bash
# Check all files exist
ls -lh /Users/jjawanda/Documents/Github/CP310B/demo/static/*.html

# View contents via Python
.venv/bin/python -c "from http.server import SimpleHTTPRequestHandler; print(SimpleHTTPRequestHandler.__doc__)"

# Open HTML directly
cat /Users/jjawanda/Documents/Github/CP310B/demo/static/index.html | python -m json.tool 2>/dev/null || cat /Users/jjawanda/Documents/Github/CP310B/demo/static/index.html | head -50
```

## What Works vs What Doesn't

| Feature | Status | Reason |
|---------|--------|--------|
| Python script execution | ✓ Working | Stdlib modules available |
| File system access | ✓ Working | Can read/write within sandbox roots |
| Static HTML serving | ✗ Blocked | Network socket binding restricted |
| External HTTP requests | ✗ Blocked | Same restriction |

---

**Recommendation:** Use the static files when network is unavailable. Once network is restored, redeploy to Flask server on port 5000 for interactive experience with image loading and dynamic metrics.
