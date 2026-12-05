"""Record docs/demo/demo.gif from a running demo (about 36 seconds, 960x600).

    streamlit run app/streamlit_app.py --server.port 8611 --server.headless true
    python scripts/record_demo_gif.py [--chrome PATH] [--url http://localhost:8611]

Drives headless Chrome through the DevTools protocol (tornado ships with Streamlit), opens each
page through its query parameters, takes a screenshot and stitches the frames with Pillow.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import subprocess
import tempfile
import time
import urllib.request
from io import BytesIO
from pathlib import Path

from PIL import Image
from tornado.ioloop import IOLoop
from tornado.websocket import websocket_connect

# (query string, seconds shown in the GIF, optional JS to run before the screenshot)
FRAMES = [
    ("page=peeking&looks=1", 4, None),
    ("page=peeking&looks=10", 3, None),
    ("page=peeking&looks=50", 4, None),
    ("page=peeking&looks=50", 4, "document.querySelector('[data-testid=stMain]').scrollTo(0,700)"),
    ("page=readout&srm=0", 4, None),
    ("page=readout&srm=3", 5, None),
    ("page=targeting&budget=10", 3, None),
    ("page=targeting&budget=20", 5, None),
    ("page=targeting&budget=50", 4, None),
]
W, H = 1280, 800


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chrome", default=r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    ap.add_argument("--url", default="http://localhost:8611")
    ap.add_argument("--wait", type=float, default=15.0, help="seconds to let each page render")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "docs" / "demo"
                                         / "demo.gif"))
    a = ap.parse_args()
    prof = tempfile.mkdtemp(prefix="demo-chrome-")
    proc = subprocess.Popen([a.chrome, "--headless=new", "--remote-debugging-port=9333",
                             f"--user-data-dir={prof}", f"--window-size={W},{H}",
                             "--hide-scrollbars", "about:blank"])
    ws_url = None
    for _ in range(150):
        try:
            tabs = json.load(urllib.request.urlopen("http://127.0.0.1:9333/json"))
            ws_url = next(t for t in tabs if t["type"] == "page")["webSocketDebuggerUrl"]
            break
        except (OSError, ValueError, StopIteration):
            time.sleep(0.3)
    if ws_url is None:
        proc.terminate()
        raise SystemExit("Chrome did not start")
    shots: list[Image.Image] = []

    async def run() -> None:
        ws = await websocket_connect(ws_url, max_message_size=200 * 1024 * 1024)
        counter = [0]

        async def call(method: str, **params):
            counter[0] += 1
            my = counter[0]
            ws.write_message(json.dumps({"id": my, "method": method, "params": params}))
            while True:
                msg = json.loads(await ws.read_message())
                if msg.get("id") == my:
                    return msg.get("result", {})

        await call("Emulation.setDeviceMetricsOverride", width=W, height=H,
                   deviceScaleFactor=1, mobile=False)
        # Warm the app so the first frame is not a loading screen.
        await call("Page.navigate", url=f"{a.url}/?{FRAMES[0][0]}")
        await asyncio.sleep(2 * a.wait)
        for query, _, js in FRAMES:
            await call("Page.navigate", url=f"{a.url}/?{query}")
            await asyncio.sleep(a.wait)
            if js:
                await call("Runtime.evaluate", expression=js)
                await asyncio.sleep(1.5)
            r = await call("Page.captureScreenshot", format="png")
            shots.append(Image.open(BytesIO(base64.b64decode(r["data"]))).convert("RGB"))
            print("frame", len(shots), query, flush=True)
        ws.close()

    try:
        IOLoop.current().run_sync(run, timeout=900)
    finally:
        proc.terminate()
    frames = [s.resize((960, 600), Image.LANCZOS)
              .quantize(colors=128, method=Image.MEDIANCUT, dither=Image.Dither.NONE)
              for s in shots]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(a.out, save_all=True, append_images=frames[1:], loop=0, optimize=True,
                   duration=[sec * 1000 for _, sec, _ in FRAMES])
    print(f"wrote {a.out} ({sum(sec for _, sec, _ in FRAMES)} s)")


if __name__ == "__main__":
    main()
