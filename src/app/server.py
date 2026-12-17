"""
Local web demo of the whole system: upload a bird photo and see the species (with Grad-CAM),
the colorized version of its grayscale image and a generated caption.

    python -m src.cli app                 # or: python -m src.app
    python -m src.app --port 8000 --no-browser

It reuses the project's own predictors (src.inference, src.evaluation.final_colorization,
src.visualization.gradcam) and needs only the Python standard library to serve the page.
A task whose checkpoint is missing is reported on the page instead of stopping the app.
"""

import argparse
import base64
import io
import json
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch
from PIL import Image, ImageOps

from src.inference.captioner import Captioner
from src.inference.classifier import DEFAULT_CHECKPOINT, Classifier
from src.visualization.gradcam import GradCAM, overlay_heatmap
from src.visualization.gradcam_report import cams_for, to_display

PAGE = Path(__file__).with_name("index.html")
CAPTIONER = "checkpoints/captioning/transformer_resnet18/best_model.pt"
MAX_UPLOAD = 15 * 1024 * 1024


def png_data_url(image) -> str:
    """PIL image or HWC uint8/float array -> data:image/png;base64,..."""
    if not isinstance(image, Image.Image):
        array = np.asarray(image)
        if array.dtype != np.uint8:
            array = (np.clip(array, 0, 1) * 255).round().astype(np.uint8)
        image = Image.fromarray(array)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


class Colorizer:
    """The final colorization system: 0.6 x regression U-Net (flip-averaged) + 0.4 x colour-bin U-Net."""

    def __init__(self, device):
        from src.data.colorization_transforms import get_colorization_transforms
        from src.evaluation.final_colorization import BINS, REG, load_model
        from src.models.colorization import ResNet18UNet
        from src.models.colorization_bins import ResNet18ColorBinUNet

        missing = [str(p) for p in (REG, BINS) if not Path(p).is_file()]
        if missing:
            raise FileNotFoundError("missing checkpoint: " + ", ".join(missing))
        self.device = device
        self.reg, _, _ = load_model(ResNet18UNet, REG, device)
        self.bins, _, _ = load_model(ResNet18ColorBinUNet, BINS, device)
        self.transform = get_colorization_transforms(256, is_training=False)

    @torch.inference_mode()
    def __call__(self, image: Image.Image):
        from src.data.color_space import rgb_to_normalized_lab
        from src.evaluation.final_colorization import colorize, grayscale

        rgb = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        light, _ = rgb_to_normalized_lab(rgb)
        gray = grayscale(light)[0].permute(1, 2, 0).cpu().numpy()
        color = colorize(self.reg, self.bins, light)[0].permute(1, 2, 0).cpu().numpy()
        return gray, color


class Demo:
    """Loads every model once; a lock keeps one request on the GPU at a time."""

    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.lock = threading.Lock()
        self.status = {}
        self.classifier = self._load("classification", lambda: Classifier(DEFAULT_CHECKPOINT, self.device))
        self.captioner = self._load("captioning", lambda: Captioner.from_checkpoint(CAPTIONER, self.device))
        self.colorizer = self._load("colorization", lambda: Colorizer(self.device))

    def _load(self, task, factory):
        start = time.perf_counter()
        try:
            model = factory()
            self.status[task] = {"ready": True, "message": f"loaded in {time.perf_counter() - start:.1f} s"}
            print(f"  {task:15s} ready")
            return model
        except Exception as error:  # a missing checkpoint disables one panel, not the app
            self.status[task] = {"ready": False, "message": str(error)}
            print(f"  {task:15s} unavailable: {error}")
            return None

    def _classify(self, image, auto_crop):
        clf = self.classifier
        top5 = clf.predict([image], top_k=5, auto_crop=auto_crop)[0]
        tensor = clf.transform(image)
        label = clf.names.index(top5[0][0])
        with torch.enable_grad(), GradCAM(clf.model, clf.model.encoder.gradcam_layer) as gradcam:
            heatmap = cams_for(gradcam, tensor.to(clf.device), [label])[0]
        overlay = overlay_heatmap(to_display(tensor, clf.model_type), heatmap, alpha=0.45)
        return {"top5": [{"species": name, "probability": p} for name, p in top5],
                "gradcam": png_data_url(overlay)}

    def analyze(self, image: Image.Image, auto_crop=False):
        image = ImageOps.exif_transpose(image).convert("RGB")
        result, timings = {}, {}
        with self.lock:
            for task, model, run in (
                ("classification", self.classifier, lambda: self._classify(image, auto_crop)),
                ("colorization", self.colorizer, lambda: dict(zip(("gray", "color"),
                                                                  map(png_data_url, self.colorizer(image))))),
                ("captioning", self.captioner, lambda: {"caption": self.captioner.caption(image)}),
            ):
                if model is None:
                    result[task] = {"error": self.status[task]["message"]}
                    continue
                start = time.perf_counter()
                try:
                    result[task] = run()
                except Exception as error:
                    result[task] = {"error": f"{type(error).__name__}: {error}"}
                timings[task] = round(time.perf_counter() - start, 2)
        result["timings"] = timings
        return result


def make_handler(demo: Demo):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status, body: bytes, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status, payload):
            self._send(status, json.dumps(payload).encode("utf-8"), "application/json")

        def do_GET(self):
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self._send(HTTPStatus.OK, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/status":
                self._json(HTTPStatus.OK, {"device": demo.device, "tasks": demo.status})
            else:
                self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self):
            url = urlparse(self.path)
            if url.path != "/api/analyze":
                return self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= MAX_UPLOAD:
                return self._json(HTTPStatus.BAD_REQUEST, {"error": "send one image of at most 15 MB"})
            try:
                image = Image.open(io.BytesIO(self.rfile.read(length)))
                image.load()
            except Exception:
                return self._json(HTTPStatus.BAD_REQUEST, {"error": "the file is not a readable image"})
            auto_crop = parse_qs(url.query).get("auto_crop", ["0"])[0] == "1"
            self._json(HTTPStatus.OK, demo.analyze(image, auto_crop=auto_crop))

        def log_message(self, fmt, *args):  # keep the console for model messages
            pass

    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    parser.add_argument("--no-browser", action="store_true", help="do not open the page automatically")
    args = parser.parse_args(argv)

    print("Loading models ...")
    demo = Demo(args.device)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(demo))
    url = f"http://{args.host}:{args.port}/"
    print(f"Demo running at {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
