"""Web demo: the HTTP API works, and a missing model disables only its own panel."""
import io
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest
from PIL import Image

from src import cli
from src.app.server import Demo, make_handler, png_data_url


def demo_without_models():
    demo = Demo.__new__(Demo)  # skip loading checkpoints
    demo.device, demo.lock = "cpu", threading.Lock()
    demo.status = {task: {"ready": False, "message": f"no {task} checkpoint"}
                   for task in ("classification", "colorization", "captioning")}
    demo.classifier = demo.colorizer = demo.captioner = None
    return demo


@pytest.fixture
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(demo_without_models()))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def request(url, data=None):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=data, method="POST" if data else "GET")) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def png_bytes():
    buffer = io.BytesIO()
    Image.new("RGB", (32, 24), (120, 90, 60)).save(buffer, "PNG")
    return buffer.getvalue()


def test_page_and_status(server):
    status, body = request(server + "/")
    assert status == 200 and b"From Pixels to Language" in body
    status, body = request(server + "/api/status")
    payload = json.loads(body)
    assert status == 200 and payload["device"] == "cpu"
    assert set(payload["tasks"]) == {"classification", "colorization", "captioning"}


def test_analyze_reports_each_missing_model_separately(server):
    status, body = request(server + "/api/analyze?auto_crop=1", png_bytes())
    result = json.loads(body)
    assert status == 200
    for task in ("classification", "colorization", "captioning"):
        assert result[task] == {"error": f"no {task} checkpoint"}
    assert result["timings"] == {}


def test_bad_uploads_are_rejected(server):
    status, body = request(server + "/api/analyze", b"not an image")
    assert status == 400 and "readable image" in json.loads(body)["error"]
    assert request(server + "/api/nothing", b"x")[0] == 404
    assert request(server + "/missing")[0] == 404


def test_png_data_url_round_trip():
    url = png_data_url(Image.new("RGB", (4, 4)))
    assert url.startswith("data:image/png;base64,")


def test_cli_routes_app_to_the_server(capsys):
    route, _ = cli.main(["app", "--dry-run"])
    assert route.module == "src.app.server"
