"""Local web interface. Serve only the UI bundle and fixed catalog assets."""
import base64
import io
import json
from pathlib import Path
import threading

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

from .inference import CHINESE_LABELS, CLASS_NAMES_38

HERE = Path(__file__).resolve().parent
LIMIT = 12 * 1024 * 1024


def _png(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", compress_level=2)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def create_site(models, crops, diagnose):
    site = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    lock = threading.Lock()
    names = {raw: zh for zh, raw in crops.items()}
    info = json.loads((HERE / "guide.json").read_text(encoding="utf-8"))
    items = [dict(name=CHINESE_LABELS[key], crop=names[key.split("___")[0]], **info[key])
             for key in CLASS_NAMES_38]

    @site.get("/api/library")
    def library():
        return dict(items=items, models=list(models), crops=list(crops))

    @site.post("/api/diagnose")
    def predict(image: UploadFile = File(...), crop: str = Form(...), model: str = Form(...)):
        if model not in models or crop not in ("自动识别", *crops):
            raise HTTPException(400, "请重新选择作物或模型。")
        data = image.file.read(LIMIT + 1)
        if len(data) > LIMIT:
            raise HTTPException(413, "照片不能超过 12 MB，请调整大小再试。")
        try:
            with Image.open(io.BytesIO(data), formats=["JPEG", "PNG", "WEBP"]) as source:
                if source.width * source.height > 32000000:
                    raise HTTPException(413, "图片分辨率过高，请使用 3200 万像素以内的照片。")
                rgb = ImageOps.exif_transpose(source).convert("RGB")
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise HTTPException(400, "无法读取图片，请换用 JPG、PNG 或 WebP 照片。") from exc

        with lock:
            scores, message, original, heat, _, state, *_ = diagnose(rgb, model, crop, 55)
        maps = None
        if state is not None:
            _, patch, (x, y) = state
            maps = dict(original=_png(original), heat=_png(heat),
                        box=[x, y, patch.width, patch.height])
        return dict(scores=scores or {}, message=message.replace("**", ""), maps=maps)

    site.mount("/", StaticFiles(directory=HERE / "web", html=True), name="ui")
    return site


def serve(models, crops, diagnose, port, lan, browser):
    import uvicorn
    import webbrowser

    site = create_site(models, crops, diagnose)
    local = f"http://127.0.0.1:{port}"

    class LocalServer(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets)
            if self.started and browser:
                webbrowser.open(local)

    print(f"叶鉴 · 本机打开 {local}", flush=True)
    server = LocalServer(uvicorn.Config(site, host="0.0.0.0" if lan else "127.0.0.1", port=port))
    server.run()
