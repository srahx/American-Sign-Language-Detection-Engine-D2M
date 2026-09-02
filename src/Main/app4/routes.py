import time
from pathlib import Path

from fastapi import APIRouter, Request, status
from fastapi.responses import RedirectResponse, StreamingResponse, JSONResponse
from fastapi.templating import Jinja2Templates

from .detection_engine import engine

router = APIRouter()

templates = Jinja2Templates(directory=str(Path(__file__).resolve().parent / "templates"))


@router.get("/")
def index(request: Request):
    if not request.session.get("is_verified"):
        return RedirectResponse(url="/app2/login", status_code=status.HTTP_303_SEE_OTHER)
    engine.start()
    return templates.TemplateResponse("home4.html", {"request": request})


def _mjpeg_generator():
    boundary = b"--frame"
    while True:
        frame = engine.get_jpeg()
        if frame is None:
            time.sleep(0.05)
            continue
        yield (boundary + b"\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
        time.sleep(0.01)


@router.get("/video_feed")
def video_feed(request: Request):
    if not request.session.get("is_verified"):
        return RedirectResponse(url="/app2/login", status_code=status.HTTP_303_SEE_OTHER)
    engine.start()
    return StreamingResponse(
        _mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@router.get("/logs")
def logs(request: Request):
    if not request.session.get("is_verified"):
        return JSONResponse({"logs": [], "running": False}, status_code=status.HTTP_401_UNAUTHORIZED)
    entries, running = engine.get_logs()
    return JSONResponse({"logs": entries, "running": running})


@router.post("/stop")
def stop(request: Request):
    if not request.session.get("is_verified"):
        return JSONResponse({"status": "unauthorized"}, status_code=status.HTTP_401_UNAUTHORIZED)
    engine.stop()
    return JSONResponse({"status": "stopped"})