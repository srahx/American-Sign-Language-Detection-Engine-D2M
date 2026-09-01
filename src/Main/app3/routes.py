from pathlib import Path

from fastapi import APIRouter, Request, status
from fastapi.responses import RedirectResponse, StreamingResponse, JSONResponse
from fastapi.templating import Jinja2Templates

# Same-package import — detection.py lives next to routes.py in app3/.
from .detection import engine

router = APIRouter()

templates = Jinja2Templates(directory=str(Path(__file__).resolve().parent / "templates"))


@router.get("/")
def home(request: Request):
    if not request.session.get("is_verified"):
        return RedirectResponse(url="/app2/login", status_code=status.HTTP_303_SEE_OTHER)
    return templates.TemplateResponse("home3.html", {"request": request})


@router.get("/video_feed")
def video_feed(request: Request):
    """MJPEG stream consumed by the <img> tag on the dashboard."""
    if not request.session.get("is_verified"):
        return RedirectResponse(url="/app2/login", status_code=status.HTTP_303_SEE_OTHER)
    return StreamingResponse(
        engine.frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@router.get("/logs")
def logs(request: Request):
    """Polled by the sidebar every second to render the live detection log."""
    if not request.session.get("is_verified"):
        return JSONResponse({"logs": [], "running": False}, status_code=status.HTTP_401_UNAUTHORIZED)
    return JSONResponse({"logs": engine.get_logs(), "running": engine.running})


@router.post("/stop")
def stop_camera(request: Request):
    """Releases the camera/model so it can be reopened cleanly later."""
    if not request.session.get("is_verified"):
        return JSONResponse({"ok": False}, status_code=status.HTTP_401_UNAUTHORIZED)
    engine.stop()
    return JSONResponse({"ok": True})