"""Application factory."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from .api import analyst, datasets, experiments, system
from .config import get_settings
from .db import init_db
from .errors import AppError
from .services.jobs import recover_interrupted

log = logging.getLogger("datapulse")


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    recover_interrupted()
    yield


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status)


def create_app() -> FastAPI:
    s = get_settings()
    app = FastAPI(
        title="DataPulse API",
        version="1.0.0",
        lifespan=lifespan,
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in s.cors_origins.split(",") if o.strip()],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["Content-Type"],
    )

    @app.middleware("http")
    async def headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        response.headers["X-Frame-Options"] = "DENY"
        return response

    @app.exception_handler(AppError)
    async def known(_: Request, exc: AppError):
        return _error(exc.status, exc.code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def invalid(_: Request, exc: RequestValidationError):
        e = exc.errors()[0]
        where = ".".join(str(p) for p in e["loc"][1:])
        return _error(422, "invalid_request", f"{where}: {e['msg']}" if where else e["msg"])

    @app.exception_handler(Exception)
    async def unknown(_: Request, exc: Exception):
        log.exception("unhandled error", exc_info=exc)
        return _error(500, "internal", "Something went wrong on the server. Try again.")

    for r in (system.router, datasets.router, experiments.router, analyst.router):
        app.include_router(r, prefix="/api")

    if s.static_dir and s.static_dir.is_dir():
        root = s.static_dir.resolve()

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            if path.startswith("api/"):
                return _error(404, "not_found", "No such endpoint.")
            target = (root / path).resolve()
            if path and target.is_file() and target.is_relative_to(root):
                cache = "public, max-age=31536000, immutable" if path.startswith("assets/") else "no-cache"
                return FileResponse(target, headers={"Cache-Control": cache})
            return FileResponse(root / "index.html", headers={"Cache-Control": "no-cache"})

    return app


app = create_app()
