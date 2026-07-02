"""FastAPI application for the NYC 311 intake UI."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.routers import articles, search, tickets


app = FastAPI(
    title="NYC 311 Service Intake API",
    description="Turn a resident's plain-language complaint into the right NYC agency and a filed service ticket.",
    version="0.1.0",
)

# In dev the Vite server runs on :5173; in prod same origin. Allow both.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request, exc):  # noqa: ANN001 - FastAPI signature
    return JSONResponse(
        status_code=500,
        content={
            "detail": f"Something went wrong: {exc.__class__.__name__}.",
            "what_to_do": "Try again. If it keeps failing, the service may be temporarily down.",
        },
    )


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


app.include_router(articles.router)
app.include_router(search.router)
app.include_router(tickets.router)