"""FastAPI application entry point."""

import logging
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starsessions import InMemoryStore, SessionMiddleware

from .api import register_error_handlers, router
from .config import get_settings
from .web import router as web_router

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)

# Get settings
settings = get_settings()

# Create FastAPI app
app = FastAPI(
    title="Research Agent API",
    description="API for fetching, ranking, and synthesizing research papers",
    version="1.0.0",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

# Add session middleware for web frontend
# Using InMemoryStore to avoid 4KB cookie size limit (papers data is too large for cookies)
app.add_middleware(
    SessionMiddleware,
    store=InMemoryStore(),
    cookie_https_only=settings.cookie_secure,
    cookie_name="research_session",
    lifetime=86400,  # 24 hours
)

# Mount static files for web frontend
static_dir = Path(__file__).parent / "web" / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# Register error handlers
register_error_handlers(app)

# Include API router (already has /api prefix)
app.include_router(router)

# Include web router (page routes)
app.include_router(web_router)


@app.on_event("startup")
async def startup_event():
    """Run on application startup."""
    logger.info("Starting Research Agent...")
    logger.info(f"Embeddings model: {settings.embeddings_model}")
    logger.info(f"Database path: {settings.database_path}")
    logger.info(f"Vector store path: {settings.chroma_path}")
    logger.info("Web frontend available at http://localhost:8000/")
    logger.info("API docs available at http://localhost:8000/api/docs")


@app.on_event("shutdown")
async def shutdown_event():
    """Run on application shutdown."""
    logger.info("Shutting down Research Agent API...")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "research_agent.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
