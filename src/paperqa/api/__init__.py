"""FastAPI service exposing the PaperQA biomedical retrieval pipeline."""

from .app import app, create_app

__all__ = ["app", "create_app"]
