from pathlib import Path
from contextlib import asynccontextmanager
import os
import sys
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Support both `uvicorn server.app:app` from /workspace and `uvicorn app:app`
# from /workspace/server. Uvicorn's reload subprocess otherwise cannot resolve
# the top-level `server` package in the latter case.
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from server.api.rest import router as rest_router
from server.api.websocket import router as websocket_router
from server.api.invoice_websocket import router as invoice_websocket_router
from server.routes.models import router as models_router
from server.routes.invoices import router as invoices_router
from server.routes.gpu import router as gpu_router
from server.api.gpu_websocket import router as gpu_websocket_router
from server.api.invoice_job_websocket import router as invoice_job_websocket_router

logger = logging.getLogger(__name__)
from server.api.socketio import InvoiceSocketIO
import socketio


class RESTCORSMiddleware(CORSMiddleware):
    async def __call__(self, scope, receive, send):
        # Socket.IO provides its own CORS handling, including polling requests.
        path = scope.get("path", "")
        if path == "/socket.io" or path.startswith("/socket.io/"):
            await self.app(scope, receive, send)
        else:
            await super().__call__(scope, receive, send)


def create_app() -> FastAPI:
    transport = InvoiceSocketIO()

    @asynccontextmanager
    async def lifespan(app):
        database_connection = None
        try:
            if os.getenv("INVOICE_DB_ENABLED", "true").lower() in {"true", "1", "yes"}:
                from storage.db import connect, initialize_schema

                database_connection = connect()
                initialize_schema(database_connection)
                app.state.postgres = database_connection
                logger.info("PostgreSQL startup check completed; database-aware invoice flow is enabled")
            else:
                logger.info("Database-aware invoice flow is disabled by INVOICE_DB_ENABLED")
            yield
        finally:
            if database_connection is not None:
                database_connection.close()
            await transport.close()

    app = FastAPI(title="Invoice OCR API", version="1.0.0", lifespan=lifespan)
    app.add_middleware(
        RESTCORSMiddleware,
        allow_origins=["https://dev.admin.logistx.us"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.socketio = transport
    app.include_router(rest_router, prefix="/api/v1")
    app.include_router(models_router, prefix="/api/v1")
    app.include_router(invoices_router, prefix="/api/v1")
    app.include_router(gpu_router, prefix="/api/v1")
    app.include_router(websocket_router, prefix="/ws")
    app.include_router(invoice_websocket_router, prefix="/ws")
    app.include_router(gpu_websocket_router, prefix="/ws")
    app.include_router(invoice_job_websocket_router, prefix="/ws")
    app.mount("/socket.io", socketio.ASGIApp(transport.sio, socketio_path=None))
    return app


app = create_app()
