"""Custom domain exceptions and FastAPI exception handlers."""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


class LoomaError(Exception):
    def __init__(self, message: str, status_code: int = 400):
        self.message = message
        self.status_code = status_code
        super().__init__(message)


class PaperNotFoundError(LoomaError):
    def __init__(self, paper_id: str):
        super().__init__(f"Research paper '{paper_id}' was not found.", status_code=404)


class InvalidUploadError(LoomaError):
    def __init__(self, message: str):
        super().__init__(message, status_code=400)


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(LoomaError)
    async def looma_error_handler(request: Request, exc: LoomaError):
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.message, "error_type": exc.__class__.__name__},
        )
