"""Errors that are safe to show to a user. Anything else becomes a generic 500."""


class AppError(Exception):
    status = 400
    code = "bad_request"

    def __init__(self, message: str, *, code: str | None = None, status: int | None = None):
        super().__init__(message)
        self.message = message
        self.code = code or self.code
        self.status = status or self.status


class NotFound(AppError):
    status = 404
    code = "not_found"


class Unprocessable(AppError):
    status = 422
    code = "unprocessable"
