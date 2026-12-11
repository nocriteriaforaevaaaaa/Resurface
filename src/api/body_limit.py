"""Bound incoming upload requests before Starlette spools multipart attachments."""

from starlette.exceptions import HTTPException
from starlette.responses import PlainTextResponse


class LimitUploadBody:
    def __init__(self, app, limit=101 * 1024 * 1024):
        self.app = app
        self.limit = limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        # The full archive upload endpoint historically accepts up to 500 MiB.
        limit = (
            self.limit if scope["path"].startswith("/social/") else 501 * 1024 * 1024
        )
        raw = dict(scope["headers"]).get(b"content-length")
        if raw and (not raw.isdigit() or len(raw) > 15 or int(raw) > limit):
            return await PlainTextResponse("Upload too large", status_code=413)(
                scope, receive, send
            )
        total = 0

        async def bounded():
            nonlocal total
            message = await receive()
            total += len(message.get("body", b""))
            if total > limit:
                raise HTTPException(413, "Upload too large")
            return message

        await self.app(scope, bounded, send)
