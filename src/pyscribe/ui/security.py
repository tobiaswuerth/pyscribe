# - Only requests addressed to this computer: a web page elsewhere could otherwise reach the server
#   through DNS rebinding (its own host name pointing at 127.0.0.1) and read or delete recordings.
# - Images only from the app itself: summaries and transcripts are rendered as Markdown, and an
#   image link in them would make the page request whatever address it names.
# - Never inside another site's frame: a hidden frame could otherwise click Delete for the user.

from collections.abc import Callable

from starlette.applications import Starlette
from starlette.datastructures import MutableHeaders
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from pyscribe.ui.playback import Answer

LOCAL_HOSTS = ("127.0.0.1", "localhost")
CONTENT_SECURITY_POLICY = "img-src 'self' data: blob:; frame-ancestors 'none'"


class ContentSecurityPolicy:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def send_with_policy(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)["Content-Security-Policy"] = CONTENT_SECURITY_POLICY
            await send(message)

        await self.app(scope, receive, send_with_policy)


def protect(app: Starlette) -> None:
    app.add_middleware(ContentSecurityPolicy)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(LOCAL_HOSTS))


type Endpoint = Callable[[str, Request], Response]


def endpoint(answer: Answer) -> Endpoint:
    def respond(run_id: str, request: Request) -> Response:
        reply = answer(run_id, request.headers.get("range"))
        return Response(reply.body, status_code=reply.status, headers=reply.headers)

    return respond
