import pytest
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route, WebSocketRoute
from starlette.testclient import TestClient, WebSocketDenialResponse
from starlette.websockets import WebSocket

from pyscribe.ui.security import protect


async def _page(_request: object) -> PlainTextResponse:
    return PlainTextResponse("recordings")


async def _socket(websocket: WebSocket) -> None:
    await websocket.accept()
    await websocket.send_text("hello")
    await websocket.close()


def _client() -> TestClient:
    app = Starlette(routes=[Route("/", _page), WebSocketRoute("/ws", _socket)])
    protect(app)
    return TestClient(app)


def test_requests_for_this_computer_are_served_with_the_image_policy() -> None:
    client = _client()

    for host in ("127.0.0.1:8080", "localhost:8080", "127.0.0.1"):
        response = client.get("/", headers={"Host": host})
        assert response.status_code == 200, host
        assert response.text == "recordings"
        policy = response.headers["Content-Security-Policy"]
        assert "img-src 'self' data: blob:" in policy
        assert "frame-ancestors 'none'" in policy


def test_a_page_reaching_the_server_under_another_name_is_refused() -> None:
    """DNS rebinding: evil.example resolves to 127.0.0.1, but the browser sends its own name."""
    response = _client().get("/", headers={"Host": "evil.example:8080"})

    assert response.status_code == 400
    assert "recordings" not in response.text


def test_websockets_follow_the_same_host_rule() -> None:
    client = _client()

    with client.websocket_connect("/ws", headers={"Host": "127.0.0.1:8080"}) as socket:
        assert socket.receive_text() == "hello"
    with (
        pytest.raises(WebSocketDenialResponse) as refused,
        client.websocket_connect("/ws", headers={"Host": "evil.example"}),
    ):
        pass
    assert refused.value.status_code == 400
