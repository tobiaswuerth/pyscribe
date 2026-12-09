import uvicorn

from pyscribe.worker.server import Serve, main


def main_without_port_check(argv: list[str], serve: Serve = uvicorn.run) -> None:
    main(argv, check_port=lambda _host, _port: None, serve=serve)
