import uvicorn

from pyscribe.worker.server import Outside, Serve, main

_REAL_OUTSIDE = Outside()


def main_without_port_check(
    argv: list[str], serve: Serve = uvicorn.run, outside: Outside = _REAL_OUTSIDE
) -> None:
    main(argv, check_port=lambda _host, _port: None, serve=serve, outside=outside)
