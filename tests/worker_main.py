from pyscribe.worker.server import main


def main_without_port_check(argv: list[str]) -> None:
    main(argv, check_port=lambda _host, _port: None)
