import argparse

MAX_PORT = 65535


def port_number(text: str) -> int:
    try:
        port = int(text)
    except ValueError:
        port = 0
    if not 1 <= port <= MAX_PORT:
        msg = f"must be a number from 1 to {MAX_PORT}"
        raise argparse.ArgumentTypeError(msg)
    return port
