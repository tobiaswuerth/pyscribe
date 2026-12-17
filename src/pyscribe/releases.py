"""The newest release of PyScribe on PyPI: its version number alone is asked for."""

import logging

import httpx2

PYPI_URL = "https://pypi.org/pypi/pyscribe-app/json"
TIMEOUT = httpx2.Timeout(5.0)
logger = logging.getLogger(__name__)


def newest_version(client: httpx2.Client | None = None) -> str | None:
    try:
        with client or httpx2.Client(timeout=TIMEOUT) as asking:
            response = asking.get(PYPI_URL)
            response.raise_for_status()
            answer: object = response.json()
    except (httpx2.HTTPError, ValueError) as error:
        logger.info("PyPI did not say which version is newest: %s", error)
        return None
    info = answer.get("info") if isinstance(answer, dict) else None
    version = info.get("version") if isinstance(info, dict) else None
    return version if isinstance(version, str) else None
