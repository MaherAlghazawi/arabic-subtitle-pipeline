"""Privacy mode: block every network connection that does not go to this machine.

Used by ``--local``: transcription and alignment must load models from the local
cache, and translation may only reach a local Ollama server. Any other connection
attempt raises :class:`NetworkBlocked` instead of leaving the machine.
"""

from __future__ import annotations

import ipaddress
import os
import socket
from collections.abc import Iterator
from contextlib import contextmanager

OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
}


class NetworkBlocked(ConnectionError):
    pass


def _is_loopback(host: str) -> bool:
    if host in ("localhost", "localhost.localdomain"):
        return True
    try:
        return ipaddress.ip_address(host.split("%")[0]).is_loopback
    except ValueError:
        return False


def is_local_url(url: str) -> bool:
    from urllib.parse import urlparse

    host = urlparse(url if "://" in url else f"http://{url}").hostname or ""
    return _is_loopback(host)


@contextmanager
def network_guard() -> Iterator[None]:
    """Allow only loopback connections and set Hugging Face offline variables."""
    orig_connect = socket.socket.connect
    orig_connect_ex = socket.socket.connect_ex
    orig_getaddrinfo = socket.getaddrinfo
    orig_create = socket.create_connection

    def check(address) -> None:
        if isinstance(address, tuple) and address:
            host = str(address[0])
            if not _is_loopback(host):
                raise NetworkBlocked(f"privacy mode blocked a connection to {host}")

    def connect(self, address):
        if self.family in (socket.AF_INET, socket.AF_INET6):
            check(address)
        return orig_connect(self, address)

    def connect_ex(self, address):
        if self.family in (socket.AF_INET, socket.AF_INET6):
            check(address)
        return orig_connect_ex(self, address)

    def getaddrinfo(host, *args, **kwargs):
        if host is not None and not _is_loopback(str(host)):
            raise NetworkBlocked(f"privacy mode blocked a DNS lookup for {host}")
        return orig_getaddrinfo(host, *args, **kwargs)

    def create_connection(address, *args, **kwargs):
        check(address)
        return orig_create(address, *args, **kwargs)

    saved_env = {k: os.environ.get(k) for k in OFFLINE_ENV}
    os.environ.update(OFFLINE_ENV)
    socket.socket.connect = connect  # type: ignore[method-assign]
    socket.socket.connect_ex = connect_ex  # type: ignore[method-assign]
    socket.getaddrinfo = getaddrinfo  # type: ignore[assignment]
    socket.create_connection = create_connection  # type: ignore[assignment]
    try:
        yield
    finally:
        socket.socket.connect = orig_connect  # type: ignore[method-assign]
        socket.socket.connect_ex = orig_connect_ex  # type: ignore[method-assign]
        socket.getaddrinfo = orig_getaddrinfo  # type: ignore[assignment]
        socket.create_connection = orig_create  # type: ignore[assignment]
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
