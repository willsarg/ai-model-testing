"""Shared fixtures + an autouse offline guard.

The whole suite is offline by design. This makes that structural: if a test ever
triggers a real outbound connection (e.g. a live model call slipping past a
missing mock), it fails loudly instead of silently hitting the network. Only
``connect``/``connect_ex`` are blocked -- socket *creation* and ``socketpair``
(used by multiprocessing) stay intact, so the spawn-subprocess timeout still works.
"""

import socket

import pytest


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    def _blocked(self, address, *args, **kwargs):
        raise RuntimeError(f"Network access blocked in tests (attempted connect to {address!r})")

    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", _blocked)


@pytest.fixture()
def tmp_db(tmp_path):
    """A fresh SQLite DB path under a temp dir (nothing created yet)."""
    return tmp_path / "test-results.sqlite"
