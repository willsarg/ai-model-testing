"""The suite is meant to be fully offline. A conftest autouse fixture must make
any real outbound socket connect fail loudly, so an accidental live call can't
pass silently."""

import socket

import pytest


def test_outbound_connect_is_blocked():
    with pytest.raises(RuntimeError, match="Network access blocked"):
        socket.socket(socket.AF_INET, socket.SOCK_STREAM).connect(("127.0.0.1", 9))
