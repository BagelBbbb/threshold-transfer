import socket

import pytest
from pytest_socket import SocketBlockedError

from ttransfer.api import UrllibTransport


def test_sockets_are_blocked():
    with pytest.raises(SocketBlockedError):
        socket.socket(socket.AF_INET, socket.SOCK_STREAM)


def test_real_transport_cannot_reach_network(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key-000000")
    with pytest.raises(SocketBlockedError):
        UrllibTransport("https://api.openai.com/v1", 5).get("/models/gpt-4o-mini-2024-07-18")
