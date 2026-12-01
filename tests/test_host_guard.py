"""The test suite may only talk to a local Deriva server (see ``tests/host_guard.py``)."""

import pytest

from tests.host_guard import HostNotAllowedError, check_test_host, is_allowed_test_host


@pytest.mark.parametrize(
    "host",
    [
        "localhost",
        "LOCALHOST",
        "localhost:443",
        "https://localhost/ermrest",
        "127.0.0.1",
        "[::1]:8443",
        "deriva.localhost",
        "my-stack.test",
    ],
)
def test_local_hosts_are_allowed(host: str) -> None:
    """Loopback names and reserved local suffixes pass, in any spelling."""
    assert is_allowed_test_host(host)


@pytest.mark.parametrize(
    "host",
    [
        "dev.eye-ai.org",
        "www.eye-ai.org",
        "https://dev.eye-ai.org/ermrest/catalog/2073",
        "localhost.eye-ai.org",
        "eye-ai.org",
        "www.facebase.org",
        "example.org",
        "localhost.example.com",
        ".localhost",
        ".test",
        "",
    ],
)
def test_non_local_hosts_are_refused(host: str) -> None:
    """Real servers (eye-ai included) and look-alike names are refused."""
    assert not is_allowed_test_host(host)
    with pytest.raises(HostNotAllowedError, match="Refusing to run tests against"):
        check_test_host(host)


def test_session_host_is_local() -> None:
    """The host this test run is configured for passed the guard at startup."""
    import os

    assert is_allowed_test_host(os.environ.get("DERIVA_HOST", "localhost"))
