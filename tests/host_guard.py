"""Keep the test suite standalone: tests may only talk to a local Deriva server.

The integration tests create and delete catalogs, so pointing them at a shared
server (for example a ``DERIVA_HOST`` exported for other work) would be
destructive. This module defines the only hosts a test run may use: the local
deriva-docker stack and other loopback or reserved local names. There is
deliberately no override; a non-local test server is out of scope.
"""

from __future__ import annotations

ALLOWED_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
"""Exact host names a test run may contact."""

ALLOWED_SUFFIXES = (".localhost", ".test")
"""Reserved local-only DNS suffixes (RFC 6761) a test run may contact."""


class HostNotAllowedError(ValueError):
    """Raised when a test run is configured to contact a non-local host."""


def normalize_host(host: str) -> str:
    """Reduce a host setting to a bare, lower-case host name.

    Strips a URL scheme, path, and port so ``https://LocalHost:8443/x`` and
    ``localhost`` compare equal. Bracketed IPv6 literals are unwrapped.

    Args:
        host: A host name, ``host:port``, or URL.

    Returns:
        The bare host name, lower-cased.

    Example:
        >>> normalize_host("https://LocalHost:8443/ermrest")
        'localhost'
        >>> normalize_host("[::1]:443")
        '::1'
    """
    h = host.strip().lower()
    if "://" in h:
        h = h.split("://", 1)[1]
    h = h.split("/", 1)[0]
    if h.startswith("["):
        return h[1 : h.index("]")]
    if h.count(":") == 1:
        h = h.split(":", 1)[0]
    return h


def is_allowed_test_host(host: str) -> bool:
    """Return True if ``host`` is a local host the test suite may contact.

    Args:
        host: A host name, ``host:port``, or URL.

    Returns:
        True for ``localhost``, loopback addresses, and names under the
        reserved ``.localhost`` / ``.test`` suffixes; False otherwise.

    Example:
        >>> is_allowed_test_host("localhost")
        True
        >>> is_allowed_test_host("dev.eye-ai.org")
        False
    """
    h = normalize_host(host)
    return h in ALLOWED_HOSTS or (h.endswith(ALLOWED_SUFFIXES) and h not in ALLOWED_SUFFIXES)


def check_test_host(host: str) -> str:
    """Validate the configured test host and return its normalized name.

    Args:
        host: The value of ``DERIVA_HOST`` (or the default ``localhost``).

    Returns:
        The normalized host name.

    Raises:
        HostNotAllowedError: If ``host`` is not a local host.

    Example:
        >>> check_test_host("localhost:443")
        'localhost'
        >>> check_test_host("www.eye-ai.org")
        Traceback (most recent call last):
        ...
        host_guard.HostNotAllowedError: ...
    """
    if not is_allowed_test_host(host):
        raise HostNotAllowedError(
            f"Refusing to run tests against {host!r}: the deriva-ml test suite only talks to a "
            f"local Deriva server ({', '.join(sorted(ALLOWED_HOSTS))}, or *{', *'.join(ALLOWED_SUFFIXES)}). "
            "Unset DERIVA_HOST or point it at your local deriva-docker stack."
        )
    return normalize_host(host)
