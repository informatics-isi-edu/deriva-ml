"""Deterministic RID-shaped strings for tests that never reach a catalog.

RIDs are opaque (see CLAUDE.md, "RIDs are opaque: equality only"), so tests
must not hand-write RID literals. Unit tests that need placeholder RIDs for
fakes and mocks generate them here; integration tests take RIDs from the
catalog instead.
"""

from __future__ import annotations


def rid(n: int, prefix: str = "1") -> str:
    """Return a catalog-shaped placeholder RID for ``n``.

    Distinct ``n`` give distinct RIDs, and the same ``n`` always gives the
    same RID, so a test can refer to "row 3" in several places.

    Args:
        n: Non-negative row number.
        prefix: Leading RID segment, for tests that need RIDs from two
            namespaces that must not collide.

    Returns:
        A string such as ``"1-0003"``.

    Example:
        >>> from tests.helpers.rids import rid
        >>> rid(3)
        '1-0003'
        >>> rid(3) == rid(3), rid(3) == rid(4)
        (True, False)
    """
    return f"{prefix}-{n:04X}"
