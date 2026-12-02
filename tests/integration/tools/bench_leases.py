"""Measure ground-state build time and per-test lease cost on the local test server.

Re-measures the template-copy cost recorded in ADR-0022
(``docs/adr/0022-test-suite-tiers-and-template-catalogs.md``) for the reset backend the fixtures
actually use.

Run from the deriva-ml repo root (a local deriva-docker stack, logged in)::

    DERIVA_ML_ALLOW_DIRTY=true uv run python -m tests.integration.tools.bench_leases --rounds 8
"""

from __future__ import annotations

import argparse
import os
import statistics
import time
from pathlib import Path
from tempfile import mkdtemp

from tests.host_guard import check_test_host
from tests.integration.ground_states import STATES, GroundStates
from tests.integration.server import DerivaTestServer


def main() -> None:
    """Build each ground state, then time ``lease()`` and ``release()`` for it."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rounds", type=int, default=8, help="leases to time per ground state")
    args = parser.parse_args()

    host = os.environ.get("DERIVA_HOST", "localhost")
    check_test_host(host)
    server = DerivaTestServer.connect(host)
    states = GroundStates(server, Path(mkdtemp(prefix="bench-leases-")))
    print(f"host {host}, reset backend {server.backend}")
    try:
        for state in STATES:
            states.release(states.lease(state, Path(mkdtemp())))  # builds the template, untimed
            lease_s, release_s = [], []
            for _ in range(args.rounds):
                t0 = time.perf_counter()
                lease = states.lease(state, Path(mkdtemp()))
                t1 = time.perf_counter()
                states.release(lease)
                lease_s.append(t1 - t0)
                release_s.append(time.perf_counter() - t1)
            print(
                f"{state:6} build {states.build_seconds.get(state, 0.0):5.1f}s  "
                f"lease median {statistics.median(lease_s):.3f}s  release median {statistics.median(release_s):.3f}s"
            )
    finally:
        states.close()
        server.close()


if __name__ == "__main__":
    main()
