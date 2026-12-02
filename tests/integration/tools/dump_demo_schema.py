"""Regenerate the canned demo-catalog schema from the ``demo`` ground state.

Offline tests load ``tests/helpers/schemas/demo-catalog-schema.json`` into a
``deriva.core.ermrest_model.Model`` instead of reaching a server. This tool
builds the ``demo`` ground state on the local test server, reads its
``/schema`` document and writes it there, so the canned copy matches what the
integration tests run against. Rerun it after a change to the deriva-ml schema
or to ``deriva_ml.demo_catalog``.

Run from the deriva-ml repo root (a local deriva-docker stack, logged in)::

    DERIVA_ML_ALLOW_DIRTY=true uv run python -m tests.integration.tools.dump_demo_schema
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import mkdtemp

from tests.host_guard import check_test_host
from tests.integration.ground_states import GroundStates
from tests.integration.server import DerivaTestServer

DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "helpers" / "schemas" / "demo-catalog-schema.json"


def main() -> None:
    """Lease a ``demo`` catalog and write its schema document to the canned file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="where to write the schema JSON")
    args = parser.parse_args()

    host = os.environ.get("DERIVA_HOST", "localhost")
    check_test_host(host)
    server = DerivaTestServer.connect(host)
    states = GroundStates(server, Path(mkdtemp(prefix="dump-demo-schema-")))
    try:
        lease = states.lease("demo", Path(mkdtemp()))
        try:
            schema = lease.ml.catalog.get("/schema").json()
        finally:
            states.release(lease)
    finally:
        states.close()
        server.close()
    # One key per line, sorted, so a regeneration diffs line by line.
    args.output.write_text(json.dumps(schema, indent=1, sort_keys=True) + "\n")
    tables = sum(len(s["tables"]) for s in schema["schemas"].values())
    print(f"wrote {args.output} ({len(schema['schemas'])} schemas, {tables} tables)")


if __name__ == "__main__":
    main()
