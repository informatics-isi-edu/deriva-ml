"""Ground-state catalogs for integration tests, built fresh every session.

Two named ground states:

* ``empty``: the deriva-ml schema plus the ``test-schema`` domain schema, with
  the unknown-provenance sentinels and system vocabulary terms. This is what
  ``create_ml_catalog`` + ``create_domain_schema`` produce.
* ``demo``: ``empty`` plus the demo subjects and images, the demo features,
  and the nested demo datasets with versions (``deriva_ml.demo_catalog``).

:class:`GroundStates` builds each state through the public API the first time
a test asks for it. With the template backend it freezes the result into a
session-private Postgres template and hands every test its own copy; without
it, every lease is built from scratch. See ``tests/integration/server.py``.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from urllib.parse import quote as urlquote

from deriva.core import ErmrestCatalog

from deriva_ml import DerivaML
from deriva_ml.core.definitions import MLVocab
from deriva_ml.demo_catalog import (
    DatasetDescription,
    create_demo_datasets,
    create_demo_features,
    create_domain_schema,
    populate_demo_catalog,
)
from deriva_ml.execution import ExecutionConfiguration
from deriva_ml.schema import create_ml_catalog

from .server import DerivaTestServer

logger = logging.getLogger(__name__)

DOMAIN_SCHEMA = "test-schema"
PROJECT_NAME = "ml-test"
STATES = ("empty", "demo")


def make_ml(hostname: str, catalog_id: str, working_dir: Path) -> DerivaML:
    """Return a ``DerivaML`` for a test catalog, with all local state under ``working_dir``.

    Args:
        hostname: Test server host.
        catalog_id: Catalog id.
        working_dir: Per-test (or per-module) directory; the cache lives in
            ``working_dir / "cache"``.

    Returns:
        A connected ``DerivaML`` instance.

    Example:
        >>> ml = make_ml("localhost", "42", tmp_path)  # doctest: +SKIP
    """
    return DerivaML(hostname, catalog_id, default_schema=DOMAIN_SCHEMA, working_dir=working_dir, use_minid=False)


def rebind_description(description: DatasetDescription, ml: DerivaML) -> DatasetDescription:
    """Return ``description`` with every ``Dataset`` re-looked-up through ``ml``.

    A template copy has the same RIDs as the catalog the description was
    built against, so the tree is re-pointed at the lease's catalog by RID.

    Args:
        description: Dataset tree returned by ``create_demo_datasets``.
        ml: ``DerivaML`` bound to the lease's catalog.

    Returns:
        A copy of the tree whose ``dataset`` fields belong to ``ml``.
    """
    members = {
        name: [rebind_description(child, ml) for child in value] if isinstance(value, list) else value
        for name, value in description.members.items()
    }
    dataset = ml.lookup_dataset(description.dataset.dataset_rid) if description.dataset else None
    return description.model_copy(update={"dataset": dataset, "members": members})


@dataclass
class CatalogLease:
    """One test's (or one module's) private catalog.

    Attributes:
        hostname: Test server host.
        catalog_id: The catalog id.
        ml: ``DerivaML`` bound to the catalog, local state under the lease's
            working directory.
        state: Ground state the catalog was copied from.
        _description: The ``demo`` dataset tree as built (RIDs only matter).
    """

    hostname: str
    catalog_id: str
    ml: DerivaML
    state: str
    _description: DatasetDescription | None = field(default=None, repr=False)

    @cached_property
    def dataset_description(self) -> DatasetDescription:
        """The demo dataset hierarchy, bound to this lease's catalog.

        Raises:
            AttributeError: For leases of a state without datasets (``empty``).
        """
        if self._description is None:
            raise AttributeError(f"a {self.state!r} catalog has no demo datasets")
        return rebind_description(self._description, self.ml)

    def snaptime(self) -> str:
        """Return the catalog's current snaptime (changes on any data or model write)."""
        return self.ml.catalog.get("/").json()["snaptime"]


@dataclass
class _Template:
    """A frozen ground state (template backend)."""

    database: str
    source_catalog_id: str
    description: DatasetDescription | None


class GroundStates:
    """Builds ground states lazily and leases catalogs from them.

    Args:
        server: The session's test server.
        workdir: Session scratch directory for builds.
    """

    def __init__(self, server: DerivaTestServer, workdir: Path):
        self.server = server
        self.workdir = workdir
        self._templates: dict[str, _Template] = {}
        self.build_seconds: dict[str, float] = {}

    # -- building -------------------------------------------------------------

    def _build_empty(self) -> ErmrestCatalog:
        catalog = create_ml_catalog(self.server.hostname, project_name=PROJECT_NAME)
        self.server.adopt_catalog(catalog)
        create_domain_schema(catalog, DOMAIN_SCHEMA)
        return catalog

    def _populate_demo(self, ml: DerivaML) -> DatasetDescription:
        """Add the demo data, features and datasets to an ``empty`` catalog."""
        ml.add_term(MLVocab.workflow_type, "Test Workflow", description="Workflow type for testing")
        steps = (("Test Population", populate_demo_catalog), ("Feature Creation", create_demo_features))
        for name, step in steps:
            workflow = ml.create_workflow(name=name, workflow_type="Test Workflow")
            execution = ml.create_execution(workflow=workflow, configuration=ExecutionConfiguration())
            with execution.execute() as exe:
                step(exe)
            execution.commit_output_assets()
        workflow = ml.create_workflow(name="Dataset Creation", workflow_type="Test Workflow")
        execution = ml.create_execution(workflow=workflow, configuration=ExecutionConfiguration())
        with execution.execute() as exe:
            description = create_demo_datasets(exe)
        execution.commit_output_assets()
        return description

    def _build(self, state: str) -> tuple[ErmrestCatalog, DatasetDescription | None]:
        """Build ``state`` from scratch through the API (no templates involved)."""
        catalog = self._build_empty()
        if state == "empty":
            return catalog, None
        ml = make_ml(self.server.hostname, str(catalog.catalog_id), self.workdir / f"build-{catalog.catalog_id}")
        return catalog, self._populate_demo(ml)

    def _template(self, state: str) -> _Template:
        """Return the frozen template for ``state``, building it on first use."""
        if state in self._templates:
            return self._templates[state]
        start = time.perf_counter()
        if state == "demo":
            # Start from a copy of the empty template instead of a second
            # create_ml_catalog (saves the ~13 s catalog creation).
            base = self.lease("empty", self.workdir / "build-demo")
            description = self._populate_demo(base.ml)
            source_id = base.catalog_id
        else:
            catalog, description = self._build(state)
            source_id = str(catalog.catalog_id)
        database = self.server.freeze_template(source_id, state)
        self.server.delete_catalog(source_id)
        self.build_seconds[state] = time.perf_counter() - start
        logger.info("built %s ground state in %.1f s", state, self.build_seconds[state])
        self._templates[state] = _Template(database, source_id, description)
        return self._templates[state]

    # -- leasing --------------------------------------------------------------

    def lease(self, state: str, working_dir: Path) -> CatalogLease:
        """Return a new private catalog in ``state``.

        Args:
            state: ``"empty"`` or ``"demo"``.
            working_dir: Directory for the lease's ``DerivaML`` local state.

        Returns:
            The lease. Release it with :meth:`release`.

        Raises:
            ValueError: For an unknown state.
        """
        if state not in STATES:
            raise ValueError(f"unknown ground state {state!r}; expected one of {STATES}")
        if self.server.backend == "build":
            catalog, description = self._build(state)
            cid = str(catalog.catalog_id)
        else:
            template = self._template(state)
            catalog = self.server.catalog_from_template(template.database)
            cid = str(catalog.catalog_id)
            _retarget_catalog_annotations(catalog, template.source_catalog_id, cid)
            description = template.description
        ml = make_ml(self.server.hostname, cid, working_dir)
        return CatalogLease(self.server.hostname, cid, ml, state, description)

    def release(self, lease: CatalogLease) -> None:
        """Delete a lease's catalog."""
        self.server.delete_catalog(lease.catalog_id)

    def close(self) -> None:
        """Drop this session's templates."""
        for template in self._templates.values():
            self.server.drop_template(template.database)
        self._templates.clear()


def _retarget_catalog_annotations(catalog: ErmrestCatalog, old_id: str, new_id: str) -> None:
    """Point catalog-level Chaise links (``#<id>/...``) at the copy's own id.

    ``create_ml_catalog`` writes the catalog id into the navbar URLs of the
    catalog-level ``chaise_config`` annotation, so a template copy would link
    to the template's source catalog. Everything else in the copy is exact.

    Args:
        catalog: The new catalog (a template copy).
        old_id: Id of the catalog the template was built from.
        new_id: Id of ``catalog``.
    """
    old, new = f"#{old_id}/", f"#{new_id}/"
    for tag, value in catalog.get("/annotation").json().items():
        text = json.dumps(value)
        if old in text:
            catalog.put(f"/annotation/{urlquote(tag, safe='')}", json=json.loads(text.replace(old, new)))
