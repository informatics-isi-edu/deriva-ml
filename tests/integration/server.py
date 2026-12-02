"""The local Deriva test server: login preflight, catalog lifecycle, Postgres templates.

Integration tests get catalogs from the fixtures in
``tests/integration/fixtures.py``; this module is the machinery underneath.

Two reset backends, chosen automatically:

* **template** (the default when the test process can ``docker exec`` into the
  deriva-docker Postgres container): a ground-state catalog is built once per
  session through the public API, frozen into a session-private template
  database, and every lease is a new ERMrest catalog whose database is a
  ``CREATE DATABASE ... TEMPLATE`` copy of it (about 0.7 s, history included).
* **build**: no Postgres access, so every lease is built through the API
  (about 13 s for ``empty``, 22 s for ``demo``).

Nothing persists between sessions: templates are dropped at session end, and
anything a crashed session left behind (catalogs named
:data:`TEST_CATALOG_NAME`, ``dmltest_tpl_*`` databases) is purged at the next
session start once it is older than :data:`STALE_AFTER`. Only those names are
ever dropped; no other catalog or database is touched.

See ADR-0022 (``docs/adr/0022-test-suite-tiers-and-template-catalogs.md``).
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from deriva.core import DerivaServer, ErmrestCatalog, get_credential

logger = logging.getLogger(__name__)

TEST_CATALOG_NAME = "deriva-ml-test"
"""Registry ``name`` of every catalog the test suite creates."""

TEMPLATE_PREFIX = "dmltest_tpl_"
"""Prefix of the session-private template databases."""

STALE_AFTER = timedelta(hours=12)
"""Leftovers from other sessions older than this are purged at session start,
even if their process id has been reused."""

PG_CONTAINER_ENV = "DERIVA_TEST_PG_CONTAINER"
RESET_BACKEND_ENV = "DERIVA_TEST_RESET"

_CATALOG_ID = re.compile(r"^\d+$")
_SESSION_TOKEN = re.compile(r"(\d{14})_(\d+)")
_TEMPLATE_NAME = re.compile(rf"^{TEMPLATE_PREFIX}[a-z]+_(\d{{14}}_\d+)$")
_CATALOG_DESCRIPTION = re.compile(r"^deriva-ml test session (\d{14}_\d+)$")


class TestServerUnavailableError(RuntimeError):
    """The test server is unusable (not logged in, Postgres mismatch, ...)."""


def catalog_db(catalog_id: str) -> str:
    """Return the Postgres database name ERMrest uses for a catalog.

    Args:
        catalog_id: Numeric ERMrest catalog id.

    Returns:
        ``_ermrest_catalog_<id>``.

    Raises:
        ValueError: If ``catalog_id`` is not purely numeric (it is interpolated
            into SQL identifiers, so anything else is refused).

    Example:
        >>> catalog_db("42")
        '_ermrest_catalog_42'
    """
    if not _CATALOG_ID.match(str(catalog_id)):
        raise ValueError(f"not a numeric catalog id: {catalog_id!r}")
    return f"_ermrest_catalog_{catalog_id}"


def template_name(state: str, token: str) -> str:
    """Return the template database name for a ground state in this session.

    Args:
        state: Ground-state name (lower-case letters only), e.g. ``"demo"``.
        token: Session token from :func:`session_token`.

    Returns:
        ``dmltest_tpl_<state>_<token>``.

    Raises:
        ValueError: If the result is not a well-formed template name.

    Example:
        >>> template_name("demo", "20261201120000_42")
        'dmltest_tpl_demo_20261201120000_42'
    """
    name = f"{TEMPLATE_PREFIX}{state}_{token}"
    if not _TEMPLATE_NAME.match(name):
        raise ValueError(f"malformed template name: {name!r}")
    return name


def session_token(now: datetime | None = None, pid: int | None = None) -> str:
    """Return a token that names this session's templates and catalogs: UTC timestamp + PID.

    A later session uses the PID to recognise leftovers of a session that
    exited without cleaning up (Ctrl-C, crash), and the timestamp to expire
    leftovers whose PID has since been reused.

    Args:
        now: Override the clock (tests).
        pid: Override the process id (tests).

    Returns:
        ``YYYYmmddHHMMSS_<pid>``.

    Example:
        >>> session_token(datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc), 42)
        '20261201120000_42'
    """
    now = now or datetime.now(timezone.utc)
    return f"{now:%Y%m%d%H%M%S}_{os.getpid() if pid is None else pid}"


def pid_alive(pid: int) -> bool:
    """Return True if a process with ``pid`` exists on this machine.

    Args:
        pid: Process id.

    Returns:
        False only when no such process exists.

    Example:
        >>> pid_alive(os.getpid())
        True
    """
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def session_is_over(token: str, now: datetime | None = None, alive: Callable[[int], bool] = pid_alive) -> bool:
    """Return True if the test session that issued ``token`` has ended.

    A session is over when its process is gone, or when it is older than
    :data:`STALE_AFTER` (its PID may have been reused since). Test sessions
    run on the machine that hosts the Postgres container (they reach it with
    ``docker exec``), so a PID check is meaningful.

    Args:
        token: A :func:`session_token`.
        now: Override the clock (tests).
        alive: Override the PID check (tests).

    Returns:
        True if the session is over; False for a live session or a string
        that is not a token.

    Example:
        >>> now = datetime(2026, 12, 2, 12, 0, 0, tzinfo=timezone.utc)
        >>> session_is_over("20261202110000_7", now, alive=lambda pid: True)
        False
        >>> session_is_over("20261202110000_7", now, alive=lambda pid: False)
        True
        >>> session_is_over("20261201000000_7", now, alive=lambda pid: True)
        True
        >>> session_is_over("not-a-token", now, alive=lambda pid: False)
        False
    """
    m = _SESSION_TOKEN.fullmatch(token)
    if not m:
        return False
    created = datetime.strptime(m.group(1), "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
    return (now or datetime.now(timezone.utc)) - created > STALE_AFTER or not alive(int(m.group(2)))


def template_is_stale(name: str, now: datetime | None = None, alive: Callable[[int], bool] = pid_alive) -> bool:
    """Return True if ``name`` is a template database left by a session that is over.

    Args:
        name: A database name.
        now: Override the clock (tests).
        alive: Override the PID check (tests).

    Returns:
        True only for well-formed ``dmltest_tpl_*`` names whose session is
        over (see :func:`session_is_over`); False for anything else.

    Example:
        >>> now = datetime(2026, 12, 2, 12, 0, 0, tzinfo=timezone.utc)
        >>> template_is_stale("dmltest_tpl_demo_20261202110000_7", now, alive=lambda pid: False)
        True
        >>> template_is_stale("dmltest_tpl_demo_20261202110000_7", now, alive=lambda pid: True)
        False
        >>> template_is_stale("_ermrest_catalog_1", now, alive=lambda pid: False)
        False
    """
    m = _TEMPLATE_NAME.match(name)
    return bool(m) and session_is_over(m.group(1), now, alive)


@dataclass
class Postgres:
    """``psql`` inside the deriva-docker Postgres container.

    Attributes:
        container: Docker container name.
    """

    container: str

    def run(self, *statements: str, db: str = "postgres") -> str:
        """Run SQL statements in one ``psql`` call and return the output.

        Each statement is its own ``-c`` (so each runs in its own transaction,
        which ``CREATE``/``DROP DATABASE`` require). One ``docker exec`` costs
        about 0.1 s, so callers batch statements rather than calling repeatedly.

        Args:
            *statements: SQL statements. Identifiers must already be validated.
            db: Database to connect to.

        Returns:
            Trimmed, unaligned, tuples-only stdout of all statements.

        Raises:
            subprocess.CalledProcessError: If any statement fails (the rest are
                skipped).
        """
        command = ["docker", "exec", self.container, "psql", "-U", "postgres", "-d", db, "-v", "ON_ERROR_STOP=1", "-At"]
        for sql in statements:
            command += ["-c", sql]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=120)
        return result.stdout.strip()

    @classmethod
    def detect(cls, container: str) -> Postgres | None:
        """Return a :class:`Postgres` if ``container`` answers ``SELECT 1``, else None.

        Args:
            container: Docker container name.

        Returns:
            The connection helper, or None when docker or the container is
            unavailable.
        """
        pg = cls(container)
        try:
            return pg if pg.run("SELECT 1") == "1" else None
        except (OSError, subprocess.SubprocessError):
            return None

    def database_exists(self, name: str) -> bool:
        """Return True if a database called ``name`` exists."""
        return self.run(f"SELECT 1 FROM pg_database WHERE datname = '{name}'") == "1"

    def terminate(self, name: str) -> None:
        """Disconnect every session attached to database ``name``."""
        self.run(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
            f"WHERE datname = '{name}' AND pid <> pg_backend_pid()"
        )

    def drop_database(self, name: str) -> None:
        """Drop database ``name`` if it exists (``FORCE`` disconnects its sessions)."""
        self.run(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')

    def drop_template(self, name: str) -> None:
        """Drop template database ``name`` if it exists (clears ``IS_TEMPLATE`` first)."""
        if self.database_exists(name):
            self.run(
                f'ALTER DATABASE "{name}" WITH IS_TEMPLATE false', f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'
            )

    def copy_database(self, source: str, target: str, owner: str) -> None:
        """Create ``target`` as a ``TEMPLATE`` copy of ``source``.

        Retries briefly: an ERMrest worker can reconnect to ``source`` between
        the disconnect and the copy, which Postgres refuses.

        Args:
            source: Database to copy.
            target: New database name (must not exist).
            owner: Owner role for ``target``.

        Raises:
            subprocess.CalledProcessError: If the copy still fails after retries.
        """
        for attempt in range(5):
            self.terminate(source)
            try:
                self.run(f'CREATE DATABASE "{target}" TEMPLATE "{source}" OWNER "{owner}"')
                return
            except subprocess.CalledProcessError as e:
                if "being accessed by other users" not in (e.stderr or "") or attempt == 4:
                    raise
                time.sleep(0.2 * (attempt + 1))


@dataclass
class DerivaTestServer:
    """The local Deriva server one test session uses.

    Attributes:
        hostname: Server host (already checked by ``tests/host_guard.py``).
        pg: Postgres helper when the template backend is available, else None.
        token: Session token naming this session's templates.
        created: Catalog ids this session created and has not yet deleted.
    """

    hostname: str
    pg: Postgres | None = None
    token: str = field(default_factory=session_token)
    created: set[str] = field(default_factory=set)
    template_owners: dict[str, str] = field(default_factory=dict)

    @property
    def backend(self) -> str:
        """``"template"`` when Postgres copies are available, else ``"build"``."""
        return "template" if self.pg else "build"

    def deriva_server(self) -> DerivaServer:
        """Return an authenticated :class:`DerivaServer` for :attr:`hostname`."""
        return DerivaServer("https", self.hostname, credentials=get_credential(self.hostname))

    @classmethod
    def connect(cls, hostname: str) -> DerivaTestServer:
        """Check the login, pick the reset backend, and purge stale leftovers.

        Args:
            hostname: The (local) Deriva host.

        Returns:
            A ready :class:`DerivaTestServer`.

        Raises:
            TestServerUnavailableError: If the client is not logged in to ``hostname``.
        """
        server = cls(hostname)
        server.preflight()
        wanted = os.environ.get(RESET_BACKEND_ENV, "auto")
        if wanted not in ("auto", "template", "build"):
            raise TestServerUnavailableError(f"{RESET_BACKEND_ENV} must be auto, template or build, not {wanted!r}")
        if wanted != "build":
            server.pg = Postgres.detect(os.environ.get(PG_CONTAINER_ENV, "deriva-postgres"))
            if server.pg is None and wanted == "template":
                raise TestServerUnavailableError(
                    f"{RESET_BACKEND_ENV}=template but Postgres is not reachable via docker exec"
                )
        if server.pg:
            server.cleanup_stale()
        logger.info("deriva test server %s, reset backend %s", hostname, server.backend)
        return server

    def preflight(self) -> None:
        """Fail once, clearly, if the client cannot use :attr:`hostname`.

        Raises:
            TestServerUnavailableError: If there is no authenticated session.
        """
        login = f"uv run deriva-credenza-auth-utils --host {self.hostname} login"
        try:
            self.deriva_server().get("/authn/session")
        except Exception as e:  # noqa: BLE001 - any failure here means "cannot use the server"
            raise TestServerUnavailableError(
                f"Not logged in to the test server {self.hostname!r} ({type(e).__name__}: {str(e)[:120]}). "
                f"Run `{login}` and retry."
            ) from None

    # -- catalogs -------------------------------------------------------------

    def create_catalog(self) -> ErmrestCatalog:
        """Create an empty ERMrest catalog tagged as a test catalog.

        Returns:
            The new catalog.
        """
        catalog = self.deriva_server().create_ermrest_catalog(
            name=TEST_CATALOG_NAME, description=f"deriva-ml test session {self.token}"
        )
        self.created.add(str(catalog.catalog_id))
        return catalog

    def adopt_catalog(self, catalog: ErmrestCatalog) -> None:
        """Track (and tag) a catalog created elsewhere, e.g. by ``create_ml_catalog``.

        Args:
            catalog: The catalog to clean up with this session.
        """
        cid = str(catalog.catalog_id)
        self.created.add(cid)
        if self.pg:
            catalog_db(cid)  # validates
            self.pg.run(
                f"UPDATE ermrest.registry SET name = '{TEST_CATALOG_NAME}', "
                f"description = 'deriva-ml test session {self.token}' WHERE id = '{cid}'",
                db="ermrest",
            )

    def delete_catalog(self, catalog_id: str) -> None:
        """Delete a test catalog and, with Postgres access, free its database.

        ERMrest only marks a deleted catalog; its database stays until
        purged. With the template backend the database and registry row are
        removed here, by explicit name.

        Args:
            catalog_id: Id of a catalog this session created.
        """
        cid = str(catalog_id)
        try:
            self.deriva_server().connect_ermrest(cid).delete_ermrest_catalog(really=True)
        except Exception as e:  # noqa: BLE001 - best effort; the purge below still runs
            logger.warning("could not delete test catalog %s: %s", cid, e)
        if self.pg:
            self._purge(cid)
        self.created.discard(cid)

    def _purge(self, catalog_id: str) -> None:
        """Drop a catalog's database and registry row in one ``psql`` call."""
        assert self.pg is not None
        self.pg.run(
            f'DROP DATABASE IF EXISTS "{catalog_db(catalog_id)}" WITH (FORCE)',
            f"DELETE FROM ermrest.registry WHERE id = '{catalog_id}'",
            db="ermrest",
        )

    # -- templates ------------------------------------------------------------

    def freeze_template(self, catalog_id: str, state: str) -> str:
        """Copy a built catalog's database into a session-private template.

        Args:
            catalog_id: The fully built ground-state catalog.
            state: Ground-state name.

        Returns:
            The template database name.

        Raises:
            TestServerUnavailableError: If the template backend is not available.
        """
        if not self.pg:
            raise TestServerUnavailableError("freeze_template needs the template backend")
        source = catalog_db(str(catalog_id))
        if not self.pg.database_exists(source):
            raise TestServerUnavailableError(
                f"{source} is not in container {self.pg.container!r}: that Postgres does not back {self.hostname}. "
                f"Set {PG_CONTAINER_ENV} or {RESET_BACKEND_ENV}=build."
            )
        name = template_name(state, self.token)
        owner = self.pg.run(f"SELECT pg_get_userbyid(datdba) FROM pg_database WHERE datname = '{source}'")
        self.pg.copy_database(source, name, owner)
        self.pg.run(f'ALTER DATABASE "{name}" WITH ALLOW_CONNECTIONS false IS_TEMPLATE true')
        self.template_owners[name] = owner
        return name

    def catalog_from_template(self, template: str) -> ErmrestCatalog:
        """Create a new test catalog whose database is a copy of ``template``.

        Args:
            template: A template database from :meth:`freeze_template`.

        Returns:
            The new catalog (registered with ERMrest, contents = template).
        """
        assert self.pg is not None
        catalog = self.create_catalog()
        target = catalog_db(str(catalog.catalog_id))
        # Replace the empty database ERMrest just created with a copy of the
        # template, in one psql call. The template disallows connections, so
        # the copy cannot be blocked. OWNER must be explicit: a copy is owned
        # by the executing role, not the template's owner (the ERMrest role).
        self.pg.run(
            f'DROP DATABASE IF EXISTS "{target}" WITH (FORCE)',
            f'CREATE DATABASE "{target}" TEMPLATE "{template}" OWNER "{self.template_owners[template]}"',
        )
        return catalog

    def drop_template(self, name: str) -> None:
        """Drop one of this session's template databases."""
        if self.pg and _TEMPLATE_NAME.match(name):
            self.pg.drop_template(name)

    # -- cleanup --------------------------------------------------------------

    def cleanup_stale(self) -> None:
        """Purge what ended sessions left: their templates and their test catalogs.

        A session is over when its process has exited (interrupted or crashed
        runs) or it is older than :data:`STALE_AFTER`; deleted test catalogs
        are always purged. Catalogs of sessions still running are left alone.
        """
        assert self.pg is not None
        for name in self.pg.run(f"SELECT datname FROM pg_database WHERE datname LIKE '{TEMPLATE_PREFIX}%'").split():
            if template_is_stale(name):
                logger.info("dropping stale template %s", name)
                self.pg.drop_template(name)
        cutoff = int(STALE_AFTER.total_seconds())
        rows = self.pg.run(
            'SELECT id, deleted_on IS NOT NULL OR "RCT" < now() - interval '
            f"'{cutoff} seconds', coalesce(description, '') FROM ermrest.registry "
            f"WHERE name = '{TEST_CATALOG_NAME}' AND is_catalog",
            db="ermrest",
        ).splitlines()
        for row in filter(None, rows):
            cid, expired, description = row.split("|", 2)
            token = _CATALOG_DESCRIPTION.match(description)
            if _CATALOG_ID.match(cid) and (expired == "t" or (token and session_is_over(token.group(1)))):
                logger.info("purging stale test catalog %s", cid)
                self._purge(cid)

    def close(self) -> None:
        """Delete every catalog this session still holds."""
        for cid in sorted(self.created):
            self.delete_catalog(cid)
