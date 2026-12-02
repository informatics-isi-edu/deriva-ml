"""``Execution.add_files`` and the ``File`` table on a live catalog.

One module-scoped scenario ingests a directory tree once on a private ``empty``
copy; the read-only tests below inspect it. Tests that write more (a legacy
``Path`` rewrite, chunked streaming, a forest ingest, error paths) take their
own private catalog. Server-free ``FileSpec`` tests are in
``tests/unit/core/test_file.py``.
"""

from __future__ import annotations

import string
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from random import choice, choices

import pytest
from pydantic import ValidationError

from deriva_ml import DerivaML, DerivaMLInvalidTerm, FileSpec, MLVocab
from deriva_ml.core.exceptions import DerivaMLException
from deriva_ml.dataset.dataset import Dataset
from deriva_ml.execution import ExecutionConfiguration
from deriva_ml.execution.execution import Execution

FILE_COUNT = 5


@dataclass
class _FileEnv:
    """A test-file tree plus a DerivaML execution for the ``File`` table tests.

    Attributes:
        ml_instance: DerivaML bound to the private catalog.
        tmp_dir: Directory holding the file tree.
        test_dir: Root of the tree (``d1``/``d2`` below it, 5 files in each of 3 directories).
        execution: A not-yet-started execution.
    """

    ml_instance: DerivaML
    tmp_dir: Path
    test_dir: Path
    execution: Execution


def _make_env(ml: DerivaML, tmp_dir: Path) -> _FileEnv:
    """Create the file tree, vocabulary terms and execution.

    Args:
        ml: DerivaML on a private catalog.
        tmp_dir: Directory in which to create ``test_dir``.

    Returns:
        The populated :class:`_FileEnv`.

    Example:
        >>> env = _make_env(ml, tmp_path)  # doctest: +SKIP
    """
    test_dir = tmp_dir / "test_dir"
    for d in [test_dir, test_dir / "d1", test_dir / "d2"]:
        d.mkdir(parents=True, exist_ok=True)
        for i in range(FILE_COUNT):
            content = "".join(choices(string.ascii_letters + string.digits, k=10))
            (d / f"file{i}.{choice(['txt', 'jpeg'])}").write_text(content)

    ml.add_term(MLVocab.workflow_type, "File Test Workflow", description="Workflow for testing files")
    workflow = ml.create_workflow(name="Test Workflow", workflow_type="File Test Workflow")
    execution = ml.create_execution(ExecutionConfiguration(workflow=workflow, description="Test Execution"))
    ml.add_term(MLVocab.asset_type, "jpeg", description="A Image file")
    ml.add_term(MLVocab.asset_type, "txt", description="A Text file")
    return _FileEnv(ml, tmp_dir, test_dir, execution)


@pytest.fixture
def file_env(empty_ml, tmp_path) -> _FileEnv:
    """A private catalog with a file tree and an unstarted execution.

    Returns:
        The :class:`_FileEnv`.
    """
    return _make_env(empty_ml, tmp_path / "files")


@dataclass
class _Ingested:
    """Result of the shared ingest scenario.

    Attributes:
        env: The file environment.
        root: Root dataset returned by ``add_files``.
        plain: A non-directory dataset created in the same execution.
        execution_rid: RID of the ingesting execution.
        jpeg_count: Number of ``jpeg`` files ingested.
        txt_count: Number of ``txt`` files ingested.
    """

    env: _FileEnv
    root: Dataset
    plain: Dataset
    execution_rid: str
    jpeg_count: int
    txt_count: int


@pytest.fixture(scope="module")
def ingested(ground_states, tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Ingested]:
    """Ingest the file tree once on a module-private ``empty`` catalog; tests only read it.

    Teardown fails the module if the catalog changed after the scenario was built.

    Args:
        ground_states: Session fixture that leases catalog copies.
        tmp_path_factory: Pytest factory for working directories.

    Yields:
        The :class:`_Ingested` scenario.
    """
    lease = ground_states.lease("empty", tmp_path_factory.mktemp("file-ingest"))
    try:
        env = _make_env(lease.ml, tmp_path_factory.mktemp("file-tree"))
        counts = {"jpeg": 0, "txt": 0}

        def typed(filename: Path) -> list[str]:
            ext = filename.suffix.lstrip(".")
            counts[ext] += 1
            return [ext]

        with env.execution.execute() as exe:
            filespecs = FileSpec.create_filespecs(env.test_dir, "Test Directory", file_types=typed)
            root = exe.add_files(filespecs, description="Ingest run", dataset_types="Complete")
            plain = exe.create_dataset(dataset_types="Complete", description="not a dir")
        before = lease.snaptime()
        yield _Ingested(env, root, plain, exe.execution_rid, counts["jpeg"], counts["txt"])
        after = lease.snaptime()
    finally:
        ground_states.release(lease)
    assert after == before, "tests on the shared file-ingest scenario must not write"


class TestIngestedFiles:
    """Read-only checks on the shared ingest."""

    def test_add_files_structure(self, ingested):
        """The root holds the top directory's 5 files and 2 child datasets of 5 files each."""
        root = ingested.root
        ml = ingested.env.ml_instance
        assert root.dataset_rid in [ds.dataset_rid for ds in ml.find_datasets()]
        members = root.list_dataset_members()
        assert len(members["File"]) == FILE_COUNT
        assert len(members["Dataset"]) == 2
        children = root.list_dataset_children()
        assert len(children) == 2
        for subdir in children:
            assert len(subdir.list_dataset_members()["File"]) == FILE_COUNT

    def test_add_files_tags_datasets_as_directory(self, ingested):
        """Every dataset add_files creates carries ``Directory`` (like ``File``); a caller type is additive."""
        root = ingested.root
        for tag in ("Directory", "File", "Complete"):
            assert tag in root.dataset_types
        for subdir in root.list_dataset_children():
            assert "Directory" in subdir.dataset_types

    def test_add_files_directory_datasets_record_path(self, ingested):
        """The root's description is the ingest-root basename; children keep the caller's.

        Each directory dataset also gets a ``Directory_Dataset`` row with its relative path.
        """
        root = ingested.root
        ml = ingested.env.ml_instance
        assert root.description == ingested.env.test_dir.name
        for child in root.list_dataset_children():
            assert child.description == "Ingest run"

        pb = ml.pathBuilder()
        rows = list(pb.schemas[ml.ml_schema].tables["Directory_Dataset"].entities().fetch())
        path_by_dataset = {r["Dataset"]: r["Path"] for r in rows}
        assert path_by_dataset[root.dataset_rid] == "test_dir"
        assert {path_by_dataset[c.dataset_rid] for c in root.list_dataset_children()} == {"d1", "d2"}

    def test_source_directory_and_is_directory_accessors(self, ingested):
        """``source_directory`` / ``is_directory`` reflect the ``Directory_Dataset`` row; plain datasets have none."""
        root = ingested.root
        assert root.source_directory == "test_dir"
        assert root.is_directory is True
        assert {c.source_directory for c in root.list_dataset_children()} == {"d1", "d2"}
        assert all(c.is_directory for c in root.list_dataset_children())
        assert ingested.plain.source_directory is None
        assert ingested.plain.is_directory is False

    def test_is_source_root_accessor(self, ingested):
        """``is_source_root`` is structural: true only for the tree root."""
        root = ingested.root
        assert root.is_source_root is True
        assert all(not c.is_source_root for c in root.list_dataset_children())
        assert ingested.plain.is_source_root is False
        tree = [root, *root.list_dataset_children()]
        assert [d.dataset_rid for d in tree if d.is_source_root] == [root.dataset_rid]

    def test_add_files_links_dataset_as_input(self, ingested):
        """add_files records one ``Dataset_Execution`` input edge for the root, no per-file ``File_Execution`` rows.

        The root's current version is produced by this execution and still
        transitively contains the registered files.
        """
        root = ingested.root
        ml = ingested.env.ml_instance
        pb = ml.pathBuilder()

        fe = pb.schemas[ml.ml_schema].File_Execution
        fe_rows = fe.filter(fe.Execution == ingested.execution_rid).entities().fetch()
        assert [r for r in fe_rows if r.get("Asset_Role") == "Input"] == []

        de = pb.schemas[ml.ml_schema].Dataset_Execution
        de_rows = list(de.filter(de.Execution == ingested.execution_rid).entities().fetch())
        assert len(de_rows) == 1
        assert de_rows[0]["Dataset"] == root.dataset_rid

        assert ml._producer_of_dataset(root.dataset_rid) == ingested.execution_rid
        assert root.list_dataset_members(recurse=True).get("File")

    def test_list_files(self, ingested):
        """``list_files`` filters by file type; several types are a union."""
        ml = ingested.env.ml_instance
        assert len(ml.list_files(file_types=["jpeg"])) == ingested.jpeg_count
        assert len(ml.list_files(file_types=["txt"])) == ingested.txt_count
        both = ml.list_files(file_types=["jpeg", "txt"])
        assert len(both) == ingested.jpeg_count + ingested.txt_count == FILE_COUNT * 3


class TestAddFiles:
    """add_files behaviours that write to a private catalog."""

    def test_add_files_rejects_bad_input(self, file_env):
        """Unknown file type, empty input and a ``role`` kwarg are all rejected.

        ``add_files`` is ``@validate_call``-wrapped, so an unknown kwarg raises a
        pydantic ``ValidationError`` (a plain function would raise ``TypeError``).
        """
        bad = [
            FileSpec(url="tag://test_dir/file1.txt", description="Test file", md5="123", length=0, file_types=["foo"])
        ]
        with file_env.execution.execute() as exe:
            with pytest.raises(DerivaMLInvalidTerm):
                exe.add_files(bad)
            with pytest.raises(DerivaMLException):
                exe.add_files([], description="empty")
            filespecs = list(FileSpec.create_filespecs(file_env.test_dir, "x"))
            with pytest.raises((TypeError, ValidationError)):
                exe.add_files(filespecs, asset_role="Output")

    def test_add_files_returns_single_root_for_forest(self, file_env):
        """add_files returns ONE dataset that transitively contains every file, even for a forest.

        Tree: ``base/a/x/f.txt`` and ``base/b/y/g.txt``: two leaf dirs at the same
        depth whose common ancestors hold no files. Nesting must follow path
        containment (synthesizing intermediate directory datasets) so no directory
        dataset is orphaned.
        """
        ml = file_env.ml_instance
        base = file_env.tmp_dir / "forest"
        (base / "a" / "x").mkdir(parents=True, exist_ok=True)
        (base / "b" / "y").mkdir(parents=True, exist_ok=True)
        (base / "a" / "x" / "f.txt").write_text("f")
        (base / "b" / "y" / "g.txt").write_text("g")

        with file_env.execution.execute() as exe:
            root = exe.add_files(FileSpec.create_filespecs(base, "Forest ingest"), description="Forest")

        def all_file_rids(ds):
            rids = {m["RID"] for m in ds.list_dataset_members().get("File", [])}
            for child in ds.list_dataset_children(recurse=True):
                rids |= {m["RID"] for m in child.list_dataset_members().get("File", [])}
            return rids

        assert len(all_file_rids(root)) == 2

        reachable = {root.dataset_rid} | {c.dataset_rid for c in root.list_dataset_children(recurse=True)}
        directory_ds = [d.dataset_rid for d in ml.find_datasets() if "Directory" in d.dataset_types]
        orphans = [rid for rid in directory_ds if rid not in reachable]
        assert not orphans, f"orphaned directory datasets not reachable from root: {orphans}"

    def test_add_files_chunked_streaming_matches_single_batch(self, file_env):
        """A generator streamed with ``chunk_size=2`` (several insert batches) gives the same dataset shape.

        Same nesting, member counts and ``Directory``/``File`` tags as the
        single-batch default path: chunking is never a behaviour change.
        """
        ml = file_env.ml_instance
        with file_env.execution.execute() as exe:
            filespecs = FileSpec.create_filespecs(file_env.test_dir, "Chunked Directory")
            file_dataset = exe.add_files(filespecs, dataset_types="Complete", chunk_size=2)

        assert file_dataset.dataset_rid in [ds.dataset_rid for ds in ml.find_datasets()]
        members = file_dataset.list_dataset_members()
        assert len(members["File"]) == FILE_COUNT
        assert len(members["Dataset"]) == 2
        for tag in ("Directory", "File", "Complete"):
            assert tag in file_dataset.dataset_types
        children = file_dataset.list_dataset_children()
        assert len(children) == 2
        for subdir in children:
            assert len(subdir.list_dataset_members()["File"]) == FILE_COUNT
            assert "Directory" in subdir.dataset_types

    def test_is_source_root_resolves_legacy_dot_path(self, file_env):
        """A pre-change catalog stores the root ``Path`` as '.'; ``is_source_root`` still finds it structurally."""
        ml = file_env.ml_instance
        with file_env.execution.execute() as exe:
            filespecs = FileSpec.create_filespecs(file_env.test_dir, "Test Directory")
            root = exe.add_files(filespecs, description="Ingest run")

        dd = ml.pathBuilder().schemas[ml.ml_schema].tables["Directory_Dataset"]
        root_row = next(r for r in dd.entities().fetch() if r["Dataset"] == root.dataset_rid)
        dd.update([{"RID": root_row["RID"], "Path": "."}])

        legacy_root = ml.lookup_dataset(root.dataset_rid)
        assert legacy_root.source_directory == "."
        assert legacy_root.is_source_root is True
