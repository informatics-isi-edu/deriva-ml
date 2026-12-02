"""Integration tests for ``find_executions(dataset=..., dataset_role=...)``.

Validates the dataset filter against the authorship-canonical model:

  - Output edges (PRODUCED) live in ``Dataset_Version.Execution``.
  - Input edges (CONSUMED) live in ``Dataset_Execution`` (with an
    optional ``Dataset_Version`` FK pinning the consumed version).

Also a regression that a dataset a *pure producer* created does NOT
show up in that producer's ``list_input_datasets()``.

The producer/consumer scenario is built once per module on a private
catalog; every test only reads it. The argument guards (``ValueError``) are
in ``tests/unit/execution/test_find_executions_by_dataset.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from deriva_ml import DerivaML
from deriva_ml import MLVocab as vc
from deriva_ml.dataset.aux_classes import DatasetSpec
from deriva_ml.execution.execution_configuration import ExecutionConfiguration


@dataclass
class Scenario:
    """The catalog and RIDs of the producer/consumer scenario."""

    ml: DerivaML
    producer_rid: str
    consumer_rid: str
    null_consumer_rid: str
    dataset_rid: str
    version: object


@pytest.fixture(scope="module")
def scenario(ground_states, tmp_path_factory, request) -> Scenario:
    """Build the producer/consumer scenario once on a private ``empty`` catalog.

    ``producer`` created ``dataset`` via ``create_dataset`` (output edge in
    ``Dataset_Version.Execution``). ``consumer`` consumed it via
    ``add_input_dataset`` at ``dataset.current_version`` (input edge in
    ``Dataset_Execution`` with the version pinned). ``null_consumer`` recorded
    an input edge with no version (``Dataset_Version`` NULL).

    Args:
        ground_states: Session ground-state manager.
        tmp_path_factory: Pytest temp-dir factory.
        request: Pytest request, for the module name in the failure message.

    Yields:
        The :class:`Scenario`; the catalog is deleted at module teardown, and
        the module fails if a test wrote to it.
    """
    lease = ground_states.lease("empty", tmp_path_factory.mktemp("fe-by-dataset"))
    try:
        ml = lease.ml
        ml.add_term(vc.workflow_type, "DS Filter Workflow", description="find_executions dataset filter tests")
        ml.add_term(vc.dataset_type, "TestSet", description="A test dataset type")
        workflow = ml.create_workflow(
            name="ds_filter_test",
            workflow_type="DS Filter Workflow",
            description="Workflow for find_executions dataset filter tests",
        )

        producer = ml.create_execution(ExecutionConfiguration(description="Producer", workflow=workflow))
        dataset = producer.create_dataset(dataset_types=["TestSet"], description="Produced dataset")
        version = dataset.current_version

        consumer = ml.create_execution(ExecutionConfiguration(description="Consumer", workflow=workflow))
        consumer.add_input_dataset(dataset.dataset_rid, version=version)

        null_consumer = ml.create_execution(
            ExecutionConfiguration(description="NULL-version consumer", workflow=workflow)
        )
        null_consumer.add_input_dataset(dataset.dataset_rid)  # no version -> Dataset_Version NULL

        before = lease.snaptime()
        yield Scenario(
            ml=ml,
            producer_rid=producer.execution_rid,
            consumer_rid=consumer.execution_rid,
            null_consumer_rid=null_consumer.execution_rid,
            dataset_rid=dataset.dataset_rid,
            version=version,
        )
        after = lease.snaptime()
    finally:
        ground_states.release(lease)
    if after != before:
        pytest.fail(f"{request.module.__name__} modified its shared scenario catalog (snaptime {before} -> {after})")


@pytest.mark.integration
def test_find_executions_input_returns_consumer(scenario):
    """dataset_role='input' returns the execution that CONSUMED the dataset."""
    rids = {r.execution_rid for r in scenario.ml.find_executions(dataset=scenario.dataset_rid, dataset_role="input")}
    assert scenario.consumer_rid in rids
    assert scenario.producer_rid not in rids


@pytest.mark.integration
def test_find_executions_output_returns_producer(scenario):
    """dataset_role='output' returns the execution that PRODUCED the dataset."""
    rids = {r.execution_rid for r in scenario.ml.find_executions(dataset=scenario.dataset_rid, dataset_role="output")}
    assert scenario.producer_rid in rids
    assert scenario.consumer_rid not in rids


@pytest.mark.integration
def test_find_executions_any_returns_union(scenario):
    """dataset_role='any' returns both producer and consumer."""
    rids = {r.execution_rid for r in scenario.ml.find_executions(dataset=scenario.dataset_rid, dataset_role="any")}
    assert scenario.producer_rid in rids
    assert scenario.consumer_rid in rids


@pytest.mark.integration
def test_find_executions_dataset_spec_version_pin(scenario):
    """A DatasetSpec(rid, version) input filter matches only the consumed version."""
    ml = scenario.ml

    # The consumed version matches -> consumer is returned.
    spec = DatasetSpec(rid=scenario.dataset_rid, version=str(scenario.version))
    rids = {r.execution_rid for r in ml.find_executions(dataset=spec, dataset_role="input")}
    assert scenario.consumer_rid in rids

    # A version the dataset never had -> no input executions match.
    bogus = DatasetSpec(rid=scenario.dataset_rid, version="99.0.0")
    rids_bogus = {r.execution_rid for r in ml.find_executions(dataset=bogus, dataset_role="input")}
    assert scenario.consumer_rid not in rids_bogus


@pytest.mark.integration
def test_find_executions_bogus_version_pin_excludes_null_version_input(scenario):
    """Regression: a bogus version pin must NOT match a NULL-version input edge.

    ``add_input_dataset(rid)`` (no version) leaves ``Dataset_Execution.Dataset_Version``
    NULL. A ``DatasetSpec`` pinned to a version the dataset never had resolves to no
    ``Dataset_Version`` RID. The input filter must then match NOTHING -- the consumer
    that recorded a NULL-version edge must not be returned just because the pin also
    failed to resolve.
    """
    ml = scenario.ml

    # Sanity: with no version pin the NULL-version consumer IS returned.
    rids = {r.execution_rid for r in ml.find_executions(dataset=scenario.dataset_rid, dataset_role="input")}
    assert scenario.null_consumer_rid in rids

    # A bogus version pin (dataset never had it) must match NOTHING on the input side.
    bogus = DatasetSpec(rid=scenario.dataset_rid, version="99.0.0")
    rids_bogus = {r.execution_rid for r in ml.find_executions(dataset=bogus, dataset_role="input")}
    assert scenario.null_consumer_rid not in rids_bogus
    assert rids_bogus == set()


@pytest.mark.integration
def test_produced_dataset_not_in_inputs(scenario):
    """Regression: a dataset a producer created is NOT among its inputs.

    The producer's ``list_input_datasets()`` reads ``Dataset_Execution``
    (input-only). Since the producer recorded no input edge, the dataset
    it produced must not appear.
    """
    producer = scenario.ml.lookup_execution(scenario.producer_rid)
    input_rids = {d.dataset_rid for d in producer.list_input_datasets()}
    assert scenario.dataset_rid not in input_rids
