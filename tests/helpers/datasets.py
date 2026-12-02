"""Walk the demo dataset tree (``DatasetDescription``) returned by ``create_demo_datasets``."""

from __future__ import annotations

from deriva_ml.demo_catalog import DatasetDescription


def list_datasets(description: DatasetDescription) -> list[DatasetDescription]:
    """Return ``description`` and every nested dataset below it, parents first.

    Args:
        description: Root of the tree, e.g. ``demo_catalog.dataset_description``.

    Returns:
        The descriptions in depth-first order, starting with ``description``.

    Example:
        >>> datasets = list_datasets(demo_catalog.dataset_description)  # doctest: +SKIP
        >>> {d.dataset.dataset_rid for d in datasets}  # doctest: +SKIP
    """
    nested = [ds for child in description.members.get("Dataset", []) for ds in list_datasets(child)]
    return [description, *nested]


def collect_rids(description: DatasetDescription) -> set[str]:
    """Return the RIDs of a dataset, its members and, recursively, its nested datasets.

    Args:
        description: Root of the tree.

    Returns:
        Dataset RIDs and member RIDs reachable from ``description``.

    Example:
        >>> rids = collect_rids(demo_catalog.dataset_description)  # doctest: +SKIP
    """
    rids = {description.dataset.dataset_rid}
    for member_type, members in description.members.items():
        rids |= set(description.member_rids.get(member_type, []))
        if member_type == "Dataset":
            for child in members:
                rids |= collect_rids(child)
    return rids
