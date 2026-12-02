"""The Directory_Dataset satellite table exists with the expected shape."""


class TestDirectoryDatasetTable:
    def test_directory_dataset_table_shape(self, ml_model, ml_schema):
        assert "Directory_Dataset" in ml_model.schemas[ml_schema].tables, (
            "Directory_Dataset satellite table must exist in the deriva-ml schema"
        )
        table = ml_model.schemas[ml_schema].tables["Directory_Dataset"]
        colnames = {c.name for c in table.columns}
        # System columns plus the two payload columns.
        assert {"Dataset", "Path"} <= colnames

        # FK Dataset -> Dataset.RID exists.
        fk_targets = {
            (fk.pk_table.name, tuple(c.name for c in fk.foreign_key_columns))
            for fk in table.foreign_keys
        }
        assert ("Dataset", ("Dataset",)) in fk_targets, (
            "Directory_Dataset.Dataset must be an FK to Dataset.RID"
        )

    def test_directory_dataset_one_row_per_dataset(self, ml_model, ml_schema):
        """A key on Dataset enforces at most one Directory_Dataset row per dataset."""
        table = ml_model.schemas[ml_schema].tables["Directory_Dataset"]
        key_colsets = {tuple(sorted(c.name for c in k.unique_columns)) for k in table.keys}
        assert ("Dataset",) in key_colsets, "expected a uniqueness key on the Dataset column"

    def test_add_directory_dataset_table_idempotent(self, empty_ml):
        """The migration is a no-op on a catalog that already has the table
        (fresh catalogs already include it via create_schema)."""
        from deriva_ml.schema.add_directory_dataset_table import add_directory_dataset_table

        # empty_ml already has the table (created by create_schema), so the
        # migration must report 'already present' and not error. It runs with
        # apply=True, so it gets a private catalog.
        added = add_directory_dataset_table(empty_ml, apply=True)
        assert added is False, "table already exists → migration should be a no-op"
        # Table still present and well-formed.
        assert "Directory_Dataset" in empty_ml.model.model.schemas[empty_ml.ml_schema].tables
