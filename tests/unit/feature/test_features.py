"""Unit tests for the ``FeatureRecord`` base class (no catalog needed)."""

from deriva_ml.feature import FeatureRecord
from tests.helpers.rids import rid


class TestFeatureRecord:
    """Test cases for the FeatureRecord base class."""

    def test_feature_record_creation(self, mocker):
        """Test basic FeatureRecord creation."""
        # Create a mock feature
        mock_feature = mocker.Mock()
        mock_feature.feature_columns = {mocker.Mock(name="value"), mocker.Mock(name="confidence")}
        mock_feature.asset_columns = {mocker.Mock(name="image_file")}
        mock_feature.term_columns = {mocker.Mock(name="category")}
        mock_feature.value_columns = {mocker.Mock(name="score")}

        # Create a test class that inherits from FeatureRecord
        class TestFeature(FeatureRecord):
            value: str
            confidence: float
            image_file: str
            category: str
            score: float

        # Set the feature reference
        TestFeature.feature = mock_feature

        # Test creation
        record = TestFeature(
            Feature_Name="test_feature",
            value="high",
            confidence=0.95,
            image_file="path/to/image.jpg",
            category="good",
            score=0.8,
        )

        assert record.Feature_Name == "test_feature"
        assert record.value == "high"
        assert record.confidence == 0.95
        assert record.image_file == "path/to/image.jpg"
        assert record.category == "good"
        assert record.score == 0.8

    def test_feature_record_column_methods(self, mocker):
        """Test the column access methods of FeatureRecord."""
        # Create mock columns
        value_col = mocker.Mock(name="value")
        confidence_col = mocker.Mock(name="confidence")
        asset_col = mocker.Mock(name="image_file")
        term_col = mocker.Mock(name="category")
        value_only_col = mocker.Mock(name="score")

        # Create a mock feature
        mock_feature = mocker.Mock()
        mock_feature.feature_columns = {value_col, confidence_col, asset_col, term_col, value_only_col}
        mock_feature.asset_columns = {asset_col}
        mock_feature.term_columns = {term_col}
        mock_feature.value_columns = {value_col, confidence_col, value_only_col}

        # Create a test class
        class TestFeature(FeatureRecord):
            value: str
            confidence: float
            image_file: str
            category: str
            score: float

        TestFeature.feature = mock_feature

        # Test column access methods
        assert TestFeature.feature_columns() == mock_feature.feature_columns
        assert TestFeature.asset_columns() == mock_feature.asset_columns
        assert TestFeature.term_columns() == mock_feature.term_columns
        assert TestFeature.value_columns() == mock_feature.value_columns

    def test_feature_record_with_execution(self):
        """Test FeatureRecord with execution RID."""

        class TestFeature(FeatureRecord):
            value: str

        record = TestFeature(Feature_Name="test_feature", Execution=rid(1), value="test_value")

        assert record.Feature_Name == "test_feature"
        assert record.Execution == rid(1)
        assert record.value == "test_value"
