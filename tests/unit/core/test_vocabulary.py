"""Server-free test of the ``VocabularyTerm`` model."""

from deriva_ml.core.definitions import VocabularyTerm
from tests.helpers.rids import rid


def test_vocabulary_term():
    """Test VocabularyTerm model."""
    term = VocabularyTerm(
        Name="Test Term",
        Synonyms=["test", "term"],
        ID="TEST:001",
        URI="http://example.com/test",
        Description="A test term",
        RID=rid(1),
    )

    assert term.name == "Test Term"
    assert term.synonyms == ("test", "term")  # Returns tuple, not list
    assert term.id == "TEST:001"
    assert term.uri == "http://example.com/test"
    assert term.description == "A test term"
    assert term.rid == rid(1)
