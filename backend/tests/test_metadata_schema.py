import pytest
from datetime import date

from app.services.metadata_schema import DocumentMetadata, DOCUMENT_TYPES


def make(**kw):
    return DocumentMetadata.model_validate(kw)


def test_known_document_type_kept():
    assert make(document_type="resume").document_type == "resume"


def test_unknown_document_type_becomes_other():
    assert make(document_type="spreadsheet").document_type == "other"
    assert make(document_type="  CV  ").document_type == "other"


def test_none_type_becomes_other():
    assert make().document_type == "other"


def test_topics_lowercased_deduped_capped():
    m = make(topics=["Python", "python", "ML", " ml ", "A", "B", "C", "D", "E", "F"])
    assert m.topics == ["python", "ml", "a", "b", "c", "d", "e", "f"]
    assert len(m.topics) == 8


def test_empty_topics():
    assert make(topics=[]).topics == []
    assert make(topics=None).topics == []


def test_summary_trimmed():
    assert make(summary="  hello  ").summary == "hello"
    assert make(summary="").summary is None


def test_summary_capped_at_500():
    long = "x" * 600
    assert len(make(summary=long).summary) == 500


def test_language_normalised():
    assert make(language="EN").language == "en"
    assert make(language="en-US").language == "en"
    assert make(language="").language is None


def test_doc_date_full_iso():
    m = make(doc_date="2024-06-15")
    assert m.doc_date == date(2024, 6, 15)


def test_doc_date_year_only():
    assert make(doc_date="2023").doc_date == date(2023, 1, 1)


def test_doc_date_year_month():
    assert make(doc_date="2023-08").doc_date == date(2023, 8, 1)


def test_bad_date_becomes_none():
    assert make(doc_date="not-a-date").doc_date is None
    assert make(doc_date="").doc_date is None


def test_to_db_fields_structure():
    m = make(document_type="resume", topics=["python"], summary="A CV.", language="en", doc_date="2024-01-01",
             title="Alice CV", entities=["Alice"])
    fields = m.to_db_fields()
    assert fields["document_type"] == "resume"
    assert fields["topics"] == ["python"]
    assert fields["language"] == "en"
    assert fields["metadata_status"] == "extracted"
    assert fields["metadata"]["title"] == "Alice CV"
    assert fields["metadata"]["entities"] == ["Alice"]


def test_entities_capped():
    m = make(entities=[str(i) for i in range(15)])
    assert len(m.entities) == 10


def test_hostile_values_do_not_crash():
    m = make(document_type=None, topics=[1, 2, True], summary=None, language=None)
    assert m.document_type == "other"
    assert isinstance(m.topics, list)
