from collections import namedtuple

from scripts.generalization.export_beir_dataset import document_text, query_text
from scripts.generalization.export_robust04 import _title


def test_beir_title_and_text_policy_is_exact_and_records_unused_fields():
    Doc = namedtuple("Doc", "doc_id text title metadata")
    text, used, unused = document_text(Doc("d1", "Body", "Title", "source"))
    assert text == "Title. Body"
    assert used == ["text", "title"]
    assert unused == ["metadata"]


def test_document_policy_does_not_add_period_without_title():
    Doc = namedtuple("Doc", "doc_id text title")
    text, used, unused = document_text(Doc("d1", "Body", ""))
    assert text == "Body"
    assert used == ["text", "title"]
    assert unused == []


def test_query_policy_uses_text_and_reports_other_source_fields():
    Query = namedtuple("Query", "query_id text description")
    text, used, unused = query_text(Query("q1", "claim", "extra narrative"))
    assert text == "claim"
    assert used == ["text"]
    assert unused == ["description"]


def test_robust04_primary_query_policy_is_title_only():
    Query = namedtuple("Query", "query_id title description narrative")
    query = Query("301", "  International Organized Crime  ", "description text", "narrative text")
    assert _title(query) == "International Organized Crime"
