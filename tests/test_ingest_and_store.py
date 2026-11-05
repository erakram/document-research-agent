import io
import sqlite3

import pytest
from pypdf import PdfWriter

from app.ingest import Chunk, IngestError, Page, chunk_pages, extract_pages
from app.store import DocumentStore
from tests.conftest import FakeEmbedder


def test_extract_text_file():
    pages = extract_pages("notes.md", "# Title\nSome text".encode())
    assert len(pages) == 1 and pages[0].number is None


@pytest.mark.parametrize("filename, data, message", [
    ("virus.exe", b"MZ", "Unsupported"),
    ("empty.txt", b"   \n", "No text"),
    ("latin1.txt", "café".encode("latin-1"), "UTF-8"),
    ("broken.pdf", b"not a pdf", "Could not read PDF"),
])
def test_extract_rejects_bad_files(filename, data, message):
    with pytest.raises(IngestError, match=message):
        extract_pages(filename, data)


def test_pdf_without_text_is_rejected():
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buffer = io.BytesIO()
    writer.write(buffer)
    with pytest.raises(IngestError, match="No text"):
        extract_pages("scan.pdf", buffer.getvalue())


def test_chunks_overlap_and_keep_page_numbers():
    words = [f"w{i}" for i in range(25)]
    chunks = chunk_pages([Page(3, " ".join(words))], chunk_words=10, overlap_words=2)
    assert [c.text.split()[0] for c in chunks] == ["w0", "w8", "w16"]
    assert chunks[-1].text.split()[-1] == "w24"
    assert all(c.page == 3 for c in chunks)


def test_short_page_is_one_chunk():
    assert len(chunk_pages([Page(None, "just a few words")], chunk_words=10, overlap_words=2)) == 1


def test_search_finds_relevant_chunk(filled_store):
    hits = filled_store.search("meals travel per day", top_k=3)
    assert "Meals during business travel" in hits[0].text
    assert hits[0].document == "handbook.md"


def test_keyword_search_catches_exact_terms(filled_store):
    hits = filled_store.search("AES-256", top_k=2)
    assert hits[0].document == "product.pdf" and hits[0].page == 2


def test_unrelated_query_returns_nothing(filled_store):
    assert filled_store.search("zebra quantum volcano") == []


def test_fts_syntax_in_query_is_safe(filled_store):
    filled_store.search('meals" OR NEAR( * -')  # must not raise an FTS5 syntax error


def test_delete_document_removes_its_chunks(filled_store):
    product_id = next(d["id"] for d in filled_store.list_documents() if d["name"] == "product.pdf")
    assert filled_store.delete_document(product_id)
    assert all(h.document != "product.pdf" for h in filled_store.search("backups encrypted AES"))
    assert not filled_store.delete_document(product_id)


def test_empty_store_search(store):
    assert store.search("anything") == []


@pytest.fixture
def owned_store(filled_store):
    filled_store.add_document("alice.txt", [Chunk(None, "Project zebra launches in March.")], owner="alice")
    filled_store.add_document("bob.txt", [Chunk(None, "Project walrus launches in June.")], owner="bob")
    return filled_store


def test_search_only_covers_samples_and_own_uploads(owned_store):
    names = lambda hits: {h.document for h in hits}
    assert names(owned_store.search("project zebra launches", visitor="alice")) == {"alice.txt"}
    assert "alice.txt" not in names(owned_store.search("project zebra launches", visitor="bob"))
    assert owned_store.search("zebra") == []  # no visitor: samples only
    assert "handbook.md" in names(owned_store.search("meals travel", visitor="alice"))  # samples stay shared


def test_vector_search_respects_owners(owned_store):
    hits = owned_store._vector_search("project zebra launches in march", "bob")
    allowed = {h.chunk_id for h in owned_store.search("project walrus launches", visitor="bob")}
    alice = {h.chunk_id for h in owned_store.search("project zebra launches", visitor="alice")}
    assert allowed - alice and not ({cid for cid, _ in hits} & (alice - allowed))


def test_list_documents_by_visitor(owned_store):
    assert {d["name"] for d in owned_store.list_documents("bob")} == {"handbook.md", "product.pdf", "bob.txt"}
    assert {d["name"] for d in owned_store.list_documents()} == {"handbook.md", "product.pdf"}
    assert owned_store.count_uploads("bob") == 1


def test_delete_requires_the_owner(owned_store):
    alice_doc = next(d["id"] for d in owned_store.list_documents("alice") if d["name"] == "alice.txt")
    sample = next(d["id"] for d in owned_store.list_documents() if d["name"] == "handbook.md")
    assert not owned_store.delete_document(alice_doc, "bob")
    assert not owned_store.delete_document(sample, "bob")
    assert owned_store.delete_document(alice_doc, "alice")


def test_expired_uploads_are_deleted_but_samples_stay(owned_store):
    assert owned_store.delete_expired(max_age_minutes=60) == 0
    assert owned_store.delete_expired(max_age_minutes=-1) == 2  # everything counts as old
    assert owned_store.search("zebra", visitor="alice") == []
    assert len(owned_store.list_documents("alice")) == 2


def test_old_database_gets_owner_column(tmp_path):
    db = tmp_path / "old.db"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE documents (id INTEGER PRIMARY KEY, name TEXT NOT NULL, pages INTEGER, "
                     "chunks INTEGER NOT NULL, created_at TEXT NOT NULL)")
        conn.execute("INSERT INTO documents (name, pages, chunks, created_at) "
                     "VALUES ('private.pdf', 1, 0, '2020-01-01T00:00:00+00:00')")
    store = DocumentStore(db, FakeEmbedder())
    assert store.list_documents("anyone") == []  # old uploads must not become shared samples
    assert store.delete_expired(max_age_minutes=60) == 1
    assert store.add_document("a.txt", [Chunk(None, "hello")], owner="alice")["sample"] is False
