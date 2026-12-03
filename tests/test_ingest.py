import logging

import pytest

from answerable_rag.config import Settings
from answerable_rag.ingest import IngestError, chunk_text, ingest_bytes, ingest_folder, safe_filename
from answerable_rag.store import Store

TEXT = " ".join(f"w{i}" for i in range(50))


def make_pdf(text: str) -> bytes:
    content = f"BT /F1 12 Tf 72 700 Td ({text}) Tj ET".encode()
    objs = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>",
        b"<</Length %d>>\nstream\n" % len(content) + content + b"\nendstream",
        b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
    ]
    out = b"%PDF-1.4\n"
    offsets = []
    for i, o in enumerate(objs, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<</Size %d/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return out


def test_chunk_counts_overlap_offsets():
    chunks = chunk_text(TEXT, "doc", size=20, overlap=0.15)
    assert [c.chunk_id for c in chunks] == ["doc#0", "doc#1", "doc#2"]
    assert all(TEXT[c.start : c.end] == c.text for c in chunks)
    assert chunks[0].text.split()[-3:] == chunks[1].text.split()[:3]
    assert chunks[1].text.split()[0] == "w17" and chunks[2].text.split()[-1] == "w49"


def test_chunking_is_deterministic_and_skips_empty():
    assert chunk_text(TEXT, "d", 20) == chunk_text(TEXT, "d", 20)
    assert chunk_text("   \n\t ", "d") == []


@pytest.mark.parametrize("name", ["../x.md", "a/../../b.md", "a\\b.md", "", ".hidden.md", "x.exe", "C:evil.md"])
def test_bad_names_rejected(name):
    with pytest.raises(IngestError):
        safe_filename(name)


def test_empty_file_yields_zero_chunks():
    store = Store()
    rep = ingest_bytes(store, "empty.md", b"", Settings())
    assert rep.chunks == 0 and store.count_chunks() == 0


def test_reingest_is_idempotent_and_change_replaces():
    store, s = Store(), Settings(chunk_tokens=20)
    data = TEXT.encode()
    first = ingest_bytes(store, "a.md", data, s)
    n = store.count_chunks()
    ids = [c.chunk_id for c in store.all_chunks()]
    second = ingest_bytes(store, "a.md", data, s)
    assert second.skipped and not first.skipped
    assert store.count_chunks() == n and [c.chunk_id for c in store.all_chunks()] == ids
    ingest_bytes(store, "a.md", b"short new text", s)
    assert store.count_chunks() == 1


def test_oversize_and_chunk_limit_rejected():
    store = Store()
    with pytest.raises(IngestError, match="limit"):
        ingest_bytes(store, "a.md", b"x" * 20, Settings(max_file_bytes=10))
    with pytest.raises(IngestError, match="Chunk limit"):
        ingest_bytes(store, "b.md", TEXT.encode(), Settings(chunk_tokens=20, max_chunks=2))


def test_invalid_utf8_is_replaced():
    store = Store()
    ingest_bytes(store, "bad.txt", b"hello \xff\xfe world", Settings())
    assert "hello" in store.all_chunks()[0].text


def test_pdf_read_and_scanned_page_warning(caplog):
    store = Store()
    rep = ingest_bytes(store, "doc.pdf", make_pdf("Hello world from the pdf"), Settings())
    assert rep.chunks == 1 and "pdf" in store.all_chunks()[0].text
    with caplog.at_level(logging.WARNING):
        blank = ingest_bytes(Store(), "scan.pdf", make_pdf(""), Settings())
    assert blank.chunks == 0 and "scanned PDF" in caplog.text


def test_folder_ingest_is_stable_across_runs(tmp_path):
    (tmp_path / "one.md").write_text("alpha beta gamma", encoding="utf-8")
    (tmp_path / "two.txt").write_text("delta epsilon", encoding="utf-8")
    (tmp_path / "skip.bin").write_bytes(b"zz")
    ids = []
    for _ in range(2):
        store = Store()
        ingest_folder(store, tmp_path, Settings())
        ids.append([c.chunk_id for c in store.all_chunks()])
    assert ids[0] == ids[1] == ["one#0", "two#0"]
    with pytest.raises(IngestError):
        ingest_folder(Store(), tmp_path / "missing", Settings())
