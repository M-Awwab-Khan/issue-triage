from pathlib import Path

from triage.rag import corpus as c

RST = """.. _doc_x:

Page title
==========

Intro text that is long enough to stand on its own as a section of documentation about this page,
with more than one hundred and twenty characters in total so it is not merged away.

.. figure:: img/a.webp
   :alt: a picture

   caption of the picture

First part
----------

See :ref:`Node<class_Node>` and :class:`Node2D` for details. This part also has enough words in it
to be longer than the minimum chunk size that the corpus builder uses for a section.

Tiny
~~~~

short

Second part
-----------

Another body that is long enough to be its own chunk, describing the second part of the page in
a few sentences so that the builder keeps it separate from the first part.
"""


def test_sections_follow_heading_levels() -> None:
    secs = c.split_sections(RST)
    paths = [p for p, _ in secs]
    assert ["Page title"] in paths
    assert ["Page title", "First part", "Tiny"] in paths
    assert ["Page title", "Second part"] in paths


def test_clean_drops_figures_and_role_markup() -> None:
    body = dict((tuple(p), b) for p, b in c.split_sections(RST))[("Page title",)]
    text = c.clean(body)
    assert "figure" not in text and "caption" not in text
    text2 = c.clean("See :ref:`Node<class_Node>` and :class:`Node2D`.")
    assert text2 == "See Node and Node2D."


def test_short_section_is_merged_and_chunks_carry_citation_fields(tmp_path: Path) -> None:
    f = tmp_path / "tutorials" / "x.rst"
    f.parent.mkdir()
    f.write_text(RST, encoding="utf-8")
    chunks = c.chunk_file(tmp_path, f)
    assert all(ch.url.startswith(c.BASE_URL + "tutorials/x.html") for ch in chunks)
    assert any(ch.url.endswith("#first-part") for ch in chunks)
    assert any("Tiny\nshort" in ch.text for ch in chunks)  # merged into the next section
    assert not any(ch.headings[-1:] == ["Tiny"] for ch in chunks)
    assert len({ch.chunk_id for ch in chunks}) == len(chunks)


def test_pack_splits_on_paragraphs() -> None:
    text = "\n\n".join(["a" * 100] * 30)
    pieces = c.pack(text, limit=1000)
    assert len(pieces) > 1
    assert all(len(p) <= 1000 for p in pieces)
    assert "\n\n".join(pieces) == text


def test_repeated_heading_gets_unique_chunk_ids(tmp_path: Path) -> None:
    body = "A sentence that is long enough to make a section of its own in this test page. " * 3
    rst = f"Title\n=====\n\nStep\n----\n\n{body}\n\nStep\n----\n\n{body}\n"
    f = tmp_path / "tutorials" / "y.rst"
    f.parent.mkdir()
    f.write_text(rst, encoding="utf-8")
    ids = [ch.chunk_id for ch in c.chunk_file(tmp_path, f)]
    assert len(ids) == len(set(ids)) and len(ids) >= 2
