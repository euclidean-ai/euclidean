import random

import pytest

from euclidean.eval.evidence import Chunk, Document, EvidenceError, Span, locate, locate_once, score

TEXT = "".join(random.Random(7).choices("abcdefghijklmnopqrstuvwxyz", k=300))
DOCUMENT = Document("policy-2024", TEXT)
REQUIRED = Span(100, 160)
POLICY = Document("leave", "Leave carries over.\n\n  Unused days expire\n on 31 March, unless approved.\n\nUnused days are paid.")


def chunk(start, end, doc_id="policy-2024"):
    return Chunk(doc_id, TEXT[start:end])


@pytest.mark.parametrize("chunks, k, status, covered, missing", [
    pytest.param([chunk(90, 130), chunk(120, 160)], 10, "complete", 60, [], id="two overlapping chunks"),
    pytest.param([chunk(140, 160), chunk(100, 120), chunk(120, 140)], 10, "complete", 60, [], id="three, out of order"),
    pytest.param([chunk(90, 130), chunk(120, 140)], 10, "partial", 40, [Span(140, 160)], id="end cut off"),
    pytest.param([chunk(110, 120), chunk(130, 140)], 10, "partial", 20,
                 [Span(100, 110), Span(120, 130), Span(140, 160)], id="three gaps"),
    pytest.param([chunk(90, 130), chunk(90, 130)], 10, "partial", 30, [Span(130, 160)], id="same chunk twice"),
    pytest.param([chunk(100, 133)], 10, "partial", 33, [Span(133, 160)], id="just over half"),
    pytest.param([chunk(200, 260)], 10, "absent", 0, [REQUIRED], id="wrong part of the document"),
    pytest.param([chunk(0, 20), chunk(20, 40), chunk(40, 60), chunk(90, 170)], 3, "absent", 0, [REQUIRED],
                 id="fourth when k is 3"),
    pytest.param([chunk(0, 20), chunk(0, 20), chunk(90, 170)], 2, "absent", 0, [REQUIRED], id="duplicate uses a place"),
    pytest.param([], 10, "absent", 0, [REQUIRED], id="nothing returned"),
])
def test_score(chunks, k, status, covered, missing):
    coverage = score(DOCUMENT, REQUIRED, chunks, k)
    assert (coverage.status, coverage.covered, coverage.required) == (status, covered, 60)
    assert coverage.missing == tuple(missing)


def test_the_same_text_from_another_edition_does_not_count():
    coverage = score(DOCUMENT, REQUIRED, [chunk(90, 170, "policy-2023")], 10)
    assert (coverage.status, coverage.document_returned) == ("absent", False)


def test_the_right_document_can_come_back_without_the_passage():
    coverage = score(DOCUMENT, REQUIRED, [chunk(200, 260)], 10)
    assert (coverage.status, coverage.document_returned) == ("absent", True)


def test_a_line_break_between_two_chunks_is_not_missing_text():
    required = locate_once(POLICY, "Unused days expire on 31 March, unless approved.", "passage")
    chunks = [Chunk("leave", "Unused days expire"), Chunk("leave", "on 31 March, unless approved.")]
    assert score(POLICY, required, chunks, 10).status == "complete"


def test_locate_ignores_line_breaks_and_letter_case():
    quote = "unused days EXPIRE on 31\nMarch, unless approved."
    (span,) = locate(POLICY, quote)
    assert POLICY.text[span.start:span.end] == "Unused days expire\n on 31 March, unless approved."


def test_locate_lists_every_place():
    assert [POLICY.text[s.start:s.end] for s in locate(POLICY, "unused days")] == ["Unused days", "Unused days"]


def test_locate_keeps_positions_when_lowercase_is_longer():
    document = Document("d", "İİ the rule applies")
    assert locate(document, "The rule") == [Span(3, 11)]


@pytest.mark.parametrize("quote, times", [("Unused days", 2), ("Unused days expire on 30 April", 0), (" \n", 0)])
def test_a_quote_without_exactly_one_place_is_refused(quote, times):
    with pytest.raises(EvidenceError, match=f"the passage was found {times} times in leave"):
        locate_once(POLICY, quote, "the passage")


def test_a_chunk_that_cannot_be_placed_is_refused_and_never_called_absent():
    with pytest.raises(EvidenceError, match="returned chunk 2 was found 0 times in policy-2024"):
        score(DOCUMENT, REQUIRED, [chunk(200, 260), Chunk("policy-2024", "Title added by the application")], 10)


@pytest.mark.parametrize("required, k, message", [(REQUIRED, 0, "k must be"), (Span(5, 5), 10, "passage is empty")])
def test_score_refuses_input_it_cannot_measure(required, k, message):
    with pytest.raises(EvidenceError, match=message):
        score(DOCUMENT, required, [chunk(90, 170)], k)
