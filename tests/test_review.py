import pytest

from euclidean.dataset.review import ProposalFile, ReviewError, apply_proposals

PROPOSALS = ProposalFile.model_validate({
    "proposed_by": "agent first pass",
    "proposed_on": "2026-12-17",
    "proposals": [
        {"id": "a", "proposal": "reviewed", "reason": "closing issue, labels match"},
        {"id": "b", "proposal": "rejected", "reason": "pr_text query names the fix"},
        {"id": "c", "proposal": "check", "reason": "mention-only link"},
    ],
})


def cases():
    return [{"id": i, "status": "candidate", "notes": "fix commit x"} for i in "abc"]


def test_accepting_applies_status_and_records_who_and_when():
    out, applied = apply_proposals(cases(), PROPOSALS, {"a", "b"}, reviewer="hanju", on="2026-12-20")
    assert applied == ["a", "b"]
    assert [c["status"] for c in out] == ["reviewed", "rejected", "candidate"]
    assert out[0]["notes"].endswith("REVIEW 2026-12-20 by hanju: accepted proposal (reviewed): closing issue, labels match")


def test_input_is_not_changed():
    original = cases()
    apply_proposals(original, PROPOSALS, {"a"}, reviewer="hanju", on="2026-12-20")
    assert original[0]["status"] == "candidate"


@pytest.mark.parametrize(
    "accept, message",
    [({"z"}, "no proposal"), ({"c"}, "by hand")],
)
def test_bad_accept_sets_are_refused(accept, message):
    with pytest.raises(ReviewError, match=message):
        apply_proposals(cases(), PROPOSALS, accept, reviewer="hanju", on="2026-12-20")


def test_only_candidates_change():
    current = cases()
    current[0]["status"] = "rejected"
    with pytest.raises(ReviewError, match="not a candidate"):
        apply_proposals(current, PROPOSALS, {"a"}, reviewer="hanju", on="2026-12-20")
