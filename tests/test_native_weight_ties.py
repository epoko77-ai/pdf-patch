"""Fallbacks compare measured ink within the available vector-weight class."""
import pytest

from pdf_patch import fonts, reflow


@pytest.mark.parametrize(("weights", "costs", "expected"), [
    ((400, 400), (.06, .04), 1),  # Equal metadata cannot distinguish the outlines.
    ((600, 400), (.06, .04), 1),  # Both miss the declared weight.
    ((700, 400), (.06, .04), 0),  # The matching master has priority.
    ((700, 700), (.06, .04), 1),
])
def test_fallback_weight_orders_available_outlines(monkeypatch, weights, costs, expected):
    monkeypatch.setattr(fonts, "_face_weight", lambda path, number: weights[number])
    assert min(range(2), key=lambda i: fonts.vector_weight_cost("face", i, (700, None), costs[i])) == expected


def test_reflow_primary_tolerance_respects_declared_weight(monkeypatch):
    # The exact primary wins close ink fits only among eligible masters. Both
    # planning and installation use this ranking for each missing character.
    chain = fonts.FontChain(("primary",), exact=True)
    monkeypatch.setattr(fonts, "style_faces", lambda path: [(path, 0), (path, 1)])
    monkeypatch.setattr(fonts, "face_ink", lambda path, number, samples: number)
    monkeypatch.setattr(reflow, "_fit_face", lambda samples, number: (None, (.001, .004)[number]))
    monkeypatch.setattr(fonts, "_face_weight", lambda path, number: (400, 700)[number])
    ranked = reflow._rank_fallback_candidates(chain, [chain.primary], {}, (700, None))
    assert [face for _, _, face, _ in ranked] == [1, 0]
