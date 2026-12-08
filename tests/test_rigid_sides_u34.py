"""U34: all moving source ink on one side of an edit takes one common vector."""
import numpy as np
import pytest

from pdf_patch import scan_move
from pdf_patch.scan_types import Move, ScanRefusal, Window


def _window(boxes, specks=()):
    samples = np.full((40, 260, 1), 255, np.uint8)
    for l, t, r, b in (*boxes, *specks):
        samples[t:b, l:r] = 0
    identity = (1., 0., 0., 1., 0., 0.)
    return Window(1, samples.shape[:2], (), {"image": samples}, "image", {"image": identity},
                  "bilevel", False, identity, (0, 0), "source", ())


OWN = (10, 10, 40, 30)
PEERS = [(60, 10, 80, 30), (100, 10, 125, 30), (140, 10, 150, 30)]


def _registration(specks=()):
    return scan_move.register_clusters(_window([OWN, *PEERS], specks), OWN, PEERS, "left")


def _peer_moves(reg, shifts):
    peers = [i for i, c in enumerate(reg.clusters) if c.kind == "peer"]
    return tuple(Move(i, (dx, 0)) for i, dx in zip(peers, shifts))


def test_uniform_side_is_unchanged():
    reg = _registration()
    moves = _peer_moves(reg, (30, 30, 30))
    assert scan_move.rigid_sides(reg, moves) == moves


def test_mixed_side_takes_the_farthest_vector_and_keeps_every_gap():
    reg = _registration()
    moves = _peer_moves(reg, (34, 32, 30))
    rigid = scan_move.rigid_sides(reg, moves)
    assert {m.shift for m in rigid} == {(30, 0)}
    window = _window([OWN, *PEERS])
    after = scan_move.transplant(window, rigid, reg).layers["image"]
    for move in rigid:
        sy, sx, dy, dx = scan_move._indices(reg, move)
        np.testing.assert_array_equal(after[dy, dx], window.layers["image"][sy, sx])


def test_stationary_ink_selects_the_largest_clear_common_vector():
    # A speck sits where the last word lands with 30 or 29 px. The planned
    # moves dodged it with one word only; the side now shares 28 px.
    reg = _registration(specks=[(178, 12, 180, 14)])
    blocked = tuple(Move(m.cluster, (30, 0)) for m in _peer_moves(reg, (30, 30, 30)))
    with pytest.raises(ScanRefusal):
        scan_move.footprints(reg, blocked)
    rigid = scan_move.rigid_sides(reg, _peer_moves(reg, (34, 28, 30)))
    assert {m.shift for m in rigid} == {(28, 0)}


def test_no_common_vector_keeps_the_planned_moves():
    # Every common vector between the smallest and the farthest one meets the speck.
    reg = _registration(specks=[(176, 12, 182, 14)])
    moves = _peer_moves(reg, (34, 32, 30))
    assert scan_move.rigid_sides(reg, moves) == moves
