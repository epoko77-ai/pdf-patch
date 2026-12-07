"""Shared contract for scan editing (R40).

Implementer A (scan writer core: clone_edit, reflow, erase, overlay, fonts, scan_move, scan_synth) and
implementer B (registration, metrics, gate, session/UI: scanreg, scancheck, scanstyle, session, ui, web)
exchange only these types. Changing a field needs both sides and the lead.

Conventions
- "Window" coordinates are integer pixels of the upright view of ONE decoded image placement, in that
  image's native sample grid (no renderer pixmaps). Boxes are half-open (x0, y0, x1, y1).
- The advance axis is the reading direction of the line (x for horizontal text, y for an upright column).
- Masks are boolean arrays of the window shape unless stated otherwise.
- Nothing here opens a PDF. Only clone_edit.upright_window decodes; B's modules are pure NumPy on Window data.
- Patent guardrails (docs/PATENT-NOTES.md): no type here may outlive one edit. Do not cache Window, Cluster or
  any donor bitmap across edits, and never build a font program from them.
"""
from __future__ import annotations


from dataclasses import dataclass
from typing import Literal, TYPE_CHECKING

if TYPE_CHECKING:
    from .scan_tail import Tail

import numpy as np

Axis = Literal["x", "y"]
Box = tuple[int, int, int, int]
Kind = Literal["own", "peer", "foreign"]

REFUSAL_CODES = frozenset({
    "foreign_ink",           # the word is fused with a stroke/handwriting that cannot be separated
    "inseparable_ink",       # erase would destroy a protected mark crossing the word
    "not_print",             # target is handwriting or a drawing, not typeset print
    "no_room",               # the line/column has no room for the replacement under the same-line rule
    "direction_unknown",     # writing direction cannot be established from pixels
    "no_matching_typeface",  # no stock face matches the measured class closely enough
    "too_coarse",            # samples per x-height too low to synthesise within tolerance
    "neighbour_risk",        # moving the following words would damage them
    "ambiguous_target",      # the click does not identify one printed run
    "unverified_style",      # a required measurement is missing, so the result cannot be verified
    "exterior_damage",       # the self-check found pixels changed outside the planned edit
    "style_mismatch",        # the self-check found new ink off in height, stroke, colour or face class
})


@dataclass(frozen=True)
class Frame:
    advance: Axis      # reading axis in the window grid
    sign: int          # +1: left→right or top→bottom along `advance`; -1 otherwise
    glyph_rot: int     # 0, 90 or 270: rotation of glyph bodies relative to the window
    skew: float        # radians; measured baseline (or column centreline) slope


Affine6 = tuple[float, float, float, float, float, float]   # (a, b, c, d, e, f) as in pymupdf.Matrix


@dataclass(frozen=True)
class Window:
    """Decoded native samples around an edit. Produced only by clone_edit.upright_window / reopen_window (A).

    The window grid is the grid of `ink_layer` (for MRC: the mask grid). Coarser layers map into it through
    `layer_to_window`; a Move's integer shift is defined in the window grid and is mapped (nearest sample) for them.
    """
    page: int                                        # 1-based page number
    shape: tuple[int, int]                           # (height, width) of the window grid
    sources: tuple[tuple[int, int, Box], ...]        # (image xref, paint occurrence on the page, window box it covers)
    layers: dict[str, np.ndarray]                    # "image" for single images; "mask", "fg", "bg" for MRC
    ink_layer: str                                   # layer that carries ink coverage ("image" or "mask")
    layer_to_window: dict[str, Affine6]              # per layer: layer sample coords -> window px
    kind: Literal["bilevel", "gray", "rgb", "mrc"]
    lossy: bool                                      # True for JPEG/JPX/lossy JBIG2 sources
    to_page: Affine6                                 # window px -> unrotated page pt
    origin: tuple[int, int]                          # window (0, 0) in the ink layer's upright native grid
    revision: str                                    # fingerprint: source sample digest + revision prefix
    words: tuple[tuple[str, Box], ...]               # hidden/OCR text words over the window (text, window box);
                                                     # these are the `text_hints` passed to scanreg


@dataclass(frozen=True)
class Cluster:
    """A set of whole connected components (with fringe) treated as one unit (a word, or a foreign mark)."""
    bbox: Box
    mask: np.ndarray        # bool, shape (y1 - y0, x1 - x0); never clipped to a line band
    kind: Kind
    order: int              # position along the advance axis for own/peer clusters; -1 for foreign


@dataclass(frozen=True)
class Registration:
    frame: Frame
    band: tuple[int, int]                 # cross-axis extent of the line (column) in window px
    labels: np.ndarray                    # int32 component labels over the window, 0 = paper
    own: np.ndarray                       # target word ink + fringe
    foreign: np.ndarray                   # rules, strikes, handwriting, stamps near the target
    clusters: tuple[Cluster, ...]         # own + peers ordered along the advance axis, then foreign
    snapped: Box                          # target bbox after snapping the hint to whole components
    expanded: bool                        # the hint was grown or shrunk to the whole word
    straddle: tuple[int, ...]             # labels cut by the ORIGINAL hint edges (diagnostic)
    alignment: Literal["left", "right", "centre", "justified", "unknown"]
    confidence: dict[str, str]            # field -> "measured" | "inferred" | "unknown"
    stationary_specks: np.ndarray | None = None  # protected source ink on a 1-bit tail's native grid


@dataclass(frozen=True)
class LineMetrics:
    baseline: float                                  # cross-axis position (column centreline for vertical)
    class_heights: dict[str, float | None]           # "x", "cap", "asc", "desc", "digit", "cjk" (window px)
    class_source: dict[str, str]                     # per class: "own" | "peer" | "profile" | "unknown"
    stroke_h: float
    stroke_v: float
    color: tuple[float, ...]                         # core ink colour in the ink layer's colour space
    color_spread: float                              # CIEDE2000 spread of peer cores
    blur_sigma: float                                # measured edge spread (window px)
    noise: float                                     # paper noise (levels)
    pitch: float | None                              # cell pitch for mono/CJK lines (window px)
    mono: bool | None                                # fixed pitch, None when not measurable
    serif: bool | None                               # serif terminals, None when not measurable
    samples_per_xheight: float
    bilevel: bool


@dataclass(frozen=True)
class Move:
    cluster: int                 # index into Registration.clusters
    shift: tuple[int, int]       # integer (dx, dy) in the window grid; coarser layers use the mapped vector
                                 # (layer_to_window inverse) with nearest-sample copy


@dataclass(frozen=True)
class HiddenOp:
    kind: Literal["insert", "delete", "shift"]
    text: str                    # characters affected ("" allowed for pure shifts of an existing run)
    rect_pt: tuple[float, float, float, float]          # resulting position, unrotated page pt
    source_rect_pt: tuple[float, float, float, float] | None   # original position for delete/shift
    shift_pt: tuple[float, float]                        # (dx, dy) applied to an existing run, page pt


@dataclass(frozen=True)
class EditPlan:
    registration: Registration
    metrics: LineMetrics | None                      # None until scanreg.line_metrics exists (tranche 1)
    new_text: str
    placements: tuple[tuple[str, Box], ...]          # grapheme -> cell bbox in window px
    moves: tuple[Move, ...]
    permitted: np.ndarray                            # own ∪ new-ink footprint ∪ move source and destination footprints
    hidden_ops: tuple[HiddenOp, ...]                 # searchable-text operations
    switched_face: bool = False
    tail: Tail | None = None


@dataclass(frozen=True)
class Failure:
    code: str                    # one of REFUSAL_CODES, or a metric failure such as "height", "exterior"
    metric: str
    measured: float | None
    expected: float | None
    tolerance: float | None


@dataclass(frozen=True)
class Verdict:
    ok: bool
    failures: tuple[Failure, ...]
    retry_knob: str | None       # parameter a bounded retry should adjust ("size", "weight", "erase", "shift"), or None
    unchecked: tuple[str, ...] = ()   # checks that could not run (e.g. "style" without metrics, "jpx"); never counted as passed


@dataclass(frozen=True)
class GateInput:
    """What a scan writer hands to the gate for one operation: the source window and the plan it executed.

    Every scan writer result dict carries `"scan_gate": tuple[GateInput, ...]`. The gate re-decodes the
    written result with clone_edit.reopen_window(doc, before) on the open staged document, per operation.
    """
    before: Window
    plan: EditPlan


class ScanRefusal(ValueError):
    """A scan edit the product declines to save, with a stable code for the UI and the log."""

    def __init__(self, code: str, detail: dict | None = None):
        if code not in REFUSAL_CODES:
            raise ValueError(f"unknown scan refusal code: {code}")
        self.code = code
        self.detail = dict(detail or {})
        super().__init__(code)
