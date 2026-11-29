"""Edit log in XMP metadata. Old/new strings are deliberately NOT recorded (privacy);
the previous revision stays in the file through incremental saving."""

from __future__ import annotations

import datetime as _dt
from xml.sax.saxutils import escape

from . import __version__

NS = "urn:pdf-patch:ns:1.0"


def log_entry(*, page: int, rect, mode: str, when: str | None = None) -> dict:
    when = when or _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {"when": when, "page": page, "rect": [round(float(v), 2) for v in rect], "mode": mode, "tool": f"pdf-patch {__version__}"}


def _description(entries: list[dict]) -> str:
    items = "".join(
        "<rdf:li rdf:parseType=\"Resource\">"
        f"<pdfpatch:when>{escape(e['when'])}</pdfpatch:when>"
        f"<pdfpatch:page>{int(e['page'])}</pdfpatch:page>"
        f"<pdfpatch:rect>{' '.join(str(v) for v in e['rect'])}</pdfpatch:rect>"
        f"<pdfpatch:mode>{escape(e['mode'])}</pdfpatch:mode>"
        f"<pdfpatch:tool>{escape(e['tool'])}</pdfpatch:tool>"
        "</rdf:li>"
        for e in entries
    )
    return f'<rdf:Description rdf:about="" xmlns:pdfpatch="{NS}"><pdfpatch:Log><rdf:Seq>{items}</rdf:Seq></pdfpatch:Log></rdf:Description>'


def merged_xmp(existing: str, entries: list[dict]) -> str:
    """Append our Description to existing XMP (keeps everything else intact)."""
    desc = _description(entries)
    if existing and "</rdf:RDF>" in existing:
        i = existing.rindex("</rdf:RDF>")
        return existing[:i] + desc + existing[i:]
    return (
        '<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        f"{desc}</rdf:RDF></x:xmpmeta><?xpacket end=\"w\"?>"
    )


def write_log(doc, entries: list[dict]) -> None:
    doc.set_xml_metadata(merged_xmp(doc.get_xml_metadata() or "", entries))
