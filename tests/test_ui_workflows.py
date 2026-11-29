"""Exercise the paper-first UI's real HTTP handlers without requiring a listening socket."""

from __future__ import annotations

import base64
import io
import json
import re
from importlib.resources import files

import pymupdf
import pytest
from PIL import Image

from pdf_patch import i18n, overlay, profile, ui
from pdf_patch.assets import samples
from test_profile import Vault
from test_ui_upload import PORT, TOKEN, _dispatch


@pytest.fixture
def client():
    session = ui.Session(allow_ocr=False)
    handler = ui.make_handler(session, TOKEN, PORT)

    def call(path, body=None, *, mime=None, code=200):
        headers = {"X-Token": TOKEN}
        if mime:
            headers["Content-Type"] = mime
        raw = body if isinstance(body, bytes) else json.dumps(body).encode() if body is not None else b""
        status, headers, result = _dispatch(handler, "GET" if body is None else "POST", path, headers=headers, body=raw)
        assert status == code, result[:400]
        return json.loads(result) if headers["content-type"].startswith("application/json") else result

    try:
        yield call
    finally:
        session.close()


POST_ROUTES = ("upload", "resume", "sample", "seal", "stamp", "format", "profile/match", "profile/save", "profile/apply",
               "check", "publish", "submission", "verify", "ocr", "value", "preview", "style", "free", "delete",
               "undo", "redo", "recipe", "save", "resize")
GET_ROUTES = ("info", "sample-cover", "published", "submission-page/1", "page/1", "thumb/1", "recipe", "download")


@pytest.mark.parametrize("bad_host", [True, False])
def test_route_access_boundaries(bad_host):
    session = ui.Session()
    handler = ui.make_handler(session, TOKEN, PORT)
    try:
        for method, routes in [("GET", GET_ROUTES), ("POST", POST_ROUTES)]:
            for route in routes:
                headers = {"Host": "other.invalid", "X-Token": TOKEN} if bad_host else {"X-Token": "wrong"}
                assert _dispatch(handler, method, "/api/" + route, headers=headers)[0] == 403
        for path in ("/", "/ui/app.css", "/ui/app.js"):
            assert _dispatch(handler, "GET", path, headers={"Host": "other.invalid"})[0] == 403
        status, headers, _ = _dispatch(handler, "GET", "/")
        assert status == 200 and "'unsafe-inline'" not in headers["content-security-policy"]
        assert headers["referrer-policy"] == "no-referrer"
        for route in ("seal", "submission", "upload"):
            headers = {"X-Token": TOKEN, "Content-Length": str(ui.MAX_UPLOAD_BYTES+1),
                       "Content-Type": "image/png" if route == "seal" else "application/pdf"}
            assert _dispatch(handler, "POST", "/api/"+route, headers=headers)[0] == 413
    finally:
        session.close()


def test_ui_resources_and_messages(client):
    assert b'data-mode="4"' in client("/")
    js = client("/ui/app.js").decode()
    assert b"--focus:" in client("/ui/app.css")
    assert client("/api/sample-cover").startswith(b"\x89PNG")
    keys = re.findall(r'"((?:ui|err)\.[a-zA-Z]+)"', js)
    assert set(keys) <= i18n.catalog("en").keys()
    client("/ui/missing", code=404)
    client("/api/ocr", {"page": 1, "doc_id": 1}, code=400)


def test_desktop_coach_preference_on_another_port():
    session = ui.Session()
    try:
        for port in (PORT, PORT + 1):
            handler = ui.make_handler(session, TOKEN, port)
            headers = {"X-Token": TOKEN, "Host": f"127.0.0.1:{port}"}
            if port != PORT:
                headers["Cookie"] = "pdf-patch.coach-seen=1"
            status, _, result = _dispatch(handler, "GET", "/api/info", headers=headers)
            assert status == 200
            assert bool(json.loads(result).get("coach_seen")) == (port != PORT)
    finally:
        session.close()


def test_bundled_samples_three_entries_and_original(client):
    form = client("/api/sample", {"kind": "native"})
    source = files(samples).joinpath(samples.SAMPLES["native"]).read_bytes()
    fields = form["fields"][:3]
    before = client("/api/page/1?original=1")
    for f, value in zip(fields, ("Min", "2001. 2. 3.", "Seoul")):
        client("/api/value", {"id": f["id"], "value": value})
    saved = client("/api/download")
    assert saved.startswith(source)
    with pymupdf.open(stream=saved) as doc:
        assert all(doc[0].search_for(value) for value in ("Min", "2001. 2. 3.", "Seoul"))
    assert client("/api/page/1?original=1") == before != client("/api/page/1")
    assert client("/api/check", {}) == {"issues": []}
    scan = client("/api/sample", {"kind": "scan"})
    assert scan["scanned_pages"] == [1] and not scan["values"]
    client("/api/sample", {"kind": "../no"}, code=400)
    assert client("/api/info")["doc_id"] == scan["doc_id"]


def test_seal_and_signature_history_and_recipe(client):
    state = client("/api/sample", {"kind": "native"})
    src = files(samples).joinpath(samples.SAMPLES["native"]).read_bytes()
    seal_url = "/api/seal?doc=" + str(state["doc_id"])
    client(seal_url, b"broken", mime="image/png", code=400)
    client(seal_url, b"broken", mime="text/plain", code=415)
    seal = client(seal_url, files(samples).joinpath(samples.SEAL).read_bytes(), mime="image/jpeg")
    with Image.open(io.BytesIO(base64.b64decode(seal["png"]))) as image:
        assert image.mode == "RGBA" and image.getchannel("A").getextrema()[0] == 0
    field = state["fields"][-1]["id"]
    assert client("/api/stamp", {"id": field, "seal_id": seal["id"]})["marked"] == [field]
    assert client("/api/download").startswith(src)
    first = client("/api/page/1")
    client("/api/stamp", {"id": field, "strokes": [[[0, 0], [80, 20], [100, 5]]]})
    with pymupdf.open(stream=client("/api/download")) as doc, pymupdf.open(stream=src) as original:
        assert len(doc[0].get_drawings()) > len(original[0].get_drawings())
    client("/api/stamp", {"id": field, "strokes": [[[1001, 0]]]}, code=400)
    recipe = client("/api/recipe")
    client("/api/undo", {})
    assert client("/api/page/1") == first
    client("/api/redo", {})
    expected = client("/api/page/1")
    client("/api/sample", {"kind": "native"})
    client("/api/recipe", {"recipe": recipe})
    assert client("/api/page/1") == expected


def test_keychain_requires_consent_and_excludes_profile_from_recipe(client, monkeypatch, tmp_path):
    fake = Vault()
    monkeypatch.setattr(profile, "_backend", lambda: fake)
    monkeypatch.setattr(profile.tempfile, "gettempdir", lambda: str(tmp_path))
    client("/api/sample", {"kind": "native"})
    item = {"values": {"성명": "Private Name"}}
    client("/api/profile/save", item, code=400)
    assert not fake.data
    client("/api/profile/save", {**item, "consent": True})
    matches = client("/api/profile/match", {})["matches"]
    assert list(matches.values()) == ["Private Name"]
    state = client("/api/profile/apply", {"ids": list(matches)})
    assert state["values"] == matches
    assert "Private Name" not in json.dumps(client("/api/recipe"))
    with pymupdf.open(stream=client("/api/download")) as doc:
        assert "Private Name" not in doc.get_xml_metadata()
        assert doc[0].search_for("Private Name")


def test_format_helpers(client):
    for kind, value, expected in [("date", "2024-02-29", "2024. 2. 29."),
                                  ("business", "0010298765", "001-02-98765"),
                                  ("mobile", "01012345678", "010-1234-5678"),
                                  ("amount", "10,000", "금 일만원정")]:
        assert client("/api/format", {"kind": kind, "value": value})["value"] == expected
    client("/api/format", {"kind": "date", "value": "2026-02-29"}, code=400)


def test_publish_verify_and_role_boundaries(client, tmp_path):
    state = client("/api/sample", {"kind": "native"})
    source = files(samples).joinpath(samples.SAMPLES["native"]).read_bytes()
    name, office = state["fields"][:2]
    rules = [{"id": f["id"], "name": label, "kind": "text", "required": True, "role": role}
             for f, label, role in [(name, "Name", "applicant"), (office, "Office", "office")]]
    pub = client("/api/publish", {"issuer": "Demo", "fields": rules})
    issued = client("/api/published?id="+pub["publication"])
    assert issued.startswith(source)
    info = client("/api/upload", issued, mime="application/pdf")
    assert info["issued"] and info["fields"][1]["locked"]
    assert client("/api/check", {})["issues"] == [{"id": name["id"], "code": "required"}]
    for path, body in [("value", {"id": office["id"], "value": "x"}),
                       ("stamp", {"id": office["id"], "strokes": [[[1, 2]]]}),
                       ("delete", {"id": name["id"]}), ("free", {"page": 1, "x": 1, "y": 1}),
                       ("style", {"id": name["id"], "override": {"dy": 1}})]:
        client("/api/"+path, body, code=400)
    client("/api/stamp", {"id": name["id"], "display_rect": office["display_rect"],
                          "strokes": [[[0, 0], [80, 20]]]}, code=400)
    client("/api/value", {"id": name["id"], "value": "Private Name"})
    good = client("/api/download")
    assert good.startswith(issued)
    src = tmp_path / "filled.pdf"
    src.write_bytes(good)
    bad = tmp_path / "changed.pdf"
    with overlay.open_copy(str(src), str(bad)) as doc:
        doc[0].draw_rect((25, 22, 40, 35), fill=(0, 0, 0))
        overlay.save_incremental(doc)
    for data, verdict in [(good, "pass"), (bad.read_bytes(), "failed"), (source, "no_policy")]:
        sub = client("/api/submission", data, mime="application/pdf")
        assert client("/api/submission-page/1?id="+sub["submission"]).startswith(b"\x89PNG")
        result = client("/api/verify", {**sub, "reference": pub["template"] if data != source else None})
        assert result["status"] == verdict
        assert "Private Name" not in json.dumps(result)
        if verdict == "failed":
            assert result["regions"] and "outside_edit" in [v["code"] for v in result["violations"]]
    client("/api/submission", b"not pdf", mime="application/pdf", code=400)
    client("/api/verify", {**sub, "reference": '{"version":1,"version":1,"fields":[]}'}, code=400)
    client("/api/verify", {"submission": "obsolete"}, code=400)
    assert client("/api/info")["doc_id"] == info["doc_id"]
    reopened = client("/api/upload", good, mime="application/pdf")
    assert reopened["prefilled"] == [name["id"]]
    assert not client("/api/check", {})["issues"]
    assert reopened["can_resume"]
    restored = client("/api/resume", {})
    assert restored["values"] == {name["id"]: "Private Name"}
    client("/api/value", {"id": name["id"], "value": "New Name"})
    rebuilt = client("/api/download")
    assert rebuilt.startswith(issued)
    result = client("/api/verify", client("/api/submission", rebuilt, mime="application/pdf"))
    assert result["ok"] and result["revisions"]["post_policy_count"] == 1


def test_exclusive_checkboxes_survive_issue_and_reopen(client):
    state = client("/api/sample", {"kind": "native"})
    a, b = state["fields"][:2]
    rows = [{"id": f["id"], "name": f["id"], "role": "applicant", "kind": "checkbox", "required": False,
             "group": "choice"} for f in (a, b)]
    pub = client("/api/publish", {"issuer": "Test", "fields": rows})
    info = client("/api/upload", client("/api/published?id="+pub["publication"]), mime="application/pdf")
    assert {f["group"] for f in info["fields"][:2]} == {"choice"}
    client("/api/value", {"id": a["id"], "value": "v"})
    assert client("/api/value", {"id": b["id"], "value": "v"})["values"] == {b["id"]: "v"}
    receipt = client("/api/submission", client("/api/download"), mime="application/pdf")
    assert client("/api/verify", receipt)["ok"]


def test_manual_resize_undo_and_recipe(client):
    client("/api/sample", {"kind": "native"})
    field = client("/api/free", {"page": 1, "rect": [20, 20, 150, 55]})
    fid = field["id"]
    client("/api/resize", {"id": fid, "rect": [90, 40, 20, 5]}, code=400)
    new = [32, 30, 180, 64]
    state = client("/api/resize", {"id": fid, "rect": new})
    assert next(f for f in state["fields"] if f["id"] == fid)["display_rect"] == new
    before = client("/api/undo", {})
    assert next(f for f in before["fields"] if f["id"] == fid)["display_rect"] == field["display_rect"]
    client("/api/redo", {})
    recipe = client("/api/recipe")
    assert next(f for f in recipe["unfilled_fields"] if f["id"] == fid)["rect"] == new


def test_legacy_issued_recipe_with_geometric_signature(client):
    state = client("/api/sample", {"kind": "native"})
    sign, = [f for f in state["fields"] if f["kind"] == "sign"]
    rows = [{"id": sign["id"], "name": "Signature", "kind": "text", "required": False, "role": "applicant"}]
    issued = client("/api/publish", {"issuer": "Test", "fields": rows})
    client("/api/upload", client("/api/published?id=" + issued["publication"]), mime="application/pdf")
    recipe = client("/api/recipe")
    recipe.pop("operations")
    record = next(f for f in recipe["unfilled_fields"] if f["id"] == sign["id"])
    record["kind"] = "underline"
    record["style"].pop("sign_marker")
    for field in recipe["unfilled_fields"]:
        for key in ("purpose", "purpose_confidence", "reason"):
            field.pop(key)
    recipe["marks"] = {sign["id"]: {"strokes": [[[2, 3], [6, 1]]]}}
    restored = client("/api/recipe", {"recipe": recipe})
    assert restored["marked"] == [sign["id"]]
    assert next(f for f in restored["fields"] if f["id"] == sign["id"])["kind"] == "sign"


@pytest.mark.parametrize("legacy", [True, False])
def test_resized_recipe_keeps_field_purpose(client, legacy):
    state = client("/api/sample", {"kind": "native"})
    sign, = [f for f in state["fields"] if f["kind"] == "sign"]
    box = list(sign["display_rect"])
    box[0] += 2
    resized = client("/api/resize", {"id": sign["id"], "rect": box})
    recipe = client("/api/recipe")
    record = next(f for f in recipe["unfilled_fields"] if f["id"] == sign["id"])
    keys = ("purpose", "purpose_confidence", "reason")
    expected = {k: sign[k] for k in keys}
    assert expected["purpose"] == "signature" and expected["reason"]
    assert {k: record[k] for k in keys} == expected
    if legacy:
        for k in keys:
            record.pop(k)
    else:
        # Full records carry the classification from the session that wrote the recipe.
        record.update(reason="reviewed_signature", purpose_confidence=0.88)
        expected = {k: record[k] for k in keys}
    client("/api/sample", {"kind": "native"})
    restored = client("/api/recipe", {"recipe": recipe})
    field = next(f for f in restored["fields"] if f["id"] == sign["id"])
    assert {k: field[k] for k in keys} == expected
    assert field["display_rect"] == next(f["display_rect"] for f in resized["fields"] if f["id"] == sign["id"])
