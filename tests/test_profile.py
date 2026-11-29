import io
import json

import pymupdf
import pytest

from pdf_patch import cli, profile
from pdf_patch.fields import Field


class Vault:
    def __init__(self):
        self.data = {}

    def get_password(self, service, key):
        assert service == profile.SERVICE
        return self.data.get(key)

    def set_password(self, service, key, value):
        assert len(value.encode("utf-16-le")) <= 2560
        self.data[key] = value

    def delete_password(self, service, key):
        del self.data[key]


@pytest.fixture
def vault(monkeypatch, tmp_path):
    fake = Vault()
    monkeypatch.setattr(profile, "_backend", lambda: fake)
    monkeypatch.setattr(profile.tempfile, "gettempdir", lambda: str(tmp_path))
    return fake


def test_chunked_merge_and_clear(vault):
    assert profile.load_profile() == {}
    data = dict.fromkeys(profile.ALIASES, "견본")
    data["주소"] = "긴주소로" * 1800
    profile.set_profile(data)
    assert len(vault.data) > 10
    profile.set_profile({"성명": "두번째"})
    assert profile.load_profile() == data | {"성명": "두번째"}
    profile.clear_profile()
    profile.clear_profile()
    assert vault.data == {}


def test_interrupted_write_keeps_last_complete_profile(vault, monkeypatch):
    profile.set_profile({"성명": "복구이름"})
    original = vault.set_password

    def interrupt(service, name, value):
        if name.endswith(".1"):
            raise RuntimeError("exception could contain supplied value")
        original(service, name, value)

    monkeypatch.setattr(vault, "set_password", interrupt)
    with pytest.raises(RuntimeError, match="^local profile vault unavailable$"):
        profile.set_profile({"주소": "긴주소" * 1000})
    assert profile.load_profile() == {"성명": "복구이름"}
    assert len(vault.data) == 2


@pytest.mark.parametrize("label", ["주민번호", "주민등록번호", profile.PREFIX])
def test_resident_prefix_opt_in_only(vault, label):
    with pytest.raises(ValueError):
        profile.set_profile({label: "010203-4000000"})
    assert not vault.data
    profile.set_profile({label: "010203-4000000"}, allow_resident_prefix=True)
    assert profile.load_profile() == {profile.PREFIX: "010203"}
    full = Field("a", 1, "cell", [], "주민등록번호")
    prefix = Field("b", 1, "cell", [], "주민등록번호(앞자리)")
    assert profile.match_profile([full, prefix]) == {"b": "010203"}
    assert profile.match_profile([full]) == {}


@pytest.mark.parametrize("value", ["0102034000000", "메모 010203-4000000", "０１０２０３－４００００００"])
def test_misfiled_resident_number(vault, value):
    with pytest.raises(ValueError):
        profile.set_profile({"주소": value})
    assert not vault.data


def test_opt_in_cli_hidden_by_default(vault, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO('{"성명": "비밀이름", "우편번호": "01234"}'))
    assert cli.main(["profile", "set", "--stdin"]) == 0
    assert capsys.readouterr().out == ""
    for flags in ([], ["--keys-only"]):
        assert cli.main(["profile", "show", *flags]) == 0
        assert json.loads(capsys.readouterr().out) == ["성명", "우편번호"]
    assert cli.main(["profile", "show", "--reveal"]) == 0
    assert json.loads(capsys.readouterr().out)["우편번호"] == "01234"
    monkeypatch.setattr(profile.getpass, "getpass", lambda _: "대화입력")
    assert cli.main(["profile", "set", "성명"]) == 0
    assert profile.load_profile()["성명"] == "대화입력"
    assert cli.main(["profile", "clear"]) == 0
    assert not vault.data


def test_matching_and_explicit_fill_precedence(vault, forms_dir, tmp_path, capsys):
    profile.set_profile({"성명": "비밀이름", "휴대전화": "010-0000-1234", "직위": "비밀직위"})
    annotation = Field("a", 1, "cell", [], "성 명(법인명)")
    assert profile.match_profile([annotation]) == {"a": "비밀이름"}
    src = forms_dir / "form01-native.pdf"
    dst = tmp_path / "out.pdf"
    assert cli.main(["fill", str(src), "-o", str(dst), "--profile", "--set", "성 명=직접입력"]) == 0
    report = str(capsys.readouterr())
    assert dst.read_bytes().startswith(src.read_bytes())
    with pymupdf.open(dst) as doc:
        text = doc[0].get_text()
        assert "직접입력" in text and "010-0000-1234" in text and "비밀이름" not in text
        for sensitive in ("비밀이름", "010-0000-1234", "비밀직위", "직접입력"):
            assert sensitive not in report + doc.get_xml_metadata()


def test_no_profile_read_during_ordinary_fill(monkeypatch, forms_dir, tmp_path):
    monkeypatch.setattr(profile, "_backend", lambda: pytest.fail("accessed keychain without opt-in"))
    assert cli.main(["fill", str(forms_dir / "form01-native.pdf"), "-o", str(tmp_path / "out.pdf"),
                     "--set", "성명=가"]) == 0


def test_english_and_korean_name_blanks(vault):
    profile.set_profile({"성명": "견본", "영문성명": "Example"})
    fields = [Field("a", 1, "cell", [], "성명(영문)"), Field("b", 1, "cell", [], "성명")]
    assert profile.match_profile(fields) == {"a": "Example", "b": "견본"}
