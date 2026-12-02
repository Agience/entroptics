"""The tag-driven Zenodo step: each tag gives one version with the paper as its own file.

The deposit API is replaced by a recording fake, so these tests make no network call.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_SRC = Path(__file__).resolve().parents[2] / "tools" / "zenodo" / "release.py"
_spec = importlib.util.spec_from_file_location("zenodo_release", _SRC)
Z = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(Z)

API = "https://zenodo.invalid/api"
REPO = "Agience/entroptics-example"


def checkout(tmp_path, version="0.1.4", doi="10.5281/zenodo.100", cff=True, pdf=True):
    meta = {"title": "Example", "description": "<p>Abstract.</p>", "version": version,
            "related_identifiers": [{"identifier": "10.5281/zenodo.100",
                                     "relation": "isVersionOf", "scheme": "doi"}]}
    (tmp_path / ".zenodo.json").write_text(json.dumps(meta), encoding="utf-8")
    if cff:
        (tmp_path / "CITATION.cff").write_text(f'title: Example\ndoi: "{doi}"\nversion: {version}\n',
                                               encoding="utf-8")
    if pdf:
        (tmp_path / "research").mkdir()
        (tmp_path / "research" / "PAPER.pdf").write_bytes(b"%PDF-1.7 paper")
    return tmp_path


class FakeZenodo:
    def __init__(self, latest_version="0.1.3", carried=("old.zip", "old.pdf"), latest_files=()):
        self.calls = []
        self.latest_version = latest_version
        self.carried = carried
        self.latest_files = latest_files

    def __call__(self, method, url, token, body=None, ctype=None):
        self.calls.append((method, url, body, ctype))
        d = f"{API}/deposit/depositions/301"
        if method == "GET" and url == f"{API}/records/100":
            return {"id": 200, "conceptrecid": "100"}
        if method == "GET" and url == f"{API}/records/100/versions/latest":
            return {"id": 200, "metadata": {"version": self.latest_version},
                    "files": [{"key": n} for n in self.latest_files]}
        if method == "POST" and url == f"{API}/deposit/depositions/200/actions/newversion":
            return {"links": {"latest_draft": d}}
        if method == "GET" and url == d:
            return {"id": 301, "files": [{"id": f"f{i}", "filename": n}
                                         for i, n in enumerate(self.carried)],
                    "links": {"self": d, "bucket": f"{API}/files/b1", "publish": f"{d}/actions/publish"}}
        if method == "GET" and url.startswith("https://github.com/"):
            assert token is None, "the Zenodo token must not go to GitHub"
            return b"PK\x03\x04 zip"
        if method == "POST" and url == f"{d}/actions/publish":
            return {"doi": "10.5281/zenodo.301"}
        return {}

    def of(self, method):
        return [c for c in self.calls if c[0] == method]


def test_a_tag_gives_a_version_with_the_paper_as_its_own_file_and_a_link_to_it(tmp_path):
    root = checkout(tmp_path)
    z = FakeZenodo()
    doi = Z.release(REPO, "v0.1.4", "research/PAPER.pdf", root, "t", API, request=z,
                    today="2026-11-28")
    assert doi == "10.5281/zenodo.301"
    deleted = [c[1] for c in z.of("DELETE")]
    assert deleted == [f"{API}/deposit/depositions/301/files/f0",
                       f"{API}/deposit/depositions/301/files/f1"]
    uploads = {c[1]: c[2] for c in z.of("PUT") if "/files/b1/" in c[1]}
    assert uploads == {f"{API}/files/b1/entroptics-example-v0.1.4.zip": b"PK\x03\x04 zip",
                       f"{API}/files/b1/entroptics-example-v0.1.4.pdf": b"%PDF-1.7 paper"}
    [put_meta] = [c for c in z.of("PUT") if c[1] == f"{API}/deposit/depositions/301"]
    meta = json.loads(put_meta[2])["metadata"]
    assert meta["version"] == "0.1.4"
    assert meta["publication_date"] == "2026-11-28"
    assert meta["description"].startswith(
        '<p><a href="https://zenodo.invalid/records/301/files/entroptics-example-v0.1.4.pdf'
        '?download=1">Paper (PDF)</a></p>')
    assert meta["description"].endswith("<p>Abstract.</p>")
    assert z.calls[-1][:2] == ("POST", f"{API}/deposit/depositions/301/actions/publish")


def test_a_tag_already_on_zenodo_makes_no_second_version(tmp_path):
    root = checkout(tmp_path)
    z = FakeZenodo(latest_version="0.1.4",
                   latest_files=("entroptics-example-v0.1.4.zip", "entroptics-example-v0.1.4.pdf"))
    assert Z.release(REPO, "v0.1.4", "research/PAPER.pdf", root, "t", API, request=z) == ""
    assert z.of("POST") == [] and z.of("PUT") == [] and z.of("DELETE") == []


def test_a_version_the_webhook_made_without_the_paper_fails_and_names_the_webhook(tmp_path):
    root = checkout(tmp_path)
    z = FakeZenodo(latest_version="0.1.4", latest_files=("entroptics-example-v0.1.4.zip",))
    with pytest.raises(Z.ZenodoError, match="webhook"):
        Z.release(REPO, "v0.1.4", "research/PAPER.pdf", root, "t", API, request=z)
    assert z.of("POST") == [] and z.of("PUT") == [] and z.of("DELETE") == []


def test_a_tag_that_disagrees_with_zenodo_json_is_refused_before_any_request(tmp_path):
    root = checkout(tmp_path, version="0.1.3")
    z = FakeZenodo()
    with pytest.raises(Z.ZenodoError, match="does not match tag"):
        Z.release(REPO, "v0.1.4", "research/PAPER.pdf", root, "t", API, request=z)
    assert z.calls == []


def test_a_tag_without_its_paper_is_refused_before_any_request(tmp_path):
    root = checkout(tmp_path, pdf=False)
    z = FakeZenodo()
    with pytest.raises(Z.ZenodoError, match="is not in the tag"):
        Z.release(REPO, "v0.1.4", "research/PAPER.pdf", root, "t", API, request=z)
    assert z.calls == []


def test_the_concept_comes_from_citation_then_from_is_version_of(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    assert Z.concept_doi(checkout(tmp_path / "a", doi="10.5281/zenodo.7")) == "10.5281/zenodo.7"
    assert Z.concept_doi(checkout(tmp_path / "b", cff=False)) == "10.5281/zenodo.100"


def test_without_a_token_nothing_is_sent(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("ZENODO_TOKEN", raising=False)
    monkeypatch.setattr(Z, "http", lambda *a, **k: pytest.fail("a request was made"))
    assert Z.main(["--repo", REPO, "--tag", "v0.1.4", "--root", str(checkout(tmp_path))]) == 1
    assert "ZENODO_TOKEN" in capsys.readouterr().err
