"""Make the Zenodo version of a release tag.

Run from a checkout of the tag, by the reusable workflow `.github/workflows/zenodo.yml`:

    python tools/zenodo/release.py --repo Agience/entroptics-jlens --tag v0.1.4 --pdf research/PAPER.pdf

The token is read from the ZENODO_TOKEN environment variable and never printed.

The version holds two files: the GitHub archive of the tag, named <repo>-<tag>.zip, and the paper
PDF from the tag, named <repo>-<tag>.pdf. The description opens with a "Paper (PDF)" link to that
file, so a reader opens the paper without unpacking the zip. The rest of the metadata is the tag's
`.zenodo.json`, with `version` checked against the tag.

The record is found from its concept DOI: the top-level `doi:` in CITATION.cff, or the
`isVersionOf` identifier in `.zenodo.json`. A tag whose version is already the latest on Zenodo,
with its paper, is skipped, so a re-run or a moved tag makes no second version. The latest version
without the paper was made by Zenodo's GitHub webhook, which must be off for the repository, and
the run fails and says so. A draft left by a failed run is
reused: Zenodo hands back the open draft from `newversion`, and its files are replaced.

Standard library only, so the workflow needs nothing but Python.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import html
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

API = "https://zenodo.org/api"


class ZenodoError(RuntimeError):
    pass


def http(method, url, token, body=None, ctype=None):
    """One request. JSON responses come back parsed, anything else as bytes."""
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    if ctype:
        headers["Content-Type"] = ctype
    req = urllib.request.Request(url, data=body, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            raw = r.read()
            kind = r.headers.get("Content-Type", "")
    except urllib.error.HTTPError as e:
        detail = e.read()[:400].decode("utf-8", "replace")
        raise ZenodoError(f"{method} {url.split('?')[0]} -> {e.code}: {detail}") from None
    if "json" in kind and raw:
        return json.loads(raw)
    return raw


def concept_doi(root: Path) -> str:
    cff = root / "CITATION.cff"
    if cff.exists():
        m = re.search(r'^doi:\s*"?([^"\s]+)"?\s*$', cff.read_text(encoding="utf-8"), re.M)
        if m:
            return m.group(1)
    meta = json.loads((root / ".zenodo.json").read_text(encoding="utf-8"))
    for rel in meta.get("related_identifiers", []):
        if rel.get("relation") == "isVersionOf" and rel.get("scheme") == "doi":
            return rel["identifier"]
    raise ZenodoError("no concept DOI: CITATION.cff has no doi: and .zenodo.json no isVersionOf")


def record_id(doi: str) -> str:
    m = re.search(r"zenodo\.(\d+)$", doi)
    if not m:
        raise ZenodoError(f"{doi} is not a Zenodo DOI")
    return m.group(1)


def paper_link(records: str, recid, name: str) -> str:
    url = f"{records}/{recid}/files/{name}?download=1"
    return f'<p><a href="{html.escape(url)}">Paper (PDF)</a></p>'


def release(repo: str, tag: str, pdf: str, root: Path, token: str, api: str = API,
            request=http, today=None) -> str:
    """Make the version and return its DOI, or "" when the tag is already the latest."""
    name = repo.rsplit("/", 1)[-1]
    version = tag[1:] if tag.startswith("v") else tag
    meta = json.loads((root / ".zenodo.json").read_text(encoding="utf-8"))
    if str(meta.get("version", version)) != version:
        raise ZenodoError(f".zenodo.json version {meta['version']} does not match tag {tag}")
    paper = root / pdf
    if not paper.is_file():
        raise ZenodoError(f"the paper {pdf} is not in the tag")

    def call(method, url, body=None, ctype=None):
        return request(method, url, token, body, ctype)

    concept = call("GET", f"{api}/records/{record_id(concept_doi(root))}")
    concept_id = concept.get("conceptrecid") or concept["id"]
    latest = call("GET", f"{api}/records/{concept_id}/versions/latest")
    pdf_name = f"{name}-{tag}.pdf"
    if str(latest.get("metadata", {}).get("version")) == version:
        keys = {f.get("key") or f.get("filename") for f in latest.get("files", [])}
        if pdf_name not in keys:
            raise ZenodoError(f"Zenodo already has {version} without {pdf_name}: its GitHub webhook "
                              f"made the version. Turn the webhook off for {repo}.")
        print(f"{name} {version} is already the latest Zenodo version; nothing to do")
        return ""

    made = call("POST", f"{api}/deposit/depositions/{latest['id']}/actions/newversion")
    draft = call("GET", made["links"]["latest_draft"])
    for f in draft.get("files", []):
        call("DELETE", f"{draft['links']['self']}/files/{f['id']}")

    zip_bytes = request("GET", f"https://github.com/{repo}/archive/refs/tags/{tag}.zip", None)
    if not isinstance(zip_bytes, (bytes, bytearray)) or not zip_bytes.startswith(b"PK"):
        raise ZenodoError(f"the GitHub archive of {tag} is not a zip")
    bucket = draft["links"]["bucket"]
    call("PUT", f"{bucket}/{name}-{tag}.zip", bytes(zip_bytes), "application/octet-stream")
    call("PUT", f"{bucket}/{pdf_name}", paper.read_bytes(), "application/octet-stream")

    records = api[: -len("/api")] + "/records" if api.endswith("/api") else api + "/records"
    meta["version"] = version
    meta["publication_date"] = today or _dt.date.today().isoformat()
    meta["description"] = paper_link(records, draft["id"], pdf_name) + meta.get("description", "")
    call("PUT", draft["links"]["self"], json.dumps({"metadata": meta}).encode(), "application/json")
    done = call("POST", draft["links"]["publish"])
    doi = done.get("doi", "")
    print(f"{name} {version} published on Zenodo as {doi}")
    return doi


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--repo", required=True, help="owner/name on GitHub")
    p.add_argument("--tag", required=True)
    p.add_argument("--pdf", default="research/PAPER.pdf", help="the paper, relative to the checkout")
    p.add_argument("--root", default=".", help="the checkout of the tag")
    p.add_argument("--api", default=API)
    a = p.parse_args(argv)
    token = os.environ.get("ZENODO_TOKEN", "")
    if not token:
        print("::error::ZENODO_TOKEN is not set for this repository", file=sys.stderr)
        return 1
    try:
        release(a.repo, a.tag, a.pdf, Path(a.root), token, a.api)
    except ZenodoError as e:
        print(f"::error::{e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
