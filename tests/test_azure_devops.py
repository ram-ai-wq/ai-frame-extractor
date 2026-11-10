"""Azure DevOps client: response handling, resumable downloads and the ``ado-frames`` command."""
from __future__ import annotations

import re
import shutil

import pytest
import requests

import frame_extractor
from frame_extractor import azure_devops
from frame_extractor.azure_devops import (
    API_VERSION,
    MAX_RETRIES,
    AzureDevOpsError,
    _check,
    download_attachment,
    get_video_attachments,
    make_session,
)

ORG = "https://dev.azure.com/Org/"


class FakeResponse:
    """Just enough of ``requests.Response`` for the code under test."""

    def __init__(self, status_code=200, *, headers=None, json_data=None, text="", chunks=(), error=None):
        self.status_code = status_code
        self.headers = headers or {}
        self._json = json_data
        self.text = text
        self._chunks = list(chunks)
        self._error = error

    @property
    def ok(self):
        return self.status_code < 400

    def json(self):
        if self._json is None:
            raise ValueError("no JSON body")
        return self._json

    def iter_content(self, chunk_size):
        yield from self._chunks
        if self._error is not None:
            raise self._error

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


class FakeSession:
    """Replays ``responses`` in order; an exception instance is raised instead of returned."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls: list[tuple[str, dict]] = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


@pytest.fixture
def sleeps(monkeypatch):
    """Record the retry back-off instead of waiting for it."""
    waited: list[float] = []
    monkeypatch.setattr(azure_devops.time, "sleep", waited.append)
    return waited


# ---- session and response checks -----------------------------------------------------

def test_session_uses_basic_auth_with_the_pat_as_password():
    session = make_session("secret")
    assert session.auth == ("", "secret")
    assert session.headers["Accept"] == "application/json"


def test_check_accepts_successful_responses():
    assert _check(FakeResponse(200, headers={"Content-Type": "application/json"}), "testing") is None


@pytest.mark.parametrize("response, message", [
    (FakeResponse(401), "Unauthorized (401) while testing"),
    (FakeResponse(403), "Unauthorized (403) while testing"),
    (FakeResponse(203), "sign-in page"),
    (FakeResponse(200, headers={"Content-Type": "text/html; charset=utf-8"}), "sign-in page"),
    (FakeResponse(404), "Not found while testing"),
    (FakeResponse(500, json_data={"message": "boom"}), "HTTP 500 while testing: boom"),
    (FakeResponse(502, text="Bad gateway"), "HTTP 502 while testing: Bad gateway"),
])
def test_check_translates_failures(response, message):
    with pytest.raises(AzureDevOpsError, match=re.escape(message)):
        _check(response, "testing")


def test_check_truncates_long_error_messages():
    with pytest.raises(AzureDevOpsError) as excinfo:
        _check(FakeResponse(500, text="x" * 1000), "testing")
    assert len(str(excinfo.value)) < 400


# ---- work item attachments -----------------------------------------------------------

def relation(url, name=None, rel="AttachedFile"):
    return {"rel": rel, "url": url, "attributes": {"name": name, "resourceSize": 10} if name else {}}


def test_get_video_attachments_keeps_only_attached_videos():
    session = FakeSession(FakeResponse(200, json_data={"relations": [
        relation("https://x/attachments/1", "demo.mp4"),
        relation("https://x/attachments/2", "screenshot.png"),
        relation("https://x/attachments/3", "other.mp4", rel="ArtifactLink"),
        relation("https://x/attachments/4/My%20Clip.MOV"),  # name only available from the URL
    ]}))
    videos = get_video_attachments(session, ORG, 402221)
    assert [v["name"] for v in videos] == ["demo.mp4", "My Clip.MOV"]
    assert videos[0] == {"name": "demo.mp4", "url": "https://x/attachments/1", "size": 10}
    url, kwargs = session.calls[0]
    assert url == "https://dev.azure.com/Org/_apis/wit/workitems/402221"
    assert kwargs["params"] == {"$expand": "relations", "api-version": API_VERSION}


def test_get_video_attachments_without_relations():
    assert get_video_attachments(FakeSession(FakeResponse(200, json_data={})), ORG, 1) == []
    assert get_video_attachments(FakeSession(FakeResponse(200, json_data={"relations": None})), ORG, 1) == []


def test_get_video_attachments_reports_network_errors():
    with pytest.raises(AzureDevOpsError, match="Network error fetching work item 7: down"):
        get_video_attachments(FakeSession(requests.ConnectionError("down")), ORG, 7)


def test_get_video_attachments_reports_http_errors():
    with pytest.raises(AzureDevOpsError, match="Not found"):
        get_video_attachments(FakeSession(FakeResponse(404)), ORG, 7)


# ---- downloads -----------------------------------------------------------------------

def test_download_writes_the_file_and_removes_the_partial(tmp_path):
    dest = tmp_path / "videos" / "demo.mp4"
    session = FakeSession(FakeResponse(200, headers={"Content-Length": "6"}, chunks=[b"abc", b"def"]))
    assert download_attachment(session, "https://x/a", dest) == dest
    assert dest.read_bytes() == b"abcdef"
    assert not dest.with_suffix(".mp4.part").exists()
    _, kwargs = session.calls[0]
    assert "Range" not in kwargs["headers"]
    assert kwargs["params"] == {"download": "true", "api-version": API_VERSION}


def test_download_resumes_a_partial_file_with_a_range_request(tmp_path):
    dest = tmp_path / "demo.mp4"
    dest.with_suffix(".mp4.part").write_bytes(b"abc")
    session = FakeSession(FakeResponse(206, headers={"Content-Length": "3"}, chunks=[b"def"]))
    download_attachment(session, "https://x/a", dest)
    assert session.calls[0][1]["headers"]["Range"] == "bytes=3-"
    assert dest.read_bytes() == b"abcdef"


def test_download_restarts_when_the_server_ignores_the_range_header(tmp_path):
    dest = tmp_path / "demo.mp4"
    dest.with_suffix(".mp4.part").write_bytes(b"abc")
    session = FakeSession(FakeResponse(200, headers={"Content-Length": "6"}, chunks=[b"abcdef"]))
    download_attachment(session, "https://x/a", dest)
    assert dest.read_bytes() == b"abcdef"


def test_download_treats_range_not_satisfiable_as_complete(tmp_path):
    dest = tmp_path / "demo.mp4"
    dest.with_suffix(".mp4.part").write_bytes(b"abcdef")
    download_attachment(FakeSession(FakeResponse(416)), "https://x/a", dest)
    assert dest.read_bytes() == b"abcdef"


def test_download_retries_and_resumes_after_a_dropped_connection(tmp_path, sleeps):
    dest = tmp_path / "demo.mp4"
    session = FakeSession(
        FakeResponse(200, headers={"Content-Length": "6"}, chunks=[b"abc"],
                     error=requests.exceptions.ChunkedEncodingError("cut")),
        FakeResponse(206, headers={"Content-Length": "3"}, chunks=[b"def"]),
    )
    download_attachment(session, "https://x/a", dest)
    assert dest.read_bytes() == b"abcdef"
    assert session.calls[1][1]["headers"]["Range"] == "bytes=3-"
    assert sleeps == [2]


def test_download_retries_connection_errors(tmp_path, sleeps):
    dest = tmp_path / "demo.mp4"
    session = FakeSession(requests.ConnectionError("down"), requests.Timeout("slow"),
                          FakeResponse(200, headers={"Content-Length": "3"}, chunks=[b"abc"]))
    download_attachment(session, "https://x/a", dest)
    assert dest.read_bytes() == b"abc"
    assert sleeps == [2, 4]


def test_download_gives_up_after_the_maximum_number_of_attempts(tmp_path, sleeps):
    session = FakeSession(*[requests.ConnectionError("down")] * MAX_RETRIES)
    with pytest.raises(AzureDevOpsError, match=f"after {MAX_RETRIES} attempts"):
        download_attachment(session, "https://x/a", tmp_path / "demo.mp4")
    assert sleeps == [2 ** attempt for attempt in range(1, MAX_RETRIES)]
    assert not (tmp_path / "demo.mp4").exists()


def test_download_does_not_retry_http_errors(tmp_path, sleeps):
    session = FakeSession(FakeResponse(401))
    with pytest.raises(AzureDevOpsError, match="Unauthorized"):
        download_attachment(session, "https://x/a", tmp_path / "demo.mp4")
    assert sleeps == [] and len(session.calls) == 1


# ---- ado-frames command ----------------------------------------------------------------

@pytest.fixture
def clean_environment(monkeypatch):
    monkeypatch.delenv("AZURE_DEVOPS_PAT", raising=False)
    monkeypatch.delenv("AZURE_DEVOPS_ORG_URL", raising=False)


def test_main_requires_a_pat(clean_environment, capsys):
    assert azure_devops.main(["1", "--org-url", ORG]) == 2
    assert "AZURE_DEVOPS_PAT" in capsys.readouterr().err


def test_main_requires_an_organization_url(clean_environment, monkeypatch, capsys):
    monkeypatch.setenv("AZURE_DEVOPS_PAT", "secret")
    assert azure_devops.main(["1"]) == 2
    assert "--org-url" in capsys.readouterr().err


def test_main_prefers_the_environment_pat_over_the_command_line(clean_environment, monkeypatch):
    monkeypatch.setenv("AZURE_DEVOPS_PAT", "from-env")
    used: list[str] = []
    monkeypatch.setattr(azure_devops, "make_session", lambda pat: used.append(pat) or object())
    monkeypatch.setattr(azure_devops, "get_video_attachments", lambda *args: [])
    assert azure_devops.main(["1", "--org-url", ORG, "--pat", "from-cli"]) == 3
    assert used == ["from-env"]


def test_main_reports_work_items_without_videos(clean_environment, monkeypatch, capsys):
    monkeypatch.setenv("AZURE_DEVOPS_PAT", "secret")
    monkeypatch.setattr(azure_devops, "get_video_attachments", lambda *args: [])
    assert azure_devops.main(["42", "--org-url", ORG]) == 3
    assert "Work Item 42 has no video attachments" in capsys.readouterr().err


def test_main_reports_azure_devops_errors(clean_environment, monkeypatch, capsys):
    def fail(*args):
        raise AzureDevOpsError("nope")

    monkeypatch.setenv("AZURE_DEVOPS_PAT", "secret")
    monkeypatch.setattr(azure_devops, "get_video_attachments", fail)
    assert azure_devops.main(["42", "--org-url", ORG]) == 1
    assert "Error: nope" in capsys.readouterr().err


@pytest.fixture
def fake_download(monkeypatch, sample_video):
    """Replace the network download by a copy of the sample clip; returns the list of downloaded URLs."""
    downloaded: list[str] = []

    def copy(session, url, dest):
        downloaded.append(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(sample_video, dest)
        return dest

    monkeypatch.setattr(azure_devops, "download_attachment", copy)
    return downloaded


def test_main_downloads_the_first_video_and_extracts_frames(clean_environment, monkeypatch, tmp_path, capsys,
                                                            fake_download):
    monkeypatch.setenv("AZURE_DEVOPS_PAT", "secret")
    monkeypatch.setattr(azure_devops, "get_video_attachments", lambda *args: [
        {"name": "my video (1).mp4", "url": "https://x/1", "size": 1},
        {"name": "second.mp4", "url": "https://x/2", "size": 1},
    ])
    code = azure_devops.main(["7", "--org-url", ORG, "--downloads-dir", str(tmp_path / "dl"),
                              "-o", str(tmp_path / "frames"), "-s", "2"])
    assert code == 0
    assert fake_download == ["https://x/1"]
    assert (tmp_path / "dl" / "7_my_video__1_.mp4").is_file()  # unsafe characters are replaced
    assert len(list((tmp_path / "frames" / "7_my_video__1_").glob("*.jpg"))) == 3
    assert "Found 2 video attachment(s)" in capsys.readouterr().out


def test_main_processes_every_video_with_all(clean_environment, monkeypatch, tmp_path, fake_download):
    monkeypatch.setenv("AZURE_DEVOPS_PAT", "secret")
    monkeypatch.setattr(azure_devops, "get_video_attachments", lambda *args: [
        {"name": "a.mp4", "url": "https://x/1", "size": 1},
        {"name": "b.mp4", "url": "https://x/2", "size": 1},
    ])
    code = azure_devops.main(["7", "--org-url", ORG, "--downloads-dir", str(tmp_path / "dl"),
                              "-o", str(tmp_path / "frames"), "-s", "3", "--all"])
    assert code == 0
    assert fake_download == ["https://x/1", "https://x/2"]
    assert sorted(p.name for p in (tmp_path / "frames").iterdir()) == ["7_a", "7_b"]


def test_main_can_reuse_an_existing_download(clean_environment, monkeypatch, tmp_path, sample_video, fake_download):
    monkeypatch.setenv("AZURE_DEVOPS_PAT", "secret")
    monkeypatch.setattr(azure_devops, "get_video_attachments",
                        lambda *args: [{"name": "a.mp4", "url": "https://x/1", "size": 1}])
    downloads = tmp_path / "dl"
    downloads.mkdir()
    shutil.copyfile(sample_video, downloads / "7_a.mp4")
    code = azure_devops.main(["7", "--org-url", ORG, "--downloads-dir", str(downloads),
                              "-o", str(tmp_path / "frames"), "-s", "3", "--skip-existing"])
    assert code == 0
    assert fake_download == []


def test_main_uses_the_standard_folders_by_default(clean_environment, monkeypatch, user_dirs, fake_download):
    monkeypatch.setenv("AZURE_DEVOPS_PAT", "secret")
    monkeypatch.setattr(azure_devops, "get_video_attachments",
                        lambda *args: [{"name": "a.mp4", "url": "https://x/1", "size": 1}])
    assert azure_devops.main(["7", "--org-url", ORG, "-s", "3"]) == 0
    assert (user_dirs / "Downloads" / "frame-extractor" / "7_a.mp4").is_file()
    assert (user_dirs / "Pictures" / "frame-extractor" / "7_a" / "index.csv").is_file()


def test_org_url_defaults_to_the_environment(clean_environment, monkeypatch):
    monkeypatch.setenv("AZURE_DEVOPS_ORG_URL", "https://dev.azure.com/FromEnv")
    assert azure_devops.build_parser().parse_args(["1"]).org_url == "https://dev.azure.com/FromEnv"


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as excinfo:
        azure_devops.build_parser().parse_args(["--version"])
    assert excinfo.value.code == 0
    assert capsys.readouterr().out.strip() == f"ado-frames {frame_extractor.__version__}"
