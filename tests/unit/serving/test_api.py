"""Tests for the web API with stub models, without deep learning."""

from __future__ import annotations

import io
import logging
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from object_search.cli import main
from object_search.retrieval.index import load_index
from object_search.serving import cli as serve_cli
from object_search.serving import guard
from object_search.serving.api import create_app
from object_search.serving.catalog import Catalog, Prediction
from object_search.serving.guard import MAX_UPLOAD_BYTES, ApiError, RateLimiter, Slots
from search_fixtures import StubClip, write_index
from training_fixtures import write_training_repo

LOCAL = "http://127.0.0.1"
KEY = "a-test-key-for-this-file"
SECRET = "secret detail"
CLASSES = ("kitchen_jug", "tableware_cup", "tableware_mug")


class StubModels(Catalog):
    """A catalog whose models call every photo a red jug."""

    def predict(self, photo: Any, top: int = 3) -> Prediction:
        shares = zip(CLASSES, (0.7, 0.2, 0.1), strict=True)
        return Prediction(tuple(shares)[:top], {"color": ("red", 0.8)})


class BrokenModels(StubModels):
    def predict(self, photo: Any, top: int = 3) -> Prediction:
        raise RuntimeError(SECRET)  # by name, because the log shows this line of code


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = write_training_repo(tmp_path_factory.mktemp("api"))
    write_index(root, root / "index")
    return root


def catalog(project: Path, kind: type[Catalog] = StubModels, clip: Any = None) -> Catalog:
    index = load_index(project / "index")
    models = {t: {"file": f"{t}.pt", "sha256": t} for t in ("classification", "attributes")}
    index.manifest["checkpoints"] = models
    index.manifest["clip_revision"] = "pinned"
    return kind(index, clip=clip or StubClip())


def client_for(project: Path, kind: type[Catalog] = StubModels, **options: Any) -> TestClient:
    options.setdefault("limiter", RateLimiter(0))
    return TestClient(create_app(catalog(project, kind), project, **options), LOCAL)


@pytest.fixture
def client(project: Path) -> Iterator[TestClient]:
    with client_for(project) as found:
        yield found


def picture(kind: str = "JPEG", size: tuple[int, int] = (40, 30)) -> bytes:
    file = io.BytesIO()
    Image.new("RGB", size, "red").save(file, kind)
    return file.getvalue()


def refused(response: Any, status: int, code: str) -> dict[str, Any]:
    assert response.status_code == status, response.text
    error = response.json()["error"]
    assert set(error) == {"code", "message", "request_id", "fields"}
    assert error["code"] == code
    assert error["request_id"] == response.headers["X-Request-ID"]
    return error


def test_health_classes_and_attributes(client: TestClient) -> None:
    health = client.get("/v1/health").json()
    assert health["status"] == "ok"
    assert health["models"] == {"classification": "classification", "attributes": "attributes"}
    assert (health["clip"], health["dataset"], len(health["index"])) == ("pinned", "v1", 16)

    classes = client.get("/v1/classes").json()["classes"]
    assert [found["class_label"] for found in classes] == list(CLASSES)
    assert classes[0] == {"class_label": "kitchen_jug", "name": "jug", "domain": "kitchen"}
    assert "red" in client.get("/v1/attributes").json()["color"]


def test_search_by_text_uses_the_models_or_clip(client: TestClient) -> None:
    known = client.post("/v1/search", json={"query": "red pitcher", "k": 2}).json()
    assert known["method"] == "finetuned"
    assert len(known["results"]) == 2
    assert known["results"][0]["class_label"] == "kitchen_jug"
    assert known["index"] == client.get("/v1/health").json()["index"]

    free = client.post("/v1/search", json={"query": "a ruby thing"}).json()
    assert free["method"] == "clip"
    assert len(free["results"]) == 5


def test_search_by_fields_equals_the_same_search_by_text(client: TestClient) -> None:
    fields = {"class_label": "kitchen_jug", "color": "red"}
    by_fields = client.post("/v1/search", json={"fields": fields}).json()
    by_text = client.post("/v1/search", json={"query": "red jug"}).json()

    assert by_fields == by_text


@pytest.mark.parametrize(
    ("body", "field"),
    [
        ({}, "body"),
        ({"query": "jug", "fields": {"class_label": "kitchen_jug"}}, "body"),
        ({"query": "jug", "k": 0}, "k"),
        ({"query": "jug", "k": 51}, "k"),
        ({"query": "x" * 201}, "query"),
        ({"query": "   "}, "query"),
        ({"query": "jug", "extra": 1}, "extra"),
        ({"fields": {"color": "red"}}, "fields.class_label"),
        ({"fields": {"class_label": "spoon"}}, "fields.class_label"),
        ({"fields": {"class_label": "kitchen_jug", "color": "loud"}}, "fields.color"),
        ({"fields": {"class_label": "kitchen_jug", "material": "wood"}}, "fields.material"),
    ],
)
def test_a_wrong_search_names_the_field(
    client: TestClient, body: dict[str, Any], field: str
) -> None:
    error = refused(client.post("/v1/search", json=body), 422, "invalid_request")

    assert field in error["fields"]


def test_broken_json_is_refused(client: TestClient) -> None:
    error = refused(client.post("/v1/search", content="{"), 422, "invalid_request")

    assert set(error["fields"]) == {"body"}


def test_text_without_a_known_object_needs_clip(project: Path) -> None:
    app = create_app(StubModels(catalog(project).index), project)
    with TestClient(app, LOCAL) as client:
        assert client.get("/v1/health").json()["clip"] is None
        answer = client.post("/v1/search", json={"query": "a ruby thing"})
        refused(answer, 422, "invalid_request")


@pytest.mark.parametrize("kind", ["JPEG", "PNG"])
def test_predict(client: TestClient, kind: str) -> None:
    # The name and the declared type are wrong on purpose: only the content counts.
    files = {"image": ("photo.txt", picture(kind), "text/plain")}
    answer = client.post("/v1/predict", files=files, data={"top_k": "2"}).json()

    assert (answer["class_label"], answer["confidence"]) == ("kitchen_jug", 0.7)
    assert [guess["name"] for guess in answer["top_k"]] == ["jug", "cup"]
    assert answer["attributes"] == {"color": {"value": "red", "confidence": 0.8}}
    assert answer["models"]["attributes"] == "attributes"


def test_predict_refuses_what_is_not_a_small_jpeg_or_png(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def send(data: bytes, **form: str) -> Any:
        return client.post("/v1/predict", files={"image": ("a.jpg", data, "image/jpeg")}, data=form)

    refused(send(picture("GIF")), 415, "unsupported_media")
    refused(send(b""), 415, "unsupported_media")
    refused(send(b"\xff\xd8\xff" + b"no photo"), 422, "invalid_request")
    refused(send(picture(), top_k="6"), 422, "invalid_request")
    refused(client.post("/v1/predict"), 422, "invalid_request")
    refused(send(b"\xff\xd8\xff" + bytes(MAX_UPLOAD_BYTES)), 413, "too_large")
    refused(send(bytes(MAX_UPLOAD_BYTES + 1_000_000)), 413, "too_large")
    monkeypatch.setattr("object_search.serving.catalog.MAX_PHOTO_PIXELS", 100)
    refused(send(picture("PNG")), 413, "too_large")
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)
    refused(send(picture("PNG", (80, 80))), 413, "too_large")


def test_a_large_body_is_refused_without_reading_it_all(client: TestClient) -> None:
    sent = 0

    def endless() -> Iterator[bytes]:  # no Content-Length, so only counting can stop it
        nonlocal sent
        for _ in range(20):
            sent += 1
            yield bytes(1_000_000)

    refused(client.post("/v1/predict", content=endless()), 413, "too_large")


def test_photos_are_found_by_id_only(client: TestClient, project: Path) -> None:
    hit = client.post("/v1/search", json={"query": "jug"}).json()["results"][0]
    photo = client.get(f"/v1/images/{hit['image_id']}")
    assert photo.status_code == 200
    opened = Image.open(io.BytesIO(photo.content))
    assert photo.headers["Content-Type"] == f"image/{opened.format.lower()}"

    name = load_index(project / "index").photos["image_path"][0]
    for wrong in ("0" * 32, "..%2F..%2FREADME.md", name.replace("/", "%2F"), "%2Fetc%2Fpasswd"):
        refused(client.get(f"/v1/images/{wrong}"), 404, "not_found")


def test_a_photo_outside_the_images_folder_stops_the_start(project: Path) -> None:
    (project / "elsewhere.jpg").write_bytes(picture())
    found = catalog(project)
    found.index.photos.loc[0, "image_path"] = "images/../elsewhere.jpg"

    with pytest.raises(ValueError, match="outside the images folder"):
        create_app(found, project)


def test_other_paths_and_methods_use_the_same_error_shape(client: TestClient) -> None:
    refused(client.get("/v1/nothing"), 404, "not_found")
    refused(client.get("/v1/search"), 405, "method_not_allowed")


def test_a_key_is_needed_when_one_is_set(project: Path) -> None:
    with TestClient(create_app(catalog(project), project, KEY), "http://example.org") as client:
        assert client.get("/v1/health").status_code == 200
        assert client.get("/ui").status_code == 200
        for key in ({}, {"X-API-Key": "wrong"}, {"X-API-Key": KEY + "x"}):
            refused(client.get("/v1/classes", headers=key), 401, "unauthorized")
        refused(client.get("/v1/openapi.json"), 401, "unauthorized")
        assert client.get("/v1/classes", headers={"X-API-Key": KEY}).status_code == 200


def test_without_a_key_only_this_computer_is_answered(client: TestClient) -> None:
    refused(client.get("/v1/health", headers={"Host": "evil.example"}), 403, "forbidden")
    assert client.get("/v1/health", headers={"Host": "localhost:8000"}).status_code == 200


def test_too_many_requests(project: Path) -> None:
    now = [0.0]
    with client_for(project, limiter=RateLimiter(2, lambda: now[0])) as client:

        def search() -> Any:
            return client.post("/v1/search", json={"query": "jug"})

        assert [search().status_code for _ in range(2)] == [200, 200]
        limited = search()
        refused(limited, 429, "rate_limited")
        assert limited.headers["Retry-After"] == "60"
        assert client.get("/v1/classes").status_code == 200  # cheap requests are not counted
        now[0] = 31.0
        assert [search().status_code for _ in range(2)] == [200, 429]


def test_the_limiter_forgets_idle_clients(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(guard, "MAX_CLIENTS", 2)
    now = [0.0]
    limiter = RateLimiter(1, lambda: now[0])
    assert limiter.allow("a") and not limiter.allow("a")
    now[0] = 1.0
    assert limiter.allow("b")
    assert limiter.allow("c")  # nobody is idle, so the oldest is forgotten
    assert not limiter.allow("b")
    now[0] = 100.0
    assert limiter.allow("d")
    assert set(limiter._buckets) == {"d"}


def test_a_full_queue_and_a_long_wait_are_refused() -> None:
    slots = Slots(running=1, waiting=0, seconds=0.01)
    with slots, pytest.raises(ApiError, match="too many"), slots:
        pass
    slow = Slots(running=1, waiting=1, seconds=0.01)
    with slow, pytest.raises(ApiError, match="busy"), slow:
        pass
    with slots, slow:  # every place was given back
        pass


def test_a_busy_server_says_so(project: Path) -> None:
    slots = Slots(running=1, waiting=0)
    with client_for(project, slots=slots) as client:
        with slots:
            busy = client.post("/v1/search", json={"query": "jug"})
            refused(busy, 503, "unavailable")
            assert client.get("/v1/health").status_code == 200
        assert client.post("/v1/search", json={"query": "jug"}).status_code == 200


def test_searches_at_the_same_time_all_get_their_own_answer(client: TestClient) -> None:
    found: dict[int, str] = {}

    def search(number: int) -> None:
        body = {"fields": {"class_label": CLASSES[number % 3]}, "k": 1}
        found[number] = client.post("/v1/search", json=body).json()["results"][0]["class_label"]

    threads = [threading.Thread(target=search, args=(number,)) for number in range(12)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert found == {number: CLASSES[number % 3] for number in range(12)}


def test_a_failure_says_nothing_about_its_cause(
    project: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger=guard.__name__)
    with client_for(project, BrokenModels) as client:
        answer = client.post("/v1/predict", files={"image": picture()})
        error = refused(answer, 500, "internal")
        client.post("/v1/search", json={"query": "red jug"})

    assert "secret" not in answer.text
    assert "RuntimeError" in caplog.text
    assert error["request_id"] in caplog.text
    assert "secret" not in caplog.text
    assert "red jug" not in caplog.text


def test_the_page_may_only_run_its_own_code(client: TestClient) -> None:
    page = client.get("/ui")

    assert "Everyday object search" in page.text
    policy = page.headers["Content-Security-Policy"]
    assert "default-src 'none'" in policy
    assert "unsafe-inline" not in policy
    assert page.headers["X-Content-Type-Options"] == "nosniff"
    assert client.get("/").text == page.text


class TestServeCommand:
    @pytest.fixture(autouse=True)
    def prepared(self, project: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
        started: dict[str, Any] = {}
        monkeypatch.chdir(project)
        monkeypatch.delenv(serve_cli.KEY_VARIABLE, raising=False)
        monkeypatch.setattr(Catalog, "load", lambda *_: catalog(project))
        monkeypatch.setattr(serve_cli, "_limit_threads", lambda: None)
        monkeypatch.setattr("uvicorn.run", lambda app, **options: started.update(options, app=app))
        return started

    ARGS = ("serve", "--index", "index", "--checkpoints", "models")

    def test_it_starts_on_this_computer(self, prepared: dict[str, Any]) -> None:
        assert main([*self.ARGS, "--port", "8123"]) == 0

        assert (prepared["host"], prepared["port"]) == ("127.0.0.1", 8123)
        assert prepared["proxy_headers"] is False

    def test_other_computers_need_a_long_key(
        self,
        prepared: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        everyone = [*self.ARGS, "--host", "0.0.0.0"]
        assert main(everyone) == 2
        assert serve_cli.KEY_VARIABLE in capsys.readouterr().err
        monkeypatch.setenv(serve_cli.KEY_VARIABLE, "short")
        assert main(everyone) == 2
        assert not prepared
        monkeypatch.setenv(serve_cli.KEY_VARIABLE, KEY)
        assert main(everyone) == 0
        assert KEY not in capsys.readouterr().out

    def test_problems_are_reported(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        for error, words in (
            (FileNotFoundError("no search index"), "no search index"),
            (ModuleNotFoundError("No module named 'torch'"), "uv sync"),
        ):

            def fail(*_: Any, error: Exception = error) -> None:
                raise error

            monkeypatch.setattr(Catalog, "load", fail)
            assert main(list(self.ARGS)) == 2
            assert words in capsys.readouterr().err
