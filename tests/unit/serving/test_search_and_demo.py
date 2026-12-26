"""Tests for searching, the benchmark command and the demo page, without deep learning."""

from __future__ import annotations

import http.client
import io
import json
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from object_search.cli import main
from object_search.retrieval import clip_encoder
from object_search.retrieval.index import load_index, save_index
from object_search.serving.catalog import Catalog, Prediction, open_photo
from object_search.serving.demo import MAX_UPLOAD_BYTES, make_server
from search_fixtures import StubClip, write_index
from training_fixtures import write_training_repo


class StubModels(Catalog):
    """A catalog whose models call every photo a red jug."""

    def predict(self, photo: Any) -> Prediction:
        return Prediction((("kitchen_jug", 0.9), ("tableware_cup", 0.1)), {"color": ("red", 0.8)})


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = write_training_repo(tmp_path_factory.mktemp("search"))
    write_index(root, root / "index")
    return root


@pytest.fixture(scope="module")
def index_dir(project: Path) -> Path:
    return project / "index"


@pytest.fixture(autouse=True)
def in_the_project(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(project)
    monkeypatch.setattr(clip_encoder, "load_clip", lambda *_, **__: StubClip())


def test_an_index_comes_back_the_same_from_disk(project: Path, index_dir: Path) -> None:
    built, read = write_index(project, project / "copy"), load_index(project / "copy")

    assert read.photos.equals(built.photos)
    np.testing.assert_array_equal(read.probabilities.class_probs, built.probabilities.class_probs)
    np.testing.assert_array_equal(read.clip_vectors, built.clip_vectors)
    assert read.manifest["class_names"] == ["kitchen_jug", "tableware_cup", "tableware_mug"]
    write_index(project, project / "copy", clip=False)
    assert load_index(project / "copy").clip_vectors is None
    with pytest.raises(FileNotFoundError, match="build-index"):
        load_index(project / "nowhere")


def test_an_index_cannot_point_outside_the_photos(project: Path, index_dir: Path) -> None:
    changed = project / "changed"
    save_index(load_index(index_dir), changed)
    manifest = json.loads((changed / "index.json").read_text())
    manifest["photos"]["image_path"][0] = "images/../../secret.png"
    (changed / "index.json").write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="not plain files"):
        load_index(changed)


def test_benchmark_compares_clip_and_the_models(
    project: Path, index_dir: Path, capsys: pytest.CaptureFixture[str], monkeypatch
) -> None:
    from object_search.retrieval import benchmark_cli
    from object_search.retrieval.benchmark import BenchmarkQuery

    command = ["benchmark", "--index", str(index_dir), "--output", "benchmark.json"]
    assert main(command) == 2  # the tiny photos have no known material, so there is no query
    assert "too few" in capsys.readouterr().err

    # The models never saw enough velvet to learn the word, so it is left out of the search.
    query = BenchmarkQuery("a photo of a red velvet jug", "kitchen_jug", "red", "velvet")
    monkeypatch.setattr(benchmark_cli, "build_queries", lambda *_: [query])
    monkeypatch.setattr(
        "object_search.retrieval.benchmark.relevant_photos",
        lambda q, labels, _: np.array(labels) == q.class_label,
    )
    assert main(command) == 0
    results = json.loads((project / "benchmark.json").read_text())["metrics"]["results"]
    assert set(results) == {"CLIP zero-shot", "index, labels", "index, text"}
    assert results["index, labels"] == results["index, text"]
    assert results["index, text"]["precision_at_5"] == 1.0
    assert main([*command[:2], str(index_dir), str(index_dir), *command[3:]]) == 2


def test_search_uses_the_labels_and_falls_back_to_clip(index_dir: Path) -> None:
    catalog = Catalog.load(index_dir, clip_weights=Path("stub"))

    jugs = catalog.search("red jugs", 6)
    assert jugs.method == "labels" and jugs.explanation == "Looking for: red jug"
    assert {hit.class_label for hit in jugs.hits} == {"kitchen_jug"}
    assert [hit.score for hit in jugs.hits] == sorted((h.score for h in jugs.hits), reverse=True)
    assert catalog.search("pitcher").query.class_labels == ("kitchen_jug",)
    ruby = catalog.search("something ruby", 6)
    assert ruby.method == "clip" and "whole sentence" in ruby.explanation
    assert {hit.class_label for hit in ruby.hits} == {"kitchen_jug"}
    with pytest.raises(ValueError, match="write what"):
        catalog.search("  ")
    with pytest.raises(ValueError, match="no known object"):
        Catalog.load(index_dir).search("something ruby")
    with pytest.raises(ValueError, match="no models"):
        catalog.predict(Image.new("RGB", (5, 5)))


def test_search_command_prints_and_draws_the_photos(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    search = ["search", "crimson", "jug", "--index", "index"]

    assert main([*search, "--top", "2", "--output", "found.png"]) == 0
    out = capsys.readouterr().out
    assert "Looking for: red jug" in out and out.count("images/") == 2
    assert (project / "found.png").read_bytes().startswith(b"\x89PNG")
    assert main([*search, "--top", "0"]) == 2


def test_predict_command_describes_photos(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Catalog, "load", lambda folder, *_: StubModels(load_index(folder)))
    command = ["predict", "--index", "index", "--checkpoints", "runs"]

    assert main([*command, "images/Team2_kitchen_jug_3_0.png"]) == 0
    assert "object: jug 90%, cup 10%" in capsys.readouterr().out
    assert main([*command, "recipe.toml"]) == 2
    assert "not a photo" in capsys.readouterr().err
    assert main([*command, "missing.png"]) == 2


@pytest.fixture
def port(index_dir: Path) -> Iterator[int]:
    server = make_server(StubModels(load_index(index_dir)), Path("."))
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    yield server.server_port
    server.shutdown()
    thread.join()
    server.server_close()


def ask(port: int, method: str, path: str, **options) -> tuple[int, bytes]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    connection.request(method, path, **options)
    response = connection.getresponse()
    return response.status, response.read()


def png(photo: Image.Image) -> bytes:
    buffer = io.BytesIO()
    photo.save(buffer, format="PNG")
    return buffer.getvalue()


def test_the_demo_page_searches_and_describes(port: int) -> None:
    status, page = ask(port, "GET", "/")
    assert status == 200 and b"Everyday object search" in page

    status, body = ask(port, "GET", "/api/search?text=red%20jug")
    hits = json.loads(body)["hits"]
    assert status == 200 and len(hits) == 10
    status, photo = ask(port, "GET", hits[0]["photo"])
    assert status == 200 and photo.startswith(b"\x89PNG")

    status, body = ask(
        port, "POST", "/api/predict", body=png(Image.new("RGB", (300, 200), "red")),
        headers={"Content-Type": "image/png"},
    )  # fmt: skip
    assert status == 200 and json.loads(body)["classes"][0][0] == "jug"


@pytest.mark.parametrize(
    ("method", "path", "options", "expected"),
    [
        ("GET", "/api/search?text=nothing", {}, 400),
        ("GET", "/api/search", {}, 400),
        ("GET", "/api/search?text=" + "x" * 201, {}, 400),
        ("GET", "/photos/999", {}, 404),
        ("GET", "/photos/../data/processed/v1/clean.csv", {}, 404),
        ("GET", "/recipe.toml", {}, 404),
        ("GET", "/", {"headers": {"Host": "evil.example"}}, 403),
        ("POST", "/other", {"body": b"x"}, 404),
        ("POST", "/api/predict", {"body": b"x"}, 415),
        ("POST", "/api/predict", {"body": b"x", "headers": {"Content-Type": "image/png"}}, 400),
        (
            "POST",
            "/api/predict",
            {"headers": {"Content-Type": "image/png", "Content-Length": str(MAX_UPLOAD_BYTES + 1)}},
            413,
        ),
    ],
)
def test_the_demo_page_refuses_bad_requests(
    port: int, method: str, path: str, options: dict, expected: int
) -> None:
    status, body = ask(port, method, path, **options)

    assert status == expected
    assert json.loads(body)["error"]


def test_a_photo_that_unpacks_to_a_huge_size_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    upload = png(Image.new("RGB", (400, 400)))
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100_000)

    with pytest.raises(ValueError, match="too large"):
        open_photo(io.BytesIO(upload))


def test_demo_command_starts_and_stops(
    index_dir: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupted(self: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(Catalog, "load", lambda folder, *_: StubModels(load_index(folder)))
    monkeypatch.setattr("http.server.ThreadingHTTPServer.serve_forever", interrupted)
    command = ["demo", "--index", str(index_dir), "--checkpoints", "runs", "--port"]
    assert main([*command, "0"]) == 0
    out = capsys.readouterr().out
    assert "Open http://127.0.0.1:" in out and "stopped" in out
    assert main([*command, "99999"]) == 2
    assert main(["demo", "--index", "nowhere", "--checkpoints", "runs"]) == 2
