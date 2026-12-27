"""The web API: search the photos and describe a new one. Nothing sent to it is stored."""

from __future__ import annotations

import base64
import hashlib
import io
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator
from starlette.exceptions import HTTPException

from object_search.data.captions import object_name
from object_search.data.manifest import compute_md5
from object_search.serving.catalog import Catalog, PhotoTooLargeError, open_photo
from object_search.serving.guard import (
    MAX_UPLOAD_BYTES,
    STATUS,
    ApiError,
    Guard,
    RateLimiter,
    Slots,
    error_response,
)

PAGE = Path(__file__).with_name("ui.html")
PHOTO_TYPES = {b"\xff\xd8\xff": ("JPEG", "image/jpeg"), b"\x89PNG\r\n\x1a\n": ("PNG", "image/png")}
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
TopK = Annotated[int, Form(ge=1, le=5)]


class Fields(BaseModel):
    model_config = ConfigDict(extra="forbid")

    class_label: Text
    color: Text | None = None
    material: Text | None = None


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: Text | None = None
    fields: Fields | None = None
    k: int = Field(5, ge=1, le=50)

    @model_validator(mode="after")
    def exactly_one(self) -> SearchRequest:
        if (self.query is None) == (self.fields is None):
            raise ValueError("give either query or fields")
        return self


class Found(BaseModel):
    image_id: str
    score: float
    class_label: str
    caption: str


class SearchResponse(BaseModel):
    method: Literal["clip", "finetuned"]
    explanation: str
    results: list[Found]
    index: str


class Guess(BaseModel):
    class_label: str
    name: str
    confidence: float


class Value(BaseModel):
    value: str
    confidence: float


class PredictResponse(BaseModel):
    class_label: str
    confidence: float
    top_k: list[Guess]
    attributes: dict[str, Value]
    models: dict[str, str]


def create_app(
    catalog: Catalog,
    root: Path,
    api_key: str | None = None,
    limiter: RateLimiter | None = None,
    slots: Slots | None = None,
) -> FastAPI:
    """The app for one loaded catalog, whose photos are under `root`/images."""
    slots = slots or Slots()
    ids, paths = _photo_ids(catalog, root)
    manifest = catalog.index.manifest
    runs = {task: Path(found["file"]).stem for task, found in manifest["checkpoints"].items()}
    index_id = _index_id(manifest, ids)
    page = PAGE.read_text(encoding="utf-8")

    # The interactive docs would load their code from another website, so they are off.
    app = FastAPI(
        title="Everyday object search",
        version="1",
        docs_url=None,
        redoc_url=None,
        openapi_url="/v1/openapi.json",
    )
    app.add_middleware(Guard, limiter=limiter or RateLimiter(), api_key=api_key)

    @app.exception_handler(ApiError)
    def known_error(request: Request, error: ApiError) -> Any:
        return error_response(error, request.state.request_id)

    @app.exception_handler(HTTPException)
    def web_error(request: Request, error: HTTPException) -> Any:
        codes = {status: code for code, status in STATUS.items()}
        code = codes.get(error.status_code, "invalid_request")
        return error_response(ApiError(code, str(error.detail)), request.state.request_id)

    @app.exception_handler(RequestValidationError)
    def schema_error(request: Request, error: RequestValidationError) -> Any:
        fields = {}
        for found in error.errors():
            # For broken JSON the place is a character's position, which names no field.
            place = () if found["type"] == "json_invalid" else found["loc"][1:]
            fields[".".join(map(str, place)) or "body"] = found["msg"]
        known = ApiError("invalid_request", "the request is not valid", fields)
        return error_response(known, request.state.request_id)

    @app.get("/", include_in_schema=False)
    @app.get("/ui", include_in_schema=False)
    def ui() -> HTMLResponse:
        return HTMLResponse(page, headers={"Content-Security-Policy": _page_policy(page)})

    @app.get("/v1/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "models": runs,
            "clip": manifest.get("clip_revision") if catalog.has_clip else None,
            "index": index_id,
            "dataset": manifest["dataset_version"],
        }

    @app.get("/v1/classes")
    def classes() -> dict[str, Any]:
        labels = catalog.index.probabilities.class_names
        return {
            "classes": [
                {"class_label": c, "name": object_name(c), "domain": c.partition("_")[0]}
                for c in labels
            ]
        }

    @app.get("/v1/attributes")
    def attributes() -> dict[str, list[str]]:
        return {k: list(v) for k, v in catalog.index.probabilities.attribute_values.items()}

    @app.post("/v1/search")
    def search(wanted: SearchRequest) -> SearchResponse:
        with slots:
            if wanted.fields is None:
                try:
                    answer = catalog.search(wanted.query or "", wanted.k)
                except ValueError as error:
                    fields = {"query": str(error)}
                    raise ApiError("invalid_request", str(error), fields) from error
            else:
                _check_fields(catalog, wanted.fields)
                answer = catalog.search_fields(**wanted.fields.model_dump(), k=wanted.k)
        return SearchResponse(
            method="clip" if answer.method == "clip" else "finetuned",
            explanation=answer.explanation,
            results=[
                Found(
                    image_id=ids[hit.row],
                    score=hit.score,
                    class_label=hit.class_label,
                    caption=hit.caption,
                )
                for hit in answer.hits
            ],
            index=index_id,
        )

    @app.post("/v1/predict")
    def predict(image: Annotated[UploadFile, File()], top_k: TopK = 3) -> PredictResponse:
        data = image.file.read()
        if len(data) > MAX_UPLOAD_BYTES:
            limit = MAX_UPLOAD_BYTES // 1_000_000
            raise ApiError("too_large", f"photos can be at most {limit} MB")
        kind, _ = _photo_type(data)
        with slots:
            try:
                photo = open_photo(io.BytesIO(data), formats=[kind])
            except PhotoTooLargeError as error:
                raise ApiError("too_large", str(error)) from error
            except ValueError as error:
                fields = {"image": str(error)}
                raise ApiError("invalid_request", str(error), fields) from error
            found = catalog.predict(photo, top_k)
        guesses = [
            Guess(class_label=c, name=object_name(c), confidence=p) for c, p in found.classes
        ]
        return PredictResponse(
            class_label=guesses[0].class_label,
            confidence=guesses[0].confidence,
            top_k=guesses,
            attributes={g: Value(value=v, confidence=p) for g, (v, p) in found.attributes.items()},
            models=runs,
        )

    @app.get("/v1/images/{image_id}")
    def photo(image_id: str) -> FileResponse:
        """The id is looked up among the index's photos; it is never used as a path."""
        path = paths.get(image_id)
        if path is None or not path.is_file():
            raise ApiError("not_found", "there is no photo with this id")
        with path.open("rb") as file:
            _, media = _photo_type(file.read(8))
        headers = {"Cache-Control": "private, max-age=3600"}
        return FileResponse(path, media_type=media, headers=headers)

    return app


def _photo_ids(catalog: Catalog, root: Path) -> tuple[list[str], dict[str, Path]]:
    """Each index row's id (the MD5 of the photo), and the file of each id."""
    folder = (root / "images").resolve()
    ids, paths = [], {}
    for name in catalog.index.photos["image_path"]:
        path = (root / name).resolve()
        if not path.is_relative_to(folder):
            raise ValueError(f"{name} is outside the images folder")
        ids.append(compute_md5(path))
        paths[ids[-1]] = path
    return ids, paths


def _index_id(manifest: Mapping[str, Any], ids: list[str]) -> str:
    """Changes with the models, the CLIP version, the data or the photos."""
    digests = [found["sha256"] for _, found in sorted(manifest["checkpoints"].items())]
    parts = [*digests, str(manifest.get("clip_revision")), str(manifest.get("data_md5")), *ids]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]


def _photo_type(start: bytes) -> tuple[str, str]:
    """Pillow's name and the media type, from the first bytes and not from the file's name."""
    for signature, kind in PHOTO_TYPES.items():
        if start.startswith(signature):
            return kind
    raise ApiError("unsupported_media", "send a JPEG or PNG photo")


def _check_fields(catalog: Catalog, fields: Fields) -> None:
    table = catalog.index.probabilities
    known = {"class_label": table.class_names, **table.attribute_values}
    unknown = {
        f"fields.{name}": "not a known value; see /v1/classes and /v1/attributes"
        for name, value in fields.model_dump().items()
        if value is not None and value not in known.get(name, ())
    }
    if unknown:
        raise ApiError("invalid_request", "the request is not valid", unknown)


def _page_policy(page: str) -> str:
    """The page may run only its own script and talk only to this server."""

    def digest(tag: str) -> str:
        found = re.search(rf"<{tag}>(.*?)</{tag}>", page, re.DOTALL)
        if found is None:
            raise ValueError(f"the page has no <{tag}>")
        code = hashlib.sha256(found[1].encode()).digest()
        return f"'sha256-{base64.b64encode(code).decode()}'"

    return (
        f"default-src 'none'; script-src {digest('script')}; style-src {digest('style')}; "
        "img-src blob:; connect-src 'self'; form-action 'none'; base-uri 'none'; "
        "frame-ancestors 'none'"
    )
