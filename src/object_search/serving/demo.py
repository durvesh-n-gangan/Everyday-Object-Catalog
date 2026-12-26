"""A small demo page on this computer: search the photos by text, or describe a photo.

It uses only Python's own web server and listens on this computer only. It is for showing the
project, not for putting on the internet.
"""

from __future__ import annotations

import io
import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from object_search.data.captions import object_name
from object_search.serving.catalog import Catalog, open_photo

HOST = "127.0.0.1"
PAGE = Path(__file__).with_name("demo.html")
RESULTS = 10
MAX_TEXT = 200
MAX_UPLOAD_BYTES = 10_000_000
PHOTO_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}


def make_server(catalog: Catalog, root: Path, port: int = 0) -> ThreadingHTTPServer:
    """A server ready for `serve_forever`; port 0 picks a free one."""
    lock = threading.Lock()  # one search or prediction at a time

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if not self._is_local():
                return
            url = urlsplit(self.path)
            if url.path == "/":
                self._send(HTTPStatus.OK, "text/html; charset=utf-8", PAGE.read_bytes())
            elif url.path == "/api/search":
                self._answer(lambda: self._search(parse_qs(url.query).get("text", [""])[0]))
            elif url.path.startswith("/photos/"):
                self._photo(url.path.removeprefix("/photos/"))
            else:
                self._error(HTTPStatus.NOT_FOUND, "page not found")

        def do_POST(self) -> None:
            if not self._is_local():
                return
            self.close_connection = True  # a refused upload is not read to its end
            size = self.headers.get("Content-Length", "")
            if self.path != "/api/predict":
                self._error(HTTPStatus.NOT_FOUND, "page not found")
            elif not self.headers.get("Content-Type", "").startswith("image/"):
                self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "send a photo")
            elif not size.isdecimal():
                self._error(HTTPStatus.LENGTH_REQUIRED, "the size of the photo is missing")
            elif int(size) > MAX_UPLOAD_BYTES:
                limit = f"photos can be at most {MAX_UPLOAD_BYTES // 1_000_000} MB"
                self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, limit)
            else:
                upload = io.BytesIO(self.rfile.read(int(size)))
                self._answer(lambda: self._predict(upload))

        def _search(self, text: str) -> dict[str, Any]:
            if len(text) > MAX_TEXT:
                raise ValueError(f"write at most {MAX_TEXT} characters")
            answer = catalog.search(text, RESULTS)
            hits = [
                {"photo": f"/photos/{hit.row}", "caption": hit.caption, "score": hit.score}
                for hit in answer.hits
            ]
            return {"explanation": answer.explanation, "hits": hits}

        def _predict(self, upload: io.BytesIO) -> dict[str, Any]:
            found = catalog.predict(open_photo(upload))
            return {
                "classes": [[object_name(label), share] for label, share in found.classes],
                "attributes": [[g, value, share] for g, (value, share) in found.attributes.items()],
            }

        def _photo(self, row: str) -> None:
            """Photos are asked for by their row in the index, never by a file name."""
            paths = catalog.index.photos["image_path"]
            if not row.isdecimal() or int(row) >= len(paths):
                self._error(HTTPStatus.NOT_FOUND, "photo not found")
                return
            path = root / paths[int(row)]
            kind = PHOTO_TYPES.get(path.suffix.lower(), "application/octet-stream")
            try:
                self._send(HTTPStatus.OK, kind, path.read_bytes())
            except FileNotFoundError:
                self._error(HTTPStatus.NOT_FOUND, "photo not found")

        def _answer(self, work: Any) -> None:
            try:
                with lock:
                    body = work()
            except ValueError as error:
                self._error(HTTPStatus.BAD_REQUEST, str(error))
                return
            self._send_json(HTTPStatus.OK, body)

        def _is_local(self) -> bool:
            """Refuse requests another website makes through a name that points here."""
            name = self.headers.get("Host", "").rsplit(":", 1)[0]
            if name in (HOST, "localhost"):
                return True
            self._error(HTTPStatus.FORBIDDEN, "open this page as http://127.0.0.1")
            return False

        def _error(self, status: HTTPStatus, message: str) -> None:
            self._send_json(status, {"error": message})

        def _send_json(self, status: HTTPStatus, body: dict[str, Any]) -> None:
            self._send(status, "application/json", json.dumps(body).encode())

        def _send(self, status: HTTPStatus, kind: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            """Keep the terminal quiet."""

    return ThreadingHTTPServer((HOST, port), Handler)
