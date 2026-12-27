"""Ask a running server for its health, one search and one photo's description.

Run it where OBJSEARCH_API_KEY is set to the server's key.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

SERVER = "http://127.0.0.1:8000"
WAIT_SECONDS = 90


def ask(path: str, body: bytes | None = None, kind: str = "application/json") -> bytes:
    headers = {"X-API-Key": os.environ["OBJSEARCH_API_KEY"], "Content-Type": kind}
    request = urllib.request.Request(SERVER + path, body, headers)
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read()


def wait_until_ready() -> None:
    for _ in range(WAIT_SECONDS):
        try:
            print(ask("/v1/health").decode())
            return
        except (urllib.error.URLError, ConnectionError):
            time.sleep(1)
    raise SystemExit("the server did not start")


def main() -> None:
    wait_until_ready()
    label = json.loads(ask("/v1/classes"))["classes"][0]["class_label"]
    wanted = json.dumps({"fields": {"class_label": label}}).encode()
    results = json.loads(ask("/v1/search", wanted))["results"]
    assert len(results) == 5, results
    photo = ask(f"/v1/images/{results[0]['image_id']}")
    form = b'--cut\r\nContent-Disposition: form-data; name="image"; filename="a"\r\n\r\n'
    kind = "multipart/form-data; boundary=cut"
    answer = json.loads(ask("/v1/predict", form + photo + b"\r\n--cut--\r\n", kind))
    print(answer)
    assert answer["class_label"] and answer["attributes"]


if __name__ == "__main__":
    main()
