import json
import urllib.request
import urllib.error

BASE = "http://127.0.0.1:8000"


def get(path: str) -> None:
    try:
        with urllib.request.urlopen(BASE + path) as r:
            print(r.status, r.read().decode())
    except urllib.error.HTTPError as e:
        print(e.code, e.reason)


def post(path: str, raw: str) -> None:
    req = urllib.request.Request(
        BASE + path,
        data=raw.encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req) as r:
            print(r.status, r.read().decode())
    except urllib.error.HTTPError as e:
        print(e.code, e.reason)


if __name__ == "__main__":
    get("/health")
    get("/no-existe")
    post("/search", json.dumps({"question": "hola", "k": 3}))
    post("/search", '{"question": ')