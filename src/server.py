import json
import sys

from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer


from src.errors import RagError
from src.validation import (_validate_file,
                            _validate_dir,
                            _validate_question,
                            _validate_int,
                            _validate_str)
from src.files_io import read_model
from src.config import (INDEX_DIR,
                        SEARCH_RESULTS_DIR,
                        CACHE_DIR)
from src.data_models import (
    MinimalSearchResults,
    IndexMeta
    )

from src.pipeline import (run_search)
from src.index_store import load_index


class RagServer(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            body = json.dumps({"status": "ok"}).encode()
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404, "Ruta no encontrada")

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) # Aqui esta el JSON de la peticion POST

        if self.path == "/search":
            # Del Json se saca la info necesaria
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                self.send_error(400, "JSON malformado")
                return

            try:
                meta = self.server.meta
                retriever = self.server.retriever
                if isinstance(data, dict):
                    question = data.get("question", None)
                    k = data.get("k", 10)
                else:
                    self._send_json_error(400,
                                          ("Only valid {question:<query>, "
                                           "k:<value>}"))
                    return

                question = _validate_question(question)
                question = _validate_str(question, "question")

                if meta.num_chunks > 0:
                    _validate_int(k, "k",
                                  min_value=1, max_value=meta.num_chunks)

                save_path = _validate_dir(SEARCH_RESULTS_DIR, True)
                cache_path = _validate_dir(str(Path(CACHE_DIR) / "search"),
                                           True)

                sources, msg = run_search(question=question,
                                          k=k,
                                          meta=meta,
                                          retriever=retriever,
                                          save_dir=save_path,
                                          no_cache=False,
                                          cache_path=cache_path
                                          )

                body = sources.model_dump_json().encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            except (RagError, AttributeError) as e:
                self._send_json_error(400, str(e))
                return
        else:
            self._send_json_error(404, "Page not found")

    def _send_json_error(self, code: int, msg: str) -> None:
        body = json.dumps({"error": msg}).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":

    try:
        meta_path = _validate_file(INDEX_DIR + "/meta.json")
        meta = read_model(meta_path, IndexMeta)
    except RagError:
        print("Index miss, make index before")
        sys.exit(1)
    try:
        retriever = load_index(Path(INDEX_DIR))
    except RagError as e:
        print(str(e))
        sys.exit(1)

    server_adress = ("127.0.0.1", 8000)

    httpd = HTTPServer(server_adress, RagServer)

    httpd.retriever = retriever
    httpd.meta = meta

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("Server Off")
    finally:
        httpd.server_close()
