import json

from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import cast


from src.retriever import Retriever
from src.data_models import IndexMeta

from src.errors import RagError
from src.validation import (_validate_question,
                            _validate_int,
                            _validate_str)
from src.pipeline import (run_search,
                          run_answer)


class RagHTTPServer(HTTPServer):
    """
    HTTP server that carries the state needed by ``RagServer``.

    Attributes:
        retriever: Retriever used to resolve search requests.
        meta: Metadata of the loaded index.
    """

    retriever: Retriever
    meta: IndexMeta


class RagServer(BaseHTTPRequestHandler):
    """
    HTTP handler exposing the RAG search and answer endpoints.

    The parent ``HTTPServer`` is expected to provide ``meta`` (index
    metadata) and ``retriever`` attributes, which are used to resolve
    incoming requests.
    """

    def do_GET(self) -> None:
        """
        Handle GET requests.

        Returns a JSON health status for ``/health`` and a 404 error
        for any other path.

        Returns:
            None. The HTTP response is written to the client.
        """
        if self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            body = json.dumps({"status": "ok"}).encode()
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path in ("/", "/index.html"):
            import os
            page_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "web",
                "index.html",
            )
            try:
                with open(page_path, "rb") as f:
                    body = f.read()
                self._send_content(body, "text/html; charset=utf-8")
            except OSError:
                self._send_json_error(404, "Web Page not found")
        else:
            self._send_json_error(404, "Path not found")

    def do_POST(self) -> None:
        """
        Handle POST requests to the search and answer endpoints.

        The JSON body must contain a ``question``, and may also
        contain ``k``, ``max_src``, and ``LLM`` for the answer
        endpoint. Each field is validated before the pipeline runs.

        Returns:
            None. The result or an error is written to the client as
            JSON.
        """
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length)

        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            self._send_json_error(400, "Json Invalid format")
            return

        if self.path == "/search":
            try:
                server = cast(RagHTTPServer, self.server)
                meta = server.meta
                retriever = server.retriever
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

                sources, _ = run_search(question=question,
                                        k=k,
                                        meta=meta,
                                        retriever=retriever,
                                        no_cache=True)

                body = sources.model_dump_json().encode()
                self._send_content(body, 'application/json')

            except (RagError, AttributeError) as e:
                self._send_json_error(400, str(e))
                return

        elif self.path == "/answer":
            try:
                server = cast(RagHTTPServer, self.server)
                meta = server.meta
                retriever = server.retriever
                if isinstance(data, dict):
                    question = data.get("question", None)
                    k = data.get("k", 10)
                    max_src = data.get("max_src", 3)
                    model_name = data.get("LLM", None)
                else:
                    self._send_json_error(400,
                                          ("Only valid {\"question\":<query>, "
                                           "\"k\":<value>, \"LLM\":<name>}"))
                    return

                question = _validate_question(question)
                question = _validate_str(question, "question")
                model_name = _validate_str(model_name, "LLM")

                if meta.num_chunks > 0:
                    _validate_int(k, "k",
                                  min_value=1, max_value=meta.num_chunks)
                max_src = _validate_int(max_src, "max_src",
                                        min_value=1, max_value=k)

                sources, _ = run_search(question=question,
                                        k=k,
                                        meta=meta,
                                        retriever=retriever,
                                        no_cache=True)

                from src.generator import Generator

                generator = Generator(model_name=model_name, max_src=max_src)
                result, _ = run_answer(question=question,
                                       search_results=sources,
                                       generator=generator,
                                       meta=meta,
                                       no_cache=True)

                body = result.model_dump_json().encode()
                self._send_content(body, 'application/json')

            except (RagError, AttributeError) as e:
                self._send_json_error(400, str(e))
                return

        else:
            self._send_json_error(404, "Page not found")
            return

    def _send_json_error(self, code: int, msg: str) -> None:
        """
        Send a JSON error response.

        Args:
            code: HTTP status code to send.
            msg: Error message included in the JSON body.

        Returns:
            None. The response is written to the client.
        """
        body = json.dumps({"error": msg}).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_content(self, body: bytes,
                      content_type: str) -> None:
        """
        Send a successful response with the given body.

        Args:
            body: Encoded response body.
            content_type: Value of the ``Content-Type`` header.

        Returns:
            None. The response is written to the client.
        """
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    from src.cli import open_server
    open_server()
