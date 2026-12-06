"""Tests for running a system behind InferX, with a fake InferX server."""

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, ClassVar

import pytest

from trustbench.corpus import build_corpus
from trustbench.runner import (
    INFERX_URL,
    OLLAMA_URL,
    Answer,
    AnswerCache,
    Generation,
    InferXModel,
    Model,
    OllamaModel,
    Result,
    Routing,
    RunnerError,
    main,
    model_from_spec,
    routing_summary,
)
from trustbench.schema import Category, Difficulty, Evidence, Example


class FakeInferX(BaseHTTPRequestHandler):
    """Answers /v1/chat/completions like InferX, with its routing and cost headers.

    The reply depends on the prompt, so one server covers the cases:
    "fail" gets a 502, "garbled" gets a body without choices, "unpriced" gets no cost
    header, and "fallback" reports that the routed backend was replaced.
    """

    requests: ClassVar[list[dict[str, Any]]] = []

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeInferX.requests.append({"path": self.path, "body": body})
        prompt = body["messages"][0]["content"]
        if prompt == "fail":
            self._send(502, {"detail": "The model backend failed to respond."}, {})
            return
        if prompt == "garbled":
            self._send(200, {"unexpected": True}, {})
            return

        headers = {"X-InferX-Backend": "ollama-large", "X-InferX-Route-Reason": "long_prompt"}
        if prompt != "unpriced":
            headers["X-InferX-Cost"] = "0.0000450000"
        if prompt == "fallback":
            headers["X-InferX-Fallback-From"] = "ollama-small"
        reply = {
            "choices": [{"message": {"role": "assistant", "content": "  Call 719-255-3460.\n"}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 9, "total_tokens": 129},
        }
        self._send(200, reply, headers)

    def _send(self, status: int, payload: dict[str, Any], headers: dict[str, str]) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for name, value in headers.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: Any) -> None:
        pass


@pytest.fixture
def inferx_url() -> Iterator[str]:
    FakeInferX.requests = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeInferX)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_sends_an_auto_routed_chat_request(inferx_url: str) -> None:
    InferXModel("length", inferx_url).generate("a prompt")

    assert FakeInferX.requests == [
        {
            "path": "/v1/chat/completions",
            "body": {
                "model": "auto",
                "messages": [{"role": "user", "content": "a prompt"}],
                "temperature": 0.0,
            },
        }
    ]


def test_reads_the_reply_tokens_and_routing(inferx_url: str) -> None:
    generation = InferXModel("length", inferx_url).generate("a prompt")

    assert generation.text == "Call 719-255-3460."
    assert generation.tokens == 9
    assert generation.seconds >= 0
    assert generation.routing == Routing(
        backend="ollama-large", reason="long_prompt", fallback_from=None, cost_usd=0.000045
    )


def test_records_a_fallback(inferx_url: str) -> None:
    generation = InferXModel("cost", inferx_url).generate("fallback")

    assert generation.routing is not None
    assert generation.routing.fallback_from == "ollama-small"


def test_a_missing_cost_header_means_unknown_cost(inferx_url: str) -> None:
    generation = InferXModel("cost", inferx_url).generate("unpriced")

    assert generation.routing is not None
    assert generation.routing.cost_usd is None


def test_inferx_errors_are_reported_clearly(inferx_url: str) -> None:
    with pytest.raises(RunnerError, match=r"HTTP 502.*failed to respond"):
        InferXModel("length", inferx_url).generate("fail")


def test_an_unexpected_response_is_reported_clearly(inferx_url: str) -> None:
    with pytest.raises(RunnerError, match="unexpected response"):
        InferXModel("length", inferx_url).generate("garbled")


def test_an_unreachable_inferx_is_reported_clearly() -> None:
    with pytest.raises(RunnerError, match="is it running"):
        InferXModel("length", "http://127.0.0.1:9", timeout=2).generate("a prompt")


def test_the_label_is_part_of_the_name_so_routers_never_share_answers() -> None:
    assert InferXModel("length").name == "inferx:length temperature=0.0"
    assert InferXModel("length").name != InferXModel("cost").name


@pytest.mark.parametrize("label", ["", "has space", "slash/label", "colon:label"])
def test_rejects_unsafe_labels(label: str) -> None:
    with pytest.raises(ValueError, match="label"):
        InferXModel(label)


def test_model_from_spec_picks_inferx_or_ollama() -> None:
    assert model_from_spec("inferx:cost") == InferXModel("cost", INFERX_URL)
    assert model_from_spec("inferx:cost", "http://gateway:9000") == InferXModel(
        "cost", "http://gateway:9000"
    )
    assert model_from_spec("llama3.2:1b") == OllamaModel("llama3.2:1b", OLLAMA_URL)


def answer(routing: Routing | None, key: str = "k1") -> Answer:
    return Answer(
        key=key,
        example_id="ex-001",
        model="m",
        dataset_version="v1",
        answer="An answer.",
        tokens=3,
        seconds=0.5,
        routing=routing,
    )


def test_routing_is_cached_and_survives_a_restart(tmp_path: Path) -> None:
    path = tmp_path / "answers.jsonl"
    routing = Routing(backend="ollama-small", reason="cheapest_fit", cost_usd=0.00001)
    AnswerCache(path).put(answer(routing))

    assert AnswerCache(path).get("k1") == answer(routing)


def test_plain_answers_are_cached_exactly_as_before(tmp_path: Path) -> None:
    path = tmp_path / "answers.jsonl"
    AnswerCache(path).put(answer(None))

    stored = json.loads(path.read_text(encoding="utf-8"))
    assert "routing" not in stored
    assert AnswerCache(path).get("k1") == answer(None)


def make_example(example_id: str) -> Example:
    return Example(
        id=example_id,
        question="financial aid phone",
        reference_answer="Call 719-255-3460.",
        category=Category.LOOKUP,
        difficulty=Difficulty.EASY,
        evidence=(Evidence(doc_id="aid", quote="q"),),
    )


def result(routing: Routing | None, example_id: str = "ex-001") -> Result:
    return Result(make_example(example_id), answer(routing), cached=False)


def test_routing_summary_counts_backends_reasons_fallbacks_and_cost() -> None:
    results = [
        result(Routing(backend="ollama-small", reason="cheapest_fit", cost_usd=0.25)),
        result(
            Routing(
                backend="ollama-large",
                reason="cheapest_fit",
                fallback_from="ollama-small",
                cost_usd=0.5,
            )
        ),
        result(Routing(backend="free", reason="cheapest_fit")),
    ]

    assert routing_summary(results) == [
        "routed to: free 1, ollama-large 1, ollama-small 1",
        "route reasons: cheapest_fit 3",
        "fallbacks: 1",
        "cost: $0.750000 for 2 priced answer(s)",
        "  1 answer(s) from unpriced backends (unknown cost)",
    ]


def test_routing_summary_is_empty_for_plain_models() -> None:
    assert routing_summary([result(None)]) == []


class FakeRoutedModel:
    """A model that reports routing, standing in for InferX in main()."""

    name = "inferx:test temperature=0.0"

    def generate(self, prompt: str) -> Generation:
        routing = Routing(backend="ollama-small", reason="cheapest_fit", cost_usd=0.001)
        return Generation("Call 719-255-3460.", tokens=4, seconds=0.1, routing=routing)


def write_project(tmp_path: Path) -> tuple[Path, Path]:
    corpus = tmp_path / "corpus"
    (corpus / "raw").mkdir(parents=True)
    (corpus / "sources.txt").write_text("aid https://example.edu/aid\n", encoding="utf-8")
    text = "Call the financial aid office at 719-255-3460 for help with the FAFSA."
    (corpus / "raw" / "aid.html").write_text(f"<main><p>{text}</p></main>", "utf-8")
    build_corpus(corpus)
    dataset = tmp_path / "data.jsonl"
    dataset.write_text(make_example("ex-001").model_dump_json() + "\n", encoding="utf-8")
    return dataset, corpus


def test_main_uses_the_inferx_url_and_prints_the_routing_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset, corpus = write_project(tmp_path)
    calls: list[tuple[str, str]] = []

    def make_model(spec: str, url: str) -> Model:
        calls.append((spec, url))
        return FakeRoutedModel()

    argv = [str(dataset), str(corpus), "--model", "inferx:cost", "--split", "all"]
    argv += ["--cache", str(tmp_path / "answers.jsonl"), "--inferx-url", "http://gateway:9000"]

    assert main(argv, make_model=make_model) == 0
    assert calls == [("inferx:cost", "http://gateway:9000")]
    output = capsys.readouterr().out
    assert "routed to: ollama-small 1" in output
    assert "cost: $0.001000 for 1 priced answer(s)" in output


def test_main_rejects_an_unsafe_inferx_label(tmp_path: Path) -> None:
    dataset, corpus = write_project(tmp_path)
    argv = [str(dataset), str(corpus), "--model", "inferx:bad label", "--split", "all"]

    with pytest.raises(SystemExit) as caught:
        main(argv)
    assert caught.value.code == 2
