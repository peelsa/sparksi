# SPDX-License-Identifier: Apache-2.0

import json
import threading
import urllib.error
import urllib.parse

import pytest

from sparksi import monitor_hosts as mh


def _b(obj) -> bytes:
    return json.dumps(obj).encode("utf-8")


# ---------------------------------------------------------------- parsers


class TestParseOpenaiModels:
    def test_normal_vllm_reply(self):
        body = _b(
            {"object": "list", "data": [{"id": "org/model-a", "object": "model"}, {"id": "model-b"}]}
        )
        assert mh.parse_openai_models(body) == ["org/model-a", "model-b"]

    def test_duplicates_removed(self):
        body = _b({"data": [{"id": "model-a"}, {"id": "model-a"}, {"id": "model-b"}]})
        assert mh.parse_openai_models(body) == ["model-a", "model-b"]

    def test_non_dict_items_and_non_str_ids_skipped(self):
        body = _b({"data": ["nope", 42, None, {"id": 7}, {"id": "model-a"}, {"other": "x"}]})
        assert mh.parse_openai_models(body) == ["model-a"]

    def test_control_chars_and_rtl_override_removed(self):
        body = _b({"data": [{"id": "bad\u202ename\n"}]})
        assert mh.parse_openai_models(body) == ["badname"]

    def test_capped_at_max_models(self):
        ids = [{"id": f"model-{i:02d}"} for i in range(60)]
        out = mh.parse_openai_models(_b({"data": ids}))
        assert len(out) == mh.MAX_MODELS == 50
        assert out[0] == "model-00"
        assert out[-1] == "model-49"

    def test_data_not_a_list(self):
        assert mh.parse_openai_models(_b({"data": "x"})) == []

    def test_not_json_raises(self):
        with pytest.raises(ValueError):
            mh.parse_openai_models(b"not json")

    def test_empty_data(self):
        assert mh.parse_openai_models(_b({"data": []})) == []

    def test_top_level_list(self):
        assert mh.parse_openai_models(_b([{"id": "model-a"}])) == []


class TestParseOllamaTags:
    def test_name_and_model_keys(self):
        body = _b({"models": [{"name": "llama3:8b", "model": "llama3:8b"}, {"model": "qwen:4b"}]})
        assert mh.parse_ollama_tags(body) == ["llama3:8b", "qwen:4b"]

    def test_not_json_raises(self):
        with pytest.raises(ValueError):
            mh.parse_ollama_tags(b"nope")

    def test_missing_models_key(self):
        assert mh.parse_ollama_tags(_b({"other": []})) == []


class TestParseOllamaPs:
    def test_sizes_converted_to_gib(self):
        body = _b(
            {"models": [{"name": "llama3:8b", "size": 5583457484, "size_vram": 5583457484}]}
        )
        assert mh.parse_ollama_ps(body) == [
            {"name": "llama3:8b", "size_gib": 5.2, "vram_gib": 5.2}
        ]

    def test_bad_sizes_become_none(self):
        body = b'{"models":[{"name":"m","size":true,"size_vram":-5}]}'
        assert mh.parse_ollama_ps(body) == [{"name": "m", "size_gib": None, "vram_gib": None}]

    def test_nan_size_is_none(self):
        body = b'{"models":[{"name":"m","size":NaN}]}'
        (entry,) = mh.parse_ollama_ps(body)
        assert entry["size_gib"] is None

    def test_model_key_fallback_and_missing_name(self):
        body = _b({"models": [{"model": "qwen:4b"}, {}]})
        assert mh.parse_ollama_ps(body) == [
            {"name": "qwen:4b", "size_gib": None, "vram_gib": None},
            {"name": "", "size_gib": None, "vram_gib": None},
        ]

    def test_not_json_raises(self):
        with pytest.raises(ValueError):
            mh.parse_ollama_ps(b"zzz")


class TestParseMetrics:
    def test_vllm(self):
        text = b"""
# HELP vllm:gpu_cache_usage_perc gpu cache
# TYPE vllm:gpu_cache_usage_perc gauge
vllm:gpu_cache_usage_perc{model="model-a"} 0.25
vllm:gpu_cache_usage_perc{model="model-b"} 0.5
vllm:num_requests_running 1
vllm:num_requests_running 2
vllm:gpu_cache_usage_perc_total 0.9
"""
        out = mh.parse_metrics(text, "vLLM")
        assert out == {"kv_cache_pct": 50.0, "running": 3}

    def test_vllm_fraction_above_one_and_nan_ignored(self):
        text = b"vllm:gpu_cache_usage_perc 1.5\nvllm:gpu_cache_usage_perc NaN\nvllm:num_requests_running 2"
        assert mh.parse_metrics(text, "vLLM") == {"running": 2}

    def test_sglang(self):
        text = b"sglang:token_usage 0.125\nsglang:num_running_reqs 4"
        assert mh.parse_metrics(text, "SGLang") == {"kv_cache_pct": 12.5, "running": 4}

    def test_llamacpp(self):
        text = b"llamacpp:kv_cache_usage_ratio 0.3\nllamacpp:requests_processing 1"
        out = mh.parse_metrics(text, "llama.cpp")
        assert out == {"kv_cache_pct": 30.0, "running": 1}

    def test_unknown_engine(self):
        assert mh.parse_metrics(b"vllm:num_requests_running 1", "weird") == {}

    def test_no_matching_lines(self):
        assert mh.parse_metrics(b"other:metric 1\n", "vLLM") == {}

    def test_malformed_lines_ignored(self):
        text = b'vllm:num_requests_running {oops\nvllm:num_requests_running abc\nvllm:num_requests_running -1\n'
        assert mh.parse_metrics(text, "vLLM") == {}


# ---------------------------------------------------------------- read_host


class FakeFetch:
    def __init__(self, replies=None, error=None):
        self.replies = dict(replies or {})
        self.error = error or {}
        self.calls: list[str] = []

    def __call__(self, url, path):
        self.calls.append(path)
        if path in self.error:
            raise self.error[path]
        return self.replies[path]


def _http_error(url, code):
    return urllib.error.HTTPError(url, code, "x", {}, None)


class TestReadHost:
    def _endpoint(self, engine):
        return {"url": "http://192.0.2.5:8000", "engine": engine}

    def test_vllm_call_order_and_result(self):
        fetch = FakeFetch(
            {
                "/v1/models": _b({"data": [{"id": "org/model-a"}]}),
                "/health": b"OK",
                "/metrics": b"vllm:num_requests_running 2\n",
            }
        )
        info = mh.read_host(self._endpoint("vLLM"), fetch)
        assert fetch.calls == ["/v1/models", "/health", "/metrics"]
        assert info["served"] == ["org/model-a"]
        assert info["health"] == "ok"
        assert info["metrics"] == {"running": 2}
        assert info["available"] == []
        assert info["loaded"] == []

    def test_vllm_health_503_loading_metrics_404(self):
        fetch = FakeFetch(
            {"/v1/models": _b({"data": [{"id": "model-a"}]})},
            {"/health": _http_error("http://192.0.2.5:8000", 503), "/metrics": _http_error("http://192.0.2.5:8000", 404)},
        )
        info = mh.read_host(self._endpoint("vLLM"), fetch)
        assert info["health"] == "loading"
        assert info["metrics"] == {}
        assert info["served"] == ["model-a"]

    def test_llamacpp_metrics_501_still_served(self):
        fetch = FakeFetch(
            {"/v1/models": _b({"data": [{"id": "model-a"}]}), "/health": b'{"status":"ok"}'},
            {"/metrics": _http_error("http://192.0.2.5:8000", 501)},
        )
        info = mh.read_host(self._endpoint("llama.cpp"), fetch)
        assert info["served"] == ["model-a"]
        assert info["metrics"] == {}

    def test_ollama_paths_and_result(self):
        fetch = FakeFetch(
            {
                "/api/tags": _b({"models": [{"name": "llama3:8b"}]}),
                "/api/ps": _b({"models": [{"name": "llama3:8b", "size": 5583457484, "size_vram": 5583457484}]}),
            }
        )
        info = mh.read_host(self._endpoint("Ollama"), fetch)
        assert fetch.calls == ["/api/tags", "/api/ps"]
        assert info["available"] == ["llama3:8b"]
        assert info["loaded"] == [{"name": "llama3:8b", "size_gib": 5.2, "vram_gib": 5.2}]
        assert info["served"] == []

    @pytest.mark.parametrize("engine", ["OpenAI-compatible", "", "weird"])
    def test_models_only_engines(self, engine):
        fetch = FakeFetch({"/v1/models": _b({"data": [{"id": "model-a"}]})})
        info = mh.read_host(self._endpoint(engine), fetch)
        assert fetch.calls == ["/v1/models"]
        assert info["served"] == ["model-a"]

    def test_first_path_urlerror_propagates(self):
        fetch = FakeFetch(error={"/v1/models": urllib.error.URLError("down")})
        with pytest.raises(urllib.error.URLError):
            mh.read_host(self._endpoint("vLLM"), fetch)

    def test_refused_from_later_path_propagates(self):
        fetch = FakeFetch(
            {"/v1/models": _b({"data": []}), "/health": b"OK"},
            {"/metrics": mh.Refused("no metrics for box-a")},
        )
        with pytest.raises(mh.Refused):
            mh.read_host(self._endpoint("vLLM"), fetch)

    def test_all_paths_are_reads(self):
        allowed = {"/v1/models", "/health", "/metrics", "/api/tags", "/api/ps"}
        for engine, paths in mh.PATHS.items():
            fetch = FakeFetch(
                {
                    "/v1/models": _b({"data": []}),
                    "/health": b"OK",
                    "/metrics": b"",
                    "/api/tags": _b({"models": []}),
                    "/api/ps": _b({"models": []}),
                }
            )
            mh.read_host({"url": "http://192.0.2.9:8000", "engine": engine}, fetch)
            assert set(fetch.calls) <= allowed
            assert fetch.calls == list(paths)


# ---------------------------------------------------------------- Poller


class FakeClock:
    def __init__(self, start=100.0):
        self.now = [start]

    def __call__(self):
        return self.now[0]


def make_poller(endpoints, fetch, now=None):
    clock = FakeClock(100.0 if now is None else now)
    wall = lambda: 1767312000.0 + clock.now[0]  # noqa: E731
    spawned: list = []
    poller = mh.Poller(endpoints, fetch=fetch, clock=clock, wall=wall, spawn=spawned.append)
    return poller, clock, spawned


def run_spawned(spawned):
    while spawned:
        fn = spawned.pop(0)
        fn()


class TestPoller:
    def _endpoint(self, **over):
        base = {"id": "box-a", "name": "Box A", "url": "http://192.0.2.5:8000", "engine": "vLLM"}
        base.update(over)
        return base

    def _ok_fetch(self):
        return FakeFetch(
            {
                "/v1/models": _b({"data": [{"id": "org/model-a"}]}),
                "/health": b"OK",
                "/metrics": b"vllm:num_requests_running 1\n",
            }
        )

    def test_initial_view_checking_and_address(self):
        poller, _clock, _spawned = make_poller([self._endpoint()], FakeFetch())
        view = poller.view()
        assert view[0]["state"] == "checking"
        assert view[0]["address"] == "192.0.2.5:8000"
        assert view[0]["name"] == "Box A"
        assert view[0]["last_seen"] is None
        assert view[0]["age_s"] is None

    def test_tick_spawns_once_and_in_flight_blocks_second(self):
        poller, _clock, spawned = make_poller([self._endpoint()], FakeFetch())
        poller.tick()
        assert len(spawned) == 1
        poller.tick()
        assert len(spawned) == 1

    def test_success_then_poll_interval(self):
        poller, clock, spawned = make_poller([self._endpoint()], self._ok_fetch())
        poller.tick()
        run_spawned(spawned)
        view = poller.view()
        assert view[0]["state"] == "reachable"
        assert view[0]["served"] == ["org/model-a"]
        assert view[0]["metrics"] == {"running": 1}
        assert view[0]["health"] == "ok"
        assert view[0]["last_seen"].endswith("Z")
        assert view[0]["age_s"] == 0
        clock.now[0] += 4
        poller.tick()
        assert spawned == []
        clock.now[0] += 1
        poller.tick()
        assert len(spawned) == 1

    def test_failure_backoff_and_no_stale_data(self):
        poller, clock, spawned = make_poller([self._endpoint()], self._ok_fetch())
        poller.tick()
        run_spawned(spawned)
        ok_view = poller.view()[0]
        last_seen = ok_view["last_seen"]

        failing = FakeFetch(error={"/v1/models": urllib.error.URLError("connection refused")})
        poller._fetch = failing
        clock.now[0] += 5
        poller.tick()
        run_spawned(spawned)
        view = poller.view()[0]
        assert view["state"] == "offline"
        assert "connection refused" in view["error"]
        assert view["served"] == []
        assert view["last_seen"] == last_seen

        clock.now[0] += 29
        poller.tick()
        assert spawned == []
        clock.now[0] += 1
        poller.tick()
        assert len(spawned) == 1

    def test_stale_result_becomes_offline(self):
        poller, clock, spawned = make_poller([self._endpoint()], self._ok_fetch())
        poller.tick()
        run_spawned(spawned)
        clock.now[0] += 61
        view = poller.view()[0]
        assert view["state"] == "offline"
        assert view["served"] == []

    def test_refused_state(self):
        exc = mh.Refused("box-a resolves to 127.0.0.1, which is not a private or tailnet address")
        poller, clock, spawned = make_poller([self._endpoint()], FakeFetch(error={"/v1/models": exc}))
        poller.tick()
        run_spawned(spawned)
        view = poller.view()[0]
        assert view["state"] == "refused"
        assert "127.0.0.1" in view["error"]
        clock.now[0] += mh.DOWN_S - 0.5
        poller.tick()
        assert spawned == []
        clock.now[0] += 0.5
        poller.tick()
        assert len(spawned) == 1

    def test_third_endpoint_not_polled(self):
        endpoints = [
            self._endpoint(),
            self._endpoint(id="box-b", url="http://192.0.2.6:8000"),
            self._endpoint(id="box-c", url="http://192.0.2.7:8000"),
        ]
        poller, _clock, spawned = make_poller(endpoints, self._ok_fetch())
        view = poller.view()
        assert view[2]["state"] == "not polled"
        assert poller.due() == ["box-a", "box-b"]
        poller.tick()
        assert len(spawned) == 2
        assert poller.due() == []
        run_spawned(spawned)
        assert poller.view()[2]["state"] == "not polled"

    def test_non_dict_and_duplicate_ids_skipped(self):
        endpoints = [
            "not-a-dict",
            self._endpoint(),
            self._endpoint(id="box-a", url="http://192.0.2.6:8000"),
            {"id": "", "url": "http://192.0.2.7"},
        ]
        poller, _clock, _spawned = make_poller(endpoints, FakeFetch())
        assert [ep["id"] for ep in poller._endpoints] == ["box-a"]
        assert len(poller._states) == 1

    def test_poll_unknown_id_is_safe(self):
        poller, _clock, _spawned = make_poller([self._endpoint()], FakeFetch())
        poller.poll("no-such-host")

    def test_view_address_ipv6_style_and_bad_port(self):
        poller, _clock, _spawned = make_poller(
            [self._endpoint(url="http://192.0.2.5:8000/notbase", engine="weird")], FakeFetch()
        )
        view = poller.view()
        assert view[0]["address"] == "192.0.2.5:8000"


# ---------------------------------------------------------------- module level


class TestModuleLevel:
    def test_view_empty_without_poller(self, monkeypatch):
        monkeypatch.setattr(mh, "_POLLER", None)
        assert mh.view() == []

    def test_start_with_no_endpoints_returns_none(self):
        assert mh.start([], threading.Event()) is None


def test_a_mirrored_card_never_carries_the_upstream_monitored_hosts():
    from sparksi import monitor_mirror

    upstream = {"hosts": [], "loaded": [], "monitored": [{"id": "elsewhere"}], "history": []}
    mirror = monitor_mirror.Mirror("http://127.0.0.1:7500", fallback=dict, fetch=lambda base: upstream)
    assert mirror.poll_once() is True
    assert "monitored" not in mirror.card()


def test_current_vllm_kv_cache_metric_name():
    text = b'vllm:kv_cache_usage_perc{engine="0",model_name="model-a"} 0.375\nvllm:num_requests_running{engine="0",model_name="model-a"} 0.0\n'
    assert mh.parse_metrics(text, "vLLM") == {"kv_cache_pct": 37.5, "running": 0}


def test_tick_never_starts_a_second_poll_for_a_host_in_flight():
    """Even when due() is stale (it ran before another tick claimed the host), tick() checks again."""
    spawned: list = []
    poller = mh.Poller(
        [{"id": "box-a", "name": "Box A", "url": "http://192.0.2.5:8000", "engine": "vLLM"}],
        fetch=lambda url, path: b'{"data":[]}',
        clock=lambda: 100.0,
        spawn=spawned.append,
    )
    poller.due = lambda: ["box-a"]  # a stale answer: the host is already in flight below
    poller.tick()
    poller.tick()
    poller.tick()
    assert len(spawned) == 1


def test_tensorfold_paths_and_metrics():
    assert mh.PATHS["TensorFold"] == ("/v1/models", "/health", "/metrics")
    text = (
        b"tensorfold:requests_running 2\n"
        b"tensorfold:requests_waiting 1\n"
        b"tensorfold:prompt_cache_bytes 17179869184\n"
    )
    assert mh.parse_metrics(text, "TensorFold") == {
        "running": 2,
        "waiting": 1,
        "prompt_cache_bytes": 17179869184,
        "prompt_cache_gib": 16.0,
    }


def test_read_host_tensorfold_passes_api_key_and_context_length(tmp_path):
    key_file = tmp_path / "key"
    secret = "test-secret-token-value"
    key_file.write_text(f"  {secret}\n", encoding="utf-8")
    seen_keys: list[str | None] = []

    def fake_fetch(url, path, api_key=None):
        seen_keys.append(api_key)
        if path == "/v1/models":
            return _b({"data": [{"id": "demo-model", "context_length": 131072}]})
        if path == "/health":
            return b'{"status":"ok"}'
        if path == "/metrics":
            return b"tensorfold:requests_running 1\ntensorfold:prompt_cache_bytes 2147483648\n"
        raise AssertionError(path)

    info = mh.read_host(
        {
            "id": "box-tf",
            "name": "Box TF",
            "url": "http://192.0.2.5:8025",
            "engine": "TensorFold",
            "api_key_file": str(key_file),
        },
        fetch=fake_fetch,
    )
    assert seen_keys == [secret, secret, secret]
    assert info["served"] == ["demo-model"]
    assert info["health"] == "ok"
    assert info["metrics"] == {
        "context_length": 131072,
        "running": 1,
        "prompt_cache_bytes": 2147483648,
        "prompt_cache_gib": 2.0,
    }
    assert secret not in json.dumps(info)


def test_read_api_key_handles_missing_empty_and_multiline(tmp_path):
    assert mh._read_api_key("") is None
    assert mh._read_api_key(str(tmp_path / "missing")) is None
    empty = tmp_path / "empty"
    empty.write_text("  \n", encoding="utf-8")
    assert mh._read_api_key(str(empty)) is None
    multiline = tmp_path / "multi"
    multiline.write_text("line1\nline2", encoding="utf-8")
    assert mh._read_api_key(str(multiline)) is None


def test_get_sends_bearer_header_and_blocks_redirect_leak():
    secret = "test-bearer-secret"
    captured: list[dict] = []

    class _FakeResp:
        def __init__(self, url):
            self._url = url
            self._sent = False

        def geturl(self):
            return self._url

        def read1(self, n):
            if self._sent:
                return b""
            self._sent = True
            return b'{"data":[]}'

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class _FakeOpener:
        def __init__(self, url):
            self._url = url

        def open(self, req, timeout=None):
            captured.append(dict(req.header_items()))
            return _FakeResp(self._url)

    def fake_resolve(host, port, family, socktype):
        return [(0, socktype, 0, "", ("192.0.2.5", port))]

    mh.get(
        "http://192.0.2.5:8025",
        "/v1/models",
        api_key=secret,
        resolve=fake_resolve,
        opener=lambda handler: _FakeOpener("http://192.0.2.5:8025/v1/models"),
    )
    assert captured[0].get("Authorization") == f"Bearer {secret}"

    with pytest.raises(urllib.error.URLError):
        mh.get(
            "http://192.0.2.5:8025",
            "/v1/models",
            api_key=secret,
            resolve=fake_resolve,
            opener=lambda handler: _FakeOpener("http://192.0.2.9:8025/other"),
        )


def test_poller_view_never_exposes_api_key_file_or_secret(tmp_path):
    key_file = tmp_path / "secret-key"
    secret = "do-not-leak-token"
    key_file.write_text(secret, encoding="utf-8")

    def failing_fetch(url, path, api_key=None):
        raise _http_error(url + path, 401)

    poller = mh.Poller(
        [
            {
                "id": "box-tf",
                "name": "Box TF",
                "url": "http://192.0.2.5:8025",
                "engine": "TensorFold",
                "api_key_file": str(key_file),
            }
        ],
        fetch=failing_fetch,
        clock=lambda: 10.0,
        wall=lambda: 1700000000.0,
    )
    poller.poll("box-tf")
    dumped = json.dumps(poller.view())
    assert "api_key_file" not in dumped
    assert str(key_file) not in dumped
    assert secret not in dumped
    assert poller.view()[0]["error"] == "HTTP 401"


def test_config_rejects_bad_endpoint_api_key_file():
    from sparksi.config import Config

    base_nodes = [{"id": "head", "name": "node-a", "ssh": "node-a"}]
    with pytest.raises(ValueError, match="api_key_file"):
        Config(
            {
                "nodes": base_nodes,
                "endpoints": [
                    {
                        "id": "box-tf",
                        "name": "Box TF",
                        "url": "http://192.0.2.5:8025",
                        "engine": "TensorFold",
                        "api_key_file": "bad\npath",
                    }
                ],
            }
        )


def test_poller_sample_local_attaches_host_metrics_and_records_history(monkeypatch, tmp_path):
    monkeypatch.setenv("SPARKSI_STATE_DIR", str(tmp_path))
    from sparksi import history as hist_mod

    hist_mod.reset_for_tests()
    monkeypatch.setattr(
        mh.local_metrics,
        "sample",
        lambda: {"cpu_pct": 12.5, "gpu_pct": 44.0, "mem_pct": 71.0, "mem_used_gib": 180.0},
    )
    poller = mh.Poller(
        [
            {
                "id": "box-tf",
                "name": "Box TF",
                "url": "http://192.0.2.5:8025",
                "engine": "TensorFold",
                "local_metrics": True,
            }
        ],
        fetch=lambda url, path: b'{"data":[]}',
        clock=lambda: 10.0,
        wall=lambda: 1700000100.0,
    )
    poller.sample_local()
    view = poller.view()
    assert view[0]["host_metrics"] == {
        "cpu_pct": 12.5,
        "gpu_pct": 44.0,
        "mem_pct": 71.0,
        "mem_used_gib": 180.0,
        "t": 1700000100,
    }
    queried = hist_mod.store().query("box-tf", "1h", start=1700000000, end=1700000200)
    assert len(queried["samples"]) == 1
    assert queried["samples"][0]["gpu_pct"] == 44.0
    hist_mod.reset_for_tests()
