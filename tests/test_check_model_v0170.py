import json

import pytest

from moduagent import OllamaClient, VLLMClient
from moduagent.cli import main
from moduagent.testing import ScriptedModel


@pytest.mark.parametrize("adapter", ["ollama", "vllm"])
def test_check_model_default_is_offline(adapter, monkeypatch, capsys):
    prefix = adapter.upper()
    monkeypatch.delenv(prefix + "_MODEL", raising=False)
    assert main(["check-model", adapter]) == 2
    assert prefix + "_MODEL" in capsys.readouterr().err
    monkeypatch.setenv(prefix + "_MODEL", "private")
    monkeypatch.setenv(prefix + "_BASE_URL", "http://private.invalid")
    calls = []

    async def unexpected(*args):
        calls.append(True)
        raise AssertionError("network")

    client = VLLMClient if adapter == "vllm" else OllamaClient
    monkeypatch.setattr(client, "complete", unexpected)
    monkeypatch.setattr(client, "stream", unexpected)
    assert main(["check-model", adapter, "--streaming"]) == 0
    raw = capsys.readouterr().out
    assert "private" not in raw
    assert json.loads(raw)["skipped"] == ["probe_chat", "probe_streaming"]
    assert not calls
    with pytest.raises(SystemExit):
        main(["check-model", adapter, "--li"])


@pytest.mark.parametrize("success", [True, False])
def test_check_model_live_exit_status_and_redaction(success, monkeypatch, capsys):
    monkeypatch.setenv("VLLM_MODEL", "private")
    monkeypatch.setenv("VLLM_BASE_URL", "http://private.invalid/v1")
    monkeypatch.setenv("VLLM_API_KEY", "private")
    model = ScriptedModel("private" if success else ValueError("private"), "OK")

    async def complete(client, request):
        return await model.complete(request)

    def stream(client, request):
        return model.stream(request)

    monkeypatch.setattr(VLLMClient, "complete", complete)
    monkeypatch.setattr(VLLMClient, "stream", stream)
    assert main(["check-model", "vllm", "--live", "--streaming"]) == int(not success)
    model.assert_exhausted()
    capture = capsys.readouterr()
    assert "private" not in capture.out + capture.err
    report = json.loads(capture.out)
    assert not report["skipped"]
    assert report["failed"] == ([] if success else ["probe_chat"])
