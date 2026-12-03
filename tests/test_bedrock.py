"""Bedrock: the key file and the token-usage line (the client itself: test_repair_and_sandbox.py)."""
from llmdpeval import generate, helper


def test_key_read_from_aws_key_file(monkeypatch, tmp_path):
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    monkeypatch.setenv("LLMDPEVAL_KEY_DIR", str(tmp_path))
    (tmp_path / "aws_key.txt").write_text("file-token\n", encoding="utf-8")
    helper.load_api_key("aws")
    assert helper.os.environ["AWS_BEARER_TOKEN_BEDROCK"] == "file-token"
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK")


def test_usage_logged(monkeypatch, tmp_path, capsys):
    class R:
        text = "```python\nprint(2)\n```"
        raw = None
        additional_kwargs = {"prompt_tokens": 11, "completion_tokens": 7}

    class Fake:
        def complete(self, prompt):
            return R()

    monkeypatch.setattr(generate, "Settings", type("S", (), {"llm": Fake()}))
    generate.generate_code("p", "stat_count", tmp_path, 1)
    assert "usage: prompt_tokens=11 completion_tokens=7" in capsys.readouterr().out
