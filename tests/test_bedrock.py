"""Bedrock: the key file."""
from llmdpeval import helper


def test_key_read_from_aws_key_file(monkeypatch, tmp_path):
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    monkeypatch.setenv("LLMDPEVAL_KEY_DIR", str(tmp_path))
    (tmp_path / "aws_key.txt").write_text("file-token\n", encoding="utf-8")
    helper.load_api_key("aws")
    assert helper.os.environ["AWS_BEARER_TOKEN_BEDROCK"] == "file-token"
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK")
