import pytest
from pydantic import ValidationError

from answerable_rag.config import Settings, load_settings


def test_defaults():
    s = Settings()
    assert s.host == "127.0.0.1"
    assert s.k == 5 and s.chunk_tokens == 250 and s.overlap == 0.15
    assert s.ollama_url.startswith("http://127.0.0.1")


def test_env_override_threshold():
    s = load_settings(env={"AR_T_SUPPORT": "0.8", "AR_K": "7", "AR_JUDGE_MODEL": ""}, config_path=None)
    assert s.t_support == 0.8 and s.k == 7 and s.judge_model is None


def test_config_toml_then_env(tmp_path):
    cfg = tmp_path / "config.toml"
    cfg.write_text('gen_model = "tiny"\nk = 3\n', encoding="utf-8")
    s = load_settings(env={"AR_K": "4"}, config_path=cfg)
    assert s.gen_model == "tiny" and s.k == 4


@pytest.mark.parametrize("env", [{"AR_K": "-1"}, {"AR_T_SUPPORT": "5"}, {"AR_OLLAMA_URL": "ftp://x"}])
def test_invalid_values_raise(env):
    with pytest.raises(ValidationError):
        load_settings(env=env, config_path=None)


def test_unknown_field_rejected():
    with pytest.raises(ValidationError):
        Settings(bogus=1)
