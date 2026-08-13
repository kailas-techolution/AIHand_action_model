"""Configuration must resolve without any absolute path baked into the code."""

from __future__ import annotations

from pathlib import Path

from AIHand_action_model.core import settings as settings_module


def test_defaults_resolve_to_absolute_paths(isolated_settings):
    assert isolated_settings.output_dir.is_absolute()
    assert isolated_settings.profiles_dir.is_absolute()
    assert isolated_settings.runs_dir == isolated_settings.output_dir / "runs"


def test_environment_overrides_win(monkeypatch, tmp_path):
    monkeypatch.setenv("AIHAND_EMBODIMENT", "somebot")
    monkeypatch.setenv("AIHAND_REASONING__DEVICE", "cpu")
    monkeypatch.setenv("AIHAND_OUTPUT_DIR", str(tmp_path))
    settings_module.get_settings.cache_clear()
    settings = settings_module.get_settings()
    assert settings.embodiment == "somebot"
    assert settings.reasoning.device == "cpu"
    settings_module.get_settings.cache_clear()


def test_profile_path_derives_from_the_embodiment(isolated_settings):
    assert isolated_settings.profile_path.name == f"{isolated_settings.embodiment}.yaml"


def test_placeholder_token_is_treated_as_absent(monkeypatch, tmp_path):
    monkeypatch.setenv("AIHAND_HF_TOKEN", "REPLACE_WITH_YOUR_HF_TOKEN")
    monkeypatch.setenv("AIHAND_OUTPUT_DIR", str(tmp_path))
    settings_module.get_settings.cache_clear()
    assert settings_module.get_settings().hf_token is None
    settings_module.get_settings.cache_clear()


def test_no_developer_paths_are_hardcoded():
    root = Path(settings_module.PACKAGE_ROOT)
    offenders = []
    for path in root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for marker in ("/home/kailas", "/mnt/data/AIHand/AIHand_instruct"):
            for line in text.splitlines():
                if marker in line and not line.strip().startswith(("#", '"', "'", "*")):
                    offenders.append(f"{path.name}: {line.strip()[:80]}")
    assert not offenders, offenders
