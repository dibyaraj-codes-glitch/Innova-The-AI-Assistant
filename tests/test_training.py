"""Tests for developer-code verification and local training mode."""

from pathlib import Path

from core.memory import MemoryStore
from core.training import authenticate_trainer, verify_developer_change_code
from innova.config import Settings
import main


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        "Innova",
        "test",
        "INFO",
        Path("test.log"),
        app_data_dir=tmp_path,
        trainer_anushka_code="test-anushka-code",
        trainer_dibyaraj_code="test-dibyaraj-code",
        trainer_mohan_code="test-mohan-code",
        developer_change_code="test-change-code",
    )


def test_training_codes_authenticate_only_their_assigned_names(tmp_path):
    settings = _settings(tmp_path)

    assert authenticate_trainer("test-anushka-code", settings) == "Anushka"
    assert authenticate_trainer("test-dibyaraj-code", settings) == "Dibyaraj"
    assert authenticate_trainer("test-mohan-code", settings) == "Mohan"
    assert authenticate_trainer("invalid", settings) is None
    assert verify_developer_change_code("test-change-code", settings)
    assert not verify_developer_change_code("test-anushka-code", settings)
    assert "test-anushka-code" not in repr(settings)
    assert "test-change-code" not in repr(settings)


def test_training_mode_saves_guidance_and_gates_developer_changes(
    monkeypatch, capsys, tmp_path
):
    settings = _settings(tmp_path)
    codes = iter(["test-anushka-code", "test-change-code"])
    inputs = iter(
        [
            "Prefer concise replies.",
            "/developers",
            "Prashant, Anushka, Mohan, Dibyaraj",
            "done",
        ]
    )
    monkeypatch.setattr("main.getpass", lambda _prompt: next(codes))
    monkeypatch.setattr("builtins.input", lambda _prompt: next(inputs))

    assert main._run_training(settings) == 0

    memory = MemoryStore(tmp_path)
    assert memory.list_training_instructions() == ["Prefer concise replies."]
    assert memory.get_developer_names() == [
        "Prashant",
        "Anushka",
        "Mohan",
        "Dibyaraj",
    ]
    assert "Authenticated as Anushka." in capsys.readouterr().out


def test_training_mode_rejects_invalid_authentication(
    monkeypatch, capsys, tmp_path
):
    settings = _settings(tmp_path)
    monkeypatch.setattr("main.getpass", lambda _prompt: "wrong")

    assert main._run_training(settings) == 1
    assert "Training access denied." in capsys.readouterr().out
    assert MemoryStore(tmp_path).list_training_instructions() == []


def test_invalid_roster_code_does_not_change_developers(
    monkeypatch, capsys, tmp_path
):
    settings = _settings(tmp_path)
    codes = iter(["test-anushka-code", "wrong", "wrong", "wrong"])
    inputs = iter(["/developers", "done"])
    monkeypatch.setattr("main.getpass", lambda _prompt: next(codes))
    monkeypatch.setattr("builtins.input", lambda _prompt: next(inputs))

    assert main._run_training(settings) == 0

    assert MemoryStore(tmp_path).get_developer_names() == [
        "Prashant",
        "Anushka",
        "Mohan",
    ]
    assert "Developer roster was not changed." in capsys.readouterr().out
