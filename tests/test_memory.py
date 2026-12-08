"""Tests for persistent SQLite conversation and fact storage."""

import sqlite3

import pytest

from core.memory import FactNotFoundError, MemoryStore, SensitiveFactError


def test_saves_and_retrieves_recent_messages(tmp_path):
    memory = MemoryStore(tmp_path)
    memory.save_message("user", "First question")
    memory.save_message("assistant", "First answer")
    memory.save_message("user", "Second question")

    messages = memory.get_recent_messages(limit=2)

    assert [(message.role, message.content) for message in messages] == [
        ("assistant", "First answer"),
        ("user", "Second question"),
    ]


def test_remember_and_recall_fact_by_query(tmp_path):
    memory = MemoryStore(tmp_path)
    fact = memory.remember_fact("project deadline", "Friday")

    assert memory.get_fact("PROJECT DEADLINE") == fact
    assert memory.search_facts("What do you remember about my projects?") == [fact]


def test_updates_existing_fact(tmp_path):
    memory = MemoryStore(tmp_path)
    original = memory.remember_fact("project deadline", "Friday")

    updated = memory.update_fact("project deadline", "Monday")

    assert updated.id == original.id
    assert updated.value == "Monday"
    assert memory.list_facts() == [updated]
    with pytest.raises(FactNotFoundError):
        memory.update_fact("unknown fact", "value")


def test_remembering_same_fact_updates_its_value(tmp_path):
    memory = MemoryStore(tmp_path)
    original = memory.remember_fact("project deadline", "Friday")

    updated = memory.remember_fact("PROJECT DEADLINE", "Monday")

    assert updated.id == original.id
    assert updated.value == "Monday"
    assert len(memory.list_facts()) == 1


def test_removes_individual_fact(tmp_path):
    memory = MemoryStore(tmp_path)
    memory.remember_fact("project deadline", "Friday")
    memory.remember_fact("preferred editor", "VS Code")

    assert memory.delete_fact("project deadline")
    assert not memory.delete_fact("project deadline")
    assert [fact.key for fact in memory.list_facts()] == ["preferred editor"]


def test_database_persists_after_store_is_reopened(tmp_path):
    MemoryStore(tmp_path).remember_fact("project deadline", "Friday")

    restarted = MemoryStore(tmp_path)

    assert restarted.get_fact("project deadline").value == "Friday"


def test_empty_database_initializes_and_returns_empty_results(tmp_path):
    memory = MemoryStore(tmp_path)

    assert memory.get_recent_messages() == []
    assert memory.list_facts() == []
    assert memory.search_facts("project") == []
    assert memory.list_training_instructions() == []
    assert memory.get_developer_names() == ["Prashant", "Anushka", "Mohan"]
    with sqlite3.connect(memory.database_path) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 2


def test_training_guidance_and_developer_roster_persist(tmp_path):
    memory = MemoryStore(tmp_path)
    assert memory.add_training_instruction("Use short, direct answers.")
    assert not memory.add_training_instruction("Use short, direct answers.")
    memory.set_developer_names(["Prashant", "Anushka", "Mohan", "Dibyaraj"])

    restarted = MemoryStore(tmp_path)

    assert restarted.list_training_instructions() == [
        "Use short, direct answers."
    ]
    assert restarted.get_developer_names() == [
        "Prashant",
        "Anushka",
        "Mohan",
        "Dibyaraj",
    ]


def test_training_rejects_sensitive_and_invalid_guidance(tmp_path):
    memory = MemoryStore(tmp_path)

    with pytest.raises(SensitiveFactError):
        memory.add_training_instruction("Remember my password is example-password")
    with pytest.raises(ValueError, match="must not be empty"):
        memory.add_training_instruction("  ")
    with pytest.raises(ValueError, match="unique"):
        memory.set_developer_names(["Anushka", "anushka"])
    assert memory.list_training_instructions() == []


def test_corrupt_database_is_preserved_and_reinitialized(tmp_path):
    database_path = tmp_path / "innova.sqlite3"
    database_path.write_bytes(b"not a sqlite database")

    memory = MemoryStore(tmp_path)

    assert memory.get_recent_messages() == []
    assert memory.database_path.exists()
    assert list(tmp_path.glob("innova.sqlite3.corrupt-*"))


def test_sensitive_facts_are_not_stored(tmp_path):
    memory = MemoryStore(tmp_path)

    with pytest.raises(SensitiveFactError):
        memory.remember_fact("email", "person@example.com")
    with pytest.raises(SensitiveFactError):
        memory.remember_fact("password", "example-password")
    with pytest.raises(SensitiveFactError):
        memory.save_message("user", "My phone number is 555-010-1234")
    assert memory.list_facts() == []
