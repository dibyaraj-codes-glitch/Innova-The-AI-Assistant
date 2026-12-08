"""Tests for voice activation state and interruption handling."""

import pytest

from voice.state_machine import (
    InvalidVoiceTransition,
    VoiceState,
    VoiceStateMachine,
    generate_wake_chime,
    play_wake_chime,
)


def test_expected_voice_state_flow_and_follow_up_timeout():
    now = [10.0]
    states = []
    machine = VoiceStateMachine(
        clock=lambda: now[0],
        on_state_change=states.append,
    )

    machine.wake()
    machine.listen()
    machine.think()
    machine.speak()
    machine.finish_speaking()
    assert machine.state is VoiceState.FOLLOW_UP
    assert not machine.poll_timeout()
    now[0] += 8
    assert machine.poll_timeout()
    assert machine.state is VoiceState.SLEEPING
    assert states == [
        VoiceState.WAKING,
        VoiceState.LISTENING,
        VoiceState.THINKING,
        VoiceState.SPEAKING,
        VoiceState.FOLLOW_UP,
        VoiceState.SLEEPING,
    ]


def test_follow_up_can_start_another_request():
    machine = VoiceStateMachine()
    machine.wake()
    machine.listen()
    machine.think()
    machine.speak()
    machine.finish_speaking()
    machine.listen()
    assert machine.state is VoiceState.LISTENING


def test_invalid_transitions_and_microphone_disable_control():
    machine = VoiceStateMachine()

    with pytest.raises(InvalidVoiceTransition):
        machine.speak()
    machine.set_microphone_enabled(False)
    assert not machine.microphone_enabled
    machine.set_microphone_enabled(True)
    assert machine.microphone_enabled

    with pytest.raises(ValueError, match="boolean"):
        machine.set_microphone_enabled(1)


def test_interrupt_stops_speech_and_cancels_active_operation():
    stopped = []
    cancelled = []
    machine = VoiceStateMachine(
        stop_speech=lambda: stopped.append(True),
        cancel_operation=lambda: cancelled.append(True),
    )
    machine.wake()
    machine.listen()
    machine.think()
    machine.speak()

    machine.interrupt()

    assert machine.state is VoiceState.FOLLOW_UP
    assert machine.cancellation.is_set()
    assert stopped == [True]
    assert cancelled == [True]


def test_interrupt_cancels_thinking_without_speech_stop():
    stopped = []
    machine = VoiceStateMachine(
        stop_speech=lambda: stopped.append(True),
    )
    machine.wake()
    machine.listen()
    machine.think()

    machine.interrupt()

    assert machine.state is VoiceState.LISTENING
    assert machine.cancellation.is_set()
    assert stopped == []


def test_wake_chime_is_generated_as_bounded_pcm_without_file_io():
    chime = generate_wake_chime()

    assert len(chime) == 16_000 * 2 * 0.24
    assert any(chime)
    assert generate_wake_chime(volume=0.5) != chime


def test_wake_chime_plays_generated_pcm_through_injected_local_output():
    class Output:
        def __init__(self):
            self.audio = None

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def write(self, data):
            self.audio = data

    output = Output()
    play_wake_chime(stream_factory=lambda **_kwargs: output)

    assert output.audio == generate_wake_chime()
