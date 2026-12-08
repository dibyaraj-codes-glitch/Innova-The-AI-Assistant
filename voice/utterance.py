"""Bounded in-memory buffering for VAD-positive speech utterances."""

from collections import deque

_PRE_ROLL_FRAMES = 15


class UtteranceBuffer:
    """Keep only one VAD-positive utterance in memory."""

    def __init__(self) -> None:
        self._pre_roll: deque[bytes] = deque(maxlen=_PRE_ROLL_FRAMES)
        self._frames: list[bytes] = []
        self._started = False
        self._silence_frames = 0

    def reset(self) -> None:
        self._pre_roll.clear()
        self._frames.clear()
        self._started = False
        self._silence_frames = 0

    def process(
        self,
        frame: bytes,
        speaking: bool,
        silence_limit: int,
        maximum_frames: int,
    ) -> bytes | None:
        if not self._started:
            if not speaking:
                self._pre_roll.append(frame)
                return None
            self._frames.extend(self._pre_roll)
            self._frames.append(frame)
            self._pre_roll.clear()
            self._started = True
            return None

        self._frames.append(frame)
        self._silence_frames = 0 if speaking else self._silence_frames + 1
        if (
            self._silence_frames < silence_limit
            and len(self._frames) < maximum_frames
        ):
            return None
        audio = b"".join(self._frames)
        self.reset()
        return audio
