"""System tray lifecycle and menu for the INNOVA desktop application."""

from __future__ import annotations

from collections.abc import Callable
from threading import Lock, Thread
from typing import Any

from PIL import Image, ImageDraw
import pystray


class SystemTray:
    """Run a small tray icon without blocking the Tk event loop."""

    def __init__(
        self,
        *,
        on_show: Callable[[], None],
        on_hide: Callable[[], None],
        on_quit: Callable[[], None],
        on_error: Callable[[str], None],
    ) -> None:
        self._on_show = on_show
        self._on_hide = on_hide
        self._on_quit = on_quit
        self._on_error = on_error
        self._icon: Any = None
        self._thread: Thread | None = None
        self._lock = Lock()

    @staticmethod
    def _create_image() -> Image.Image:
        image = Image.new("RGBA", (64, 64), (8, 15, 30, 255))
        draw = ImageDraw.Draw(image)
        draw.ellipse((6, 6, 58, 58), fill=(15, 45, 80, 255), outline=(30, 220, 255, 255), width=3)
        draw.ellipse((15, 15, 49, 49), fill=(20, 130, 220, 255))
        draw.ellipse((24, 24, 40, 40), fill=(160, 250, 255, 255))
        return image

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            menu = pystray.Menu(
                pystray.MenuItem("Show INNOVA", self._dispatch(self._on_show)),
                pystray.MenuItem("Hide INNOVA", self._dispatch(self._on_hide)),
                pystray.MenuItem("Quit INNOVA", self._dispatch(self._on_quit)),
            )
            self._icon = pystray.Icon(
                "innova",
                self._create_image(),
                "INNOVA",
                menu=menu,
            )
            self._thread = Thread(
                target=self._run,
                name="innova-system-tray",
                daemon=True,
            )
            self._thread.start()

    def stop(self) -> None:
        with self._lock:
            icon = self._icon
        if icon is not None:
            try:
                icon.stop()
            except Exception as exc:
                self._on_error(type(exc).__name__)

    def _dispatch(
        self,
        callback: Callable[[], None],
    ) -> Callable[[Any, Any], None]:
        def invoke(_icon: Any, _item: Any) -> None:
            callback()

        return invoke

    def _run(self) -> None:
        try:
            self._icon.run()
        except Exception as exc:
            self._on_error(type(exc).__name__)
