"""Tests for system tray menu wiring without a native tray."""

from threading import Event

from ui import tray as tray_module
from ui.tray import SystemTray


def test_tray_menu_dispatches_show_hide_and_quit(monkeypatch):
    called = []
    runner_started = Event()
    icon_stopped = Event()

    class MenuItem:
        def __init__(self, label, action):
            self.label = label
            self.action = action

    class Menu:
        def __init__(self, *items):
            self.items = items

    class Icon:
        def __init__(self, *_args, **kwargs):
            self.menu = kwargs["menu"]

        def run(self):
            runner_started.set()

        def stop(self):
            icon_stopped.set()

    monkeypatch.setattr(tray_module.pystray, "MenuItem", MenuItem)
    monkeypatch.setattr(tray_module.pystray, "Menu", Menu)
    monkeypatch.setattr(tray_module.pystray, "Icon", Icon)
    tray = SystemTray(
        on_show=lambda: called.append("show"),
        on_hide=lambda: called.append("hide"),
        on_quit=lambda: called.append("quit"),
        on_error=lambda error: called.append(f"error:{error}"),
    )

    tray.start()
    assert runner_started.wait(timeout=1)
    icon = tray._icon
    for item in icon.menu.items:
        item.action(icon, item)
    tray.stop()

    assert [item.label for item in icon.menu.items] == [
        "Show INNOVA",
        "Hide INNOVA",
        "Quit INNOVA",
    ]
    assert called == ["show", "hide", "quit"]
    assert icon_stopped.is_set()


def test_tray_icon_is_created_in_memory():
    image = SystemTray._create_image()

    assert image.size == (64, 64)
    assert image.mode == "RGBA"
