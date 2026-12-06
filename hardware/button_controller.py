"""
button_controller.py
--------------------
Handles physical NEXT and PREV push buttons with debouncing and callback binding.
Supports both real GPIO interrupts (gpiozero) and software simulation triggers.
"""

import time
from typing import Callable, Optional
from config import GPIOConfig
from hardware.gpio_controller import GPIOController


class ButtonController:
    """
    Controls NEXT and PREV sample navigation buttons.
    Provides software debouncing guard alongside hardware bounce_time to prevent
    duplicate navigation or processing triggers on mechanical switches.
    """

    def __init__(
        self,
        gpio_controller: GPIOController,
        gpio_config: GPIOConfig,
        on_next: Optional[Callable[[], None]] = None,
        on_prev: Optional[Callable[[], None]] = None,
    ) -> None:
        self.gpio = gpio_controller
        self.config = gpio_config
        self.on_next = on_next
        self.on_prev = on_prev

        self._last_next_time: float = 0.0
        self._last_prev_time: float = 0.0
        self._next_press_count: int = 0
        self._prev_press_count: int = 0

        self._next_btn = self.gpio.create_button(
            bcm_pin=self.config.next_button_pin,
            pull_up=self.config.button_pull_up,
            bounce_time=self.config.button_bounce_seconds,
        )
        self._prev_btn = self.gpio.create_button(
            bcm_pin=self.config.prev_button_pin,
            pull_up=self.config.button_pull_up,
            bounce_time=self.config.button_bounce_seconds,
        )

        if self._next_btn is not None:
            self._next_btn.when_pressed = self.trigger_next
        if self._prev_btn is not None:
            self._prev_btn.when_pressed = self.trigger_prev

    def trigger_next(self) -> bool:
        """
        Invoke the NEXT action if outside the software debounce window.
        Returns True if the press was accepted, False if debounced.
        """
        now = time.monotonic()
        if (now - self._last_next_time) < self.config.button_bounce_seconds:
            return False
        self._last_next_time = now
        self._next_press_count += 1
        if self.on_next is not None:
            self.on_next()
        return True

    def trigger_prev(self) -> bool:
        """
        Invoke the PREV action if outside the software debounce window.
        Returns True if the press was accepted, False if debounced.
        """
        now = time.monotonic()
        if (now - self._last_prev_time) < self.config.button_bounce_seconds:
            return False
        self._last_prev_time = now
        self._prev_press_count += 1
        if self.on_prev is not None:
            self.on_prev()
        return True

    def status_snapshot(self) -> dict:
        """Return current button state metadata for the dashboard."""
        return {
            "mode": self.gpio.active_mode,
            "next_pin_bcm": self.config.next_button_pin,
            "prev_pin_bcm": self.config.prev_button_pin,
            "next_presses": self._next_press_count,
            "prev_presses": self._prev_press_count,
        }
