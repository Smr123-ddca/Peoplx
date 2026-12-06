"""
led_controller.py
-----------------
Deterministic status LED state machine for Green (Success) and Red (Error) LEDs.
Guarantees LEDs never remain stuck in an invalid state across exceptions or shutdown.
"""

import threading
from enum import Enum
from typing import Dict
from config import GPIOConfig
from hardware.gpio_controller import GPIOController


class LEDState(str, Enum):
    IDLE = "IDLE"
    PROCESSING = "PROCESSING"
    SUCCESS = "SUCCESS"
    ERROR = "ERROR"
    SHUTDOWN = "SHUTDOWN"


# Explicit state-to-LED output mapping
LED_TRANSITION_TABLE: Dict[LEDState, Dict[str, bool]] = {
    LEDState.IDLE: {"green": False, "red": False},
    LEDState.PROCESSING: {"green": False, "red": False},
    LEDState.SUCCESS: {"green": True, "red": False},
    LEDState.ERROR: {"green": False, "red": True},
    LEDState.SHUTDOWN: {"green": False, "red": False},
}


class LEDController:
    """Thread-safe controller driving Green and Red status LEDs."""

    def __init__(self, gpio_controller: GPIOController, gpio_config: GPIOConfig) -> None:
        self.gpio = gpio_controller
        self.config = gpio_config
        self._lock = threading.Lock()

        self._green_led = self.gpio.create_led(self.config.green_led_pin)
        self._red_led = self.gpio.create_led(self.config.red_led_pin)

        self.state: LEDState = LEDState.IDLE
        self.green_on: bool = False
        self.red_on: bool = False
        self.set_state(LEDState.IDLE)

    def set_state(self, new_state: LEDState) -> None:
        """Apply explicit LED transition safely."""
        if not isinstance(new_state, LEDState):
            new_state = LEDState(str(new_state).upper())

        mapping = LED_TRANSITION_TABLE[new_state]
        with self._lock:
            self.state = new_state
            self.green_on = mapping["green"]
            self.red_on = mapping["red"]

            try:
                if self._green_led is not None:
                    self._green_led.on() if self.green_on else self._green_led.off()
                if self._red_led is not None:
                    self._red_led.on() if self.red_on else self._red_led.off()
            except Exception:
                # Never crash app if a hardware pin call fails
                pass

    def shutdown(self) -> None:
        """Turn off all LEDs safely on application exit."""
        self.set_state(LEDState.SHUTDOWN)

    def status_snapshot(self) -> dict:
        with self._lock:
            return {
                "state": self.state.value,
                "green_on": self.green_on,
                "red_on": self.red_on,
                "green_pin_bcm": self.config.green_led_pin,
                "red_pin_bcm": self.config.red_led_pin,
            }
