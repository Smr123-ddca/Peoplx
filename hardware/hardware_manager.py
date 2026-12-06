"""
hardware_manager.py
-------------------
Coordinates Raspberry Pi GPIO initialization, button events, LED transitions,
display output updates, and graceful shutdown in synchronization with AppStateManager.
"""

from typing import Optional
from config import DEFAULT_GPIO_CONFIG, GPIOConfig, HARDWARE_MODE
from hardware.button_controller import ButtonController
from hardware.display_controller import DisplayController
from hardware.gpio_controller import GPIOController
from hardware.led_controller import LEDController, LEDState


class HardwareManager:
    """
    Unified coordinator bridging AppStateManager and physical/simulated hardware modules.
    """

    def __init__(
        self,
        state_manager,
        gpio_config: Optional[GPIOConfig] = None,
        hardware_mode: Optional[str] = None,
    ) -> None:
        self.state_manager = state_manager
        self.gpio_config = gpio_config or DEFAULT_GPIO_CONFIG
        mode = hardware_mode or HARDWARE_MODE

        self.gpio = GPIOController(self.gpio_config, mode=mode)
        self.leds = LEDController(self.gpio, self.gpio_config)
        self.display = DisplayController(self.gpio_config, hardware_mode=self.gpio.active_mode)
        self.buttons = ButtonController(
            self.gpio,
            self.gpio_config,
            on_next=self._handle_next_button,
            on_prev=self._handle_prev_button,
        )

        # Register observer so web updates automatically sync LEDs & physical display
        self.state_manager.subscribe(self.sync_from_state)
        self.sync_from_state(self.state_manager.get_snapshot())

    def _handle_next_button(self) -> None:
        self.state_manager.next_sample()

    def _handle_prev_button(self) -> None:
        self.state_manager.prev_sample()

    def sync_from_state(self, snapshot: dict) -> None:
        """Synchronize LEDs and Display immediately with AppStateManager snapshot."""
        sys_status = snapshot.get("system_status", "ONLINE")

        if sys_status == "PROCESSING":
            self.leds.set_state(LEDState.PROCESSING)
            disp_status = "PROCESSING"
        elif sys_status == "ERROR":
            self.leds.set_state(LEDState.ERROR)
            disp_status = "ERROR"
        elif sys_status == "SHUTDOWN":
            self.leds.set_state(LEDState.SHUTDOWN)
            disp_status = "OFFLINE"
        elif snapshot.get("latest_count") is not None:
            self.leds.set_state(LEDState.SUCCESS)
            disp_status = "DONE"
        else:
            self.leds.set_state(LEDState.IDLE)
            disp_status = "READY"

        selected_sample = snapshot.get("selected_sample") or {}
        img_label = snapshot.get("current_image_name") or selected_sample.get("filename") or ""

        self.display.render(
            crowd_count=snapshot.get("latest_count"),
            sample_index=snapshot.get("selected_sample_index", 0),
            sample_total=snapshot.get("total_samples", 0),
            status_text=disp_status,
            image_label=img_label,
        )

    def get_status(self) -> dict:
        """Return full hardware telemetry & unconfirmed pin table for dashboard."""
        return {
            "mode": self.gpio.active_mode,
            "pin_mapping_confirmed": self.gpio_config.pin_mapping_confirmed,
            "warning": self.gpio.warning_message,
            "leds": self.leds.status_snapshot(),
            "buttons": self.buttons.status_snapshot(),
            "display": self.display.status_snapshot(),
            "pin_table": self.gpio_config.pin_table(),
        }

    def shutdown(self) -> None:
        """Cleanly reset LEDs, clear display, and release GPIO resources."""
        self.leds.shutdown()
        self.display.shutdown()
        self.gpio.cleanup()
