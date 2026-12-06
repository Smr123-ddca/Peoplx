"""
gpio_controller.py
------------------
Low-level GPIO backend factory and lifecycle handler.
Safely abstracts `gpiozero` on Raspberry Pi OS (32-bit/64-bit) while allowing
unconfirmed or non-Raspberry Pi environments to operate in safe simulation mode.
"""

from typing import Any, Optional
from config import GPIOConfig


class GPIOController:
    """
    Manages GPIO initialization, backend discovery, and deterministic pin cleanup.
    Physical GPIO is NEVER accessed unless `config.pin_mapping_confirmed` is True
    and `mode == 'gpio'`.
    """

    def __init__(self, gpio_config: GPIOConfig, mode: str = "simulation") -> None:
        self.config = gpio_config
        self.requested_mode = str(mode).lower().strip()
        self.active_mode = "simulation"
        self.gpiozero: Any = None
        self.warning_message: Optional[str] = None
        self._devices: list[Any] = []

        self._initialize_backend()

    def _initialize_backend(self) -> None:
        if not self.config.pin_mapping_confirmed:
            self.active_mode = "simulation"
            self.warning_message = (
                "GPIO pin mapping is UNCONFIRMED (no circuit diagram supplied). "
                "Running in safe Simulation Mode. Confirm BCM pins in config.py "
                "and set PEOPLX_GPIO_CONFIRMED=1 to enable live hardware."
            )
            return

        if self.requested_mode != "gpio":
            self.active_mode = "simulation"
            return

        try:
            import gpiozero

            self.gpiozero = gpiozero
            self.active_mode = "gpio"
        except Exception as exc:
            self.active_mode = "simulation"
            self.warning_message = (
                f"gpiozero unavailable ({exc}); falling back to safe Simulation Mode."
            )

    def create_led(self, bcm_pin: int) -> Optional[Any]:
        """Instantiate a `gpiozero.LED` in live GPIO mode, else return None."""
        if self.active_mode != "gpio" or self.gpiozero is None:
            return None
        led = self.gpiozero.LED(bcm_pin)
        self._devices.append(led)
        return led

    def create_button(
        self, bcm_pin: int, pull_up: bool = True, bounce_time: float = 0.2
    ) -> Optional[Any]:
        """Instantiate a `gpiozero.Button` in live GPIO mode, else return None."""
        if self.active_mode != "gpio" or self.gpiozero is None:
            return None
        btn = self.gpiozero.Button(
            bcm_pin, pull_up=pull_up, bounce_time=bounce_time
        )
        self._devices.append(btn)
        return btn

    def cleanup(self) -> None:
        """Close all registered GPIO devices safely without raising during shutdown."""
        for dev in reversed(self._devices):
            try:
                if hasattr(dev, "off"):
                    dev.off()
            except Exception:
                pass
            try:
                if hasattr(dev, "close"):
                    dev.close()
            except Exception:
                pass
        self._devices.clear()
