"""
test_hardware_sync.py
---------------------
Automated unit tests for GPIO configuration, physical/simulated button navigation,
LED state machine transitions, display mirroring, state synchronization, and graceful
shutdown using mocked GPIO devices (zero physical hardware required).
"""

import time
from unittest.mock import MagicMock, patch
import pytest

from config import GPIOConfig
from hardware.hardware_manager import HardwareManager
from hardware.led_controller import LEDState
from web.services.state_manager import AppStateManager


def _sample_list(n: int = 8):
    return [
        {"index": i, "filename": f"sample_0{i + 1}.jpg", "url": f"/media/samples/sample_0{i + 1}.jpg"}
        for i in range(n)
    ]


def test_unconfirmed_pins_force_safe_simulation_mode():
    """Physical GPIO must NEVER engage if pin_mapping_confirmed is False."""
    cfg = GPIOConfig(pin_mapping_confirmed=False, button_bounce_seconds=0.0)
    state = AppStateManager(samples=_sample_list(8))
    hw = HardwareManager(state_manager=state, gpio_config=cfg, hardware_mode="gpio")

    try:
        status = hw.get_status()
        assert status["mode"] == "simulation"
        assert status["pin_mapping_confirmed"] is False
        assert "UNCONFIRMED" in status["warning"]
        assert hw.leds.state == LEDState.IDLE
    finally:
        hw.shutdown()


def test_next_and_prev_buttons_sync_state_and_display():
    """Physical NEXT/PREV presses update AppStateManager and 4-line SSD1306 OLED buffer."""
    cfg = GPIOConfig(pin_mapping_confirmed=False, button_bounce_seconds=0.0)
    state = AppStateManager(samples=_sample_list(8))
    hw = HardwareManager(state_manager=state, gpio_config=cfg, hardware_mode="simulation")

    try:
        assert state.get_snapshot()["selected_sample_index"] == 0
        lines = hw.display.status_snapshot()["lines"]
        assert lines[0] == "CROWD COUNTER"
        assert "IMG: 1/8" in lines[1]

        # Press NEXT -> index 1 ("IMG: 2/8 ...")
        assert hw.buttons.trigger_next() is True
        assert state.get_snapshot()["selected_sample_index"] == 1
        assert "IMG: 2/8" in hw.display.status_snapshot()["lines"][1]

        # Wrap backwards with PREV twice -> index 7 ("IMG: 8/8 ...")
        assert hw.buttons.trigger_prev() is True
        assert hw.buttons.trigger_prev() is True
        assert state.get_snapshot()["selected_sample_index"] == 7
        assert "IMG: 8/8" in hw.display.status_snapshot()["lines"][1]
        # Navigating never starts inference
        assert state.get_snapshot()["is_processing"] is False
    finally:
        hw.shutdown()


def test_button_software_debounce_ignores_rapid_bounce():
    """Software debounce window blocks bounce events cleanly."""
    cfg = GPIOConfig(pin_mapping_confirmed=False, button_bounce_seconds=0.5)
    state = AppStateManager(samples=_sample_list(8))
    hw = HardwareManager(state_manager=state, gpio_config=cfg, hardware_mode="simulation")

    try:
        assert hw.buttons.trigger_next() is True
        # Immediate bounce must be rejected
        assert hw.buttons.trigger_next() is False
        assert state.get_snapshot()["selected_sample_index"] == 1
    finally:
        hw.shutdown()


def test_led_state_machine_transitions_and_cleanup_with_mocked_gpio():
    """Verify live GPIO initialization, LED states, and shutdown cleanup with mocked gpiozero."""
    mock_led_instances = []
    mock_btn_instances = []

    def fake_led(pin):
        obj = MagicMock(name=f"LED({pin})")
        mock_led_instances.append(obj)
        return obj

    def fake_button(pin, pull_up=True, bounce_time=0.2):
        obj = MagicMock(name=f"Button({pin})")
        mock_btn_instances.append(obj)
        return obj

    fake_gpiozero = MagicMock()
    fake_gpiozero.LED.side_effect = fake_led
    fake_gpiozero.Button.side_effect = fake_button

    cfg = GPIOConfig(
        pin_mapping_confirmed=True,
        next_button_pin=17,
        prev_button_pin=27,
        green_led_pin=22,
        red_led_pin=23,
    )
    state = AppStateManager(samples=_sample_list(8))

    with patch.dict("sys.modules", {"gpiozero": fake_gpiozero}):
        hw = HardwareManager(state_manager=state, gpio_config=cfg, hardware_mode="gpio")
        assert hw.get_status()["mode"] == "gpio"
        assert len(mock_led_instances) == 2
        assert len(mock_btn_instances) == 2

        green_mock, red_mock = mock_led_instances[0], mock_led_instances[1]

        # Processing -> both LEDs OFF
        assert state.try_start_processing("a.jpg", "sample", "/media/samples/a.jpg") is True
        assert hw.leds.state == LEDState.PROCESSING
        assert hw.leds.green_on is False
        assert hw.leds.red_on is False

        # Success -> Green ON, Red OFF
        state.complete_processing_success(
            image_name="a.jpg",
            source="sample",
            original_url="/media/samples/a.jpg",
            annotated_url="/media/processed/a.jpg",
            count=14,
            processing_time=1.25,
            conf=0.25,
            imgsz=320,
            model_name="yolov8n.pt",
            backend_used="onnx_dnn",
        )
        assert hw.leds.state == LEDState.SUCCESS
        assert hw.leds.green_on is True
        assert hw.leds.red_on is False
        disp_lines = hw.display.status_snapshot()["lines"]
        assert "STS: DONE" in disp_lines[2]
        assert "CNT: 14" in disp_lines[3]
        assert green_mock.on.called

        # Error -> Green OFF, Red ON
        state.complete_processing_error("Disk write failed")
        assert hw.leds.state == LEDState.ERROR
        assert hw.leds.green_on is False
        assert hw.leds.red_on is True
        assert red_mock.on.called

        # Shutdown -> All LEDs OFF and hardware handles closed cleanly
        hw.shutdown()
        assert hw.leds.state == LEDState.SHUTDOWN
        assert hw.leds.green_on is False
        assert hw.leds.red_on is False
        assert green_mock.close.called
        assert red_mock.close.called
        assert mock_btn_instances[0].close.called
        assert mock_btn_instances[1].close.called


def test_ssd1306_oled_driver_with_mock_smbus():
    """Verify 0.96-inch SSD1306 I2C OLED initialization and 4-line page writes with mocked smbus2."""
    mock_bus = MagicMock()
    mock_smbus2 = MagicMock()
    mock_smbus2.SMBus.return_value = mock_bus

    cfg = GPIOConfig(
        pin_mapping_confirmed=True,
        display_interface="i2c_oled_128x64",
        display_i2c_bus=1,
        display_i2c_address=0x3C,
    )

    from hardware.display_controller import DisplayController

    with patch.dict("sys.modules", {"smbus2": mock_smbus2}):
        disp = DisplayController(cfg, hardware_mode="gpio")
        assert disp.active_driver_name == "i2c_oled_128x64"
        lines = disp.render(crowd_count=8, sample_index=0, sample_total=8, status_text="DONE", image_label="23.jpg")
        assert lines == ["CROWD COUNTER", "IMG: 1/8 23.jpg", "STS: DONE", "CNT: 8"]
        assert mock_bus.write_i2c_block_data.called
        disp.shutdown()
        assert mock_bus.close.called
