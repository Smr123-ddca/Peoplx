"""
display_controller.py
---------------------
Configurable physical display controller tailored for the circuit diagram's
0.96" I2C OLED Module (SSD1306 128x64 @ 0x3C on I2C Bus 1), plus optional
PCF8574 16x2 I2C LCD and Simulation fallback.

Displays the exact 4-row layout matching the hardware schematic:
  Line 1: CROWD COUNTER
  Line 2: IMG: <idx>/<total> <name>
  Line 3: STS: <READY|PROCESSING|DONE|ERROR>
  Line 4: CNT: <count|-->
"""

import threading
import time
from typing import Any, List, Optional
from config import GPIOConfig


class _SSD1306OLEDDriver:
    """
    Lightweight pure-Python SSD1306 (128x64 I2C) driver using `smbus2` + `Pillow`.
    Requires ZERO CircuitPython/Blinka/luma dependencies on 32-bit Raspberry Pi OS.
    """

    WIDTH = 128
    HEIGHT = 64
    PAGES = 8

    def __init__(self, bus_id: int = 1, address: int = 0x3C) -> None:
        import smbus2  # Lazy import so Windows/unit tests never require Linux /dev/i2c-*
        from PIL import Image, ImageDraw, ImageFont

        self._Image = Image
        self._ImageDraw = ImageDraw
        self._font = ImageFont.load_default()
        self.bus = smbus2.SMBus(bus_id)
        self.address = address
        self._init_display()

    def _cmd(self, *cmds: int) -> None:
        for c in cmds:
            self.bus.write_byte_data(self.address, 0x00, c)

    def _init_display(self) -> None:
        init_seq = (
            0xAE,        # Display OFF
            0xD5, 0x80,  # Set display clock divide ratio/oscillator freq
            0xA8, 0x3F,  # Multiplex ratio (64 - 1)
            0xD3, 0x00,  # Display offset 0
            0x40,        # Start line 0
            0x8D, 0x14,  # Enable charge pump
            0x20, 0x00,  # Horizontal addressing mode
            0xA1,        # Segment remap
            0xC8,        # COM output scan direction
            0xDA, 0x12,  # COM pins hardware config
            0x81, 0xCF,  # Contrast
            0xD9, 0xF1,  # Pre-charge period
            0xDB, 0x40,  # VCOMH deselect level
            0xA4,        # Resume RAM content display
            0xA6,        # Normal (non-inverted) display
            0x2E,        # Deactivate scroll
            0xAF,        # Display ON
        )
        self._cmd(*init_seq)
        self.clear()

    def write_lines(self, lines: List[str]) -> None:
        img = self._Image.new("1", (self.WIDTH, self.HEIGHT), 0)
        draw = self._ImageDraw.Draw(img)

        y_positions = (2, 18, 34, 50)
        for idx, text in enumerate(lines[:4]):
            draw.text((2, y_positions[idx]), text[:21], font=self._font, fill=1)

        # Pack 128x64 monochrome bitmap into 8 SSD1306 horizontal pages (128 bytes each)
        pixels = img.load()
        for page in range(self.PAGES):
            self._cmd(0x21, 0, self.WIDTH - 1, 0x22, page, page)
            page_bytes = []
            y_base = page * 8
            for x in range(self.WIDTH):
                byte_val = 0
                for bit in range(8):
                    if pixels[x, y_base + bit]:
                        byte_val |= 1 << bit
                page_bytes.append(byte_val)

            # Write in 32-byte I2C SMBus blocks
            for offset in range(0, len(page_bytes), 32):
                self.bus.write_i2c_block_data(
                    self.address, 0x40, page_bytes[offset : offset + 32]
                )

    def clear(self) -> None:
        for page in range(self.PAGES):
            self._cmd(0x21, 0, self.WIDTH - 1, 0x22, page, page)
            zeros = [0] * 32
            for _ in range(4):
                self.bus.write_i2c_block_data(self.address, 0x40, zeros)

    def close(self) -> None:
        try:
            self.clear()
            self._cmd(0xAE)  # Display OFF cleanly
        finally:
            self.bus.close()


class _PCF8574LCDDriver:
    """Minimal self-contained I2C HD44780 LCD driver (PCF8574) using smbus2."""

    LCD_CLEARDISPLAY = 0x01
    LCD_ENTRYMODESET = 0x04
    LCD_DISPLAYCONTROL = 0x08
    LCD_FUNCTIONSET = 0x20
    LCD_SETDDRAMADDR = 0x80
    LCD_BACKLIGHT = 0x08
    ENABLE_BIT = 0x04
    RS_BIT = 0x01

    def __init__(self, bus_id: int, address: int, cols: int = 16, rows: int = 2) -> None:
        import smbus2

        self.bus = smbus2.SMBus(bus_id)
        self.address = address
        self.cols = cols
        self.rows = rows
        self._init_lcd()

    def _strobe(self, data: int) -> None:
        self.bus.write_byte(self.address, data | self.ENABLE_BIT | self.LCD_BACKLIGHT)
        time.sleep(0.0005)
        self.bus.write_byte(self.address, (data & ~self.ENABLE_BIT) | self.LCD_BACKLIGHT)
        time.sleep(0.0002)

    def _write_byte(self, value: int, mode: int = 0) -> None:
        high = mode | (value & 0xF0) | self.LCD_BACKLIGHT
        low = mode | ((value << 4) & 0xF0) | self.LCD_BACKLIGHT
        self.bus.write_byte(self.address, high)
        self._strobe(high)
        self.bus.write_byte(self.address, low)
        self._strobe(low)

    def _init_lcd(self) -> None:
        for cmd in (0x03, 0x03, 0x03, 0x02):
            self._write_byte(cmd)
            time.sleep(0.005)
        self._write_byte(self.LCD_FUNCTIONSET | 0x08)
        self._write_byte(self.LCD_DISPLAYCONTROL | 0x04)
        self._write_byte(self.LCD_CLEARDISPLAY)
        self._write_byte(self.LCD_ENTRYMODESET | 0x02)
        time.sleep(0.005)

    def write_lines(self, lines: List[str]) -> None:
        row_offsets = [0x00, 0x40, 0x14, 0x54]
        for idx, text in enumerate(lines[: self.rows]):
            self._write_byte(self.LCD_SETDDRAMADDR | row_offsets[idx])
            padded = text[: self.cols].ljust(self.cols)
            for ch in padded:
                self._write_byte(ord(ch), self.RS_BIT)

    def clear(self) -> None:
        self._write_byte(self.LCD_CLEARDISPLAY)
        time.sleep(0.002)

    def close(self) -> None:
        try:
            self.clear()
        finally:
            self.bus.close()


class DisplayController:
    """
    Thread-safe display controller rendering compact crowd estimation metrics
    onto a 0.96" I2C OLED (SSD1306), I2C LCD, or simulation buffer.
    """

    def __init__(self, gpio_config: GPIOConfig, hardware_mode: str = "simulation") -> None:
        self.config = gpio_config
        self.requested_interface = (
            gpio_config.display_interface
            if hardware_mode == "gpio" and gpio_config.pin_mapping_confirmed
            else "simulation"
        )
        self.active_driver_name = "simulation"
        self.error_note: Optional[str] = None
        self._driver: Optional[Any] = None
        self._lock = threading.Lock()
        self._lines: List[str] = [
            "CROWD COUNTER",
            "IMG: 0/0 --",
            "STS: READY",
            "CNT: --",
        ]

        self._initialize_driver()

    def _initialize_driver(self) -> None:
        if self.requested_interface == "simulation":
            self.active_driver_name = "simulation"
            return

        if self.requested_interface == "i2c_oled_128x64":
            try:
                self._driver = _SSD1306OLEDDriver(
                    bus_id=self.config.display_i2c_bus,
                    address=self.config.display_i2c_address,
                )
                self.active_driver_name = "i2c_oled_128x64"
                return
            except Exception as exc:
                self.error_note = f'0.96" I2C OLED not reachable ({exc}); using simulation mirror.'
                self.active_driver_name = "simulation"
                return

        if self.requested_interface == "i2c_lcd_16x2":
            try:
                self._driver = _PCF8574LCDDriver(
                    bus_id=self.config.display_i2c_bus,
                    address=self.config.display_i2c_address,
                    cols=self.config.display_cols,
                    rows=self.config.display_rows,
                )
                self.active_driver_name = "i2c_lcd_16x2"
                return
            except Exception as exc:
                self.error_note = f"I2C LCD not reachable ({exc}); using simulation mirror."
                self.active_driver_name = "simulation"
                return

        self.error_note = (
            f"Unsupported display interface '{self.requested_interface}'; using simulation mirror."
        )
        self.active_driver_name = "simulation"

    def render(
        self,
        crowd_count: Optional[int],
        sample_index: int,
        sample_total: int,
        status_text: str,
        image_label: Optional[str] = None,
    ) -> List[str]:
        """Format 4 compact SSD1306 OLED lines cleanly (or 2 lines on 16x2 LCD)."""
        cnt_str = f"{crowd_count}" if crowd_count is not None else "--"
        smp_str = f"{sample_index + 1}/{sample_total}" if sample_total > 0 else "0/0"
        short_img = (image_label or "").strip()
        if len(short_img) > 10:
            short_img = short_img[:10]

        if self.config.display_rows <= 2 and self.requested_interface == "i2c_lcd_16x2":
            cols = self.config.display_cols
            formatted = [
                f"Cnt:{cnt_str:<4} Smp:{smp_str}".ljust(cols)[:cols],
                f"Sts:{status_text}".ljust(cols)[:cols],
            ]
        else:
            # Exact 4-line layout matching the 0.96" OLED in the circuit diagram
            formatted = [
                "CROWD COUNTER",
                f"IMG: {smp_str} {short_img}".strip()[:21],
                f"STS: {status_text}"[:21],
                f"CNT: {cnt_str}"[:21],
            ]

        with self._lock:
            self._lines = formatted
            if self._driver is not None:
                try:
                    self._driver.write_lines(formatted)
                except Exception as exc:
                    self.error_note = f"Display write error: {exc}"
        return list(self._lines)

    def shutdown(self) -> None:
        """Clear display cleanly on shutdown."""
        with self._lock:
            self._lines = [
                "CROWD COUNTER",
                "IMG: --",
                "STS: OFFLINE",
                "CNT: --",
            ]
            if self._driver is not None:
                try:
                    self._driver.close()
                except Exception:
                    pass
                self._driver = None

    def status_snapshot(self) -> dict:
        with self._lock:
            return {
                "driver": self.active_driver_name,
                "configured_interface": self.config.display_interface,
                "i2c_address": hex(self.config.display_i2c_address),
                "lines": list(self._lines),
                "note": self.error_note,
            }
