"""Serial controls for the gimbal motor; forwards Teleplot samples over UDP."""

from __future__ import annotations

import queue
import socket
import threading
import tkinter as tk
from tkinter import ttk

import serial
from serial.tools import list_ports


BAUD_RATE = 115200
TELEPLOT_UDP = ("127.0.0.1", 47269)


class MotorPanel:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Gimbal motor controls")
        self.port = tk.StringVar()
        self.status = tk.StringVar(value="Connect to the ESP32 serial port.")
        self.messages: queue.Queue[str] = queue.Queue()
        self.udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.serial_port: serial.Serial | None = None
        self.reader_thread: threading.Thread | None = None
        self.stop_reader = threading.Event()

        ports = [item.device for item in list_ports.comports()]
        self.port.set(ports[0] if ports else "COM4")

        frame = ttk.Frame(root, padding=12)
        frame.grid(sticky="nsew")
        ttk.Label(frame, text="ESP32 port").grid(row=0, column=0, sticky="w")
        self.port_box = ttk.Combobox(frame, textvariable=self.port, values=ports, width=12)
        self.port_box.grid(row=0, column=1, padx=6)
        self.connect_button = ttk.Button(frame, text="Connect", command=self.toggle_connection)
        self.connect_button.grid(row=0, column=2)

        controls = ttk.LabelFrame(frame, text="Motor mode", padding=8)
        controls.grid(row=1, column=0, columnspan=3, sticky="ew", pady=10)
        buttons = [
            ("Speed", "s"), ("Hold zero", "p"), ("Indexed knob", "k"),
            ("Dual torque mode", "t"), ("Pull pattern", "a"),
            ("Next phase", "n"), ("Set zero here", "z"), ("Stop both", "x"),
        ]
        for index, (label, command) in enumerate(buttons):
            ttk.Button(
                controls,
                text=label,
                command=lambda value=command: self.send_command(value),
            ).grid(row=index // 3, column=index % 3, padx=4, pady=4, sticky="ew")

        torque_controls = ttk.LabelFrame(
            frame,
            text="Signed torque voltage (pull: Motor 1 positive, Motor 2 negative)",
            padding=8,
        )
        torque_controls.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(0, 8))
        self.torque_values = {1: tk.DoubleVar(value=0.0), 2: tk.DoubleVar(value=0.0)}
        for row, axis in enumerate((1, 2)):
            ttk.Label(torque_controls, text=f"Motor {axis}").grid(row=row, column=0, sticky="w")
            tk.Scale(
                torque_controls,
                variable=self.torque_values[axis],
                from_=-12.0,
                to=12.0,
                resolution=0.1,
                orient="horizontal",
                length=220,
                showvalue=True,
            ).grid(row=row, column=1, sticky="ew", padx=4)
            ttk.Button(
                torque_controls,
                text="Apply",
                command=lambda motor=axis: self.apply_torque(motor),
            ).grid(row=row, column=2, padx=4)
            ttk.Button(
                torque_controls,
                text="Stop motor",
                command=lambda motor=axis: self.send_command(f"M{motor}X"),
            ).grid(row=row, column=3, padx=4)
        torque_controls.columnconfigure(1, weight=1)

        ttk.Label(frame, textvariable=self.status, wraplength=360).grid(
            row=3, column=0, columnspan=4, sticky="w"
        )
        ttk.Label(
            frame,
            text="Click Pull pattern to start; Next phase advances manually (click again after Grasping to stop). Torque sliders are signed volts (-12 to +12 V). Teleplot receives both encoder plots via UDP 47269.",
            wraplength=360,
        ).grid(row=4, column=0, columnspan=4, sticky="w", pady=(8, 0))

        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(100, self.drain_messages)

    def toggle_connection(self) -> None:
        if self.serial_port and self.serial_port.is_open:
            self.close_serial()
            return
        try:
            self.serial_port = serial.Serial(self.port.get(), BAUD_RATE, timeout=0.1)
        except (serial.SerialException, ValueError) as error:
            self.status.set(f"Could not open {self.port.get()}: {error}")
            return

        self.stop_reader.clear()
        self.reader_thread = threading.Thread(target=self.read_serial, daemon=True)
        self.reader_thread.start()
        self.connect_button.configure(text="Disconnect")
        self.status.set(f"Connected to {self.port.get()}; forwarding plots to Teleplot UDP.")

    def send_command(self, command: str) -> None:
        if not self.serial_port or not self.serial_port.is_open:
            self.status.set("Connect to the ESP32 before sending a command.")
            return
        try:
            line = command.rstrip("\r\n") + "\n"
            self.serial_port.write(line.encode("ascii"))
            self.status.set(f"Sent command: {line.strip()}")
        except serial.SerialException as error:
            self.status.set(f"Serial write failed: {error}")

    def apply_torque(self, axis: int) -> None:
        voltage = self.torque_values[axis].get()
        self.send_command(f"M{axis}={voltage:.1f}")

    def read_serial(self) -> None:
        while not self.stop_reader.is_set():
            port = self.serial_port
            if not port or not port.is_open:
                break
            try:
                line = port.readline().decode("utf-8", errors="replace").strip()
            except serial.SerialException as error:
                self.messages.put(f"Serial read failed: {error}")
                break
            if not line:
                continue
            if line.startswith(">"):
                # Serial Teleplot form is >name:value; UDP Teleplot omits the >.
                packet = line[1:].strip()
                if ":" in packet:
                    try:
                        self.udp.sendto(packet.encode("utf-8"), TELEPLOT_UDP)
                    except OSError as error:
                        self.messages.put(f"Teleplot UDP send failed: {error}")
            else:
                self.messages.put(line)

    def drain_messages(self) -> None:
        latest = None
        while True:
            try:
                latest = self.messages.get_nowait()
            except queue.Empty:
                break
        if latest:
            self.status.set(latest)
        self.root.after(100, self.drain_messages)

    def close_serial(self) -> None:
        self.stop_reader.set()
        port = self.serial_port
        if port and port.is_open:
            try:
                port.write(b"x\n")
                port.close()
            except serial.SerialException:
                pass
        self.serial_port = None
        self.connect_button.configure(text="Connect")
        self.status.set("Disconnected. Stop-both command sent if the port was open.")

    def close(self) -> None:
        self.close_serial()
        self.udp.close()
        self.root.destroy()


if __name__ == "__main__":
    window = tk.Tk()
    MotorPanel(window)
    window.mainloop()
