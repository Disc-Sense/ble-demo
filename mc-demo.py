import tkinter as tk
from tkinter import ttk
import spidev

import bluetooth
import threading

target_angle = 0
target_lock = threading.Lock()

server = bluetooth.BluetoothSocket(bluetooth.RFCOMM)
server.bind(("", bluetooth.PORT_ANY))
server.listen(1)
channel = server.getsockname()[1]
bluetooth.advertise_service(
    server,
    "DiscSense",
    service_classes=[bluetooth.SERIAL_PORT_CLASS],
    profiles=[bluetooth.SERIAL_PORT_PROFILE])

def handle_client(client, address):
    print(f"Client connected: {address}")

    global target_angle

    try:
        while True:
            data = client.recv(1024)

            if not data:
                break

            print(f"[{address}] Received: {data.hex(' ')}")

            if len(data) == 2:
                value = int.from_bytes(data, "little")
                update_angle(value)
                with target_lock:
                    target_angle = value
            
    except OSError as e:
        print(f"[{address}] Error: {e}")
    finally:
        client.close()
        print(f"[{address}] Client disconnected")

def bt_conn_waiter():
    while True:
        client, address = server.accept()

        thread = threading.Thread(
            target=handle_client,
            args=(client, address),
            daemon=True
        )

        thread.start()

waiter_thread = threading.Thread(
    target=bt_conn_waiter,
    daemon=True
)
waiter_thread.start()

spi = spidev.SpiDev()
spi.open(0, 0)
spi.max_speed_hz = 1_000
spi.mode = 0

def update_angle(value: str | int):
    angle = float(value)
    angle_label.config(text=f"Angle: {angle:.1f}")

    angle_u16 = int(angle).to_bytes(2, byteorder="big")
    spi.xfer2(list(angle_u16))

root = tk.Tk()
root.title("Motor Controller Demo")
root.geometry("400x180")

angle_label = ttk.Label(root, text="Angle: 50.0")
angle_label.pack(pady=20)

slider = ttk.Scale(
    root,
    from_=0,
    to=200,
    orient="horizontal",
    command=update_angle
)
slider.set(50)
slider.pack(fill="x", padx=30, pady=10)

root.mainloop()
