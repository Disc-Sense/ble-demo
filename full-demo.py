# Imports for Computer Vision Model
import time
import cv2
from picamera2 import Picamera2
from ultralytics import YOLO

# Imports for MCU Communication
import spidev
import threading

# Bluezero modules (BLE Communication) + DBus
from bluezero import adapter
from bluezero import peripheral
from bluezero import device
from gi.repository import GLib
import dbus

# constants
UART_SERVICE = '6E400001-B5A3-F393-E0A9-E50E24DCCA9E'
RX_CHARACTERISTIC = '6E400002-B5A3-F393-E0A9-E50E24DCCA9E'
TX_CHARACTERISTIC = '6E400003-B5A3-F393-E0A9-E50E24DCCA9E'

# Model Setup
model = YOLO("ml/runs/detect/disc5d/weights/best.pt")
camera = Picamera2()
config = camera.create_video_configuration(
    main={"size": (640, 480), "format": "RGB888"},
    buffer_count=4
)
camera.configure(config)
camera.start()

# SPI Setup
spi = spidev.SpiDev()
spi.open(0, 0)
spi.max_speed_hz = 1_000
spi.mode = 0

class UARTDevice:
    tx_obj = None

    @classmethod
    def on_connect(cls, ble_device: device.Device):
        print("Connected to " + str(ble_device.address))

    @classmethod
    def on_disconnect(cls, adapter_address, device_address):
        print("Disconnected from " + device_address)

    @classmethod
    def uart_notify(cls, notifying, characteristic):
        if notifying:
            cls.tx_obj = characteristic
        else:
            cls.tx_obj = None

    @classmethod
    def update_tx(cls, value):
        if cls.tx_obj:
            print("Sending")
            cls.tx_obj.set_value(value)

    @classmethod
    def uart_write(cls, value, options):
        print('raw bytes:', value)
        print('With options:', options)
        print('Text value:', bytes(value).decode('utf-8'))
        cls.update_tx(value)

# Function to Update Motor Angle through MCU
def update_angle(value: str | int):
    angle = float(value)
    angle_label.config(text=f"Angle: {angle:.1f}")

    angle_u16 = int(angle).to_bytes(2, byteorder="big")
    spi.xfer2(list(angle_u16))

def main(adapter_address):
    ble_uart = peripheral.Peripheral(adapter_address, local_name='BLE UART')
    ble_uart.add_service(srv_id=1, uuid=UART_SERVICE, primary=True)
    ble_uart.add_characteristic(srv_id=1, chr_id=1, uuid=RX_CHARACTERISTIC,
                                value=[], notifying=False,
                                flags=['write', 'write-without-response'],
                                write_callback=UARTDevice.uart_write,
                                read_callback=None,
                                notify_callback=None)
    ble_uart.add_characteristic(srv_id=1, chr_id=2, uuid=TX_CHARACTERISTIC,
                                value=[], notifying=False,
                                flags=['notify'],
                                notify_callback=UARTDevice.uart_notify,
                                read_callback=None,
                                write_callback=None)

    ble_uart.on_connect = UARTDevice.on_connect
    ble_uart.on_disconnect = UARTDevice.on_disconnect

    ble_uart.dongle.powered = dbus.Boolean(True)
    ble_uart.dongle.alias = dbus.String("Disc Sense")
    ble_uart.dongle.discoverabletimeout = dbus.UInt32(0)
    ble_uart.dongle.discoverable = dbus.Boolean(True)
    ble_uart.dongle.pairabletimeout = dbus.UInt32(0)
    ble_uart.dongle.pairable = dbus.Boolean(False)

    ble_uart.publish()

    # Motor Angle Control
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

    # Run the ML model
    try:
        while True:
            frame = camera.capture_array()
            start = time.perf_counter()

            results = model.predict(
                frame,
                imgsz=640,
                conf=0.13,
                verbose=False,
            )

            fps = 1.0 / (time.perf_counter() - start)

            for box in results[0].boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])

                x1, y1, x2, y2 = box.xyxy[0].tolist()

                print(
                    f"{model.names[class_id]} "
                    f"confidence={confidence:.2f} "
                    f"box=({x1:.0f}, {y1:.0f}), "
                    f"{x2:.0f}, {y2:.0f}"
                )

            annotated = results[0].plot()
            cv2.putText(
                annotated,
                f"Inference: {fps:.1f} FPS",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.imshow("Frisbee Detection", annotated)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.stop()
        camera.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    address = list(adapter.Adapter.available())[0].address
    main(address)






