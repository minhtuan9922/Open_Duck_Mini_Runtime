import glob
import os

# USB-serial chips used on the motor control boards. The /dev/serial/by-id
# name contains the vendor, e.g. usb-1a86_USB_Single_Serial_<serial>-if00.
KNOWN_ADAPTERS = ("1a86", "QinHeng", "FTDI", "Silicon_Labs", "CP210")


def find_motor_port(default="/dev/ttyACM0"):
    """Return the serial port of the motor control board.

    /dev/ttyACM0 can become /dev/ttyACM1 when the board reconnects while the
    old port is still open, so prefer the stable /dev/serial/by-id link.
    Order: $DUCK_SERIAL_PORT, a known adapter in /dev/serial/by-id, the only
    entry in /dev/serial/by-id, the first /dev/ttyACM* or /dev/ttyUSB*,
    then `default`.
    """
    env = os.environ.get("DUCK_SERIAL_PORT")
    if env:
        return env

    by_id = sorted(glob.glob("/dev/serial/by-id/*"))
    for path in by_id:
        if any(name in os.path.basename(path) for name in KNOWN_ADAPTERS):
            return path
    if len(by_id) == 1:
        return by_id[0]

    for pattern in ("/dev/ttyACM*", "/dev/ttyUSB*"):
        ports = sorted(glob.glob(pattern))
        if ports:
            return ports[0]

    return default


if __name__ == "__main__":
    print(find_motor_port())
