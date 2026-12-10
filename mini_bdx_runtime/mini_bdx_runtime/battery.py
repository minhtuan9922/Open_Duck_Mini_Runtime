"""Battery level for the duck, read from the servos.

Every STS3215 servo measures its supply voltage, which is the battery
(2 x 18650 in series: 8.4 V full). rustypot has no call for it, so this
module sends the Feetech "read register" packet itself on a second handle of
the motor serial port.

The control loop calls update() once per step. It only reads while the robot
stands still, between two of its own motor reads, so the packets never mix
with the motor traffic; one servo per step, a few ms each.
"""

import time

import serial

PRESENT_VOLTAGE = 62  # STS3215 register, 1 byte, unit 0.1 V
FULL_V = 8.4
LOW_V = 7.0  # about 3.5 V per cell: roughly 10 % left
# Walking is blocked while hungry. A resting battery climbs back a little, so
# it takes a clearly higher voltage (a charged battery) to unblock it.
RECOVER_V = 7.4
# Resting voltage per cell -> percent, for 18650 Li-ion
CELL_CURVE = [(3.3, 0), (3.4, 5), (3.5, 10), (3.6, 20), (3.7, 35), (3.8, 50),
              (3.9, 65), (4.0, 80), (4.1, 90), (4.2, 100)]
CELLS = 2


def percent(voltage):
    cell = voltage / CELLS
    if cell <= CELL_CURVE[0][0]:
        return 0
    for (v0, p0), (v1, p1) in zip(CELL_CURVE, CELL_CURVE[1:]):
        if cell <= v1:
            return round(p0 + (p1 - p0) * (cell - v0) / (v1 - v0))
    return 100


class Battery:
    def __init__(self, port, servo_ids, on_low=None, still_s=2.0, every_s=30.0,
                 warn_every_s=300.0):
        # No reset of the board on open: keep DTR/RTS as they are
        self.serial = serial.Serial()
        self.serial.port = port
        self.serial.baudrate = 1000000
        self.serial.timeout = 0.01
        self.serial.dtr = self.serial.rts = False
        self.serial.open()
        self.servo_ids = list(servo_ids)
        self.on_low = on_low  # called when the battery is found low
        self.still_s, self.every_s, self.warn_every_s = still_s, every_s, warn_every_s
        self.still_since = None
        self.round = []  # voltages read in the current measurement
        self.last_read = 0.0
        self.last_warn = 0.0
        self.low_count = 0
        self.hungry = False  # low battery: no walking
        self.voltage = None
        self.time = None  # when self.voltage was measured

    def read_voltage(self, servo_id):
        """One servo's supply voltage in volts, or None."""
        body = [servo_id, 4, 0x02, PRESENT_VOLTAGE, 1]
        packet = bytes([0xFF, 0xFF] + body + [~sum(body) & 0xFF])
        self.serial.reset_input_buffer()
        self.serial.write(packet)
        reply = self.serial.read(7)  # FF FF id 03 error value checksum
        self.serial.reset_input_buffer()
        if (
            len(reply) != 7
            or reply[:2] != b"\xff\xff"
            or reply[2] != servo_id
            or reply[3] != 3
            or (~sum(reply[2:6]) & 0xFF) != reply[6]
        ):
            return None
        return reply[5] / 10.0

    def update(self, moving):
        """Call once per control step. moving: the robot is asked to move."""
        now = time.time()
        if moving:
            self.still_since = None
            self.round = []
            return
        if self.still_since is None:
            self.still_since = now
        if now - self.still_since < self.still_s or now - self.last_read < self.every_s:
            return
        servo_id = self.servo_ids[len(self.round)]
        try:
            v = self.read_voltage(servo_id)
        except (OSError, serial.SerialException) as e:
            print("Battery read failed:", e)
            v = None
        self.round.append(v)
        if len(self.round) < len(self.servo_ids):
            return
        values = sorted(x for x in self.round if x is not None)
        self.round = []
        self.last_read = now
        if not values:
            return
        self.voltage = values[len(values) // 2]
        self.time = now
        self.low_count = self.low_count + 1 if self.voltage < LOW_V else 0
        if self.low_count >= 2:
            self.hungry = True
        elif self.hungry and self.voltage >= RECOVER_V:
            self.hungry = False
            print("Battery: charged again, walking allowed")
        print(f"Battery: {self.voltage:.1f} V ({percent(self.voltage)} %)")
        # Twice in a row, so one bad reading does not cry wolf
        if self.hungry and now - self.last_warn > self.warn_every_s:
            self.last_warn = now
            if self.on_low is not None:
                self.on_low(self.voltage)

    def status(self):
        if self.voltage is None:
            return None
        return {
            "voltage": round(self.voltage, 1),
            "percent": percent(self.voltage),
            "low": self.voltage < LOW_V,
            "hungry": self.hungry,
            "age_s": round(time.time() - self.time),
        }

    def close(self):
        try:
            self.serial.close()
        except Exception:
            pass
