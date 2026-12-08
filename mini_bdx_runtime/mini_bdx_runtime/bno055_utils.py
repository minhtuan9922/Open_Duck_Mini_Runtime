import adafruit_bno055

# The BNO055 answers on 0x28 when its ADR pin is low and on 0x29 when it is
# high. Breakouts differ in which one is the default, so try both.
BNO055_ADDRESSES = (0x28, 0x29)


def open_bno055(i2c):
    """Return a BNO055_I2C on the first address that answers."""
    for address in BNO055_ADDRESSES:
        try:
            return adafruit_bno055.BNO055_I2C(i2c, address=address)
        except ValueError:  # no device at this address
            continue
    raise RuntimeError(
        "BNO055 not found on I2C at "
        + " or ".join(hex(a) for a in BNO055_ADDRESSES)
        + ". Check the wiring and that I2C is enabled."
    )
