import time

import adafruit_bno055

# The BNO055 answers on 0x28 when its ADR pin is low and on 0x29 when it is
# high. Breakouts differ in which one is the default, so try both.
BNO055_ADDRESSES = (0x28, 0x29)


def open_bno055(i2c, attempts=5):
    """Return a BNO055_I2C on the first address that answers.

    An I/O error during setup (the chip is still resetting, or a glitch on the
    bus) is retried a few times instead of killing the walk at start-up.
    """
    last_error = None
    for attempt in range(attempts):
        for address in BNO055_ADDRESSES:
            try:
                return adafruit_bno055.BNO055_I2C(i2c, address=address)
            except ValueError:  # no device at this address
                continue
            except OSError as e:  # answered, then failed mid-setup
                last_error = e
                print(f"BNO055 at {hex(address)}: {e}, retrying")
        time.sleep(0.5)
    if last_error is not None:
        raise last_error
    raise RuntimeError(
        "BNO055 not found on I2C at "
        + " or ".join(hex(a) for a in BNO055_ADDRESSES)
        + ". Check the wiring and that I2C is enabled."
    )
