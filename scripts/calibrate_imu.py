from mini_bdx_runtime.raw_imu import Imu
from mini_bdx_runtime.duck_config import DuckConfig

if __name__ == "__main__":
    duck_config = DuckConfig()
    imu = Imu(50, calibrate=True, upside_down=duck_config.imu_upside_down)
