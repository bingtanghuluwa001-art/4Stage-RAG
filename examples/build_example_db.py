"""Build the SQLite database for the synthetic example dataset."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.data_module import DataModule  # noqa: E402
from src.utils import Config  # noqa: E402


def main():
    cfg = Config.from_yaml(str(ROOT / "config.example.yaml"))
    dm = DataModule(cfg.data_module, str(ROOT / cfg.vault.path))
    stats = dm.build()
    print("built:", dm.db_path)
    print(stats)


if __name__ == "__main__":
    main()
