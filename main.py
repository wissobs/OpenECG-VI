"""Point d'entree d'OpenECG-VI.

Usage :
    python main.py                  # lance l'interface graphique
    python main.py --config c.json  # avec une configuration personnalisee
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.utils.config import Config
from src.utils.logging_setup import setup_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="OpenECG-VI — instrument virtuel ECG")
    parser.add_argument("--config", type=str, default="config/default.json",
                        help="chemin du fichier de configuration JSON")
    args = parser.parse_args()

    setup_logging()
    config = Config.load(args.config)

    try:
        from PyQt6.QtWidgets import QApplication
    except ImportError:
        print("PyQt6 n'est pas installe. Lancez : pip install -r requirements.txt")
        return 1

    from src.gui.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("OpenECG-VI")
    window = MainWindow(config)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
