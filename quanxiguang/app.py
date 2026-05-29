from __future__ import annotations

import logging
import sys


def _setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def main() -> None:
    _setup_logging()
    logger = logging.getLogger(__name__)
    logger.info("QuanXiGuang starting...")

    from PyQt6.QtWidgets import QApplication

    app = QApplication(sys.argv)
    app.setApplicationName("全息光刺激系统")
    app.setOrganizationName("QuanXiGuang")

    from quanxiguang import PipelineConfig
    from quanxiguang.ui.main_window import MainWindow

    cfg = PipelineConfig()
    if "--sim" in sys.argv:
        cfg.camera.backend = "simulated"
        logger.info("Using simulated camera backend")

    window = MainWindow(cfg)
    window.show()

    logger.info("Application window shown")
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
