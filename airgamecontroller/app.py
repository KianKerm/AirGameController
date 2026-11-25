"""Phase-one Windows desktop shell."""

import argparse
import sys

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QApplication, QHBoxLayout, QLabel, QListWidget, QMainWindow,
    QStackedWidget, QVBoxLayout, QWidget,
)


PAGES = (
    ("Play", "Preview", "Camera preview will appear here."),
    ("Gestures", "Your gestures", "Capture and train custom gestures in a later phase."),
    ("Bindings", "Key bindings", "Gesture-to-key controls will appear here."),
    ("Settings", "Settings", "Camera and data settings will appear here."),
)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AirGameController")
        self.resize(820, 500)

        self.navigation = QListWidget()
        self.navigation.setFixedWidth(160)
        self.pages = QStackedWidget()
        for name, heading, description in PAGES:
            self.navigation.addItem(name)
            page = QWidget()
            layout = QVBoxLayout(page)
            title = QLabel(heading)
            font = title.font()
            font.setPointSize(22)
            title.setFont(font)
            layout.addWidget(title)
            layout.addWidget(QLabel(description))
            layout.addStretch()
            self.pages.addWidget(page)

        self.navigation.currentRowChanged.connect(self.pages.setCurrentIndex)
        self.navigation.setCurrentRow(0)

        content = QWidget()
        layout = QHBoxLayout(content)
        layout.addWidget(self.navigation)
        layout.addWidget(self.pages, 1)
        self.setCentralWidget(content)
        self.statusBar().showMessage("Keyboard output disarmed")


def main():
    parser = argparse.ArgumentParser(description="AirGameController Windows desktop shell.")
    parser.add_argument("--smoke-test", action="store_true", help="Verify desktop startup and exit.")
    args = parser.parse_args()

    app = QApplication([sys.argv[0]])
    window = MainWindow()
    window.show()

    if args.smoke_test:
        def check_shell():
            for row in range(len(PAGES)):
                window.navigation.setCurrentRow(row)
                if window.pages.currentIndex() != row:
                    app.exit(1)
                    return
            print("AirGameController desktop smoke test passed.", flush=True)
            app.quit()

        QTimer.singleShot(0, check_shell)

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
