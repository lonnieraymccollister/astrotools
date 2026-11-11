import sys
import numpy as np
from astropy.io import fits

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from PyQt6.QtWidgets import (
    QApplication,
    QWidget,
    QPushButton,
    QFileDialog,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QSpinBox,
    QCheckBox,
    QMessageBox
)


class FITSContourGenerator(QWidget):

    def __init__(self):
        super().__init__()

        self.setWindowTitle("FITS Percentage Contour Generator")
        self.resize(450, 180)

        layout = QVBoxLayout()

        level_layout = QHBoxLayout()

        level_label = QLabel("Contour Levels:")

        self.level_spin = QSpinBox()
        self.level_spin.setRange(2, 100)
        self.level_spin.setValue(20)

        level_layout.addWidget(level_label)
        level_layout.addWidget(self.level_spin)

        self.log_checkbox = QCheckBox(
            "Use Logarithmic Scaling"
        )

        self.clean_checkbox = QCheckBox(
            "Contour Plot Only (No Labels / Axes)"
        )

        self.transparent_checkbox = QCheckBox(
            "Transparent Background"
        )

        layout.addWidget(self.clean_checkbox)
        layout.addWidget(self.transparent_checkbox)

        layout.addWidget(self.clean_checkbox)

        self.process_button = QPushButton(
            "Open FITS and Generate Contours"
        )

        self.process_button.clicked.connect(
            self.process_fits
        )

        layout.addLayout(level_layout)
        layout.addWidget(self.log_checkbox)
        layout.addWidget(self.process_button)

        self.setLayout(layout)

    def process_fits(self):

        fits_path, _ = QFileDialog.getOpenFileName(
            self,
            "Open FITS File",
            "",
            "FITS Files (*.fits *.fit *.fts)"
        )

        if not fits_path:
            return

        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Contour Map",
            "contour_map.png",
            "PNG Files (*.png)"
        )

        if not save_path:
            return

        try:
            with fits.open(fits_path) as hdul:
                image = hdul[0].data

            if image is None:
                raise ValueError("No image data found.")

            # Handle accidental singleton dimensions
            image = np.squeeze(image)

            if image.ndim != 2:
                raise ValueError(
                    f"Expected 2D image, got {image.ndim}D"
                )

            image = image.astype(np.float64)

            image = np.nan_to_num(
                image,
                nan=0.0,
                posinf=0.0,
                neginf=0.0
            )

            self.create_contour_map(
                image,
                save_path
            )

            QMessageBox.information(
                self,
                "Success",
                f"Saved:\n{save_path}"
            )

        except Exception as e:
            QMessageBox.critical(
                self,
                "Error",
                str(e)
            )

    def create_contour_map(
        self,
        image,
        save_path
    ):

        #
        # Robust normalization
        #
        low = np.percentile(image, 1)
        high = np.percentile(image, 99.5)

        image = np.clip(image, low, high)

        image = image - image.min()

        if image.max() > 0:
            image /= image.max()

        #
        # Optional log stretch
        #
        if self.log_checkbox.isChecked():

            image = np.log10(
                1 + 999 * image
            )

            image /= image.max()

        #
        # Contour levels
        #
        n_levels = self.level_spin.value()

        contour_levels = np.linspace(
            0.05,
            1.0,
            n_levels
        )

        #
        # Get image dimensions
        #
        height, width = image.shape

        #
        # Create figure matching FITS size
        #
        dpi = 100

        fig = plt.figure(
            figsize=(width / dpi, height / dpi),
            dpi=dpi
        )

        ax = fig.add_axes([0, 0, 1, 1])

        #
        # User options
        #
        clean_plot = self.clean_checkbox.isChecked()

        transparent_bg = (
            self.transparent_checkbox.isChecked()
        )

        #
        # Transparency settings
        #
        if transparent_bg:

            fig.patch.set_alpha(0.0)
            ax.patch.set_alpha(0.0)

        #
        # Show image background only
        # when not making an overlay
        #
        if not clean_plot and not transparent_bg:

            ax.imshow(
                image,
                cmap="gray",
                origin="lower",
                aspect="equal"
            )

        #
        # Draw contours
        #
        contours = ax.contour(
            image,
            levels=contour_levels,
            colors="red",
            linewidths=1.0,
            origin="lower"
        )

        #
        # Optional contour labels
        #
        if not clean_plot:

            fmt = {
                level: f"{int(level * 100)}%"
                for level in contour_levels
            }

            ax.clabel(
                contours,
                contours.levels,
                fmt=fmt,
                fontsize=8
            )

        #
        # Clean overlay mode
        #
        if clean_plot:

            ax.set_axis_off()

        else:

            ax.set_title(
                "Percentage Contour Map"
                + (
                    " (Log Scale)"
                    if self.log_checkbox.isChecked()
                    else ""
                )
            )

            ax.set_xlabel("X Pixels")
            ax.set_ylabel("Y Pixels")

        #
        # Match image dimensions exactly
        #
        ax.set_xlim(0, width)
        ax.set_ylim(0, height)

        #
        # Save file
        #
        fig.savefig(
            save_path,
            dpi=dpi,
            transparent=transparent_bg
        )

        plt.close(fig)

        plt.close(fig)

        #
        # Optional background image
        #
        #
        # Determine whether to show the image background
        #
        show_background = not self.transparent_checkbox.isChecked()

        if show_background and not self.clean_checkbox.isChecked():

            ax.imshow(
                image,
                cmap="gray",
                origin="lower"
            )

        #
        # Draw contours
        #
        contours = ax.contour(
            image,
            levels=contour_levels,
            colors="red",
            linewidths=0.7
        )

        #
        # Annotation labels
        #
        if (
            not self.clean_checkbox.isChecked()
        ):

            fmt = {
                level: f"{int(level*100)}%"
                for level in contour_levels
            }

            ax.clabel(
                contours,
                contours.levels,
                fmt=fmt,
                fontsize=8
            )

        #
        # Clean contour-only plot
        #
        if self.clean_checkbox.isChecked():

            ax.set_axis_off()

            plt.subplots_adjust(
                left=0,
                right=1,
                top=1,
                bottom=0
            )

        else:

            ax.set_title(
                "Percentage Contour Map"
                + (
                    " (Log Scale)"
                    if self.log_checkbox.isChecked()
                    else ""
                )
            )

            ax.set_xlabel("X Pixels")
            ax.set_ylabel("Y Pixels")

        fig.savefig(
            save_path,
            bbox_inches="tight",
            pad_inches=0.0,
            transparent=True
        )

        plt.close(fig)

if __name__ == "__main__":

    app = QApplication(sys.argv)

    window = FITSContourGenerator()
    window.show()

    sys.exit(app.exec())
