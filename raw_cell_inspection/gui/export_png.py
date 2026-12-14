"""Export a pyqtgraph figure to PNG as it is shown."""

from __future__ import annotations

from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets
from pyqtgraph.exporters import ImageExporter

# Single plots are redrawn at twice the on-screen width so lines stay sharp.
# Paired plots are captured together, so a dendrogram stays lined up with its matrix.
_EXPORT_SCALE = 2


def png_button(tooltip: str) -> QtWidgets.QToolButton:
    button = QtWidgets.QToolButton()
    button.setText("PNG")
    button.setToolTip(tooltip)
    return button


def safe_filename(text: str) -> str:
    cleaned = "".join("_" if c in '<>:"/\\|?*' or ord(c) < 32 else c for c in str(text))
    cleaned = cleaned.strip().rstrip(".")
    return cleaned or "figure"


def render_graphics_item(item) -> QtGui.QImage:
    """Redraw one plot or image view at twice its on-screen width."""
    exporter = ImageExporter(item)
    width = int(exporter.params["width"])
    height = int(exporter.params["height"])
    if width < 2 or height < 2:
        raise RuntimeError("This figure is not visible yet. Resize the window and try again.")
    try:
        exporter.params.param("width").setValue(int(round(width * _EXPORT_SCALE)))
    except ZeroDivisionError as exc:
        raise RuntimeError("This figure is not visible yet. Resize the window and try again.") from exc
    image = exporter.export(toBytes=True)
    if not isinstance(image, QtGui.QImage) or image.isNull():
        raise RuntimeError("Could not render this figure.")
    return image


def render_widget(widget: QtWidgets.QWidget) -> QtGui.QImage:
    """Capture a row of plots together, at the size they have on screen."""
    if widget.width() < 2 or widget.height() < 2:
        raise RuntimeError("This figure is not visible yet. Open its tab and try again.")
    pixmap = widget.grab()
    if pixmap.isNull() or pixmap.width() < 2 or pixmap.height() < 2:
        raise RuntimeError("Could not capture this figure.")
    return pixmap.toImage()


def export_figure(
    parent: QtWidgets.QWidget,
    settings: QtCore.QSettings,
    directory: Path,
    filename: str,
    *,
    item=None,
    widget: QtWidgets.QWidget | None = None,
    status: QtWidgets.QStatusBar | None = None,
) -> None:
    try:
        if item is not None:
            image = render_graphics_item(item)
        elif widget is not None:
            image = render_widget(widget)
        else:
            raise RuntimeError("Nothing to export.")
    except Exception as exc:
        QtWidgets.QMessageBox.critical(parent, "Export PNG", str(exc))
        return
    dest = _ask_png_path(parent, settings, directory, filename)
    if dest is None:
        return
    if not image.save(str(dest), "PNG"):
        QtWidgets.QMessageBox.critical(parent, "Export PNG", f"Could not write {dest}.")
        return
    settings.setValue("last_png_dir", str(dest.parent))
    if status is not None:
        status.showMessage(f"Exported {dest.name}", 6000)


def _ask_png_path(parent, settings, directory: Path, filename: str) -> Path | None:
    remembered = settings.value("last_png_dir", "")
    start = remembered if isinstance(remembered, str) and remembered else str(directory)
    path, _ = QtWidgets.QFileDialog.getSaveFileName(
        parent, "Export PNG", str(Path(start) / filename), "PNG images (*.png)"
    )
    if not path:
        return None
    dest = Path(path)
    if dest.suffix.lower() != ".png":
        dest = dest.with_name(dest.name + ".png")
    return dest
