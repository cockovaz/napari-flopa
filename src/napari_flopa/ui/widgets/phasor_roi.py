import contextlib
from collections.abc import Callable

import numpy as np
from matplotlib.patches import Polygon
from matplotlib.widgets import LassoSelector, RectangleSelector

ROI_DRAW_HINT = "Left-drag: draw ROI (pan and zoom are off while drawing)"

_LINE = {"color": "yellow", "linewidth": 1.0, "alpha": 0.9}


def napari_label_color(layer, label_id: int) -> tuple:
    """Return (R, G, B, A) float 0-1 for label_id from a napari Labels layer."""
    try:
        rgba = layer.get_color(label_id)
        return (float(rgba[0]), float(rgba[1]), float(rgba[2]), float(rgba[3]))
    except Exception:
        return (0.5, 0.5, 0.5, 0.8)


class PhasorRoiDrawer:
    """Lasso / rectangle drawing on a phasor plot, plus ROI outlines.

    Only the mouse interaction and the outlines live here: every closed
    shape is handed to *on_finished* as ``(kind, vertices)`` with vertices
    an (N, 2) array in (G, S). The owner keeps the ROI list.

    Plots rebuild their axes, so the owner calls :meth:`attach` with the
    new axes after every draw (it is a no-op while inactive).
    """

    def __init__(self, canvas, on_finished: Callable[[str, np.ndarray], None]):
        self._canvas = canvas
        self._on_finished = on_finished
        self._mode = "lasso"
        self._ax = None
        self._selector = None
        self._outlines: list = []
        self.active = False

    @property
    def mode(self) -> str:
        return self._mode

    def set_mode(self, mode: str) -> None:
        """Switch between "lasso" and "rect"."""
        if mode == self._mode:
            return
        self._mode = mode
        if self.active:
            self.attach(self._ax)

    def activate(self, ax) -> None:
        self.active = True
        self.attach(ax)

    def deactivate(self) -> None:
        self.active = False
        self._drop_selector()
        self._canvas.draw_idle()

    def attach(self, ax) -> None:
        """Bind the selector to *ax* (the plot's current axes)."""
        self._ax = ax
        self._drop_selector()
        if not self.active or ax is None:
            return
        if self._mode == "rect":
            self._selector = RectangleSelector(
                ax,
                self._on_rect,
                useblit=True,
                button=[1],
                minspanx=1e-4,
                minspany=1e-4,
                spancoords="data",
                interactive=False,
                props={**_LINE, "fill": False},
            )
        else:
            self._selector = LassoSelector(
                ax, self._on_lasso, useblit=True, button=[1], props=_LINE
            )

    def _drop_selector(self) -> None:
        if self._selector is not None:
            with contextlib.suppress(Exception):
                self._selector.disconnect_events()
                self._selector.set_visible(False)
            self._selector = None

    def _on_lasso(self, verts) -> None:
        v = np.asarray(verts, dtype=np.float64)
        if len(v) >= 3 and np.isfinite(v).all():
            self._on_finished("lasso", v)

    def _on_rect(self, eclick, erelease) -> None:
        g0, s0, g1, s1 = (
            eclick.xdata,
            eclick.ydata,
            erelease.xdata,
            erelease.ydata,
        )
        if None in (g0, s0, g1, s1) or g0 == g1 or s0 == s1:
            return
        verts = np.array([(g0, s0), (g1, s0), (g1, s1), (g0, s1)])
        self._on_finished("rect", verts)

    def draw_outlines(self, ax, rois, colors: dict) -> None:
        """Draw every ROI as a colored outline with its id.

        *colors* maps roi_id to an RGBA tuple.
        """
        for artist in self._outlines:
            with contextlib.suppress(Exception):
                artist.remove()
        self._outlines = []
        if ax is None:
            return
        for roi in rois:
            rgba = colors.get(roi.roi_id, (1.0, 1.0, 0.0, 1.0))
            edge = (*rgba[:3], 1.0)
            fill = (*rgba[:3], 0.12)
            poly = Polygon(
                roi.vertices,
                closed=True,
                facecolor=fill,
                edgecolor=edge,
                linewidth=1.3,
                zorder=18,
            )
            ax.add_patch(poly)
            # Label at the topmost vertex, so it sits above the shape
            top = roi.vertices[np.argmax(roi.vertices[:, 1])]
            txt = ax.text(
                top[0],
                top[1],
                str(roi.roi_id),
                color=edge,
                fontsize=8,
                fontweight="bold",
                ha="center",
                va="bottom",
                zorder=19,
                clip_on=True,
            )
            self._outlines += [poly, txt]
        self._canvas.draw_idle()
