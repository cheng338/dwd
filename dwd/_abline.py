"""Matplotlib artist for a linear decision boundary."""

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.transforms import TransformWrapper


class _OverlayTransform(TransformWrapper):
    """Map overlay coordinates to the display without admitting data limits."""

    def __eq__(self, other):
        return self is other

    def contains_branch(self, other):
        return self is other


class ABLine2D(Line2D):
    """Draw the segment of y = slope * x + intercept across the current x range.

    The segment belongs to the supplied axes, or to the current pyplot axes
    when omitted. Additional style arguments are passed to Matplotlib's Line2D.
    Reattaching the artist updates its segment to the destination view, and
    the next limit change redraws it there. Explicit transforms remain in effect.
    """

    __module__ = "dwd.viz"
    _limit_subscription = None
    _uses_axes_transform = False
    _assigning_default_transform = False
    _awaiting_registration = False
    _pending_axes_patch = None
    _axes_clip_path = None
    _axes_clip_box = None

    def __init__(self, slope, intercept, *args, axes=None, **kwargs):
        if axes is None:
            from matplotlib.pyplot import gca

            axes = gca()

        self._equation = slope, intercept
        self._rendered_view = None
        super().__init__([], [], *args, **kwargs)

        # Render the background and settle autoscaling before the first overlay.
        axes.figure.canvas.draw()
        # Register an empty path so this overlay contributes no data limits.
        axes.add_line(self)
        self._request_paint(axes)

    def set_figure(self, fig):
        super().set_figure(fig)
        # add_line assigns the figure before supplying a missing transform.
        self._assigning_default_transform = (
            fig is not None and self.axes is None and not self.is_transform_set()
        )

    @Line2D.axes.setter
    def axes(self, axes):
        attaching = axes is not None and axes is not self.axes
        Line2D.axes.fset(self, axes)
        if axes is None:
            self._pending_axes_patch = None
            self._awaiting_registration = False
            self._disconnect_limits()
        elif hasattr(self, "_equation"):
            if attaching:
                if self._assigning_default_transform:
                    self._uses_axes_transform = self.get_transform() is axes.transData
                self._prepare_axes_clip(axes)
                if self._uses_axes_transform and super().get_transform() is not axes.transData:
                    super().set_transform(axes.transData)
                if self._rendered_view is not None:
                    # Reading the view can trigger autoscaling. Sync before
                    # subscribing so the new segment isn't painted during add.
                    self._sync_view(axes)
                    self._awaiting_registration = self._uses_axes_transform
            self._connect_limits(axes)
        self._assigning_default_transform = False

    def get_transform(self):
        transform = super().get_transform()
        if self._awaiting_registration:
            # Before add_line registers this overlay, present the same display
            # coordinates without a data-transform branch for autoscaling.
            if self not in self.axes.lines:
                return _OverlayTransform(transform)
            self._awaiting_registration = False
        return transform

    def set_transform(self, t):
        # An explicit transform stays fixed when this artist moves to new axes.
        self._awaiting_registration = False
        self._uses_axes_transform = False
        super().set_transform(t)

    def update_from(self, other):
        # Line2D copies transforms and clipping directly, bypassing their setters.
        if other is not self:
            self._awaiting_registration = False
            self._uses_axes_transform = False
            self._axes_clip_path = None
            self._axes_clip_box = None
        super().update_from(other)

    def _prepare_axes_clip(self, axes):
        # add_line installs the target patch only when the line has no clip
        # path. Remove the previous axes' contribution, including a rectangle
        # that Matplotlib optimized into a clip box.
        path = self._axes_clip_path
        box = self._axes_clip_box
        if path is not None and self.get_clip_path() is path:
            super().set_clip_path(None)
        if box is not None and self.get_clip_box() is box:
            super().set_clip_box(None)
        self._axes_clip_path = None
        self._axes_clip_box = None
        self._pending_axes_patch = axes.patch if self.get_clip_path() is None else None

    def set_clip_path(self, path, transform=None):
        old_box = self.get_clip_box()
        super().set_clip_path(path, transform)
        from_axes = path is not None and path is self._pending_axes_patch
        self._pending_axes_patch = None
        self._axes_clip_path = self.get_clip_path() if from_axes else None
        box = self.get_clip_box()
        if box is not old_box:
            self._axes_clip_box = box if from_axes else None

    def _request_paint(self, axes):
        if axes is self.axes:
            self._rendered_view = None
            axes.draw_artist(self)

    def _sync_view(self, axes):
        view = (*axes.get_xlim(), *axes.get_ylim())
        if view != self._rendered_view:
            self._rendered_view = view
            x = np.asarray(sorted(view[:2]))
            slope, intercept = self._equation
            self.set_data(x, slope * x + intercept)

    def draw(self, renderer):
        axes = self.axes
        # Older pickles may contain only the saved Line2D data.
        if axes is not None and hasattr(self, "_equation"):
            self._awaiting_registration = False
            self._sync_view(axes)
            # Restoring a pickled figure can bypass the axes setter.
            self._connect_limits(axes)

        super().draw(renderer)

    def _connect_limits(self, axes):
        registry = axes.callbacks
        subscription = self._limit_subscription
        if subscription is None or subscription[0] is not registry:
            self._disconnect_limits()
            ids = tuple(
                registry.connect(event, self._request_paint)
                for event in ("xlim_changed", "ylim_changed")
            )
            self._limit_subscription = registry, ids

    def _disconnect_limits(self):
        if self._limit_subscription is not None:
            registry, ids = self._limit_subscription
            for cid in ids:
                registry.disconnect(cid)
            self._limit_subscription = None

    def __getstate__(self):
        state = super().__getstate__()
        # Matplotlib drops user callbacks when serializing its registry.
        # The next draw on the restored axes registers fresh connections.
        state["_limit_subscription"] = None
        return state
