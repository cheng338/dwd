"""The base installation provides numeric helpers and the plot extra adds artists."""
from pathlib import Path
import pickle
import subprocess
import sys
import tomllib

import numpy as np
import pytest
from packaging.requirements import Requirement


def test_plotting_dependency_is_available_as_an_extra():
    source = Path(__file__).resolve().parents[1] / "pyproject.toml"
    project = tomllib.loads(source.read_text(encoding="utf-8"))["project"]
    assert "matplotlib" not in {Requirement(item).name.lower() for item in project["dependencies"]}
    extras = project["optional-dependencies"]
    for group in ("plot", "test", "test-base"):
        assert "matplotlib" in {Requirement(item).name.lower() for item in extras[group]}


def _without_matplotlib():
    requests = []

    class BlockMatplotlib:
        def find_spec(self, fullname, path=None, target=None):
            if fullname.split(".")[0] == "matplotlib":
                requests.append(fullname)
                raise ModuleNotFoundError("Matplotlib blocked in child", name=fullname)

    assert "matplotlib" not in sys.modules
    sys.meta_path.insert(0, BlockMatplotlib())
    from dwd import sim_fun, viz

    assert "ABLine2D" in dir(viz)
    assert viz.clf2D_slope_intercept([2, 4], -8) == (-0.5, 2)
    X = np.array([[0, 0], [2, 2]])
    mesh, xx, yy = viz.get_mesh_grid(X, mesh_step=1, excess=0)
    np.testing.assert_array_equal(mesh, [[0, 0], [1, 0], [0, 1], [1, 1]])
    assert xx.shape == yy.shape == (2, 2)
    np.testing.assert_array_equal(sim_fun.lin_clf_predict(X, [1, 2], -1), [-1, 1])
    train, labels, test, truth, beta = sim_fun.sample_meatballs(4, 2, 2)
    assert train.shape == (4, 2) and test.shape == (2, 2)
    assert labels.shape == (4,) and truth.shape == beta.shape == (2,)
    assert requests == []

    with pytest.raises(ModuleNotFoundError, match="Matplotlib blocked"):
        from dwd.viz import ABLine2D
    with pytest.raises(ModuleNotFoundError, match="Matplotlib blocked"):
        sim_fun.cv_tuning(None, "C")
    with pytest.raises(ModuleNotFoundError, match="Matplotlib blocked"):
        sim_fun.tuning_curve(X, labels, X, labels, [1], None)


def test_numeric_helpers_without_matplotlib(tmp_path):
    import dwd

    # Select the same source tree or installed wheel as this pytest process.
    package_root = Path(dwd.__file__).resolve().parents[1]
    child = subprocess.run(
        [sys.executable, "-IB", str(Path(__file__).resolve()), str(package_root)],
        cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert child.returncode == 0, child.stdout + child.stderr


def test_abline_follows_selected_axes_and_preserves_public_identity():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from dwd.viz import ABLine2D

    names = {}
    exec("from dwd.viz import *", names)
    assert {"ABLine2D", "get_mesh_grid", "clf2D_slope_intercept"} <= names.keys()
    assert names["ABLine2D"] is ABLine2D
    assert issubclass(ABLine2D, Line2D)
    assert ABLine2D.__module__ == "dwd.viz"
    assert ABLine2D is pickle.loads(pickle.dumps(ABLine2D))

    figure, (left, right) = plt.subplots(1, 2)
    try:
        plt.sca(right)
        left.scatter([10, 40], [-1, 1])
        data_limits = left.dataLim.get_points().copy()
        bounds = left.get_xbound()
        line = ABLine2D(-2, 3, axes=left, c="navy", ls="--", label="boundary")
        default = ABLine2D(0, 5)
        assert list(left.lines) == [line] and list(right.lines) == [default]
        assert left.get_xbound() == bounds
        np.testing.assert_array_equal(left.dataLim.get_points(), data_limits)
        np.testing.assert_array_equal(line.get_xdata(), bounds)
        assert (line.get_color(), line.get_linestyle(), line.get_label()) == ("navy", "--", "boundary")

        left.set_xscale("log")
        left.set_xlim(8, 2)
        np.testing.assert_array_equal(line.get_data(), [[2, 8], [-1, -13]])
        # A vertical limit notification also restores the full horizontal span.
        line.set_data([0, 1], [0, 1])
        left.set_ylim(1, 2)
        np.testing.assert_array_equal(line.get_data(), [[2, 8], [-1, -13]])
        right.set_xlim(-3, 3)
        np.testing.assert_array_equal(default.get_data(), [[-3, 3], [5, 5]])
        line.set_data([2, 4], [1, 1])
        figure.canvas.draw()
        np.testing.assert_array_equal(line.get_data(), [[2, 4], [1, 1]])
        left.set_xlim(6, 3, emit=False)
        figure.canvas.draw()
        np.testing.assert_array_equal(line.get_data(), [[3, 6], [-3, -9]])
        restored = pickle.loads(pickle.dumps(figure))
        try:
            saved = restored.axes[0].lines[0]
            assert type(saved) is ABLine2D
            np.testing.assert_array_equal(saved.get_data(), line.get_data())
            restored.canvas.draw()
            saved.axes.set_xlim(2, 7)
            np.testing.assert_array_equal(saved.get_data(), [[2, 7], [-1, -11]])
        finally:
            plt.close(restored)
    finally:
        plt.close(figure)


def _check_one_paint(ax, background, reference):
    canvas = ax.figure.canvas
    observed = np.asarray(canvas.buffer_rgba()).copy()
    canvas.restore_region(background)
    before = np.asarray(canvas.buffer_rgba()).copy()
    ax.draw_artist(reference)
    expected = np.asarray(canvas.buffer_rgba())
    assert np.any(expected != before)
    np.testing.assert_array_equal(observed, expected)


@pytest.mark.parametrize("animated", [False, True])
def test_abline_paints_once_on_construction_and_on_limit_changes(animated):
    pytest.importorskip("matplotlib").use("Agg", force=True)
    import matplotlib.pyplot as plt
    from dwd.viz import ABLine2D

    fig, ax = plt.subplots()
    try:
        ax.set(xlim=(0, 1), ylim=(0, 1))
        fig.canvas.draw()

        background = fig.canvas.copy_from_bbox(fig.bbox)
        line = ABLine2D(.75, .1, axes=ax, color="red", alpha=.5,
                        linewidth=4, animated=animated)
        _check_one_paint(ax, background, line)
        for update in (lambda: ax.set_xlim(0, .85), lambda: ax.set_ylim(0, .9)):
            background = fig.canvas.copy_from_bbox(fig.bbox)
            update()
            _check_one_paint(ax, background, line)
    finally:
        plt.close(fig)


@pytest.mark.parametrize("animated", [False, True], ids=["ordinary", "animated"])
@pytest.mark.parametrize("reuse_axes", [True, False], ids=["same-axes", "other-axes"])
def test_reattached_abline_paints_on_zoom_before_and_after_canvas_draw(animated, reuse_axes):
    pytest.importorskip("matplotlib").use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from dwd.viz import ABLine2D

    fig, (source, other) = plt.subplots(1, 2)
    try:
        target = source if reuse_axes else other
        for ax in (source, other):
            ax.set(xlim=(0, 4), ylim=(0, 4))
        source_events = []
        source.callbacks.connect("xlim_changed", source_events.append)
        style = dict(color="red", alpha=.5, linewidth=4)
        line = ABLine2D(.5, .25, axes=source, animated=animated, **style)
        # A separate artist uses the target's data transform and default clip.
        reference = Line2D([1, 3], [.75, 1.75], animated=True, **style)
        target.add_line(reference)
        line.remove()
        target.add_line(line)

        background = fig.canvas.copy_from_bbox(fig.bbox)
        target.set_xlim(1, 3)
        np.testing.assert_array_equal(line.get_data(), reference.get_data())
        _check_one_paint(target, background, reference)

        fig.canvas.draw()
        # A vertical zoom must also restore the equation and paint immediately.
        line.set_data([1, 2], [1, 1])
        background = fig.canvas.copy_from_bbox(fig.bbox)
        target.set_ylim(0, 2)
        np.testing.assert_array_equal(line.get_data(), reference.get_data())
        _check_one_paint(target, background, reference)

        line.remove()
        source_events.clear()
        source.set_xlim(-2, 2)
        assert source_events == [source]
        np.testing.assert_array_equal(line.get_data(), reference.get_data())
    finally:
        plt.close(fig)


def test_reattached_abline_uses_target_clip_after_each_move_between_projections():
    pytest.importorskip("matplotlib").use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from dwd.viz import ABLine2D

    fig = plt.figure()
    try:
        polar = fig.add_subplot(1, 2, 1, projection="polar")
        cartesian = fig.add_subplot(1, 2, 2)
        polar.set_ylim(0, 3)
        cartesian.set(xlim=(0, 4), ylim=(0, 3))
        style = dict(color="red", alpha=.5, linewidth=4)
        line = ABLine2D(.25, .5, axes=polar, **style)

        for target, bounds in ((cartesian, (.5, 3.5)), (polar, (0, np.pi))):
            line.remove()
            target.add_line(line)
            x = np.array(bounds)
            reference = Line2D(x, .25 * x + .5, animated=True, **style)
            target.add_line(reference)
            background = fig.canvas.copy_from_bbox(fig.bbox)
            target.set_xlim(*bounds)
            _check_one_paint(target, background, reference)
    finally:
        plt.close(fig)


@pytest.mark.parametrize("set_after_creation", [False, True], ids=["constructor", "setter"])
def test_reattached_abline_preserves_explicit_transform_and_clip(set_after_creation):
    pytest.importorskip("matplotlib").use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from dwd.viz import ABLine2D

    fig, (source, target) = plt.subplots(1, 2)
    try:
        clip = Circle((.5, .5), .2, transform=fig.transFigure)
        transform_kw = {} if set_after_creation else {"transform": source.transData}
        line = ABLine2D(1, 0, axes=source, clip_path=clip, **transform_kw)
        if set_after_creation:
            line.set_transform(source.transData)
        saved_clip = line.get_clip_path()
        assert saved_clip is not None
        line.remove()
        target.add_line(line)
        target.set_xlim(.25, .75)
        assert line.get_transform() is source.transData
        assert line.get_clip_path() is saved_clip
    finally:
        plt.close(fig)


@pytest.mark.parametrize("animated", [False, True], ids=["ordinary", "animated"])
def test_moved_abline_keeps_source_endpoints_out_of_destination_autoscale(animated):
    pytest.importorskip("matplotlib").use("Agg", force=True)
    import matplotlib.pyplot as plt
    from dwd.viz import ABLine2D

    fig, (source, target) = plt.subplots(1, 2)
    try:
        source.plot([100, 200], [100, 200])
        target.plot([0, 1], [0, 1])
        fig.canvas.draw()
        data_limits = target.dataLim.get_points().copy()
        view = target.get_xlim(), target.get_ylim()
        line = ABLine2D(1, 0, axes=source, animated=animated)
        line.remove()
        target.add_line(line)
        np.testing.assert_array_equal(target.dataLim.get_points(), data_limits)
        assert line.get_path().vertices.shape == (2, 2)
        np.testing.assert_array_equal(line.get_path().vertices, np.asarray(line.get_data()).T)
        target.autoscale_view()
        np.testing.assert_array_equal([target.get_xlim(), target.get_ylim()], view)
        target.set_xlim(.25, .75)
        np.testing.assert_array_equal(line.get_path().vertices, [[.25, .25], [.75, .75]])
        line.set_data([5, 6], [7, 8])
        target.relim()
        np.testing.assert_array_equal(target.dataLim.get_points(), [[0, 0], [6, 8]])
    finally:
        plt.close(fig)


@pytest.mark.parametrize(("xscale", "yscale"), [("log", "log"), ("linear", "log"), ("log", "linear")])
def test_reattachment_keeps_a_boundary_out_of_nonlinear_axes_data_limits(xscale, yscale):
    pytest.importorskip("matplotlib").use("Agg", force=True)
    import matplotlib.pyplot as plt
    from dwd.viz import ABLine2D

    fig, (source, target) = plt.subplots(1, 2)
    try:
        source.set_xlim(100, 200)
        target.set(xscale=xscale, yscale=yscale)
        target.plot([1, 2], [1, 2])
        line = ABLine2D(2, 60, axes=source)
        expected = target.dataLim.get_points().copy()
        line.remove()
        target.add_line(line)
        np.testing.assert_array_equal(target.dataLim.get_points(), expected)
        assert line.get_transform() is target.transData
        x = np.asarray(target.get_xlim())
        np.testing.assert_array_equal(line.get_data(), [x, 2 * x + 60])
    finally:
        plt.close(fig)


@pytest.mark.parametrize("explicit", [False, True], ids=["axes-default", "figure-coordinates"])
def test_moved_abline_honors_copied_line_properties(explicit):
    pytest.importorskip("matplotlib").use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from dwd.viz import ABLine2D

    fig, (source, target) = plt.subplots(1, 2)
    try:
        for ax in (source, target):
            ax.set(xlim=(0, 1), ylim=(0, 1))
        line = ABLine2D(.5, .25, axes=source, animated=True)
        style = dict(color="red", alpha=.5, linewidth=4)
        donor_style = dict(style)
        if explicit:
            donor_style["transform"] = fig.transFigure
        donor = Line2D([], [], **donor_style)
        line.update_from(donor)
        for ax in (target, source):
            line.remove()
            ax.add_line(line)
            transform = fig.transFigure if explicit else ax.transData
            reference = Line2D([.2, .8], [.35, .65], transform=transform, animated=True, **style)
            ax.add_line(reference)
            background = fig.canvas.copy_from_bbox(fig.bbox)
            ax.set_xlim(.2, .8)
            assert line.get_transform() is transform
            _check_one_paint(ax, background, reference)
    finally:
        plt.close(fig)


@pytest.mark.parametrize("animated", [False, True], ids=["ordinary", "animated"])
def test_relim_before_first_paint_matches_a_fresh_destination_abline(animated):
    pytest.importorskip("matplotlib").use("Agg", force=True)
    import matplotlib.pyplot as plt
    from dwd.viz import ABLine2D

    fig, (source, target, reference) = plt.subplots(1, 3)
    try:
        source.plot([100, 200], [100, 200])
        target_data, = target.plot([1, 2], [1, 2])
        reference_data, = reference.plot([1, 2], [1, 2])
        fresh = ABLine2D(1, 0, axes=reference, animated=animated)
        line = ABLine2D(1, 0, axes=source, animated=animated)
        line.remove()
        target.add_line(line)
        np.testing.assert_array_equal(line.get_path().vertices, fresh.get_path().vertices)
        for ax, observations in ((target, target_data), (reference, reference_data)):
            observations.set_data([1, 3], [1, 3])
            ax.relim()
            ax.autoscale_view()
        np.testing.assert_array_equal(target.dataLim.get_points(), reference.dataLim.get_points())
        np.testing.assert_array_equal(target.get_xlim(), reference.get_xlim())
        np.testing.assert_array_equal(target.get_ylim(), reference.get_ylim())
    finally:
        plt.close(fig)


def test_moving_an_anchored_drawing_area_preserves_its_boundary_path():
    pytest.importorskip("matplotlib").use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea
    from dwd.viz import ABLine2D

    fig, (source, target) = plt.subplots(1, 2)
    try:
        for ax in (source, target):
            ax.set(xlim=(0, 12), ylim=(0, 12))
        area = DrawingArea(20, 20)
        line = ABLine2D(1, 1, axes=source)
        line.remove()
        line.set_transform(area.get_transform())
        area.add_artist(line)
        box = AnchoredOffsetbox(loc="center", child=area)
        source.add_artist(box)
        fig.canvas.draw()
        box.remove()
        target.add_artist(box)
        fig.canvas.draw()
        np.testing.assert_array_equal(line.get_path().vertices, [[0, 1], [12, 13]])
    finally:
        plt.close(fig)


@pytest.mark.parametrize("reuse_axes", [False, True])
@pytest.mark.parametrize("draw_before_removal", [False, True])
def test_cleared_and_reattached_line_keeps_other_limit_listeners(reuse_axes, draw_before_removal):
    pytest.importorskip("matplotlib").use("Agg", force=True)
    import matplotlib.pyplot as plt
    from dwd.viz import ABLine2D

    fig, (left, right) = plt.subplots(1, 2)
    try:
        line = ABLine2D(2, 1, axes=left)
        left.clear()
        target = left if reuse_axes else right
        target.set(xlim=(0, 1), ylim=(0, 1))
        events = []
        target.callbacks.connect("xlim_changed", lambda ax: events.append("x"))
        target.callbacks.connect("ylim_changed", lambda ax: events.append("y"))
        target.add_line(line)
        if draw_before_removal:
            fig.canvas.draw()
            target.set_xlim(2, 4)
            np.testing.assert_array_equal(line.get_data(), [[2, 4], [5, 9]])

        line.remove()
        events.clear()
        target.set_xlim(-2, 1)
        target.set_ylim(-3, 2)
        assert events == ["x", "y"]
    finally:
        plt.close(fig)


if __name__ == "__main__":
    sys.path.insert(0, sys.argv[1])
    _without_matplotlib()
