"""Labels and legends of two drawn figures stay clear of the frame and of the lines they would cross."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.text import Text

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import plot_convergence_orders as conv  # noqa: E402
import plot_graded_sphere_diagram as sphere  # noqa: E402
import plot_irregular_body_diagram as diagram  # noqa: E402


@pytest.fixture(autouse=True)
def plain_figures():
    """Each figure from the default settings, and none left open."""
    with matplotlib.rc_context():
        yield
    plt.close("all")


def test_each_legend_of_the_convergence_figure_is_inside_its_panel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(conv, "OUT", tmp_path / "fig.pdf")
    assert conv.main() == 0
    fig = plt.gcf()
    fig.canvas.draw()
    assert len(fig.axes) == 4
    for ax in fig.axes:
        legend = ax.get_legend()
        assert legend is not None
        box, frame = legend.get_window_extent(), ax.get_window_extent()
        assert frame.x0 <= box.x0 and box.x1 <= frame.x1, f"legend across the frame: {ax.get_title('left')}"
        assert frame.y0 <= box.y0 and box.y1 <= frame.y1, f"legend across the frame: {ax.get_title('left')}"


def test_the_sphere_diagram_labels_are_clear(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "LatexPDFs" / "ExactCouplingIntegrals" / "figures").mkdir(parents=True)
    (tmp_path / "scratch" / "taup").mkdir(parents=True)
    monkeypatch.setattr(sphere, "ROOT", tmp_path)
    assert sphere.main() == 0
    fig = plt.gcf()
    fig.canvas.draw()
    section, profile = fig.axes
    # named in the script, so that the drawing does not depend on the machine it is made on
    assert matplotlib.rcParams["font.family"] == ["DejaVu Sans"]
    # the extent of the words alone: an annotation's own extent takes in its pointer
    texts = {t.get_text(): Text.get_window_extent(t) for t in section.texts}
    to_pixels = section.transData.transform
    right_of_cells = to_pixels((sphere.A, sphere.ZC))[0]
    top_of_sphere = to_pixels((0, sphere.ZC - sphere.A))[1]
    assert texts["core, $a/10$"].x0 > right_of_cells, "the core's label lies over the cells"
    depth = texts["$1.5a$"]
    assert depth.x0 > to_pixels((-1.45, 0))[0], "the depth's label crosses its arrow or the axis"
    assert depth.y0 > top_of_sphere, "the depth's label lies over the cells"
    values = next(t for t in profile.texts if "GPa" in t.get_text()).get_window_extent()
    full = profile.transData.transform((0, 1))[1]
    assert values.y0 > full, "the values of the contrast lie on the profile"
    for line in profile.lines:
        assert np.max(np.asarray(line.get_ydata(), dtype=float)) <= 1.0, (
            "a line runs up through the values of the contrast"
        )


def test_the_body_diagram_shows_the_model_that_is_solved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "LatexPDFs" / "ExactCouplingIntegrals" / "figures").mkdir(parents=True)
    (tmp_path / "scratch" / "taup").mkdir(parents=True)
    monkeypatch.setattr(diagram, "ROOT", tmp_path)
    assert diagram.main() == 0
    fig = plt.gcf()
    fig.canvas.draw()
    left = fig.axes[0]
    # the labels are clear of each other, and P and Q of the cells
    boxes = [t.get_window_extent() for t in left.texts if t.get_text()]
    for i, one in enumerate(boxes):
        assert not any(one.overlaps(other) for other in boxes[i + 1 :])
    cell_edges = left.transData.transform([(-1.0, 0.0), (1.0, 0.0)])[:, 0]
    named = {t.get_text(): t.get_window_extent() for t in left.texts}
    assert named["P"].x1 < cell_edges[0]
    assert named["Q"].x0 > cell_edges[1]
    # the line PQ starts and ends outside every lobe
    ends = np.array([diagram.P, diagram.Q])
    for which in (diagram.LAMBDA, diagram.MU, diagram.RHO):
        assert diagram.contrast(ends, which) == pytest.approx([0.0, 0.0], abs=1e-12)
    # 60 of the 64 cells of the layer beside the plane y = 0 overlap the sphere, as in the model of 408 cells
    assert len(diagram.cells(8)) == 60
