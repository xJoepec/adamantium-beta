from html.parser import HTMLParser
from pathlib import Path


class Surface(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags_by_id = {}
        self.attributes_by_id = {}

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if values.get("id"):
            self.tags_by_id[values["id"]] = tag
            self.attributes_by_id[values["id"]] = values


def test_primary_surface_preserves_the_original_two_view_workbench():
    surface = Surface()
    surface.feed((Path("web") / "index.html").read_text())

    assert surface.tags_by_id["mask"] == "canvas"
    assert surface.tags_by_id["field"] == "canvas"
    assert surface.tags_by_id["spark"] == "canvas"
    assert surface.tags_by_id["throughput"] == "section"
    assert surface.tags_by_id["ports-panel"] == "section"
    assert surface.tags_by_id["solve-panel"] == "section"


def test_strict_verification_is_an_optional_collapsed_control():
    surface = Surface()
    surface.feed((Path("web") / "index.html").read_text())

    assert surface.tags_by_id["verification"] == "details"
    assert "open" not in surface.attributes_by_id["verification"]


def test_locked_surface_adds_lab_only_as_progressive_disclosure():
    """Removing the closed disclosure would strand advanced tools in the primary UI."""
    surface = Surface()
    surface.feed((Path("web") / "index.html").read_text())

    assert surface.tags_by_id["lab"] == "details"
    assert "open" not in surface.attributes_by_id["lab"]
    assert surface.tags_by_id["mask"] == "canvas"
    assert surface.tags_by_id["field"] == "canvas"


def test_lab_contains_four_semantic_instrument_modes():
    """Flattening advanced tools into the workbench would break progressive disclosure."""
    surface = Surface()
    surface.feed((Path("web") / "index.html").read_text())

    assert surface.tags_by_id["lab-drawer"] == "div"
    assert surface.tags_by_id["inspect-panel"] == "section"
    assert surface.tags_by_id["monitor-panel"] == "section"
    assert surface.tags_by_id["runs-panel"] == "section"
    assert surface.tags_by_id["campaign-panel"] == "section"
    assert surface.tags_by_id["probe-chart"] == "canvas"
    assert surface.tags_by_id["monitor-chart"] == "canvas"
    assert surface.tags_by_id["run-table"] == "table"
    assert surface.tags_by_id["campaign-table"] == "table"
    assert surface.tags_by_id["sort-campaign-primary"] == "button"
    assert surface.tags_by_id["sort-campaign-residual"] == "button"
    assert surface.tags_by_id["sort-campaign-duration"] == "button"
