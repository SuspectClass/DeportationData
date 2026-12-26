"""A project with several reports names a guide location for each (`[storage.guide_location]`); project-written."""

from deportation.storage import guide
from tests.test_storage_cli import OFFICIAL, project, with_config  # noqa: F401  (project is a fixture)

LOCATIONS = OFFICIAL + '\n[locations.second]\nurl = "../published/second"\nmode = "update"\n'
EACH = '\n[storage.guide_location]\ndemo = "official"\nother = "second"\n'


def configured(project, extra):  # noqa: F811
    """The project's config with two locations, and `extra` (more TOML) added at the end."""
    config = with_config(project, LOCATIONS)
    config.write_text(config.read_text() + extra)
    return config


def test_a_table_gives_each_report_its_own_location(project):  # noqa: F811
    config = configured(project, EACH)
    assert guide.guide_location(config, "demo") == "official"
    assert guide.guide_location(config, "other") == "second"


def test_a_report_with_no_entry_in_the_table_has_no_guide_location(project, tmp_path):  # noqa: F811
    config = configured(project, '\n[storage.guide_location]\nother = "second"\n')
    assert guide.guide_location(config, "demo") is None
    assert guide.guide_publication(config, tmp_path, "demo") == ""


def test_a_plain_name_still_applies_to_every_report(project):  # noqa: F811
    config = with_config(project, LOCATIONS)
    config.write_text(config.read_text().replace("[storage]\n", '[storage]\nguide_location = "official"\n', 1))
    assert guide.guide_location(config, "demo") == "official"
    assert guide.guide_location(config, "other") == "official"


def test_the_publication_found_is_the_one_of_the_reports_own_location(project):  # noqa: F811
    config = configured(project, EACH)
    assert guide.guide_publication(config, project, "demo").endswith("/published/official/publication.json")
    assert guide.guide_publication(config, project, "other").endswith("/published/second/publication.json")
