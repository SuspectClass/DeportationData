from deportation.guide_reproduce import reproduce_section


def test_there_is_no_section_without_a_publication():
    assert reproduce_section("", "reproduce-v2") == ""


def test_the_section_holds_the_command_for_the_publication_at_the_tag():
    text = reproduce_section("gdrive:1AbC/publication.json", "reproduce-v2")
    assert text.startswith("\n\n### Reproducibility check")
    assert ("curl -fsSL 'https://raw.githubusercontent.com/SuspectClass/DeportationData/reproduce-v2/scripts/bootstrap.sh'"
            " | sh -s -- reproduce-v2 'gdrive:1AbC/publication.json'") in text
    assert text.count("```") == 2
