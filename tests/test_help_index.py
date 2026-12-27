"""Coverage of the utility library in the shipped help."""

from collections import Counter

from rederive import library
from rederive.model import help as helps

LIBRARY = "help:functions/utility-library"


def test_the_library_contents_link_to_each_heading_in_order():
    page = helps.document().page(LIBRARY)
    assert page is not None
    headings = [
        helps.slug(line[4:])
        for line in page.source.splitlines()
        if line.startswith("### ")
    ]
    anchors = [link[1:] for link in helps.links(page.source) if link.startswith("#")]
    assert anchors and anchors == headings


def test_each_library_name_has_one_description_and_search_lands_on_it():
    document = helps.document()
    homes = Counter()
    for row in document.rows:
        if row.place.address != LIBRARY:
            continue
        names = helps.row_names(row)
        assert names and row.texts[1], row
        homes.update(names)
        for name in names:
            entry = document.search(name)[0]
            assert entry.kind == "library" and entry.label == name
            assert entry.place == document.resolve(f"name:{name}") == row.place
    assert homes == Counter(library.NAMES)
