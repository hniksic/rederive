"""Coverage of the functions and utility library in the shipped help."""

from collections import Counter

from rederive import library
from rederive.model import help as helps
from rederive.syntax import names

LIBRARY = "help:functions/utility-library"


def test_every_function_has_a_completion_description_including_old_spellings():
    functions = helps.document().functions
    assert functions.keys() == names.KNOWN_FUNCTIONS | library.FUNCTIONS
    assert all(f.parameters and f.description for f in functions.values())
    assert functions["DIMENSION"] == functions["DIM"]
    # One row in the help, separate descriptions in the list.
    assert functions["SIN"].description == "sine"
    assert functions["COS"].description == "cosine"
    assert functions["DIF"].parameters == "u, x, n"


def test_functions_sharing_a_help_row_have_distinct_completions_unless_synonymous():
    document = helps.document()
    synonyms = (
        {"STIRLING1", "STIRLING_CYCLE"},
        {"STIRLING2", "STIRLING_SUBSET"},
        {"CHEBYCHEV_T_LIST", "CHEBYSHEV_T_LIST"},
    )
    for row in document.rows:
        functions = set(helps.row_names(row)) & document.functions.keys()
        if len(functions) > 1 and functions not in synonyms:
            descriptions = {document.functions[name].description for name in functions}
            assert len(descriptions) == len(functions), functions


def test_every_library_variable_and_constant_has_a_completion_description():
    descriptions = helps.document().value_descriptions
    assert descriptions.keys() == library.VARIABLES | names.CONSTANTS
    assert all(descriptions.values())
    assert "derivative order" in descriptions["default1"]
    assert "circumference" in descriptions["pi"]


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
