"""Integration with Textual's option list, Markdown widgets and modal focus."""

import pytest
from screen import prompt

from rederive.model import help as helps
from rederive.ui.app import RederiveApp
from rederive.ui.help import FenceCode, HelpScreen, HelpTable

# Long enough to wrap in the split view, short enough for a wide reader.
PROGRAM = "f(x) := " + " + ".join(f"x^{n}" for n in range(1, 13))


@pytest.fixture
def app(monkeypatch):
    # Exercise scrolling and wrapping independently of the shipped help files.
    pages = "".join(f"## Page {i}\nBody {i}\n\n" for i in range(1, 17))
    pages += "[Details](#more-details)\n\n" + "Text.\n\n" * 20 + "### More details\n\n"
    table = (
        "## Table\n\nName | Description\n--- | ---\n"
        + "Other | A row\n" * 24
        + "`MATCH_A` | First\n"
        + "`MATCH_B` | A long description that wraps in a narrow column "
        "[edit](help:entering/line-editing)\n"
    )
    document = helps.Document(
        (
            helps.read_topic("basics", "# Basics\n\n" + pages + table),
            helps.read_topic(
                "entering",
                "# Entering\n\n## Line editing\n\n"
                "```examples\nx+1\n```\n\n"
                f"```program\n{PROGRAM}\n```\n\n"
                "[Index](help:basics/table)\n",
            ),
        )
    )
    monkeypatch.setattr(helps, "document", lambda: document)
    return RederiveApp()


async def idle(pilot):
    """Wait for the Markdown worker and the layout of the new blocks."""
    for _ in range(500):
        await pilot.pause()
        screen = pilot.app.screen
        if not isinstance(screen, HelpScreen) or not (
            screen.fetching or screen.markdown.lock.is_locked
        ):
            # A resize can trigger another layout as Markdown blocks reflow.
            for _ in range(10):
                await pilot.pause()
            return
    pytest.fail("Help page did not finish loading")


async def opened(pilot, address=None) -> HelpScreen:
    if address is not None:
        pilot.app.help_place = helps.Place(address)
    await pilot.press("h")
    await idle(pilot)
    screen = pilot.app.screen
    assert isinstance(screen, HelpScreen)
    return screen


def lines(app):
    return [
        "".join(segment.text for segment in strip)
        for strip in app.screen._compositor.render_strips()
    ]


async def test_moving_within_the_visible_tree_does_not_scroll_it(app):
    async with app.run_test(size=(100, 18)) as pilot:
        help = await opened(pilot, "help:basics/page-16")
        tree = help.tree
        top = tree.scroll_y
        assert top > 0
        await pilot.press("up")
        await idle(pilot)
        assert tree.highlighted == 15 and help.address == "help:basics/page-15"
        assert tree.scroll_y == top
        await pilot.click(tree, offset=(3, 3))
        await idle(pilot)
        assert help.reading and tree.highlighted == top + 3
        assert tree.scroll_y == top
        # Scroll only once the highlight crosses the top edge.
        await pilot.press("left", "up", "up", "up")
        assert tree.scroll_y == top
        await pilot.press("up")
        assert tree.scroll_y == top - 1
        await pilot.press("down")
        await idle(pilot)
        assert tree.scroll_y == top - 1


async def test_tree_position_survives_search_history_and_reopening(app):
    async with app.run_test(size=(100, 18)) as pilot:
        help = await opened(pilot, "help:basics/page-16")
        top = help.tree.scroll_y
        await pilot.press("up", "up")
        await idle(pilot)
        for excursion in [("slash", "m", "escape"), ("home", "backspace")]:
            await pilot.press(*excursion)
            await idle(pilot)
            assert help.tree.highlighted == 14 and help.tree.scroll_y == top
        await pilot.press("escape")
        await idle(pilot)
        help = await opened(pilot)
        assert help.tree.highlighted == 14 and help.tree.scroll_y == top


async def test_reopening_restores_both_panes_before_the_first_frame(app, monkeypatch):
    async with app.run_test(size=(100, 18)) as pilot:
        help = await opened(pilot, "help:basics/table")
        help.page.scroll_end(animate=False, immediate=True)
        tree, page = help.tree.scroll_y, help.page.scroll_y
        assert tree > 0 and page > 0
        await pilot.press("escape")
        await idle(pilot)

        frames = set()

        def record():
            # Textual calls the hook even for updates suppressed by a batch.
            screen = app.screen
            if isinstance(screen, HelpScreen) and not app._batch_count:
                frames.add(
                    (screen.tree.scroll_y, screen.page.scroll_y, screen.tree.has_focus)
                )

        monkeypatch.setattr(app, "post_display_hook", record)
        await opened(pilot)
        assert frames == {(tree, page, True)}


async def test_resize_and_expansion_keep_the_active_rows_in_view(app):
    async with app.run_test(size=(100, 32)) as pilot:
        help = await opened(pilot, "help:basics/page-16")
        await pilot.resize_terminal(100, 18)
        await idle(pilot)
        assert any("• Page 16" in line for line in lines(app))
        await pilot.press("end")
        top = help.tree.scroll_y
        await pilot.press("right")
        await idle(pilot)
        assert help.tree.scroll_y == top + 1
        await pilot.press("down")
        await idle(pilot)
        assert help.address == helps.LINE_EDITING
        assert help.tree.scroll_y == top + 1


async def test_rapid_navigation_displays_the_last_requested_page(app):
    async with app.run_test() as pilot:
        help = await opened(pilot, "help:basics/table")
        await pilot.press(*["up"] * 8)
        await idle(pilot)
        assert help.tree.highlighted == 9
        assert any("Body 9" in line for line in lines(app))


async def test_search_previews_a_wrapped_table_row_and_tab_follows_its_link(app):
    async with app.run_test(size=(80, 18)) as pilot:
        help = await opened(pilot)
        await pilot.press("slash", *"match", "down")
        await idle(pilot)
        assert app.focused is help.search and help.tree.highlighted == 1
        assert help.page.scroll_y > 0 and help.page.max_scroll_x == 0
        assert len(help.marked) > 1
        assert any("MATCH_B" in line for line in lines(app))
        await pilot.press("enter", "tab")
        assert isinstance(help.picked.block, HelpTable)
        await pilot.press("enter")
        await idle(pilot)
        assert help.address == helps.LINE_EDITING
        await pilot.press("backspace")
        await idle(pilot)
        assert help.reading and help.picked.text == helps.LINE_EDITING


async def test_cancel_search_restores_focus_and_the_picked_item(app):
    async with app.run_test(size=(64, 18)) as pilot:
        help = await opened(pilot, helps.LINE_EDITING)
        await pilot.press("enter", "tab")
        await idle(pilot)
        picked = help.picked.text
        for typed in [(), ("m", "backspace"), ("m", "backspace", "p")]:
            await pilot.press("slash", *typed)
            await idle(pilot)
            assert app.focused is help.search
            await pilot.press("escape")
            await idle(pilot)
            assert help.reading and help.query_one("#help-reader").display
            assert help.picked.text == picked


async def test_follow_a_heading_and_return_to_the_link(app):
    async with app.run_test(size=(80, 18)) as pilot:
        help = await opened(pilot, "help:basics/page-16")
        await pilot.press("enter", "tab", "enter")
        await idle(pilot)
        assert any("More details" in line for line in lines(app))
        await pilot.press("backspace")
        await idle(pilot)
        assert help.page.scroll_y == 0 and help.picked.text == "#more-details"


async def test_clicking_a_wrapped_continuation_copies_the_whole_program(app):
    async with app.run_test(size=(80, 24)) as pilot:
        help = await opened(pilot, helps.LINE_EDITING)
        _, code = help.markdown.query(FenceCode)
        assert code.content_size.height > 1
        await pilot.click(code, offset=(3, 1))
        await idle(pilot)
        assert help.reading and app.clipboard == PROGRAM
        await pilot.resize_terminal(140, 24)
        await idle(pilot)
        assert code.content_size.height == 1
        assert any(PROGRAM in line for line in lines(app))


async def test_unwrapped_code_pans_and_rewraps_with_the_selection(app):
    async with app.run_test(size=(80, 24)) as pilot:
        help = await opened(pilot, helps.LINE_EDITING)
        await pilot.press("enter", "tab", "tab", "w")
        await idle(pilot)
        block = help.picked.block
        await pilot.press("shift+right")
        assert block.scroll_x > 0
        await pilot.press("w", "f")
        await idle(pilot)
        assert block.scroll_x == 0 and help.picked.block is block
        assert not help.query_one("#help-side").display
        await pilot.press("left")
        await idle(pilot)
        assert app.focused is help.tree and help.picked is None


async def test_paging_past_the_edge_waits_for_the_previous_page_layout(app):
    async with app.run_test(size=(100, 18)) as pilot:
        help = await opened(pilot, "help:basics/table")
        await pilot.press("enter")
        help.page.scroll_end(animate=False, immediate=True)
        assert help.page.scroll_y == help.page.max_scroll_y > 0
        await pilot.press("pagedown")
        await idle(pilot)
        assert help.address == helps.LINE_EDITING and help.page.scroll_y == 0
        await pilot.press("pageup")
        await idle(pilot)
        assert help.page.scroll_y == help.page.max_scroll_y > 0


async def test_f3_returns_to_the_input_line_and_inserts_at_the_cursor(app):
    async with app.run_test() as pilot:
        await pilot.press("a", "(", ")", "left", "f1")
        await idle(pilot)
        assert app.screen.reading
        await pilot.press("tab", "f3")
        await idle(pilot)
        assert not isinstance(app.screen, HelpScreen)
        assert prompt(app)[1] == "(x+1)"
