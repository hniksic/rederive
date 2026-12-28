"""Read a running app's screen as text, plus which runs are in inverse video."""

from rich.text import Text


def text_of(widget):
    """The Rich text a widget currently shows."""
    content = getattr(widget, "content", None)
    return content if isinstance(content, Text) else widget.render()


def styled(widget, style):
    """The runs of `widget`'s rendered text carrying `style`."""
    text = text_of(widget)
    return [
        text.plain[span.start : span.end] for span in text.spans if span.style == style
    ]


async def laid_out(pilot, app, identifier):
    """Wait until the widget `identifier` has been given a size.

    Showing a widget or setting its height only writes a style; the compositor assigns
    the size a few message-loop turns later, on the screen's idle. A test that reads
    `size` or `region` after a keystroke must wait for that layout, not just for the
    widget's queue to drain.
    """
    for _ in range(20):
        if app.query_one(identifier).size.height:
            return
        await pilot.pause()
    raise AssertionError(f"{identifier} was never laid out")


async def resized(pilot, app, width, height):
    """Resize the terminal and wait until the screen has been laid out for it.

    The menu is redrawn for the new size only later, in its `on_resize`, and its height
    then determines the room left for the windows above it. So this waits until the menu
    has been drawn at the new width and laid out at the height it asked for.
    """
    await pilot.resize_terminal(width, height)
    menu = app.query_one("#menu")
    for _ in range(50):
        if (
            menu.size.width == width
            and menu.drawn_width == width
            and menu.size.height == menu.styles.height.value
        ):
            return
        await pilot.pause()
    raise AssertionError("the resize never reached the menu")


def band_id(app):
    """Which of the two bands is showing: a menu, or an Options dialog."""
    return "#fields" if app.editor is not None else "#menu"


def band(app):
    """The command band as lines of text, stripped of trailing blanks."""
    text = text_of(app.query_one(band_id(app)))
    return [line.rstrip() for line in text.plain.splitlines()]


def highlighted(app):
    """What the band shows in inverse video, or None if nothing is."""
    options = styled(app.query_one(band_id(app)), app.palette.styles["option-highlight"])
    return options[0] if options else None


def pointed(app):
    """The band word the pointer is marking, or None if it is marking none."""
    words = styled(app.query_one(band_id(app)), app.palette.styles["option-pointed"])
    return words[0] if words else None


def content(app, number=None):
    """The widget holding a window's expressions; the active window's by default."""
    pane = app.work_area if number is None else app.panes[app.windows.numbered(number)]
    return pane.content


def highlighted_rows(app, number=None):
    """The rows of the selection rectangle, trailing blanks stripped."""
    style = app.palette.styles["selection"]
    return [row.rstrip() for row in styled(content(app, number), style)]


def highlighted_expression(app, number=None):
    """The selected subexpression as it is drawn, one line per row."""
    return "\n".join(highlighted_rows(app, number))


def work_area(app, number=None):
    """A window's expressions as lines of text, stripped of trailing blanks."""
    text = text_of(content(app, number))
    return [line.rstrip() for line in text.plain.splitlines()]


def in_view(app, number=None):
    """The rows of a window's expressions that its pane shows, scrolled as it is."""
    pane = app.work_area if number is None else app.panes[app.windows.numbered(number)]
    top = round(pane.scroll_y)
    return work_area(app, number)[top : top + pane.size.height]


def frame(app):
    """The window borders as lines of text, including the rule below them."""
    lines = text_of(app.query_one("#frame")).plain.splitlines()
    return lines + [text_of(app.query_one("#rule")).plain]


def window_type(app):
    """The status line's right field: the product name and the window's type."""
    return text_of(app.query_one("#status")).plain.rstrip().split("  ")[-1].strip()


def message(app):
    return text_of(app.query_one("#message")).plain.strip()


def annotation(app):
    """The status line's left field: where the selected entry came from."""
    return text_of(app.query_one("#status")).plain.strip().split("  ")[0]


def flags(app):
    """The mode words the status line shows beside the memory field."""
    said = text_of(app.query_one("#status")).plain
    return [word for word in ("Ovr", "Lin") if f" {word}" in said]


def line(app):
    """The line widget being typed on: the Author line, or the one other lines share."""
    author = app.query_one("#prompt-text")
    return author if author.display else app.query_one("#prompt-input")


def prompt(app):
    """The prompt band: what it asks for, and what is on the line."""
    label = text_of(app.query_one("#prompt-label")).plain
    return label.strip(), line(app).value


def completions(app):
    """The names the completion list is showing, or None if it is closed."""
    listing = app.query_one("#completions")
    if not listing.display:
        return None
    rows = [row.strip() for row in text_of(listing).plain.splitlines()]
    if app.query_one("#prompt-text").display:
        # Only the Author list has a second column. A file name can include spaces.
        return [row.partition("  ")[0] for row in rows]
    return rows


def chosen(app):
    """The name that list is pointing at, or None while it points at none."""
    rows = styled(app.query_one("#completions"), app.palette.styles["selection"])
    return rows[0].strip() if rows else None


def listing_title(app):
    """The completion list's border title: the directory and how much is shown."""
    return app.query_one("#completions").border_title.strip()


def entries(app):
    """Each entry's text: an expression's, or the text of prose."""
    return [
        entry.prose.text if hasattr(entry, "prose") else entry.text
        for entry in app.session.entries
    ]
