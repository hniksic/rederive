"""The Rederive Algebra pane as a Textual application.

Key handling bypasses Textual's focus model. In DOS Derive the command menu and the
expression highlight are two simultaneous cursors driven by disjoint keys:
Tab/Space/Backspace/Enter and the mnemonic letters drive the menu, and the arrow keys
drive the selection. So the menu keys are app-level priority bindings, disabled by
`check_action` while a prompt line is up and its Input should get the keys. The keys
that move the highlight between expressions keep working under a prompt line, since a
line has no vertical movement; Left, Right, Home and End belong to the line while it
is up.

The mouse drives the same two cursors. Clicking a menu word does what its letter does,
clicking an expression moves the highlight (one level deeper per click, so a term of a
long sum is reachable without hitting its exact character), and the wheel scrolls the
pane. A right-click on an expression at the command menu moves the highlight as a click
does and opens Derive 6's popup menu on it, whose words do what F2, Delete, Ctrl-X,
Ctrl-C and Ctrl-V do there. Each gesture applies only where its key would, so the mouse
can't do anything the keyboard can't. Textual's text selection is off, leaving
Shift-drag (Option-drag on a Mac) to the terminal; a drag over the input line selects
text in the line, for Ctrl-C and Ctrl-X.

At the command menu, several whole entries can be highlighted at once: Shift with the
keys that move between expressions highlights every entry from where it started, Ctrl-A
highlights them all, Ctrl-click adds an entry or takes it out, and Shift-click extends
to the entry clicked (where the terminal passes Shift-click on). Delete, Ctrl-X and
Ctrl-C act on all of them, as do those words of the popup menu opened on one of them,
and Ctrl-V enters in front of the first. Every other command acts on one entry, the
cursor (see `Session.selected`), and a prompt line or dialog about it highlights it
alone; one about something else, such as a file name or a setting, leaves the highlight
as it is. On a line those keys and clicks keep their own meaning.

Submenus and Options dialogs stack on the command menu. Esc pops one level, and
committing a dialog returns to the command menu, as in Derive. Commands with their own
question (the block `Remove` deletes, where `Unremove` restores) also use a dialog,
whose answer is passed to the command rather than stored in settings.

Commands that read a line (Author, Simplify, approX, Factor, Expand, Jump, the
Transfer commands) show the prompt band, an Input with a label. The mode says which
command the line belongs to and what Enter does. A completed command returns to the
command menu; Esc abandons the line and leaves the submenu up.

The Author line is a widget of its own, which grows to several rows: Enter on an
unfinished expression starts a new row, as do Shift-Enter and Alt-Enter on any. Once it
has several rows, Up and Down move along them, while Ctrl-Up and Ctrl-Down (Alt on a
Mac, where Ctrl-Up is Mission Control) move the highlight on every line; the F1 help
lists them. At the command menu, where Up and Down already move the highlight, Ctrl-Up
and Ctrl-Down scroll the pane instead, like the wheel. Tab completes the name before
the cursor, listing alternatives as on a file prompt, and otherwise indents.

Ctrl-L switches the Author line between an expression and text, which is entered as a
text object of a worksheet: a paragraph per row, styled with the tags of
`rederive.model.prose`. What is typed stays and is read the other way. Nothing is parsed
while the line takes text. Enter starts a new paragraph, unindented, except on an empty
last row, which ends the text and enters it; Ctrl-Enter enters it from anywhere. A long
paragraph wraps to the field. Each Author starts on an expression.

F2 at the command menu edits the highlighted expression in place, as Derive 6 for
Windows does, or only the highlighted part of it: the Author line comes up holding its
text, and Enter puts the line in its place (see `Session.edit`). What is edited is fixed
when the edit starts and stays marked, while the highlight moves on as under the Author
line, to copy from other expressions. Highlighted text is edited the same way, on the
Author line as it takes text (see `Session.edit_text`), and stays text. Ctrl-F2 flips the
overlays of a window.

Ctrl-Enter is Enter followed by simplifying the entered expression, on every line that
enters an expression, and on a line that takes text, enters the text wherever the cursor
is. Terminals without the extended keyboard protocol send Ctrl-J for it.

Ctrl-C copies the highlighted expressions to the system clipboard (through the terminal
and through desktop tools), or the selected text if part of the line is selected;
Ctrl-X also cuts it. Ctrl-V pastes from the system clipboard onto the line, falling back
on an internal copy where there are no desktop tools (as over ssh). The terminal's own
paste key works everywhere, and in a browser Ctrl-V goes to the browser. At the command
menu, as in Derive 6, Ctrl-X cuts the highlighted expressions whole, Delete removes
them, and Ctrl-V, or a paste, enters the clipboard in front of them; each numbers the
expressions again. The clipboard holds only text, an entry after another with a blank
row between them, prose as a math file writes it, and a paste reads the entries back
from that text alone (see `Session.copied` and `Session.paste_items`), so that it
works the same from another instance or the browser. A paste at the command menu reads
in Word input mode, as a file is read, since the text writes every product out: a
run of letters is one name, whatever the receiving session's mode. Pasted onto a
line, text is read in the session's mode when the line is entered, as typing is.
Derive's F3 and F4, which copy the highlight onto the line, still work, but help
documents copy and paste instead.

At the command menu, Ctrl-Z undoes the last command that changed a worksheet, its
definitions or the settings, in whichever window it ran, and Ctrl-Y redoes what it
undid (see `rederive.model.undo`). Each command is one step, taken as it starts: in
`invoke_command`, in `_commit` for a dialog of settings, and at each demo step; a point
a plot window sends is a step of its own. Undo changes the window the step belongs to
without switching to it, and the message line names that window if it is not the
active one. On a line, Ctrl-Y is the line's own, putting back what was deleted.

File name lines complete as you type. The first matching name appears dimmed after the
cursor and Right accepts it. Tab completes a prefix or lists the directory. Up and
Down preview names, including the parent directory, and typing filters the list.
Enter takes a choice or keeps the typed name. Esc cancels the preview.

Commands that reach the math engine are awaited on a worker task. Where the engine can
be aborted, the screen enters a modal state until the answer arrives: the worksheet
isn't read or repainted, and only Esc (abort) is active. The message line shows the
running command and elapsed time, and the status line shows memory use, so the user can
decide whether to wait. All dispatches go through one helper and finish in a completion
handler.

Two things use the band for something other than a menu. Yes/no questions (Quit, and
the Clear commands that discard expressions) leave the menu up without a highlight,
with `confirm` holding the action for Y. A question about the name entered on a line
(whether a save replaces a file that isn't the session's own) leaves the line up
instead, as it was, and any answer but Y returns to it. A demo takes over the band,
showing the comment for each step, and any key runs the next step, or shows the next
page of a step's text where that is longer than the pane; End runs the rest without
waiting.

Multi-question commands keep their partial answers in a state object, since each prompt
is gone when the next appears, and since the questions asked depend on the answers, the
sequence lives in the handlers rather than in a table:

- Factor and Expand share one flow, `Asking`: an expression, then variables one at a
  time on the prompt band, then an amount from a menu. A `Command` holds what differs
  (the prompt word, the amounts, when to ask for one, and what runs at the end). A
  number is factored without asking anything further.
- Manage Renumber runs immediately, Annotate asks for a label in a dialog then for the
  text on a line, and Ordering edits the order list on a line. None of them appends to
  the history.
- Manage Substitute (`Substituting`) asks for an expression, then a value for each of
  its variables, or one replacement for a highlighted subexpression. It appends the
  result unsimplified, so Ctrl-Enter on the last value is useful.
- The Declare commands (`Declaring`, `Defining`, `Entering`) replace each question with
  the next rather than stacking them, because Derive abandons the whole command from any
  of them; one Esc always returns to the Declare menu.
- Build (`Building`) loops until `Done`: an operand on a line, an operator from a menu,
  and another operand if the operator is binary. Each operator folds the tree so far
  into a new node. The menu is taken down while an operand is asked for, so Esc
  abandons the whole command as in Derive.
- soLve (`Solving`) asks for an expression, then as many variables as it leaves
  undetermined (computed from the target's variables and equation count), then, only in
  Approximate precision, a search interval in a dialog. It may append any number of
  expressions; with no solutions it appends nothing and says so on the message line,
  as Derive does.
- The eight Calculus commands ask for an expression and a variable (defaulting to the
  expression's primary variable), then show a command-specific dialog. A `Calculus`
  holds the head to write, the annotation word, the dialog, and how its answers become
  arguments. They append the head unevaluated, for Simplify.

Substitute, Build, Calculus and the edit line handle Ctrl-Enter on their last question
themselves, passing it to the session rather than leaving the general path to simplify
what they entered, as `Simp(#2)`. As the annotations in Derive 6 worksheets show,
Calculus enters its expression and then the simplified result annotated
`Simp(Dif(#1,x))`, and Substitute enters only the result, annotated `Simp(Sub(#1))`.
Build, which Derive 6 lacks, follows Calculus. The edit line puts the simplified line in
place of what it edits, as Derive 6's Simplify button there does.

The `Window` commands work across worksheets. `self.session` is the active window's, so
other commands deal with a single session; window commands change which one is active
or create another. There is one work area per window over a frame that draws the
borders. With one window the frame is empty, matching Derive's unsplit borderless
screen.
"""

from __future__ import annotations

import asyncio
import re
import sys
import threading
import time
from collections.abc import Awaitable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, Callable

from rich.cells import cell_len
from textual import events
from textual._keyboard_protocol import MODIFIER_FUNCTIONAL_KEYS
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal
from textual.errors import NoWidget
from textual.geometry import Offset
from textual.suggester import Suggester
from textual.widget import Widget
from textual.widgets import Input, Static
from textual.widgets.input import Selection

from rederive import __version__, platform
from rederive.engine.client import Amount, EngineAborted
from rederive.model import building, markdown, printout, state, windows, worksheet
from rederive.model import demos as catalogue
from rederive.model import help as helps
from rederive.model import session as sessions
from rederive.model.demonstration import Action, Computation, Demonstration, Pick
from rederive.model.expr import Node
from rederive.model.plotting import (
    Unplottable,
    classify,
    drawn,
    learned,
    preferences,
)
from rederive.model.session import LoadReport, Session, Unfactored
from rederive.model.settings import (
    PLOT_PREFERENCES,
    ChoiceField,
    Dialog,
    DialogEditor,
    Settings,
    TextField,
)
from rederive.model.undo import History, Step
from rederive.model.windows import Window, Windows
from rederive.plot import PREFIX, UNAVAILABLE, available
from rederive.plot import protocol as plots
from rederive.plot.proxy import PlotError, PlotProxy
from rederive.syntax import (
    LANGUAGES,
    DeriveSyntaxError,
    Language,
    ParseState,
    name_prefix,
    write_expression,
)
from rederive.ui import menu as menus
from rederive.ui.help import Closed, HelpScreen, HelpView
from rederive.ui.menu import (
    ALGEBRA,
    COLORS,
    ENTER_OPTION,
    EXPRESSION_ITEMS,
    Menu,
    MenuCursor,
    Popup,
)
from rederive.ui.theme import COLOR_SETTINGS, Palette
from rederive.ui.widgets import (
    AuthorText,
    CompletionList,
    FieldBand,
    Frame,
    MenuBand,
    MenuRule,
    MessageLine,
    Panes,
    PopupMenu,
    PromptLine,
    StatusLine,
    WorkArea,
)

MODE_MENU = "menu"
MODE_AUTHOR = "author"
#: The line editing an expression in place, which F2 opens on the Author line.
MODE_EDIT = "edit"
#: The Author line taking text rather than an expression, which Ctrl-L switches to, and
#: the line editing a text in place, which F2 opens on highlighted text.
MODE_AUTHOR_TEXT = "author_text"
MODE_EDIT_TEXT = "edit_text"
MODE_SIMPLIFY = "simplify"
MODE_APPROX = "approx"
#: Prompt band modes while Factor or Expand is asking.
MODE_ASKING = "asking"
MODE_ASKING_VARIABLE = "asking_variable"
#: Build's two operand lines; the second returns after every binary operator.
MODE_BUILD = "build"
MODE_BUILD_NEXT = "build_next"
#: The two lines every Calculus command reads before its own dialog.
MODE_CALCULUS = "calculus"
MODE_CALCULUS_VARIABLE = "calculus_variable"
#: The two lines soLve reads before the interval (asked only in Approximate precision).
MODE_SOLVE = "solve"
MODE_SOLVE_VARIABLE = "solve_variable"
MODE_JUMP = "jump"
MODE_FILE = "file"
MODE_CONFIRM = "confirm"
MODE_VARIABLE_NAME = "variable_name"
MODE_VARIABLE_VALUE = "variable_value"
MODE_FUNCTION_NAME = "function_name"
MODE_FUNCTION_VALUE = "function_value"
MODE_FUNCTION_VARIABLE = "function_variable"
MODE_ELEMENT = "element"
MODE_ANNOTATION = "annotation"
MODE_ORDER = "order"
#: Prompt band modes while Manage Substitute is asking.
MODE_SUBSTITUTE = "substitute"
MODE_SUBSTITUTE_VALUE = "substitute_value"
MODE_DEMO = "demo"
#: The mode while a computation runs. It is modal because the command owns the session
#: until done: nothing may read the worksheet, and only Esc is active.
MODE_COMPUTE = "compute"
#: The mode while the help dialog is up. Like a computation it leaves the worksheet
#: alone, and no binding of the app applies: the dialog's screen has the keys.
MODE_HELP = "help"
#: The mode while a popup menu is up, which has the keys and the mouse until it closes.
MODE_POPUP = "popup"

#: Modes in which the menu band has the keys.
MENU_MODES = (MODE_MENU,)

#: Modes in which the prompt band is shown and has the keys.
PROMPT_MODES = (
    MODE_AUTHOR,
    MODE_EDIT,
    MODE_AUTHOR_TEXT,
    MODE_EDIT_TEXT,
    MODE_SIMPLIFY,
    MODE_APPROX,
    MODE_ASKING,
    MODE_ASKING_VARIABLE,
    MODE_BUILD,
    MODE_BUILD_NEXT,
    MODE_CALCULUS,
    MODE_CALCULUS_VARIABLE,
    MODE_SOLVE,
    MODE_SOLVE_VARIABLE,
    MODE_JUMP,
    MODE_FILE,
    MODE_VARIABLE_NAME,
    MODE_VARIABLE_VALUE,
    MODE_FUNCTION_NAME,
    MODE_FUNCTION_VALUE,
    MODE_FUNCTION_VARIABLE,
    MODE_ELEMENT,
    MODE_ANNOTATION,
    MODE_ORDER,
    MODE_SUBSTITUTE,
    MODE_SUBSTITUTE_VALUE,
)

#: Prompt lines that ignore history navigation keys: only the Factor and Expand
#: variable line, where Derive keeps the highlight still. Under every other line the
#: highlight can still move, since it is also used to find values to copy onto the
#: line.
SETTLED_MODES = (MODE_ASKING_VARIABLE,)

#: Prompt lines under which the highlight can be moved: all the others.
WALKED_MODES = tuple(mode for mode in PROMPT_MODES if mode not in SETTLED_MODES)

#: Prompt lines on the Author line that take text, a paragraph per row, rather than an
#: expression. Enter enters the text only from an empty last row, so Ctrl-Enter is
#: there to enter it from anywhere, with nothing to simplify.
TEXT_LINES = (MODE_AUTHOR_TEXT, MODE_EDIT_TEXT)

#: Prompt lines on the Author line, which grows to several rows.
AUTHOR_LINES = (MODE_AUTHOR, MODE_EDIT, *TEXT_LINES)

#: The two ways of the Author line opened by the Author command, which Ctrl-L switches
#: between. An edit stays what it edits.
AUTHORING_MODES = (MODE_AUTHOR, MODE_AUTHOR_TEXT)

#: Prompt lines that start out with the highlighted expression's label, and follow the
#: highlight as it moves, as long as the offered label is still selected (typing takes
#: the line over). The Declare lines also take expressions but start empty, so they
#: have nothing to keep in sync.
LABELLED_MODES = (
    MODE_SIMPLIFY,
    MODE_APPROX,
    MODE_ASKING,
    MODE_BUILD,
    MODE_BUILD_NEXT,
    MODE_CALCULUS,
    MODE_SOLVE,
    MODE_SUBSTITUTE,
)

#: Prompt lines that enter an expression, where Ctrl-Enter enters and then simplifies.
#: Lines that derive an expression (Simplify, approX, Factor and Expand's expression)
#: already simplify it, and Jump enters nothing, so there Ctrl-Enter is plain Enter.
#: Substitute's value line is included because it leaves its result unsimplified.
ENTERING_MODES = (
    MODE_AUTHOR,
    MODE_VARIABLE_VALUE,
    MODE_FUNCTION_VALUE,
    MODE_ELEMENT,
    MODE_FILE,
    MODE_SUBSTITUTE_VALUE,
)

#: Prompt lines that take or name an expression, where expression keys apply: F3 and F4
#: copy onto them, and F6 gives them the left/right keys. The manual documents F3 for
#: the author line and says the Declare and Substitute value lines take "all the normal
#: line editing features provided by the Author command"; Derive shows the `Lin` flag
#: on exactly this set.
#:
#: Lines collecting something else (a variable, file name, label number, annotation)
#: always keep the left/right keys, regardless of the arrow key setting.
EXPRESSION_LINES = (
    tuple(mode for mode in ENTERING_MODES if mode != MODE_FILE)
    + LABELLED_MODES
    + (MODE_EDIT,)
)

#: The mouse button that opens a popup menu.
RIGHT_BUTTON = 3

#: Keys reported on their own that only modify or lock other keys.
LONE_KEYS = MODIFIER_FUNCTIONAL_KEYS | {"caps_lock", "num_lock", "scroll_lock"}

#: What each Alt key inserts, a shortcut for typing the name out (as in Derive, whose
#: table used the IBM PC character set).
#:
#: Where Derive's case differs (its `Θ`, `Φ` and `Ω` were the only forms its character
#: set had), the key inserts what this program prints, so input and output match. `ê`
#: and `î` read as `#e` and `#i`, which can still be typed out.
#:
#: Alt-minus needs a terminal with the extended keyboard protocol; otherwise it arrives
#: as Escape plus hyphen and isn't seen. The letters work either way. Without Alt-minus,
#: type `±` as `+-`.
ALT_GLYPHS = {
    "a": "α",
    "b": "β",
    "d": "δ",
    "n": "ε",
    "h": "θ",
    "m": "μ",
    "p": "π",
    "s": "σ",
    "t": "τ",
    "f": "φ",
    "o": "ω",
    "g": "Γ",
    "q": "√",
    "e": "ê",
    "i": "î",
    "0": "∞",
    "minus": "±",
    # The subscript operator, a glyph in Derive and a word here, spaced as printed.
    "v": " SUB ",
}

# A prompt on the message line says what is expected, in a few words. It is not where
# keys are documented: that is the F1 help, which every line offers. A key is named here
# only where the prompt says what the key is for, as the Author line names Ctrl-L for
# text and F1 for help; a key named in passing explains nothing. As in Derive, only the
# Author line names F1.
ENTER_EXPRESSION = "Enter expression (Ctrl-L: text, F1: help)"
#: The Author line's prompt while it takes text, which says how the text ends and names
#: the tags that style it.
ENTER_TEXT = (
    "Enter text, ending with an empty row; <b>, <i>, <u> style it (F1: help)"
)
#: Prompt for commands that derive an expression, without the Author line's help hint.
ENTER_TO_DERIVE = "Enter expression"
#: Asked by Quit and the two Clear commands that discard expressions.
ABANDON_PROMPT = "Abandon expressions (Y/N)?"
DEFAULTS_PROMPT = "Restore factory defaults (Y/N)?"
#: Asked by a command that writes a file, before replacing one not its own.
REPLACE_PROMPT = "Replace existing file (Y/N)?"
AUTHOR_PROMPT = " AUTHOR expression: "
EDIT_PROMPT = " EDIT expression: "
AUTHOR_TEXT_PROMPT = " AUTHOR text: "
EDIT_TEXT_PROMPT = " EDIT text: "
#: The message line while an expression is edited, as Derive 6 words it, and while a
#: text is, which says how to end the edit wherever the cursor is.
EDITING = "Editing expression #{number}; press Esc to cancel"
EDITING_TEXT = (
    "Editing text; end with an empty row or Ctrl-Enter, or press Esc to cancel"
)
#: How undo names an edit, which has no menu word.
EDIT_COMMAND = "Edit"
SIMPLIFY_PROMPT = " SIMPLIFY expression: "
APPROX_PROMPT = " APPROX expression: "
JUMP_PROMPT = " JUMP to: "
EXPRESSION_PROMPT = " {word} expression: "
VARIABLE_PROMPT = " {word} variable {number}: "
#: Build's two operand prompts; the second returns after every binary operator.
BUILD_PROMPT = " BUILD first expression: "
BUILD_NEXT_PROMPT = " BUILD next expression: "
#: The first and second prompts of every Calculus command.
CALCULUS_PROMPT = " CALCULUS {word} expression: "
CALCULUS_VARIABLE_PROMPT = " CALCULUS {word} variable: "
ENTER_VARIABLE = "Enter variable"
#: soLve's two prompts. As in Derive, the variable prompt isn't numbered, though it is
#: asked once per variable.
SOLVE_PROMPT = " SOLVE expression: "
SOLVE_VARIABLE_PROMPT = " SOLVE variable: "
#: Shown when solving finds nothing. Nothing is appended and the highlight stays put.
NO_SOLUTIONS = "No solutions found"
#: Message line text while collecting variables. Return on the first prompt selects
#: all of them; on later prompts it ends the list.
FIRST_VARIABLE = "Return for all or select 1: {variables}"
NEXT_VARIABLE = "Return for no more or select next: {variables}"
#: Shown once an answer arrives.
COMPUTE_TIME = "Compute time: {elapsed}"
#: Shown during a computation: the command, the elapsed time, and how to abort.
COMPUTING = "{command}: {elapsed}   ESC aborts"
#: Shown on abort. Like Derive, this reports the time even for unfinished commands.
ABORTED = "Aborted after {elapsed}"
#: How computing commands name themselves while running.
SIMPLIFYING = "Simplifying"
APPROXIMATING = "Approximating"
SOLVING = "Solving"
#: The name for Substitute, Build and Calculus confirmed with plain Enter. They don't
#: reach the engine, so this is never shown, but the shared dispatch needs a name.
WRITING = "Writing"
#: Shown while a command asks the engine which variables to offer, which is usually
#: but not always fast.
READING = "Reading expression"
#: The Plot command's name while running. It queries the engine for variables and then
#: the plot host, which must start up on the first plot, so it can take a while.
PLOTTING = "Plotting"
#: Shown when a plot is done. No window is named, since windows are titled by content
#: and the target window has just been raised. The second wording tells the user that
#: the plot replaced an existing curve.
PLOTTED = "Plotting {label}"
REPLOTTED = "Replotting {label}"
#: Shown by Plot when nothing is highlighted.
NOTHING_TO_PLOT = "no expression to plot"
#: Plot 2D and Plot 3D's name while running, and what they say when done. Like Plot,
#: they may have to start the plot host first.
OPENING = "Opening plot window"
OPENED = "New {kind} plot window"
#: Shown when a plot window sends back a traced point, naming the new entry's label so
#: the next command can refer to it.
POINT_ENTERED = "Entered {text} as {label}"
#: Retry delay for a point sent back from a plot while a command owns the worksheets.
POINT_RETRY = 0.25
#: Seconds between elapsed time updates, fast enough to look like a running clock.
TICK = 0.1
#: How long a computation runs before the clock appears. Most commands finish sooner,
#: and a clock that appears only briefly would just flicker.
CLOCK_AFTER = 1.0

#: Jump's input: a label number, optionally surrounded by spaces. A sign is accepted,
#: as in Derive.
LABEL_NUMBER = re.compile(r"[-+]?[0-9]+")

#: Shown by Unremove when there is nothing to restore. Other refusals in Remove and
#: Unremove only beep, but this one has no dialog to leave up.
BUFFER_EMPTY = "Unremove buffer empty"

#: What Ctrl-Z and Ctrl-Y say they did, naming the command undone or redone, and the
#: window it ran in if that is not the active one; and what they say with nothing to do.
UNDID = "Undid {command}"
REDID = "Redid {command}"
ELSEWHERE = "{done} in window {number}"
NOTHING_TO_UNDO = "Nothing to undo"
NOTHING_TO_REDO = "Nothing to redo"

#: How undo names a step of a demo, and a point a plot window sent.
DEMO_STEP = "Demo step"
TRACED_POINT = "Trace point"

#: Confirmation of Ctrl-C, since copying leaves no visible trace. The copied expression
#: isn't quoted, since it may not fit on the line.
COPIED = "Copied the highlighted expression"
#: Confirmation of Ctrl-C copying selected text from the input line.
COPIED_TEXT = "Copied the selected text"
COPIED_PROSE = "Copied the highlighted text"
COPIED_ENTRIES = "Copied the {count} highlighted entries"

#: What the status line says of highlighted prose, where it shows where an expression
#: came from.
PROSE = "Text"
#: Confirmation of Ctrl-X.
CUT_TEXT = "Cut the selected text"
#: Shown by Ctrl-X with no selection on the line. Cutting only applies to the line, not
#: to a highlighted expression, which the message makes clear.
NOTHING_TO_CUT = "Nothing is selected on the line to cut"
#: Confirmation of cutting the highlighted expression, or prose, at the command menu.
CUT_EXPRESSION = "Cut the highlighted expression"
CUT_PROSE = "Cut the highlighted text"
CUT_ENTRIES = "Cut the {count} highlighted entries"
#: How undo names the commands of the popup menu and their keys, which have no menu
#: words.
DELETE_COMMAND = "Delete"
CUT_COMMAND = "Cut"
PASTE_COMMAND = "Paste"

# Prompts and messages for the Declare commands. `default` stands for all undeclared
# variables, hence the name field's hint.
VARIABLE_NAME_PROMPT = " DECLARE VARIABLE name: "
VARIABLE_VALUE_PROMPT = " DECLARE VARIABLE value: "
FUNCTION_NAME_PROMPT = " DECLARE FUNCTION name: "
FUNCTION_VALUE_PROMPT = " DECLARE FUNCTION value: "
FUNCTION_VARIABLE_PROMPT = " DECLARE FUNCTION variable: "
VECTOR_ELEMENT_PROMPT = " VECTOR element: "
MATRIX_ELEMENT_PROMPT = " MATRIX element: "
ENTER_VARIABLE_NAME = 'Enter name or type "default"'
ENTER_FUNCTION_NAME = "Enter name"
ENTER_DEFINITION = "Enter expression"
ENTER_FUNCTION_VARIABLE = "Enter variable or press ENTER"
ENTER_VECTOR_ELEMENT = "Enter vector element {number}"
ENTER_MATRIX_ELEMENT = "Enter matrix element ({row},{column})"

#: Default for a matrix element, so entering a sparse matrix is mostly pressing Enter.
#: Vector elements have no default, as in Derive.
MATRIX_ZERO = "0"

# The two Manage commands that read a line. Annotate starts with the entry's current
# annotation (`User`, or a command's `Simp(#3)`), and Ordering with the current order
# list, both selected so typing replaces them. Derive overwrites instead (typing `w`
# over `x y z` gives `w y z`), but every prefilled line here starts selected.
ANNOTATION_PROMPT = " ANNOTATION: "
ORDER_PROMPT = " MANAGE ORDER variables: "
ENTER_ANNOTATION = "Enter annotation"
ENTER_ORDER = "Enter variables in desired order"

# Manage Substitute reads the expression, then one line per value. A variable's line
# starts with its own name, so Enter leaves it unchanged; a subexpression's line starts
# empty, with the message line saying what is being replaced.
SUBSTITUTE_PROMPT = " MANAGE SUBSTITUTE expression: "
SUBSTITUTE_VALUE_PROMPT = " MANAGE SUBSTITUTE value: "
ENTER_REPLACEMENT = "Enter replacement for {name}"
SUBEXPRESSION = "subexpression"

# Prompts for the commands that take a file name. Instead of Derive's F1 directory
# listing, Tab completes on the line.
LOAD_PROMPT = " TRANSFER LOAD DERIVE file: "
LOAD_STATE_PROMPT = " TRANSFER LOAD STATE file: "
LOAD_DATA_PROMPT = " TRANSFER LOAD DATA file: "
LOAD_UTILITY_PROMPT = " TRANSFER LOAD UTILITY file: "
MERGE_PROMPT = " TRANSFER MERGE file: "
SAVE_PROMPT = " TRANSFER SAVE DERIVE file: "
SAVE_SOURCE_PROMPT = " TRANSFER SAVE {word} file: "
SAVE_STATE_PROMPT = " TRANSFER SAVE STATE file: "
PRINT_PROMPT = " TRANSFER PRINT FILE file: "
#: Shown while the print dialog is open.
PRINTING = "Printing"
#: Shown by the Transfer Print commands with nothing to print. The second is for Range
#: Selected in a worksheet that isn't empty.
NOTHING_TO_PRINT = "Nothing to print: the worksheet is empty"
NOTHING_SELECTED_TO_PRINT = "Nothing to print: nothing is highlighted"
DEMO_PROMPT = " TRANSFER DEMO OTHER file: "
ENTER_FILE = "Enter filename (TAB completes, opens the list)"
#: Shown while a file dialog is open for a command that reads a file; see `Chooser`.
CHOOSING_FILE = "Choose the file in the dialog"
FILE_NOT_FOUND = "File not found"
CANNOT_READ = "Cannot read file"
CANNOT_WRITE = "Cannot write file"
#: Shown when blocks of a data file are not numbers. A math file or worksheet reports
#: what it could not take in its own words; see `LoadReport`.
UNREADABLE = "{count} expression{s} could not be read"
#: The same for a state file, whose lines are settings.
UNSET = "{count} setting{s} could not be read"
#: Default for the state file prompts before any state file has been used.
STATE_FILE = "rederive.ini"
#: Shown between demo steps. Esc is mentioned because a demo is the only thing that
#: keeps the screen on its own, and users should know how to leave it early.
PRESS_ANY_KEY = "Press any key to continue, END to run to the end, ESC to stop"

#: Shown while downloading one of Derive's demos. It uses the file name rather than
#: the menu word, since that's what the demo is called afterwards.
FETCHING = "Fetching {name} from the Internet Archive..."
#: Shown when the download fails after all sources are tried, with the error from the
#: primary source.
CANNOT_FETCH = "{name} could not be downloaded: {trouble}"
#: Shown when a demo is requested while another is still downloading. Two at once would
#: race for the same worksheet.
STILL_FETCHING = "{name} is still on its way; the next one can be asked for after"

#: The opening notice, shown until something else is drawn. Derive's included an
#: address, fax number and a copying warning; this keeps the name, description and
#: version, with the basics and the help hint at the bottom, spaced like Derive's title
#: page.
GREETING = (
    "R E D E R I V E",
    "A Mathematical Assistant",
    "",
    f"Version {__version__}",
)
#: The notice's footer lines. They give the basics, for users who don't know Derive:
#: its menu doesn't say that Enter starts a line (it invokes Author, the highlighted
#: word), or that an entered expression stays as typed until Simplify is asked for,
#: which is one word among twenty. Simplify shows how a command is given, by its letter;
#: the other commands worth trying first are spelled as the menu spells them, so their
#: capitals give the keys. The last line mentions the demos, which nothing else on
#: screen would.
GREETING_FOOTER = (
    "Press Enter to type an expression, S to Simplify (evaluate) it",
    "Also try approX, soLve and Plot",
    "",
    "H for help  \N{MIDDLE DOT}  T D for demos",
)


class FileNames(Suggester):
    """Suggests the first matching file name as a file prompt is typed.

    Textual shows the rest of the name dimmed after the cursor and accepts it on Right
    or End. This complements the list Tab opens. Only names that extend the line are
    suggested.

    Nothing is cached, since files come and go while the program runs.
    """

    def __init__(self, suffix: str | tuple[str, ...]) -> None:
        # Case-sensitive, since the filesystem distinguishes `Work.mth` from `work.mth`.
        super().__init__(use_cache=False, case_sensitive=True)
        self.suffix = suffix

    async def get_suggestion(self, value: str) -> str | None:
        found = worksheet.completions(value, self.suffix)
        return found[0] if found else None


def _shared_prefix(names: Sequence[str]) -> str:
    """The text Tab can fill in, even partway through a file name."""
    if not names:
        return ""
    # Every name between the two extremes shares their common prefix.
    first, last = min(names), max(names)
    for i, (a, b) in enumerate(zip(first, last)):
        if a != b:
            return first[:i]
    return first


def _parent(directory: str) -> str | None:
    """The prompt text for going up, keeping relative paths relative."""
    path = Path(directory)
    try:
        expanded = path.expanduser()
    except RuntimeError:
        return None
    absolute = worksheet.absolute(expanded)
    if absolute == absolute.parent:
        return None
    if not path.name or path.name == "..":
        return directory + "../"
    # Going above ~/ is the one step we can't spell relative to home.
    if path.parent == Path("."):
        path = expanded
    parent = path.parent
    if parent == Path("."):
        return ""
    return parent.as_posix().rstrip("/") + "/"


@dataclass
class NameList:
    """Completions of a name, with a reversible preview.

    A file prompt's parent row belongs to the menu only. Tab skips it both when
    completing a prefix and when cycling through the matches.
    """

    prefix: str
    matches: list[str]
    parent: str | None = None
    at: int | None = None
    #: The prompt to restore when the list closes.
    message: str = ENTER_FILE

    @property
    def first(self) -> int:
        """Row of the first ordinary name, after the optional parent."""
        return int(self.parent is not None)

    @property
    def count(self) -> int:
        return self.first + len(self.matches)

    @property
    def value(self) -> str:
        """What should be on the line, including any preview."""
        if self.at is None:
            return self.prefix
        if self.at < self.first:
            assert self.parent is not None
            return self.parent
        return self.matches[self.at - self.first]

    def step(self, by: int, *, tab: bool = False) -> None:
        """Arrows include the parent. From no selection, Up reaches it directly."""
        first = self.first if tab else 0
        count = self.count - first
        if not count:
            return
        if self.at is not None and self.at >= first:
            self.at = first + (self.at - first + by) % count
        elif by > 0:
            self.at = min(self.first, self.count - 1)
        else:
            self.at = 0 if self.first and not tab else self.count - 1


@dataclass(kw_only=True)
class AuthorNames(NameList):
    """A name between two pieces of the expression that completion leaves alone."""

    before: str
    after: str
    original: str

    @property
    def insertion(self) -> str:
        """Avoid a second opening parenthesis when editing a call."""
        if self.after.lstrip().startswith("("):
            return self.value.removesuffix("(")
        return self.value


@dataclass(frozen=True)
class Command:
    """What differs between Factor and Expand, which ask the same questions.

    `needs_amount` says whether to ask for the amount: Factor asks unless the
    expression is a number, and Expand asks for a quotient, root sum or
    complex logarithm.
    """

    #: The command word in prompts and in the amount menu title.
    word: str
    #: The command's name on the message line while running.
    running: str
    amounts: Menu
    needs_amount: Callable[[Session, str], bool]
    run: Callable[[Session, str, Amount, tuple[str, ...]], Awaitable[object]]


FACTOR = Command(
    "FACTOR",
    "Factoring",
    menus.AMOUNT,
    lambda session, request: not session.decomposes(request),
    lambda session, request, amount, variables: session.factor(
        request, amount, variables
    ),
)

EXPAND = Command(
    "EXPAND",
    "Expanding",
    menus.EXPAND_AMOUNT,
    lambda session, request: session.expansion_needs_amount(request),
    lambda session, request, amount, variables: session.expand(
        request, amount, variables
    ),
)


#: Menus that answer a command's question rather than listing commands.
AMOUNT_MENUS = (FACTOR.amounts, EXPAND.amounts)


def _text(values: Mapping[str, str | int], setting: str) -> str:
    """One answer from a Calculus dialog: an expression, or blank."""
    return str(values[setting]).strip()


def _filled(values: Mapping[str, str | int], *settings: str) -> str | None:
    """The first of `settings` left blank while another is filled in, or None.

    Paired limits must be both blank (indefinite) or both filled (definite). As in
    Derive, a half-filled pair is refused with the highlight on the empty field.
    """
    blank = [setting for setting in settings if not _text(values, setting)]
    return blank[0] if blank and len(blank) < len(settings) else None


def _needed(values: Mapping[str, str | int], *settings: str) -> str | None:
    """The first of the required `settings` left blank, or None."""
    return next((setting for setting in settings if not _text(values, setting)), None)


def _limits(values: Mapping[str, str | int], setting: str) -> tuple[str, ...]:
    """A pair of limits as arguments: both, or neither."""
    low, high = _text(values, f"{setting}Lower"), _text(values, f"{setting}Upper")
    return (low, high) if low and high else ()


@dataclass(frozen=True)
class Calculus:
    """What differs among the eight Calculus commands.

    All ask for an expression and a variable, then show their own `dialog`. Its answers
    become the arguments after the variable, in the head's order rather than the
    dialog's: `Taylor` asks for the degree first but writes the point first.

    None of them computes. Each appends `head(u, x, ...)` for a later Simplify, and
    `prefix` names it in the annotation, as in `Dif(#1,x)`.
    """

    word: str
    head: str
    prefix: str
    dialog: Dialog
    arguments: Callable[[Mapping[str, str | int]], tuple[str, ...]]
    refuses: Callable[[Mapping[str, str | int]], str | None] = lambda values: None


def _order(values: Mapping[str, str | int]) -> tuple[str, ...]:
    """The order of a derivative, omitted for a first derivative.

    Derive writes `DIF(u, x)` for a first derivative and `DIF(u, x, n)` otherwise. The
    text is compared rather than its value, so `2 - 1` is still written out.
    """
    order = _text(values, "DifferentiateOrder")
    return () if order == "1" else (order,)


def _index_range(values: Mapping[str, str | int], setting: str) -> tuple[str, ...]:
    """A `Vector` or `Table` index's start, end, and step, omitting a step of 1."""
    step = _text(values, f"{setting}Step")
    arguments = (_text(values, f"{setting}Start"), _text(values, f"{setting}End"))
    return arguments if step == "1" else (*arguments, step)


CALCULUS_COMMANDS: dict[str, Calculus] = {
    "Differentiate": Calculus(
        "DIFFERENTIATE",
        "DIF",
        "Dif",
        menus.DIFFERENTIATE,
        _order,
        lambda values: _needed(values, "DifferentiateOrder"),
    ),
    "Integrate": Calculus(
        "INTEGRATE",
        "INT",
        "Int",
        menus.INTEGRATE,
        partial(_limits, setting="Integrate"),
        lambda values: _filled(values, "IntegrateLower", "IntegrateUpper"),
    ),
    "Limit": Calculus(
        "LIMIT",
        "LIM",
        "Lim",
        menus.LIMIT,
        lambda values: (
            _text(values, "LimitPoint"),
            menus.DIRECTIONS[str(values["LimitDirection"])],
        ),
        lambda values: _needed(values, "LimitPoint"),
    ),
    "Product": Calculus(
        "PRODUCT",
        "PRODUCT",
        "Product",
        menus.PRODUCT,
        partial(_limits, setting="Product"),
        lambda values: _filled(values, "ProductLower", "ProductUpper"),
    ),
    "Sum": Calculus(
        "SUM",
        "SUM",
        "Sum",
        menus.SUM,
        partial(_limits, setting="Sum"),
        lambda values: _filled(values, "SumLower", "SumUpper"),
    ),
    "Taylor": Calculus(
        "TAYLOR",
        "TAYLOR",
        "Taylor",
        menus.TAYLOR,
        lambda values: (_text(values, "TaylorPoint"), _text(values, "TaylorDegree")),
        lambda values: _needed(values, "TaylorDegree", "TaylorPoint"),
    ),
    "Vector": Calculus(
        "VECTOR",
        "VECTOR",
        "Vector",
        menus.VECTOR,
        partial(_index_range, setting="Vector"),
        lambda values: _needed(values, "VectorEnd", "VectorStart", "VectorStep"),
    ),
    "tAble": Calculus(
        "TABLE",
        "TABLE",
        "Table",
        menus.TABLE,
        partial(_index_range, setting="Table"),
        lambda values: _needed(values, "TableEnd", "TableStart", "TableStep"),
    ),
}


#: A file dialog for a command that reads a file, as `RederiveApp.chooser`. It is
#: called with the extensions the command reads, a callback for the name of the file
#: picked, and one for a dismissed dialog, and returns whether a dialog opened; where
#: none did, the command asks for the name at its prompt. The name callback returns the
#: name the command reads the file by, which the chooser stores it under, or None if the
#: command no longer wants it. Either callback may be called from outside the app's loop.
Chooser = Callable[
    [tuple[str, ...], Callable[[str], str | None], Callable[[], None]], bool
]


@dataclass
class Helping:
    """The help dialog on screen, and what closing it returns to.

    `resume` and `message` record the screen's mode and message when help was opened.
    Help can be opened from a partly typed line, which must come back intact along with
    its message.
    """

    resume: str = MODE_MENU
    message: str = ENTER_OPTION


@dataclass
class Asking:
    """A Factor or Expand command in progress.

    It asks for an expression, then variables, then an amount, keeping the answers.
    """

    command: Command
    request: str = ""
    #: Variables not yet chosen, in the order offered.
    remaining: tuple[str, ...] = ()
    #: Variables chosen so far, in order; the first is the primary variable.
    chosen: tuple[str, ...] = ()


@dataclass
class Building:
    """A Build command in progress: the expression so far and its annotation.

    Each operator folds the expression so far into a new tree: `#1 + #2` becomes the
    sum, and a following `*` multiplies that sum by the next operand. `annotation` is
    built the same way from the operands' names, written flat as in Derive, so
    `#1+#2*#3` names `(#1 + #2)·#3`.

    `operator` is a binary operator awaiting its right operand, or None while the
    operator menu is shown.
    """

    node: Node | None = None
    annotation: str = ""
    operator: building.Operator | None = None


@dataclass
class Calculating:
    """A Calculus command in progress.

    Keeps the expression and variable from their lines; the rest is answered in the
    final dialog.
    """

    command: Calculus
    request: str = ""
    variable: str = ""


@dataclass
class Solving:
    """A soLve command in progress.

    It asks for an expression, then as many variables as it leaves undetermined, then,
    only in Approximate precision, a search interval. `wanted` is the number of
    variables still to ask for: one for an ambiguous scalar equation, and one per
    equation for an underdetermined system.
    """

    request: str = ""
    wanted: int = 0
    #: Variables not yet chosen, most significant first, the order defaults are
    #: offered in.
    remaining: tuple[str, ...] = ()
    #: Variables chosen so far, in order.
    chosen: tuple[str, ...] = ()


@dataclass
class Substituting:
    """A Manage Substitute command in progress.

    It asks for an expression, then for one value per variable, or for a single
    replacement of a highlighted subexpression. `part` says which.
    """

    request: str = ""
    part: bool = False
    #: Variables not yet answered, most significant first, as Derive asks them.
    remaining: tuple[str, ...] = ()
    #: Answers so far, one value per variable.
    values: tuple[tuple[str, str], ...] = ()


@dataclass
class Declaring:
    """A Declare Variable command in progress.

    It asks for a name, then a value or domain, then, for Integer and Real, an
    interval.
    """

    name: str
    #: The domain, once chosen from the menu.
    kind: str = ""


@dataclass
class Defining:
    """A Declare Function command in progress.

    It asks for a name and a definition. A blank definition declares an arbitrary
    function, whose variables are then asked for until a blank answer.
    """

    name: str
    variables: tuple[str, ...] = ()


@dataclass
class Entering:
    """A Declare Matrix or Declare vectoR command collecting its elements.

    A vector has `rows` set to None.
    """

    columns: int
    rows: int | None = None
    elements: tuple[str, ...] = ()

    @property
    def wanted(self) -> int:
        return self.columns * (self.rows or 1)

    @property
    def place(self) -> tuple[int, int]:
        """The row and column of the element being asked for, counting from 1."""
        entered = len(self.elements)
        return entered // self.columns + 1, entered % self.columns + 1

    @property
    def grid(self) -> list[tuple[str, ...]]:
        """The elements grouped into rows."""
        return [
            self.elements[start : start + self.columns]
            for start in range(0, len(self.elements), self.columns)
        ]


#: What navigation keys do in an Options dialog's number field.
CURSOR_MOVES = {
    "left": "back",
    "right": "forward",
    "first_sibling": "start",
    "last_sibling": "end",
}

#: Movements that navigate the history, even on a prompt line or a dialog whose fields
#: name expressions. Other movements move the cursor of whatever is shown.
ENTRY_MOVES = ("up", "down", "page_up", "page_down", "first_entry", "last_entry")
#: The entry moves whose keys move along the Author line's text once it has several
#: rows. Paging stays with the highlight, since the line is at most a few rows.
TEXT_MOVES = ("up", "down", "first_entry", "last_entry")

#: Movements that depend on the pane height.
PAGE_MOVES = ("page_up", "page_down")

#: Keys shared between the completion list, the line and the history.
LIST_MOVES = {"up": "up", "down": "down", "pageup": "page_up", "pagedown": "page_down"}


def _takes_anything(values: dict[str, str | int]) -> str | None:
    """A refusal check that accepts everything, for dialogs without validation."""
    return None


def _pane_of(widget: Widget | None) -> WorkArea | None:
    """The work area that is or contains `widget`, or None.

    A pane paints into a child widget, so clicks land on the child and must be mapped
    to the pane.
    """
    if widget is None:
        return None
    for node in widget.ancestors_with_self:
        if isinstance(node, WorkArea):
            return node
    return None


def _variables_wanted(equations: int, variables: int) -> int:
    """How many variables soLve asks for.

    A scalar expression (`equations` is 0) asks once, unless it has exactly one
    variable. A system asks once per equation, but only if there are more variables
    than equations; otherwise there is nothing to choose.
    """
    if not equations:
        return 0 if variables == 1 else 1
    return equations if variables > equations else 0


@dataclass(frozen=True)
class Outcome:
    """The result of a session command, whichever task it ran on.

    Every outcome is captured here rather than raised, because the task that ran the
    command isn't the one that reports it, and a computation killed mid-way has no
    return path of its own.
    """

    value: object = None
    error: Exception | None = None
    seconds: float = 0.0
    notice: str | None = None
    """What the command had to say beyond its answer (see `Session.notice`)."""


async def _ran(run: Callable[[], Awaitable[object]]) -> Outcome:
    """Await a session command and time it, however it ends.

    All exceptions are caught: a refusal, a dead engine worker, or a bug should be
    reported on the message line rather than crash the app.
    """
    started = time.monotonic()
    try:
        return Outcome(await run(), None, time.monotonic() - started)
    except Exception as error:
        return Outcome(None, error, time.monotonic() - started)


def _elapsed(seconds: float) -> str:
    """A duration, with precision appropriate to its size.

    `3.1s` under ten seconds, then `42s`, `10m 8s` or `2h 10m 8s`.
    """
    tenths = f"{seconds:.1f}"
    return f"{tenths}s" if float(tenths) < 10 else _whole(seconds)


def _whole(seconds: float) -> str:
    """A duration in whole seconds: `3s`, `42s`, `10m 8s` or `2h 10m 8s`.

    Used by the running clock, where tenths would be stale as soon as shown.
    """
    minutes, second = divmod(round(seconds), 60)
    if not minutes:
        return f"{second}s"
    hours, minute = divmod(minutes, 60)
    return f"{minute}m {second}s" if not hours else f"{hours}h {minute}m {second}s"


def _plot_reason(error: Exception) -> str:
    """The message for a failed Plot command, after the `Plot: ` prefix.

    Expected failures carry a readable message. Anything else is a bug, for which the
    exception type name is better than nothing.
    """
    return str(error) or type(error).__name__


def _appending(kept: list[tuple[str, bytes]]) -> Callable[[str, bytes], None]:
    """A callback for a download to store extra files it received.

    It runs on the download thread, so it only appends to a list that the event loop
    processes later.
    """
    return lambda file, data: kept.append((file, data))


def _reported(outcome: Outcome) -> str:
    """The message line text for a finished command."""
    error = outcome.error
    if error is None and outcome.notice:
        return outcome.notice
    if error is None:
        return COMPUTE_TIME.format(elapsed=_elapsed(outcome.seconds))
    if isinstance(error, EngineAborted):
        return ABORTED.format(elapsed=_elapsed(outcome.seconds))
    return str(error)


class RederiveApp(App[None]):
    """A single full-screen Algebra pane."""

    CSS_PATH = "rederive.tcss"
    TITLE = "Rederive"
    AUTO_FOCUS = None
    # The screen belongs entirely to the pane.
    ENABLE_COMMAND_PALETTE = False
    # Leave screen text selection to the terminal; see "mouse routing".
    ALLOW_SELECT = False
    BINDINGS = [
        Binding("tab", "menu_next", "Next option", priority=True, show=False),
        Binding("space", "menu_space", "Next option", priority=True, show=False),
        Binding(
            "shift+tab", "menu_previous", "Previous option", priority=True, show=False
        ),
        Binding("backspace", "menu_erase", "Previous option", priority=True, show=False),
        Binding("delete", "menu_delete", "Delete", priority=True, show=False),
        Binding("enter", "menu_invoke", "Invoke option", priority=True, show=False),
        # Terminals without the extended keyboard protocol send Ctrl-Enter as Ctrl-J.
        Binding(
            "ctrl+j",
            "enter_and_simplify",
            "Enter and simplify",
            priority=True,
            show=False,
        ),
        Binding(
            "ctrl+enter",
            "enter_and_simplify",
            "Enter and simplify",
            priority=True,
            show=False,
        ),
        # Ctrl-C copies the highlighted expression and Ctrl-V pastes the clipboard onto
        # the line, to build new expressions from existing ones. The arrows still move
        # the highlight while a line is up, so you can move, copy, and paste.
        Binding("ctrl+c", "copy_highlighted", "Copy", priority=True, show=False),
        Binding("ctrl+v", "paste_clipboard", "Paste", priority=True, show=False),
        # Ctrl-X cuts the selection on the line. It is bound at the app level because
        # the line's own binding would also cut a label offered by a command.
        Binding("ctrl+x", "cut_selected", "Cut", priority=True, show=False),
        # Ctrl-Z and Ctrl-Y undo and redo commands at the command menu. On a line,
        # `check_action` leaves Ctrl-Y to the line, which yanks.
        Binding("ctrl+z", "undo", "Undo", priority=True, show=False),
        Binding("ctrl+y", "redo", "Redo", priority=True, show=False),
        # Derive's equivalents, kept for users following the manual: F3 inserts the
        # highlighted expression onto the line, and F4 inserts it in parentheses. Help
        # documents copy and paste instead.
        Binding("f3", "insert_highlighted(0)", "Insert", priority=True, show=False),
        Binding("f4", "insert_highlighted(1)", "Insert ()", priority=True, show=False),
        # F1 steps to the next window, and Ctrl-F2 to the next overlay. They only apply
        # at the command menu, since on input lines Derive uses F1 for help.
        Binding("f1", "window_step(1)", "Next window", priority=True, show=False),
        Binding(
            "shift+f1", "window_step(-1)", "Previous window", priority=True, show=False
        ),
        # On an input line F1 is help instead; `check_action` picks the binding.
        Binding("f1", "help", "Help", priority=True, show=False),
        # F2 edits the highlighted expression or text in place, as in Derive 6 for
        # Windows.
        Binding("f2", "edit", "Edit", priority=True, show=False),
        # On the Author line, Ctrl-L switches between typing an expression and text.
        Binding("ctrl+l", "toggle_text", "Text", priority=True, show=False),
        Binding("ctrl+f2", "window_flip(1)", "Next overlay", priority=True, show=False),
        Binding(
            "ctrl+shift+f2",
            "window_flip(-1)",
            "Previous overlay",
            priority=True,
            show=False,
        ),
        # F6 toggles whether left/right keys go to the line or the highlight; Ins
        # toggles insert/overwrite. Derive also used Ctrl-V for Ins, but here it pastes.
        Binding("f6", "toggle_arrow_mode", "Arrow keys", priority=True, show=False),
        Binding("insert", "toggle_inserting", "Insert mode", priority=True, show=False),
        *[
            Binding(
                f"alt+{key}",
                f"insert_glyph({key!r})",
                "Glyph",
                priority=True,
                show=False,
            )
            for key in ALT_GLYPHS
        ],
        Binding("escape", "menu_escape", "Go back", priority=True, show=False),
        Binding("up", "nav('up')", "Up", priority=True, show=False),
        Binding("down", "nav('down')", "Down", priority=True, show=False),
        # The same on a line, where Up and Down may move along the Author line's rows.
        # Alt is for a Mac, where Ctrl-Up and Ctrl-Down are Mission Control's.
        *[
            Binding(f"{modifier}+{key}", f"walk({key!r})", key, priority=True, show=False)
            for modifier in ("ctrl", "alt")
            for key in ("up", "down")
        ],
        Binding("left", "nav('left')", "Left", priority=True, show=False),
        Binding("right", "nav('right')", "Right", priority=True, show=False),
        Binding("home", "nav('first_sibling')", "Home", priority=True, show=False),
        Binding("end", "nav('last_sibling')", "End", priority=True, show=False),
        Binding("pageup", "nav('page_up')", "Page up", priority=True, show=False),
        Binding("pagedown", "nav('page_down')", "Page down", priority=True, show=False),
        Binding("ctrl+home", "nav('first_entry')", "Top", priority=True, show=False),
        Binding("ctrl+end", "nav('last_entry')", "Bottom", priority=True, show=False),
        # At the command menu, Shift with the keys that move between expressions
        # highlights every expression it passes, and Ctrl-A all of them. Elsewhere they
        # belong to the line, which selects text with them.
        *[
            Binding(key, f"extend({movement!r})", key, priority=True, show=False)
            for key, movement in (
                ("shift+up", "up"),
                ("shift+down", "down"),
                ("shift+pageup", "page_up"),
                ("shift+pagedown", "page_down"),
                ("shift+home", "first_entry"),
                ("shift+end", "last_entry"),
                ("ctrl+shift+home", "first_entry"),
                ("ctrl+shift+end", "last_entry"),
            )
        ],
        Binding("ctrl+a", "select_all", "Select all", priority=True, show=False),
        # Derive's alternative keys for the same two commands.
        Binding("ctrl+pageup", "nav('first_entry')", "Top", priority=True, show=False),
        Binding(
            "ctrl+pagedown", "nav('last_entry')", "Bottom", priority=True, show=False
        ),
        # Ctrl-Right and Ctrl-Left scroll a render that is too wide for the pane. They
        # don't move the selection, so they aren't `nav`.
        Binding("ctrl+right", "scroll_work(1)", "Right", priority=True, show=False),
        Binding("ctrl+left", "scroll_work(-1)", "Left", priority=True, show=False),
        # At the command menu, where they don't move the highlight, Ctrl-Up and
        # Ctrl-Down scroll a history too tall for the pane, Alt again for a Mac.
        *[
            Binding(
                f"{modifier}+{key}",
                f"scroll_work_along({step})",
                key,
                priority=True,
                show=False,
            )
            for modifier in ("ctrl", "alt")
            for key, step in (("up", -1), ("down", 1))
        ],
        # Alternatives for terminals where those Ctrl keys don't arrive. Being
        # characters, they only scroll when no line is being typed.
        Binding(">", "scroll_work_typed(1)", "Right", priority=True, show=False),
        Binding("<", "scroll_work_typed(-1)", "Left", priority=True, show=False),
    ]

    def __init__(
        self,
        session: Session | None = None,
        settings: Settings | None = None,
        demo: Path | None = None,
        opening: str = "",
        plotter: Any = None,
    ) -> None:
        """`demo` and `opening` come from the command line.

        The demo, if any, starts once the screen is up. `opening` is a message from
        loading the other files (such as a count of unparsable lines), shown instead
        of the usual prompt.

        `plotter` receives plot requests, defaulting to the standard plot host. Callers
        that draw plot windows differently (a browser, a test) pass their own.
        """
        # Set up before the base class, which reads the CSS variables on init. A session
        # brings its own settings, since there is only one store.
        if settings is None:
            settings = session.settings if session is not None else Settings()
        self.settings = settings
        self.palette = Palette(self.settings)
        super().__init__()
        #: All windows. `session` is the active one, which all commands here act on.
        self.windows = Windows(session if session is not None else Session(self.settings))
        #: Each window's work area, created with the window and kept for reuse after it
        #: closes. The mapping must be stable, since a pane's scroll belongs to its
        #: window.
        self.panes: dict[Window, WorkArea] = {}
        self.spare: list[WorkArea] = []
        #: The initial worksheet, and whether the opening notice is still shown. As in
        #: Derive, the notice is replaced by whatever draws the work area next (an
        #: expression, a window command, a Clear) and never returns, while menus,
        #: dialogs and help leave it in place. See `_opening_screen`.
        self.opening_session = self.windows.session
        self.greeting = True
        #: The plot windows, in a child process started on the first plot. Constructing
        #: this is cheap and doesn't import Qt or numpy, keeping them (like sympy) out
        #: of the app process. Callers may pass another implementation; the calls
        #: below are its whole interface.
        self.plots = PlotProxy() if plotter is None else plotter
        #: The event loop's thread (the app is run on the thread that creates it), used
        #: to tell whether an event must be passed to the loop thread.
        self._on_loop = threading.get_ident()
        #: The last text a running program showed, while it runs (see `_progressed`).
        self.progress: str | None = None
        runner = self.windows.session.runner
        if hasattr(runner, "progress"):
            runner.progress = self._progressed
        self.plots.events = self._plot_reported
        self.plots.prefer(preferences(self.settings))
        self.settings.watch(self._settings_changed)
        self.mode = MODE_MENU
        #: The command menu, plus any submenus or dialogs stacked on it.
        self.stack: list[MenuCursor | DialogEditor] = [MenuCursor(ALGEBRA)]
        self.message = opening or ENTER_OPTION
        #: The demo named on the command line, until started.
        self.opening_demo = demo
        #: The action for the file named on the prompt line.
        self.file_command: Callable[[str], None] | None = None
        #: That command's file extensions, used for completion.
        self.file_suffix: str | tuple[str, ...] = worksheet.SUFFIX
        self.browser: NameList | None = None
        #: The handler for the values of a dialog that doesn't store them.
        self.answer: Callable[[dict[str, str | int]], None] | None = None
        #: Returns the first field of that dialog the command refuses, if any.
        self.refuses: Callable[[dict[str, str | int]], str | None] = _takes_anything
        #: The label range the next save writes, if one was asked for.
        self.block: tuple[int | None, int | None] = (None, None)
        #: Every window's commands as steps for Ctrl-Z to undo, in the order they ran.
        self.history = History()
        #: State of the Factor or Expand command in progress, if any.
        self.asking: Asking | None = None
        #: State of the Build in progress, if any.
        self.building: Building | None = None
        #: State of the Calculus command in progress, if any.
        self.calculating: Calculating | None = None
        #: State of the soLve command in progress, if any.
        self.solving: Solving | None = None
        #: State of the Manage Substitute in progress, if any.
        self.substituting: Substituting | None = None
        #: State of the multi-question Declare commands in progress, if any.
        self.declaring: Declaring | None = None
        self.defining: Defining | None = None
        self.entering: Entering | None = None
        #: The entry `Manage Annotate` is annotating, once chosen.
        self.annotating: int | None = None
        #: What the edit line is editing, an expression or a text, while it is up.
        self.editing: sessions.Editing | sessions.EditingText | None = None
        #: The popup menu a right-click opened, while it is up.
        self.popup: Popup | None = None
        #: The defaults for the next Declare Matrix and Declare vectoR: the last size
        #: entered. As in Derive, matrices start at three by three and vectors with no
        #: default.
        self.matrix_size = (3, 3)
        self.dimension: int | str = ""
        #: Whether the left/right keys go to the line rather than the highlight. Reset
        #: from `ArrowKeyMode` whenever a line is shown, and toggled by F6.
        self.line_edit = True
        #: Insert mode, as opposed to Derive's overwrite mode. Unlike the arrow key mode,
        #: it isn't reset per command.
        self.inserting = True
        #: The line text and selection a command prefilled. Once the line differs, it
        #: belongs to the user, and copy and cut act on its selection.
        self.offering: tuple[str, Selection] | None = None
        #: The action for Y while a command asks a yes/no question.
        self.confirm: Callable[[], None] | None = None
        #: Whether that question was asked over a dialog, which the answer must close.
        self.confirmed_over = False
        #: The mode and message of the line that question was asked over, if it was,
        #: which the answer returns to.
        self.confirmed_on: tuple[str, str] | None = None
        #: The dialog `_ask` last showed, so a command can redisplay it with its answer.
        self.asked: Dialog | None = None
        #: The history when Ctrl-Enter was pressed, or None. Entries the command adds
        #: after it are simplified when the command is done.
        self.simplifying: tuple[sessions.Item, ...] | None = None
        #: The help on screen, or None.
        self.helping: Helping | None = None
        #: Where Help opens: the page last read, or the first page.
        self.help_place: helps.Place | HelpView = helps.Place(helps.START)
        #: The current demo, running or paused.
        self.demo: Demonstration | None = None
        #: The worksheet the current demo runs in, where a catalogue demo resumes.
        self.demo_session: Session | None = None
        #: The plot window a gallery opened of each kind, which its later steps of that
        #: kind are drawn in.
        self.demo_windows: dict[plots.WindowKind, int] = {}
        #: The last step a gallery drew of each kind that cleared its window, which a
        #: step drawn over the picture draws again where that window has been closed.
        self.demo_ground: dict[plots.WindowKind, plots.Add] = {}
        #: The menu and the index of the word under the pointer whose message the
        #: message line says, or None; see `_say_pointed`.
        self.pointed: tuple[Menu, int] | None = None
        #: The demo being downloaded, or None. Only one at a time, since two would race
        #: for the same worksheet.
        self.fetching: str | None = None
        #: Fetches one of Derive's demos. Uses sockets by default; in a browser tab,
        #: `rederive.web.demos` replaces it with a browser-based fetch.
        self.fetcher: Callable[[catalogue.Demo], Awaitable[bytes]] = self._downloaded
        #: Opens a file dialog for a command that reads a file, or None where the name
        #: prompt is the only way to name one. In a browser tab, which can't name a file
        #: on disk, only have one picked, `rederive.web.files` supplies it; see
        #: `Chooser`.
        self.chooser: Chooser | None = None
        #: The command whose file dialog is open, as `_ask_name` partially applied,
        #: or None.
        self.choosing: Callable[[str], None] | None = None
        #: Told the files a `LOAD` could not find, once the command that looked for them
        #: is done. The message line names them everywhere; a browser tab also says how
        #: to supply them.
        self.unfound: Callable[[list[str]], None] | None = None
        #: What `at_menu` was asked to run while a computation was being aborted, run
        #: once the abort is in, with what to tell if it never runs, or None.
        self.returning: (
            tuple[Callable[[], None], Callable[[], None] | None] | None
        ) = None
        #: Whether a plot window closed while a demo was waiting. Closing a window
        #: returns focus here, and the closing click arrives along with it.
        self.closed_window = False
        #: The name of the running computation for the message line, or None.
        self.computing: str | None = None
        #: When it started, and the timer that updates the elapsed time.
        self.started = 0.0
        self.ticker: Any = None
        #: The mode to return to when it finishes: the one it was dispatched from, so a
        #: refused line finds its prompt still up.
        self.resumed = MODE_MENU
        #: The state file last read or written, offered by both state commands.
        self.state_file = STATE_FILE
        #: The state files that are this run's own, which Save State replaces without
        #: asking: those the State commands read or wrote, and the one a browser tab
        #: keeps the settings in (see `rederive.web.files`). Settings are shared by the
        #: windows, so these belong to the app rather than to a session. The name
        #: `state_file` starts as isn't one until something reads or writes it.
        self.state_files: set[Path] = set()
        #: Each amount menu's cursor, kept across invocations since Derive opens it on
        #: the last choice.
        self.amounts = {
            amounts: MenuCursor(amounts, amounts.words.index("Rational"))
            for amounts in AMOUNT_MENUS
        }
        # Commands not listed here are present and navigable but inert.
        self.commands: dict[tuple[Menu, str], Callable[[], None]] = {
            (ALGEBRA, "Author"): self._command_author,
            (ALGEBRA, "Build"): self._command_build,
            (ALGEBRA, "Expand"): lambda: self._command_asking(EXPAND),
            (ALGEBRA, "Help"): self._command_help,
            (ALGEBRA, "Factor"): lambda: self._command_asking(FACTOR),
            (ALGEBRA, "Jump"): self._command_jump,
            (ALGEBRA, "Quit"): self._command_quit,
            (ALGEBRA, "Remove"): self._command_remove,
            (ALGEBRA, "Simplify"): self._command_simplify,
            (ALGEBRA, "soLve"): self._command_solve,
            (ALGEBRA, "Unremove"): self._command_unremove,
            (ALGEBRA, "moVe"): self._command_move,
            (ALGEBRA, "approX"): self._command_approx,
            (menus.OPTIONS, "Defaults"): self._command_defaults,
            (menus.MANAGE, "Annotate"): self._command_annotate,
            (menus.MANAGE, "Ordering"): self._command_ordering,
            (menus.MANAGE, "Renumber"): self._command_renumber,
            (menus.MANAGE, "Substitute"): self._command_substitute,
            (menus.DECLARE, "Function"): self._command_declare_function,
            (menus.DECLARE, "Variable"): self._command_declare_variable,
            (menus.DECLARE, "Matrix"): self._command_declare_matrix,
            (menus.DECLARE, "vectoR"): self._command_declare_vector,
            (menus.TRANSFER_DEMO, menus.DEMO_FILE): self._command_demo,
            (menus.TRANSFER, "Merge"): self._command_merge,
            (menus.TRANSFER_PRINT, "preView"): partial(self._command_printer, True),
            (menus.TRANSFER_PRINT, "Printer"): partial(self._command_printer, False),
            (menus.TRANSFER_PRINT, "File"): self._command_print,
            (menus.TRANSFER_CLEAR, "All"): self._command_clear_all,
            (menus.TRANSFER_CLEAR, "Expressions"): self._command_clear_expressions,
            (menus.TRANSFER_CLEAR, "Functions"): self._command_clear_functions,
            (menus.TRANSFER_CLEAR, "Hidden"): self._command_clear_hidden,
            (menus.TRANSFER_CLEAR, "Variables"): self._command_clear_variables,
            (menus.TRANSFER_LOAD, "Derive"): self._command_load,
            (menus.TRANSFER_LOAD, "State"): self._command_load_state,
            (menus.TRANSFER_LOAD, "daTa"): self._command_load_data,
            (menus.TRANSFER_LOAD, "Utility"): self._command_load_utility,
            (menus.TRANSFER_SAVE, "Derive"): self._command_save,
            (menus.TRANSFER_SAVE, "Markdown"): self._command_save_markdown,
            (menus.TRANSFER_SAVE, "State"): self._command_save_state,
            (menus.PLOT, "Plot"): self._command_plot,
            (menus.PLOT, "2D"): partial(self._command_open, plots.WindowKind.TWO_D),
            (menus.PLOT, "3D"): partial(self._command_open, plots.WindowKind.THREE_D),
            (menus.WINDOW, "Close"): self._command_window_close,
            (menus.WINDOW, "Flip"): self._command_window_flip,
            (menus.WINDOW, "Goto"): self._command_window_goto,
            (menus.WINDOW, "Next"): partial(self._command_window_step, 1),
            (menus.WINDOW, "Open"): self._command_window_open,
            (menus.WINDOW, "Previous"): partial(self._command_window_step, -1),
            (menus.WINDOW_SPLIT, "Horizontal"): partial(
                self._command_window_split, False
            ),
            (menus.WINDOW_SPLIT, "Vertical"): partial(self._command_window_split, True),
        }
        # The Calculus commands share one implementation, parametrized by `Calculus`.
        for word, calculus in CALCULUS_COMMANDS.items():
            self.commands[(menus.CALCULUS, word)] = partial(
                self._command_calculus, calculus
            )
        # Likewise the language saves, parametrized by language.
        for language in LANGUAGES:
            self.commands[(menus.TRANSFER_SAVE, language.word)] = partial(
                self._command_save_source, language
            )
        # Likewise the demos, parametrized by the catalogue entry.
        for demonstration in catalogue.DEMOS:
            listed = menus.DEMO_MENUS[demonstration.group]
            self.commands[(listed, demonstration.word)] = partial(
                self._command_demonstration, demonstration
            )

    # -- composition -------------------------------------------------------

    def get_css_variables(self) -> dict[str, str]:
        return {**super().get_css_variables(), **self.palette.css_variables()}

    def get_driver_class(self) -> Any:
        """Textual's driver, replaced by one that reads the keyboard more fully.

        Textual's Linux/macOS driver is replaced by its subclass, which also handles
        terminal hangup, and its Windows driver by one that reads console input records,
        which report Shift-Enter. A driver named in the environment is left alone. The
        drivers are imported here because each imports a module that fails on the other
        platforms.
        """
        chosen = super().get_driver_class()
        if sys.platform == "win32":
            from textual.drivers.windows_driver import WindowsDriver

            from rederive.ui.windriver import ConsoleDriver

            return ConsoleDriver if chosen is WindowsDriver else chosen
        from textual.drivers.linux_driver import LinuxDriver

        from rederive.ui.driver import TerminalDriver

        return TerminalDriver if chosen is LinuxDriver else chosen

    @property
    def session(self) -> Session:
        """The active window's worksheet, which commands act on."""
        return self.windows.session

    @property
    def work_area(self) -> WorkArea:
        """The active window's pane."""
        return self.panes[self.windows.active]

    def compose(self) -> ComposeResult:
        yield Panes(Frame(id="frame"), id="panes")
        # Between the work area, whose rows it borrows, and the input line it belongs to.
        yield CompletionList(id="completions")
        yield MenuRule(id="rule")
        yield MenuBand(id="menu")
        yield FieldBand(id="fields")
        # The two line widgets share the kill ring, so text killed on one can be yanked
        # into the other.
        kills: list[str] = []
        yield Horizontal(
            Static(AUTHOR_PROMPT, id="prompt-label"),
            # The prompt chooses its own selection: the label number without the `#`.
            PromptLine(kills, id="prompt-input", select_on_focus=False),
            AuthorText(
                kills,
                self._unfinished,
                self._author_room,
                self._author_key,
                id="prompt-text",
            ),
            id="prompt-band",
        )
        yield MessageLine(id="message")
        yield PopupMenu(id="popup")
        yield StatusLine(id="status")

    def on_unmount(self) -> None:
        """Shut down the plot host on exit.

        The host is a daemon child and would exit anyway, but this closes its windows
        cleanly.
        """
        self.plots.shutdown()

    def on_mount(self) -> None:
        self.query_one("#prompt-band").display = False
        self.query_one("#prompt-text").display = False
        self.query_one("#fields").display = False
        self.query_one("#completions").display = False
        self.query_one("#popup").display = False
        self.refresh_screen()
        # Start the demo after the first render, so its first step has a screen.
        if self.opening_demo is not None:
            demo, self.opening_demo = self.opening_demo, None
            self._demo(str(demo))

    def on_resize(self) -> None:
        """Size the Author line again, whose limit for text follows the screen's height,
        once the screen has its new size."""
        self.call_after_refresh(self.query_one(AuthorText).fit)

    # -- top of the stack --------------------------------------------------

    @property
    def top(self) -> MenuCursor | DialogEditor:
        return self.stack[-1]

    @property
    def editor(self) -> DialogEditor | None:
        """The Options dialog on screen, if any."""
        return self.top if isinstance(self.top, DialogEditor) else None

    # -- rendering ---------------------------------------------------------

    def place_windows(self) -> None:
        """Give every window a pane, position it, and paint it.

        Panes are created on demand and kept for reuse when a window closes.

        As in Derive, every window shows its own highlight, active or not; the active
        window is marked by its number in the frame.

        A resize can arrive while a command is computing and owns the worksheet. Then
        the panes are only repositioned, not repainted.
        """
        panes = self.query_one(Panes)
        height, width = panes.size.height, panes.size.width
        areas = self.windows.areas(height, width)
        framed = self.windows.framed
        painting = self.mode != MODE_COMPUTE
        if painting and not self._opening_screen():
            self.greeting = False
        for window in self.windows.windows:
            pane = self.panes.get(window)
            if pane is None:
                pane = self.spare.pop() if self.spare else WorkArea(classes="work")
                pane.reset()
                self.panes[window] = pane
                if pane.parent is None:
                    panes.mount(pane)
            pane.display = True
            rect = windows.interior(areas[window], framed)
            pane.styles.offset = (rect.left, rect.top)
            pane.styles.width = rect.width
            pane.styles.height = rect.height
            if not painting:
                continue
            if self.greeting:
                # There is only one window while the notice is shown.
                pane.show_greeting(
                    GREETING, GREETING_FOOTER, rect.height, rect.width
                )
            else:
                session = window.session
                pane.show(
                    session.entries,
                    session.selected,
                    session.selection_rect(),
                    rect.width,
                    self._edited_in(session),
                    rect.height,
                    session.extra,
                )
        for window in [window for window in self.panes if window not in areas]:
            spare = self.panes.pop(window)
            spare.display = False
            self.spare.append(spare)
        self.query_one(Frame).refresh()
        self.query_one(MenuRule).refresh()

    def _unfinished(self, text: str) -> bool:
        """Whether `text` on the Author line is an expression still to be continued, as
        the line editing an expression reads it if one is up."""
        editing = self.editing
        return self.session.unfinished(
            text, editing if isinstance(editing, sessions.Editing) else None
        )

    def _author_room(self) -> int:
        """The columns the Author line takes: the screen's, less its prompt's."""
        label = self.query_one("#prompt-label", Static).content
        return max(1, self.size.width - cell_len(str(label)))

    def _edited_in(self, session: Session) -> tuple[int, sessions.Rect | None] | None:
        """Where what is being edited is drawn in `session`, if it is there."""
        if self.editing is None or session is not self.session:
            return None
        return session.edit_rect(self.editing)

    def _opening_screen(self) -> bool:
        """Whether the screen is still as the program started, for the opening notice.

        True if there is one session, the initial one, and it is empty. Everything that
        replaces the notice (an expression, a split or overlay) breaks one of these,
        except the Clear commands, which clear the notice themselves. Help is a dialog
        over the screen, so the notice is still there when it closes.
        """
        sessions = self.windows.sessions()
        return (
            len(sessions) == 1
            and sessions[0] is self.opening_session
            and not sessions[0].entries
        )

    def refresh_screen(self) -> None:
        """Push the whole model state at the widgets."""
        self.place_windows()
        editor = self.editor
        self.query_one("#menu").display = (
            editor is None
            and self.mode not in PROMPT_MODES
            and self.confirmed_on is None
        )
        self.query_one("#fields").display = editor is not None
        if editor is not None:
            self.query_one(FieldBand).show(editor)
            # Unless a yes/no question is asked over the dialog, which takes the message
            # line.
            if self.mode != MODE_CONFIRM:
                self.message = editor.message
        elif self.mode == MODE_DEMO:
            # A demo shows the comment for the step just run in place of the menu.
            self.query_one(MenuBand).say(self._demo_comment())
        else:
            cursor = self.top
            assert isinstance(cursor, MenuCursor)
            # A yes/no question removes the menu highlight.
            highlighted = None if self.mode == MODE_CONFIRM else cursor.index
            # Update the pointer mark too, since whether words respond to clicks depends
            # on the mode, which may have just changed. The app tracks the pointer
            # position, since a stationary mouse sends no events.
            self._point(self.mouse_position)
            self.query_one(MenuBand).show(cursor.menu, highlighted)
            self._say_pointed(self.mouse_position)
        self.query_one(MessageLine).show(self.message)
        popup = self.query_one(PopupMenu)
        popup.display = self.popup is not None
        if self.popup is not None:
            popup.show(self.popup)
        # The highlighted entry's annotation, and the name (not path) of the file the
        # session last read or wrote; the file prompt offers the full path.
        entry = self.session.selected_item
        file = self.session.file
        self.query_one(StatusLine).show(
            PROSE if isinstance(entry, sessions.Note)
            else "" if entry is None else entry.annotation,
            "" if file is None else file.name,
            self._flags(),
            f"{self.TITLE} {self.windows.kind}",
        )
        # A command is done once the screen is drawn outside a computation, which may
        # perform several `LOAD`s between the redraws it makes while it runs.
        if self.mode != MODE_COMPUTE:
            unfound = self.session.take_unfound()
            if unfound and self.unfound is not None:
                self.unfound(unfound)

    def _flags(self) -> str:
        """The mode indicators for the status line, where Derive shows them.

        Both only apply while a line is being typed. `Ovr` marks overwrite mode (Derive
        marked insert instead, but insert is the default here). `Lin` marks that the
        left/right keys go to the line, shown only on expression lines where they could
        go to the highlight.
        """
        if self.mode not in PROMPT_MODES:
            return ""
        words = [] if self.inserting else ["Ovr"]
        if self.line_edit and self.mode in EXPRESSION_LINES:
            words.append("Lin")
        return " ".join(words)

    def _show_flags(self) -> None:
        """Update the mode indicators without refreshing the rest of the screen."""
        self.query_one(StatusLine).indicate(self._flags())

    def _set_message(self, message: str) -> None:
        self.message = message
        self.query_one(MessageLine).show(message)

    def _settings_changed(self, changed: frozenset[str]) -> None:
        """React to settings changes that affect the screen or the plot host.

        A color change repaints everything. Display settings don't, since as in Derive
        an entry keeps the render it was authored with.

        Plot preferences go to the proxy, which forwards them with the next request,
        since the host may not be running. This covers both a loaded state file and a
        change reported by the host.
        """
        if changed & COLOR_SETTINGS:
            self.refresh_css()
            self.refresh_screen()
        if changed & PLOT_PREFERENCES:
            self.plots.prefer(preferences(self.settings))

    def _beep(self) -> None:
        """Beep for an invalid key, unless muted."""
        if self.settings["Mute"] == "No":
            self.bell()

    # -- computing ---------------------------------------------------------
    #
    # Every command that reaches the math engine goes through here. Where the engine
    # can be aborted, the screen is modal while it runs: the command owns the session,
    # so the worksheet isn't read or repainted until the completion handler runs. Only
    # the elapsed time and the memory gauge keep updating.

    @property
    def _abortable(self) -> bool:
        """Whether the session's engine can be aborted."""
        return hasattr(self.session.runner, "abort")

    def _compute(
        self,
        label: str,
        run: Callable[[], Awaitable[object]],
        done: Callable[[Outcome], None],
    ) -> None:
        """Await a session command on its own task, then pass the outcome to `done`.

        This works for every engine; how the call waits (on the desktop, a thread
        blocking on a pipe) is the engine's business. The task leaves the event loop
        free to repaint and handle Esc.

        The modal state is only used for abortable engines. An in-process engine can't
        be aborted or watched, so it gets the task without the mode, clock or Esc.
        """
        if self._abortable:
            self.resumed = self.mode
            self.mode = MODE_COMPUTE
            self.computing = label
            self.started = time.monotonic()
            # The line stays visible but loses focus, so all keys reach the app, which
            # ignores all but Esc.
            self.set_focus(None)
            # The clock appears only if the command is still running after a second.
            self.ticker = self.set_interval(TICK, self._tick)
        self.run_worker(self._computing(run, done))

    async def _computing(
        self, run: Callable[[], Awaitable[object]], done: Callable[[Outcome], None]
    ) -> None:
        """Wait for the answer on the worker task, then finish the command."""
        self.progress = None
        outcome = await _ran(run)
        notice = self.session.take_notice()
        if notice is not None and outcome.error is None:
            outcome = replace(outcome, notice=notice)
        self._computed(done, outcome)

    def _progressed(self, text: str, displayed: bool) -> None:
        """Show a text a running program's `DISPLAY` or `WRITE` showed on the message
        line, from whatever thread the engine reports it on."""
        if threading.get_ident() == self._on_loop:
            self.call_next(self._show_progress, text)
            return
        self.call_from_thread(self._show_progress, text)

    def _show_progress(self, text: str) -> None:
        """Show a running program's text, in place of the clock, until it ends."""
        self.progress = text
        self._set_message(text)

    def _computed(self, done: Callable[[Outcome], None], outcome: Outcome) -> None:
        """Stop the clock and let the command finish.

        The mode is restored before the handler runs, since a handler that leaves its
        prompt up (for an unparsable line) expects that prompt's mode. `computing` says
        whether the command was modal. Focus isn't restored here: Textual applies focus
        on the next tick, and if the handler hides the prompt, a hidden line would keep
        the keyboard.
        """
        if self.ticker is not None:
            self.ticker.stop()
            self.ticker = None
        if self.computing is not None:
            self.computing = None
            self.mode = self.resumed
        done(outcome)
        self._returned()

    def _tick(self) -> None:
        """Update the elapsed time on the message line.

        Nothing is shown before `CLOCK_AFTER`, and the line is only repainted when the
        whole-second figure changes.
        """
        if self.computing is None or self.progress is not None:
            return
        running = time.monotonic() - self.started
        if running < CLOCK_AFTER:
            return
        said = COMPUTING.format(command=self.computing, elapsed=_whole(running))
        if said != self.message:
            self._set_message(said)

    def _abort(self) -> None:
        """Esc during a computation: abort the engine."""
        abort = getattr(self.session.runner, "abort", None)
        if abort is not None:
            abort()

    # -- commands from outside the program -------------------------------------
    #
    # The web page has controls of its own, its demonstration menu and File > Open and
    # Save among them, which can be used whatever the program is doing. Each gets the
    # program back to its command menu first, as Esc would, and then does its work
    # there.

    def at_menu(
        self, then: Callable[[], None], dropped: Callable[[], None] | None = None
    ) -> None:
        """Run `then` at the command menu, getting there from whatever state the
        program is in as Esc would.

        A half-answered prompt or dialog, a question, help, or a paused demo is
        abandoned at once. A running computation is aborted, and since the engine
        reports an abort back rather than ending at once, `then` runs when the aborted
        command has finished. Running anything sooner would leave the old command's
        answer to land in the new one's worksheet. Asked again in the meantime, only
        the latest runs, and `dropped` is called for the one it replaces.
        """
        held, self.returning = self.returning, None
        if held is not None and held[1] is not None:
            held[1]()
        if self.mode == MODE_COMPUTE:
            self.returning = (then, dropped)
            self._abort()
            return
        self._leave_for_menu()
        then()

    def _returned(self) -> None:
        """Run what `at_menu` held back once the computation it aborted has finished.

        A command whose ending started another computation has that aborted too.
        """
        if self.returning is None:
            return
        if self.mode == MODE_COMPUTE:
            self._abort()
            return
        (then, _), self.returning = self.returning, None
        self._leave_for_menu()
        then()

    def open_worksheet(
        self,
        chooser: Chooser | None = None,
        dropped: Callable[[], None] | None = None,
    ) -> None:
        """Transfer Load Derive, run from whatever state the program is in as
        `at_menu` runs it, for the web page's File > Open.

        The command asks `chooser` for its file rather than the app's own, so what the
        page has for this one Open (a dialog it opened during the click, or a file
        already here) goes to this command and to no other. `dropped` is called if the
        command never runs, replaced by another control while a computation is aborted.
        """
        self.at_menu(partial(self._open_worksheet, chooser), dropped)

    def _open_worksheet(self, chooser: Chooser | None) -> None:
        usual = self.chooser
        if chooser is not None:
            self.chooser = chooser
        try:
            self._run_command(menus.TRANSFER_LOAD, "Derive")
        finally:
            self.chooser = usual

    def save_worksheet(self, empty: Callable[[], None] | None = None) -> None:
        """Transfer Save Derive, run as `open_worksheet` runs Load, for File > Save.

        With nothing to save the command only beeps, and `empty` is told as well.
        """
        self.at_menu(partial(self._save_worksheet, empty))

    def _save_worksheet(self, empty: Callable[[], None] | None) -> None:
        nothing = not self.session.entries and not self.session.hidden()
        if nothing and empty is not None:
            empty()
        self._run_command(menus.TRANSFER_SAVE, "Derive")

    def _leave_for_menu(self) -> None:
        """Abandon whatever is on screen for the command menu, as Esc does.

        A gallery paused between steps lets its window go, as Esc does: the picture
        stays as an ordinary window.
        """
        if self.helping is not None:
            self.helping = None
            self.pop_screen()
        if self.mode == MODE_DEMO and self.demo is not None and self.demo.plotting:
            self.run_worker(self.plots.release(False))
        self.mode = MODE_MENU
        self.confirm = None
        self.confirmed_over = False
        self.confirmed_on = None
        self.choosing = None
        self.closed_window = False
        self.popup = None
        self._end_prompt()

    # -- key routing -------------------------------------------------------

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Enable menu and navigation keys only while a command band is up.

        While a prompt line is up, the keys belong to the Input, including Space and
        Backspace. Exceptions:

        - History movements keep moving the highlight, since a line has no vertical
          movement, except on the Factor and Expand variable line. On expression lines,
          subexpression arrow mode sends left/right to the highlight as well, leaving
          the line no cursor movement.
        - Ctrl-Enter applies wherever Enter does: menus, dialogs and prompt lines.
        - Tab steps the menu or goes to the line for completion or indentation.
        - F3, F4 and F6 apply only on expression lines. The Alt keys, Ctrl-V and the
          insert toggle apply on every line.
        - Ctrl-C copies the highlighted expression when nothing is selected, so it also
          works at the menu, but not in a demo. Ctrl-X applies wherever Ctrl-C does, so
          it can report that there's nothing to cut.
        - Completion list keys apply only while the list is open; otherwise Up and Down
          move through the history as on other lines.
        - Ctrl-Z and Ctrl-Y apply only at the command menu, as window switching does, so
          that nothing is undone under a half-answered question. So does F2, which edits
          the highlighted expression or text.
        - Ctrl-L applies only on the Author line the Author command opens, not on the
          line of an edit, which stays what it edits.

        - At the command menu, Ctrl-X and Delete act on the highlighted expressions, and
          Ctrl-V enters the clipboard as new ones.
        - The Shift keys that highlight several expressions, and Ctrl-A, apply only at
          the command menu, leaving a line or a dialog its own.

        During a computation, and while a popup menu is up, no bindings apply; their
        keys are handled with the unbound keys.
        """
        if self.mode in (MODE_COMPUTE, MODE_HELP, MODE_POPUP):
            return False
        if action == "walk":
            return self.mode in WALKED_MODES
        if action.startswith("menu_"):
            return self.mode in MENU_MODES
        if action in ("scroll_work", "scroll_work_along"):
            return self.mode == MODE_MENU
        if action == "scroll_work_typed":
            # Like the Ctrl keys, except that a text field takes the characters.
            return self.mode == MODE_MENU and self.editor is None
        if action == "help":
            # As in Derive, F1 is help on a line and the next window elsewhere.
            return self.mode in PROMPT_MODES
        if action.startswith("window_") or action in ("undo", "redo", "edit"):
            # Only at the command menu, not even in a Window submenu, so windows never
            # switch under a half-answered question.
            return self.mode == MODE_MENU and len(self.stack) == 1
        if action == "nav":
            # The line decides whether these keys move in the list or the history.
            # A Tab opening the list may still be in its queue.
            if (
                self.mode in (MODE_FILE, MODE_AUTHOR, MODE_EDIT)
                and parameters[0] in LIST_MOVES.values()
            ):
                return False
            if self.mode == MODE_MENU:
                return True
            if self.mode not in WALKED_MODES:
                return False
            if parameters[0] in ENTRY_MOVES:
                # Several rows on the Author line take the keys that move along text;
                # Ctrl-Up and Ctrl-Down still move the highlight.
                return not (self._several_rows and parameters[0] in TEXT_MOVES)
            return self.mode in EXPRESSION_LINES and not self.line_edit
        if action == "toggle_text":
            return self.mode in AUTHORING_MODES
        if action == "enter_and_simplify":
            return self.mode == MODE_MENU or self.mode in PROMPT_MODES
        if action == "insert_highlighted":
            return self.mode in EXPRESSION_LINES
        if action == "toggle_arrow_mode":
            return self.mode in EXPRESSION_LINES
        if action in ("copy_highlighted", "cut_selected"):
            return self.mode == MODE_MENU or self.mode in PROMPT_MODES
        if action == "paste_clipboard":
            return self.mode in PROMPT_MODES or self._at_command_menu
        if action in ("extend", "select_all"):
            return self._at_command_menu
        if action in ("insert_glyph", "toggle_inserting"):
            return self.mode in PROMPT_MODES
        return True

    def on_key(self, event: Any) -> None:
        """Handle unbound keys: mnemonics, digits, and yes/no answers.

        A text field also takes other printable characters, since interval bounds use
        `-`, `.` and `/`.

        During a computation only Esc (abort) works. Other keys are discarded rather
        than queued, so keys pressed at a seemingly frozen screen don't all fire when
        the answer arrives. Ctrl-Z and Ctrl-Y beep, since what they would undo is still
        being done.

        A modifier or lock key pressed alone, which terminals with the kitty keyboard
        protocol report, isn't a key here: Shift on the way to a capital Y doesn't
        answer a question, and doesn't step a demo.

        A popup menu takes every key while it is up; see `_popup_key`.
        """
        if event.key in LONE_KEYS or self.mode == MODE_HELP:
            return
        if self.mode == MODE_POPUP:
            event.stop()
            event.prevent_default()
            self._popup_key(event.key, event.character)
        elif self.mode == MODE_COMPUTE:
            event.stop()
            event.prevent_default()
            if event.key == "escape":
                self._abort()
            elif event.key in ("ctrl+z", "ctrl+y"):
                self._beep()
        elif self.mode in MENU_MODES:
            character = event.character
            if character and (
                character.isalnum()
                or self._typing_text(character)
                or self._menu_takes(character)
            ):
                event.stop()
                event.prevent_default()
                self._typed(character)
        elif self.mode == MODE_CONFIRM:
            event.stop()
            event.prevent_default()
            self._answer_confirm(bool(event.character) and event.character.lower() == "y")
        elif self.mode == MODE_DEMO:
            # Any key reads the demo on; End runs it to the end, and Esc pauses it.
            event.stop()
            event.prevent_default()
            if event.key == "escape":
                self._suspend_demo()
            elif event.key == "end":
                self._run_demo()
            else:
                self._demo_on()
        elif self.mode in PROMPT_MODES and event.key == "escape":
            event.stop()
            event.prevent_default()
            self._end_prompt(done=False)

    def _typing_text(self, character: str) -> bool:
        """Whether the active field takes `character` as text."""
        editor = self.editor
        return (
            character.isprintable()
            and editor is not None
            and isinstance(editor.field, TextField)
        )

    def _menu_takes(self, character: str) -> bool:
        """Whether the top menu has a word that `character` invokes.

        Letters and digits are always passed on; this is for other characters, which
        only the Build operator menu uses as mnemonics, such as `+` and `!`.
        """
        cursor = self.top
        if not isinstance(cursor, MenuCursor):
            return False
        return character.lower() in cursor.menu.mnemonics

    def _typed(self, character: str) -> None:
        """A letter or digit while a menu or a dialog is up."""
        editor = self.editor
        if editor is None:
            cursor = self.top
            assert isinstance(cursor, MenuCursor)
            index = cursor.menu.mnemonics.get(character.lower())
            if index is None:
                self._beep()
            else:
                self.invoke_command(index)
            return
        if editor.type_character(character):
            self.refresh_screen()
            return
        field = editor.field
        choice = (
            menus.pick(field.choices, character.lower())
            if isinstance(field, ChoiceField)
            else None
        )
        if choice is None:
            self._beep()
            return
        editor.choose(choice)
        if editor.settles_on_choice:
            self._commit()
        else:
            self.refresh_screen()

    # -- mouse routing -----------------------------------------------------
    #
    # Each mouse gesture ends in the same handler as the equivalent key: clicking a
    # menu word invokes it as its letter would, clicking an expression moves the
    # highlight, and clicking a dialog value sets it as typing its letter would. The
    # mouse can't reach anything the keyboard can't, and gestures apply only where
    # their keys do; for example, a click can't switch windows under a half-answered
    # question any more than F1 can.
    #
    # Only the pointer position is used. The command bands lay out for the actual
    # width, so each band is asked what it drew at a given cell.
    #
    # `ALLOW_SELECT` is off so that drag-selecting screen text is left to the terminal
    # instead of Textual.

    def on_click(self, event: events.Click) -> None:
        """Route a click to whatever it points at.

        Clicks are ignored during a computation, and in a demo they step it like any
        key.

        When a demo's plot window is closed, most desktops pass the closing click
        through to this window. That click is dropped so that closing a plot doesn't
        step the demo and open another one.

        The right button opens a popup menu on an expression (see `_right_clicked`)
        and does nothing anywhere else. While a popup menu is up, every click goes to it.
        """
        if self.mode in (MODE_COMPUTE, MODE_HELP):
            return
        if self.mode == MODE_POPUP:
            self._clicked_popup(event)
            return
        if self.mode == MODE_DEMO:
            if self.closed_window:
                self.closed_window = False
                return
            self._demo_on()
            return
        if event.button == RIGHT_BUTTON:
            self._right_clicked(event)
            return
        widget = self._under(event)
        if isinstance(widget, CompletionList):
            self._clicked_name(widget, event)
        elif isinstance(widget, MenuBand):
            self._clicked_word(widget, event)
        elif isinstance(widget, FieldBand):
            self._clicked_field(widget, event)
        else:
            pane = _pane_of(widget)
            if pane is not None:
                self._clicked_entry(pane, event)

    def on_mouse_move(self, event: events.MouseMove) -> None:
        """Mark the menu word under the pointer.

        The only gesture with no key equivalent; it just shows that words can be
        clicked, and only marks words that a click would invoke. Over a popup menu, it
        highlights the word under the pointer, as a desktop menu does.
        """
        if self.mode == MODE_POPUP:
            self._hovered_popup(event.screen_offset)
            return
        self._point(event.screen_offset)
        self._say_pointed(event.screen_offset)

    def _point(self, at: Offset | None) -> None:
        """Tell the menu band where the pointer is, if words are clickable."""
        self.query_one(MenuBand).point_at(at if self.picking else None)

    def _say_pointed(self, at: Offset | None) -> None:
        """Say on the message line what the menu word under the pointer at `at` is, on
        a menu that says what each word is, as the highlighted word's is said; and the
        highlighted word's again once the pointer has left the words.

        Only a change of the word pointed at says anything, so that a message the
        pointer has nothing to do with, such as a download's, stays up while the
        pointer rests where it was.
        """
        cursor = self.top
        pointed = None
        if self.picking and isinstance(cursor, MenuCursor) and cursor.menu.messages:
            index = self.query_one(MenuBand).word_at(at)
            if index is not None:
                pointed = (cursor.menu, index)
        left, self.pointed = self.pointed, pointed
        if pointed == left:
            return
        if pointed is not None:
            menu, index = pointed
            self._set_message(menu.message_at(index))
        elif (
            left is not None
            and isinstance(cursor, MenuCursor)
            and cursor.menu is left[0]
            and self.message == left[0].message_at(left[1])
        ):
            self._set_message(cursor.message)

    @property
    def picking(self) -> bool:
        """Whether a click on a menu word would invoke it.

        Not while a dialog or yes/no question occupies the band, during a computation,
        or in a demo.
        """
        return self.mode in MENU_MODES and self.editor is None

    @property
    def wants_typing(self) -> bool:
        """Whether the screen is waiting for typed input.

        True for a prompt line, help's search box, a yes/no question, or a typed dialog
        field. Menus and dialog choices can be clicked, so they don't count. A touch
        screen uses this to decide whether to show its on-screen keyboard.
        """
        if (
            isinstance(self.focused, (Input, AuthorText))
            or self.mode == MODE_CONFIRM
        ):
            return True
        editor = self.editor
        return self.mode == MODE_MENU and editor is not None and editor.text is not None

    def on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        self._wheel(1, event)

    def on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        self._wheel(-1, event)

    def on_mouse_scroll_right(self, event: events.MouseScrollRight) -> None:
        self._wheel_across(1, event)

    def on_mouse_scroll_left(self, event: events.MouseScrollLeft) -> None:
        self._wheel_across(-1, event)

    def _under(self, event: events.MouseEvent) -> Widget | None:
        """The widget under the pointer, whatever the event was delivered to.

        Uses the pointer position, since wheel events don't say what they landed on.
        """
        try:
            widget, _ = self.get_widget_at(*event.screen_offset)
        except NoWidget:
            return None
        return widget

    def _clicked_word(self, band: MenuBand, event: events.Click) -> None:
        """Invoke the clicked menu word, as its letter would.

        Like a mnemonic, it leaves the highlight in place. Only applies when `picking`.
        """
        if not self.picking:
            return
        index = band.word_at(event.screen_offset)
        if index is not None:
            self.invoke_command(index)

    def _clicked_field(self, band: FieldBand, event: events.Click) -> None:
        """Handle a click on an Options dialog field or value.

        Clicking a value sets it as typing its letter would, which commits a dialog that
        settles on a choice. Clicking elsewhere on a field activates it, as Tab would,
        with the cursor at its start.

        Clicking the value a field already holds activates the field without moving
        on, and clicking it once more, on the active field, is Enter. A touch screen
        has no Enter key while nothing is typed, so this is how it commits a dialog.
        """
        editor = self.editor
        if editor is None or self.mode != MODE_MENU:
            return
        found = band.field_at(event.screen_offset)
        if found is None:
            return
        index, choice = found
        held = choice is not None and choice == editor.value(editor.fields[index])
        if held and index == editor.active:
            self._commit()
            return
        if not editor.activate(index):
            self._beep()
        elif (
            choice is not None
            and not held
            and editor.choose(choice)
            and editor.settles_on_choice
        ):
            self._commit()
            return
        self.refresh_screen()

    def _clicked_name(self, listing: CompletionList, event: events.Click) -> None:
        """Highlight and take the clicked name, as Enter on it would.

        A directory is entered with the list kept open, and a file is put on the line
        for the next Enter to open, so a click never opens a file.
        """
        if self.browser is None:
            return
        at = listing.name_at(event.screen_offset)
        if at is not None and at < self.browser.count:
            self.browser.at = at
            self._take_name()

    def _clicked_entry(self, pane: WorkArea, event: events.Click) -> None:
        """Select what was clicked in a window's history.

        A click in an inactive window activates it, like Window Goto, so it only works
        at the command menu with nothing half-answered.

        In the active window, the click moves the highlight wherever history keys apply:
        under every prompt line except the Factor and Expand variable line, and under
        dialogs whose fields name expressions. The line or field then takes the new
        label, as with the arrow keys.

        Unlike the arrows, a click reaches subexpressions regardless of the arrow key
        mode, which only resolves a key conflict the mouse doesn't have.

        At the command menu, a left click with Ctrl adds the expression to the highlight
        or takes it out, and with Shift highlights every expression from the anchor to
        it (see `Session.toggle` and `Session.extend_to`). With a part of an expression
        highlighted, Ctrl-click is a plain click, as it is anywhere else.
        """
        window = next((each for each in self.panes if self.panes[each] is pane), None)
        if window is None:
            return
        editor = self.editor
        active = window is self.windows.active
        if not active:
            if self.mode != MODE_MENU or len(self.stack) > 1:
                return
            self.windows.goto(self.windows.windows.index(window) + 1)
        elif self.mode == MODE_MENU:
            if editor is not None and not editor.dialog.tracks_selection:
                return
        elif self.mode not in WALKED_MODES:
            return
        pointed = pane.pointed(event.screen_offset)
        many = active and self._at_command_menu and event.button != RIGHT_BUTTON
        if pointed is not None:
            if many and event.ctrl and not self.session.route:
                self.session.toggle(pointed[0])
            elif many and event.shift:
                self.session.extend_to(pointed[0])
            else:
                self.session.select_at(*pointed)
        if editor is not None:
            entry = self.session.selected_entry
            if entry is not None:
                editor.retype(str(entry.number))
        elif self.mode in LABELLED_MODES:
            self._relabel_prompt()
        self.refresh_screen()

    def _wheel(self, direction: int, event: events.MouseEvent) -> None:
        """Handle the wheel over whatever it points at.

        Textual already scrolls a history pane, leaving the highlight in place. This
        handles what doesn't scroll itself: the completion list, and sideways
        scrolling, which repaints one entry rather than scrolling the pane.
        """
        if self.mode in (MODE_COMPUTE, MODE_HELP):
            return
        if event.shift or event.ctrl:
            self._wheel_across(direction, event)
            return
        widget = self._under(event)
        if isinstance(widget, CompletionList) and self.browser is not None:
            self._step_name(direction)

    def _wheel_across(self, direction: int, event: events.MouseEvent) -> None:
        """Scroll the pane under the pointer sideways.

        As with Ctrl-Right and Ctrl-Left, the selection and active window don't change.
        """
        if self.mode == MODE_COMPUTE:
            return
        pane = _pane_of(self._under(event))
        if pane is None:
            return
        pane.scroll_across(direction)
        self.refresh_screen()

    # -- menu actions ------------------------------------------------------

    def action_menu_next(self) -> None:
        editor = self.editor
        if editor is None:
            self._move_highlight(1)
        elif not editor.next_field():
            self._beep()
        self.refresh_screen()

    def action_menu_previous(self) -> None:
        editor = self.editor
        if editor is None:
            self._move_highlight(-1)
        elif not editor.previous_field():
            self._beep()
        self.refresh_screen()

    def action_menu_space(self) -> None:
        """Space steps the highlight, or the active field's value.

        On a text field it types a space, which is how a bound is blanked out.
        """
        editor = self.editor
        if editor is None:
            self._move_highlight(1)
        elif editor.lists_choices():
            self.stack.append(MenuCursor(COLORS, _color_index(editor)))
        elif isinstance(editor.field, TextField):
            editor.type_character(" ")
        elif not editor.cycle():
            self._beep()
        self.refresh_screen()

    def action_menu_erase(self) -> None:
        """Backspace reverses Space, or steps back.

        On a text field it erases the character before the cursor, and on a choice field
        it steps back through the choices rather than leaving the field.
        """
        editor = self.editor
        if editor is not None and (editor.erase() or editor.cycle(-1)):
            self.refresh_screen()
        else:
            self.action_menu_previous()

    def action_menu_delete(self) -> None:
        """Delete removes the highlighted expression at the command menu, and deletes
        the character at the cursor of a dialog's text field."""
        if self._at_command_menu:
            self._delete_highlighted()
            return
        editor = self.editor
        if editor is not None and editor.delete():
            self.refresh_screen()
        else:
            self._beep()

    def action_menu_invoke(self) -> None:
        if self.editor is None:
            cursor = self.top
            assert isinstance(cursor, MenuCursor)
            self.invoke_command(cursor.index)
        else:
            self._commit()

    def action_enter_and_simplify(self) -> None:
        """Ctrl-Enter: Enter, then simplify the entered expression.

        The manual documents it only for vectors and matrices, but Derive accepts it on
        every line that enters an expression. On a line that takes text it enters the
        text from wherever the cursor is, which Enter does only from an empty last row.
        Elsewhere it acts as Enter.
        """
        if isinstance(self.browser, AuthorNames):
            self._close_list()
        if self.mode == MODE_EDIT:
            self._edit(self._line.value, simplified=True)
            return
        if self.mode in ENTERING_MODES or self._enters_expression():
            self.simplifying = tuple(self.session.entries)
        if self.mode == MODE_MENU:
            self.action_menu_invoke()
        else:
            self._submitted(self._line.value)

    def _enters_expression(self) -> bool:
        """Whether Enter on the current menu or dialog appends an unsimplified expression.

        True for `Done` on Build's operator menu and for each Calculus command's final
        dialog, where Ctrl-Enter is useful outside a prompt line.
        """
        if self.mode != MODE_MENU:
            return False
        top = self.top
        if isinstance(top, DialogEditor):
            return top.dialog.enters
        return top.menu is menus.BUILD_OPERATOR and top.word == building.DONE

    def action_menu_escape(self) -> None:
        """Pop the submenu or dialog on top, discarding its changes.

        Popping a menu that asks a question also abandons its command, since there is
        no earlier question to return to: the amount is Factor and Expand's last
        question, and the Declare Variable questions replace each other, so Esc returns
        to the Declare menu as in Derive.

        On the command menu, with nothing to pop, it moves the highlight back to the
        first word.
        """
        if len(self.stack) == 1:
            self._restart_menu()
            self.refresh_screen()
        else:
            left = self.stack.pop()
            if isinstance(left, MenuCursor) and left.menu in AMOUNT_MENUS:
                self.asking = None
            self.building = None
            self.calculating = None
            self.solving = None
            self.declaring = None
            self._restart_menu()
            self._ask_again()
            self.refresh_screen()

    def _ask_again(self) -> None:
        """Restore the uncovered menu's prompt on the message line.

        Dialogs do this themselves, since their prompt depends on the active field.
        """
        if isinstance(self.top, MenuCursor):
            self.message = self.top.message

    def _restart_menu(self) -> None:
        """Highlight the first word of the menu just uncovered.

        Derive redraws a menu each time it appears, so returning from a command or
        submenu always highlights the first word (Author on the command menu).
        """
        cursor = self.top
        if isinstance(cursor, MenuCursor):
            cursor.index = 0

    def action_nav(self, movement: str) -> None:
        """Arrow keys move the highlight, or a number field's cursor.

        With a prompt line up, only history movements reach here; `check_action` leaves
        the rest to the line. Choice fields have no cursor, so as in Derive they ignore
        arrows.

        In dialogs whose fields name expressions, history keys move the highlight and
        the field takes its label, which the manual recommends over typing the number.
        """
        if self.mode in WALKED_MODES:
            self._walk_prompt(movement)
            return
        editor = self.editor
        if editor is None:
            self._move_selection(movement)
        elif editor.dialog.tracks_selection and movement in ENTRY_MOVES:
            self._walk_history(editor, movement)
        elif not editor.move_cursor(CURSOR_MOVES.get(movement)):
            self._beep()
        self.refresh_screen()

    def action_extend(self, movement: str) -> None:
        """Shift with a key that moves the highlight, at the command menu: move it, and
        highlight every expression from where the first such key found it."""
        self.session.extend(partial(self._move_selection, movement))
        self.refresh_screen()

    def action_select_all(self) -> None:
        """Ctrl-A at the command menu: highlight every expression."""
        self.session.select_all()
        self.refresh_screen()

    def _walk_prompt(self, movement: str) -> None:
        """Move the highlight while a prompt line is up.

        The line keeps its contents, so the history can be browsed mid-command; the
        manual recommends naming an expression by highlighting it.
        """
        self._move_selection(movement)
        if self.mode in LABELLED_MODES:
            self._relabel_prompt()
        self.refresh_screen()

    def _relabel_prompt(self) -> None:
        """Replace the label on the prompt line with the highlighted entry's.

        Only while the line is as the command prefilled it. Moving the cursor, typing,
        or selecting text makes the line the user's, and it is then left alone. Prose
        has no label, so highlighting it leaves the line naming nothing.
        """
        item = self.session.selected_item
        line = self.query_one("#prompt-input", Input)
        if item is None or self.offering != (line.value, line.selection):
            return
        start, end = sorted(line.selection)
        number = str(item.number) if isinstance(item, sessions.Entry) else ""
        line.value = f"{line.value[:start]}{number}{line.value[end:]}"
        line.selection = Selection(start, start + len(number))
        # The relabeled line still counts as the command's offering.
        self.offering = (line.value, line.selection)

    def _selected_on_line(self) -> str | None:
        """The text the user selected on the prompt line, or None.

        None if no line is up, nothing is selected, or the selection is the command's
        untouched prefilled offering.
        """
        if self.mode not in PROMPT_MODES:
            return None
        line = self._line
        if line.selection.is_empty or self.offering == (line.value, line.selection):
            return None
        return line.selected_text

    def copy_to_clipboard(self, text: str) -> None:
        """Copy text to the system clipboard, also keeping the copy Ctrl-V falls back on.

        Two mechanisms are used. The base class writes an escape sequence asking the
        terminal to copy the text; that's the only option over ssh, but it reports
        nothing back, and VTE-based terminals ignore it. The platform layer copies via
        the desktop clipboard where there is one. Headless runs (tests) skip the
        platform layer so as not to touch the real clipboard.

        `_copy_refused` reports when neither mechanism works. That happens only in a
        browser, where the escape sequence goes nowhere and clipboard access needs the
        user's permission.
        """
        super().copy_to_clipboard(text)
        if self.is_headless:
            return
        platform.current().copy(text, self._copy_refused)

    def _copy_refused(self, why: str) -> None:
        """Report that the copy failed.

        This arrives asynchronously (a browser clipboard write returns a promise), so it
        overwrites the earlier confirmation on the message line, as it should.
        """
        self._set_message(why)

    def action_copy_highlighted(self) -> None:
        """Ctrl-C: copy the selected text on the line, or the highlighted expression.

        Without a user selection, it copies the highlighted expressions, or the
        highlighted part of one, as linear text, which can be typed back in, laid out
        on rows as on the Author line (see `layout`), and highlighted prose as a math
        file writes it; Ctrl-V reads the text back as the entries it was (see
        `Session.copied`). A label prefilled on the line doesn't count as a selection,
        so under a line one can move the highlight and copy.

        The text goes to the system clipboard (see `copy_to_clipboard`). Since that
        gives no feedback, the message line confirms the copy.
        """
        marked = self._selected_on_line()
        if marked is not None:
            self.copy_to_clipboard(marked)
            self._set_message(COPIED_TEXT)
            return
        session = self.session
        text = session.copied()
        if text is None:
            self._beep()
            return
        self.copy_to_clipboard(text)
        count = len(session.selection)
        if count > 1:
            self._set_message(COPIED_ENTRIES.format(count=count))
        elif session.selected_note is not None:
            self._set_message(COPIED_PROSE)
        else:
            self._set_message(COPIED)

    def action_cut_selected(self) -> None:
        """Ctrl-X: cut the user's selection on the line, or at the command menu, the
        highlighted expression (see `_cut_highlighted`).

        On a line, without a user selection (a highlighted expression or a prefilled
        label don't count), the message line says there is nothing to cut.
        """
        if self._at_command_menu:
            self._cut_highlighted()
            return
        text = self._selected_on_line()
        if text is None:
            self._beep()
            if self.mode in PROMPT_MODES:
                self._set_message(NOTHING_TO_CUT)
            return
        line = self._line
        self.copy_to_clipboard(text)
        line.delete_selection()
        self._set_message(CUT_TEXT)

    def action_paste_clipboard(self) -> None:
        """Ctrl-V: paste the clipboard onto the line, or at the command menu, enter it
        as a new expression (see `_paste_expression`).

        On a line, it inserts at the cursor, replacing any selection, including the `#`
        of a prefilled label.
        """
        text = self._clipboard_text()
        if self._at_command_menu:
            self._paste_expression(text)
            return
        if not text:
            self._beep()
            return
        self._paste_on_line(text)

    def _clipboard_text(self) -> str:
        """What the clipboard holds: the system clipboard where it can be read, and
        otherwise (and in headless runs) the internal copy."""
        text = None if self.is_headless else platform.current().paste()
        return text or self.clipboard

    def on_paste(self, event: events.Paste) -> None:
        """A paste from the terminal or browser at the command menu enters the text as
        a new expression, as Ctrl-V there does; a line takes its own pastes."""
        if self._at_command_menu:
            self._paste_expression(event.text)

    def on_prompt_line_pasted(self, event: PromptLine.Pasted) -> None:
        """Handle a paste from the terminal's key or the browser's Ctrl-V, like Ctrl-V."""
        if self.mode in PROMPT_MODES and event.text:
            self._paste_on_line(event.text)

    def _paste_on_line(self, text: str) -> None:
        """Write `text` onto the line, replacing a prefilled label.

        The Author line takes it row by row. The others take it as one line, each line
        break and the indentation after it becoming a blank, so laid-out text pastes as
        the expression it is.
        """
        lines = text.splitlines()
        if not any(lines):
            return
        if self.mode in AUTHOR_LINES:
            self._write_on_line("\n".join(lines))
            return
        self._take_offered_label()
        self._write_on_line(" ".join(line.strip() for line in lines if line.strip()))

    def action_insert_highlighted(self, fenced: int) -> None:
        """F3 and F4: insert the highlighted expression onto the line.

        F4 wraps it in parentheses, so that, say, `x + 1` next to a factor stays one
        term. It inserts at the cursor, replacing any selection, including the `#` of a
        prefilled label. On the Author line a program is laid out on rows, continuing
        from the text before it (see `layout`).
        """
        line = self._line
        opening = "(" if fenced else ""
        if isinstance(line, AuthorText):
            text = self.session.highlighted_layout(line.before_cursor + opening)
        else:
            text = self.session.highlighted_text
        if text is None:
            self._beep()
            return
        if fenced:
            text = f"({text})"
        self._take_offered_label()
        self._write_on_line(text)

    def _take_offered_label(self) -> None:
        """Extend the selection over the `#` of a prefilled label, if still selected."""
        if self.mode not in LABELLED_MODES:
            return
        line = self.query_one("#prompt-input", PromptLine)
        start, end = sorted(line.selection)
        if start == 1 and end == len(line.value) and line.value.startswith("#"):
            line.selection = Selection(0, end)

    def action_insert_glyph(self, key: str) -> None:
        """An Alt key: insert its glyph onto the line."""
        self._write_on_line(ALT_GLYPHS[key])

    def _write_on_line(self, text: str) -> None:
        """Insert `text` at the cursor, replacing any selection."""
        self._line.write(text)

    @property
    def _line(self) -> PromptLine | AuthorText:
        """The line being typed: the Author line, or the one the other commands share."""
        author = self.query_one(AuthorText)
        return author if author.display else self.query_one("#prompt-input", PromptLine)

    @property
    def _several_rows(self) -> bool:
        """Whether the Author line is up with more than one row."""
        return self.mode in AUTHOR_LINES and self.query_one(AuthorText).rows > 1

    def action_walk(self, movement: str) -> None:
        """Ctrl-Up and Ctrl-Down: move the highlight under a line, whatever its rows."""
        self._walk_prompt(movement)

    def action_toggle_text(self) -> None:
        """Ctrl-L on the Author line: take text rather than an expression, or the other
        way round. What is typed stays on the line, to be read the other way."""
        text = self.mode == MODE_AUTHOR
        self._close_list()
        self.mode = MODE_AUTHOR_TEXT if text else MODE_AUTHOR
        self.query_one("#prompt-label", Static).update(
            AUTHOR_TEXT_PROMPT if text else AUTHOR_PROMPT
        )
        line = self.query_one(AuthorText)
        line.prose = text
        line.refresh()
        self._set_message(ENTER_TEXT if text else ENTER_EXPRESSION)
        self._show_flags()

    def action_toggle_arrow_mode(self) -> None:
        """F6: toggle whether left/right keys go to the line or the highlight.

        Each line starts in the mode from `Options Input`; this changes it only for the
        current line.
        """
        self.line_edit = not self.line_edit
        self._show_flags()

    def action_toggle_inserting(self) -> None:
        """Ins: toggle insert and overwrite modes."""
        self.inserting = not self.inserting
        self.query_one(PromptLine).overwrite = not self.inserting
        self.query_one(AuthorText).overwrite = not self.inserting
        self._show_flags()

    def _move_selection(self, movement: str) -> bool:
        """Move the highlight, returning whether it moved.

        Page movements are sized by the pane, whose width decides how prose wraps.
        """
        if movement in PAGE_MOVES:
            rows = max(1, self.work_area.size.height)
            width = max(1, self.work_area.size.width)
            return getattr(self.session, f"move_{movement}")(rows, width)
        return getattr(self.session, f"move_{movement}")()

    def _walk_history(self, editor: DialogEditor, movement: str) -> None:
        """Move the selection, and set the active field to the new entry's label."""
        if not self._move_selection(movement):
            self._beep()
        entry = self.session.selected_entry
        if entry is not None:
            editor.retype(str(entry.number))

    def action_scroll_work(self, direction: int) -> None:
        """Ctrl-Right and Ctrl-Left: scroll a selected render wider than the pane."""
        self.work_area.scroll_across(direction)
        self.refresh_screen()

    def action_scroll_work_along(self, direction: int) -> None:
        """Ctrl-Up and Ctrl-Down at the menu: scroll the pane, leaving the highlight."""
        self.work_area.scroll_along(direction)

    def action_scroll_work_typed(self, direction: int) -> None:
        """`>` and `<`, equivalent to the Ctrl keys."""
        self.action_scroll_work(direction)

    def _move_highlight(self, step: int) -> None:
        """Move the menu highlight, and on a menu that says what each word is, say it."""
        cursor = self.top
        assert isinstance(cursor, MenuCursor)
        cursor.move(step)
        if cursor.menu.messages:
            self.message = cursor.message

    def invoke_command(self, index: int) -> None:
        """Run the command at `index`, leaving the menu highlight alone."""
        cursor = self.top
        assert isinstance(cursor, MenuCursor)
        word = cursor.menu.words[index]
        # The color and amount menus answer a question, so they pick values, not
        # commands.
        if cursor.menu is COLORS:
            self._chose_color(index)
            return
        if cursor.menu in AMOUNT_MENUS:
            self._chose_amount(index)
            return
        if cursor.menu is menus.BUILD_OPERATOR:
            self._chose_operator(word)
            return
        if cursor.menu is menus.DECLARE_VARIABLE:
            self._chose_domain(word)
            return
        if cursor.menu is menus.DECLARE_INTERVAL:
            self._chose_interval(word)
            return
        target = menus.TARGETS.get(cursor.menu, {}).get(word)
        if target is not None:
            self._open(target)
            return
        self._run_command(cursor.menu, word)

    def _run_command(self, menu: Menu, word: str) -> None:
        """Run the command that `word` on `menu` stands for, as one step for undo."""
        command = self.commands.get((menu, word))
        if command is None:
            self._set_message(f"{word}: not implemented yet")
        else:
            self.history.begin(self.session, _command_name(menu.title, word))
            command()

    # -- Options -----------------------------------------------------------

    def _open(self, target: Menu | Dialog) -> None:
        """Push a submenu or an Options dialog. Neither is about an entry, so the
        highlight stays as it is."""
        if isinstance(target, Menu):
            self.stack.append(MenuCursor(target))
        else:
            self.stack.append(DialogEditor(target, self.settings))
        self._ask_again()
        self.refresh_screen()

    def _ask(
        self,
        dialog: Dialog,
        answer: Callable[[dict[str, str | int]], None],
        refuses: Callable[[dict[str, str | int]], str | None] = _takes_anything,
        alone: bool = False,
    ) -> None:
        """Push a dialog whose values go to `answer` instead of the settings.

        `refuses` returns the first field the command can't accept, for checks a field
        can't make itself, such as whether a label number names an existing entry.

        A dialog about the cursor's entry highlights that one `alone`, as a line about
        it does (see `_prompt`). One about the highlighted block, or about no entry,
        leaves the highlight as it is.
        """
        if alone:
            self.session.collapse()
        self.answer = answer
        self.refuses = refuses
        self.asked = dialog
        self._open(dialog)

    def _answered(self, values: dict[str, str | int]) -> None:
        """Pass an unstored dialog's values to its command."""
        refused = self.refuses(values)
        if refused is not None:
            # As in Derive, a refused answer just beeps: the dialog stays up with its
            # contents, and the offending field becomes active.
            editor = self.editor
            assert editor is not None
            editor.focus(refused)
            self._beep()
            self.refresh_screen()
            return
        self.stack.pop()
        answer, self.answer = self.answer, None
        self.refuses = _takes_anything
        assert answer is not None
        answer(values)

    def _names_nothing(self, values: dict[str, str | int], *settings: str) -> str | None:
        """The first of `settings` whose label names no entry, or None.

        `end` is accepted, since it means the position after the last entry.
        """
        for setting in settings:
            value = values[setting]
            if value != menus.END and self.session.numbered(int(value)) is None:
                return setting
        return None

    def _chose_color(self, index: int) -> None:
        """Apply a color chosen from the color menu to the dialog beneath it."""
        self.stack.pop()
        editor = self.editor
        assert editor is not None
        editor.choose(menus.color_at(index))
        self.refresh_screen()

    def _commit(self) -> None:
        """Apply the dialog on top, and record what it changed."""
        editor = self.editor
        assert editor is not None
        asking = editor.prompt is not None
        values = editor.commit()
        if values is None:
            # Don't beep if Enter just opened the `Other` prompt.
            if asking or editor.prompt is None:
                self._beep()
            self.refresh_screen()
            return
        if not editor.dialog.stored:
            self._answered(values)
            return
        self.history.begin(self.session, _command_name(editor.dialog.title))
        changed = editor.changes(self.settings)
        if editor.dialog.keeps_menu:
            self.stack.pop()
        else:
            del self.stack[1:]
        self._restart_menu()
        self.settings.apply(values)
        # Record after applying, so the record uses the new settings.
        for field in changed:
            if field.recorded:
                self.session.record(field.setting)
        self._return_to_menu(ENTER_OPTION)

    # -- commands ----------------------------------------------------------

    def _command_author(self) -> None:
        self._prompt(MODE_AUTHOR, AUTHOR_PROMPT, "", ENTER_EXPRESSION)

    def _command_simplify(self) -> None:
        """Ask which expression to simplify, offering the highlighted one."""
        self._ask_expression(MODE_SIMPLIFY, SIMPLIFY_PROMPT)

    def _command_approx(self) -> None:
        """Ask which expression to approximate, offering the highlighted one."""
        self._ask_expression(MODE_APPROX, APPROX_PROMPT)

    def _offered_label(self) -> str:
        """The label a line asking for an expression offers: the highlighted one's, or
        when prose is highlighted, a bare `#`, which names nothing until the highlight
        moves to an expression."""
        entry = self.session.selected_entry
        if entry is not None:
            return f"#{entry.number}"
        return "#" if self.session.selected_note is not None else ""

    def _ask_expression(self, mode: str, label: str) -> None:
        """Show the expression line shared by Simplify and approX.

        It offers the highlighted expression's label. approX takes its precision from
        the settings, so the two commands differ only in what they run.
        """
        offered = self._offered_label()
        self._prompt(mode, label, offered, ENTER_TO_DERIVE, keep=1)

    def _prompt(
        self,
        mode: str,
        label: str,
        offered: str,
        message: str,
        keep: int = 0,
        alone: bool = True,
    ) -> None:
        """Show the prompt band for a command that reads a line.

        `offered` starts selected, so typing replaces it and Enter accepts it. `keep` is
        how many leading characters stay unselected, such as the `#` of a label. The
        selection is recorded as the offering, to tell it apart from a user selection.

        The arrow key mode is reset from the settings for each command; F6 changes it
        only for the current line.

        A line about the cursor's entry, as most are, highlights that one `alone`, so
        that several highlighted entries don't seem to be what it acts on. A line about
        something else, such as a file name or a name to declare, leaves the highlight
        as it is.
        """
        if alone:
            self.session.collapse()
        self.mode = mode
        self.line_edit = self.settings["ArrowKeyMode"] == "LineEdit"
        self.query_one("#menu").display = False
        # Hide any dialog that asked the previous question (such as `Manage Annotate`'s
        # label or `Declare Matrix`'s size).
        self.query_one("#fields").display = False
        self.query_one("#prompt-band").display = True
        self.query_one("#prompt-label", Static).update(label)
        author = mode in AUTHOR_LINES
        self.query_one(AuthorText).display = author
        self.query_one(AuthorText).prose = mode in TEXT_LINES
        self.query_one(PromptLine).display = not author
        line = self._line
        line.overwrite = not self.inserting
        self._close_list()
        line.value = offered
        if isinstance(line, PromptLine):
            # File prompts set their own suggester afterwards.
            line.suggester = None
            line.file_key = self._file_key if mode == MODE_FILE else None
            line.selection = Selection(min(keep, len(offered)), len(offered))
            self.offering = (line.value, line.selection)
        else:
            self.offering = None
        line.focus()
        self._set_message(message)
        self._show_flags()

    # -- Help --------------------------------------------------------------
    #
    # Help is a dialog over the whole screen (`rederive.ui.help`). While it is up the
    # mode is `MODE_HELP`, in which none of the app's bindings apply, so the dialog
    # gets every key. The menu stack and the prompt line stay as they were under it,
    # and closing it restores the mode and message, so a partly typed line comes back
    # intact.

    def _command_help(self) -> None:
        """The Help command: open help at the page last read."""
        self._open_help(self.help_place)

    def action_help(self) -> None:
        """F1 on an input line: open help at line editing, or on a line that takes text
        at writing text, keeping the line.

        The page has the keys, so Up and Down scroll it.
        From a line that takes an expression, F3 in help inserts an example there.
        """
        text = self.mode in TEXT_LINES
        self._open_help(
            helps.Place(helps.WRITING_TEXT if text else helps.LINE_EDITING),
            line=self.mode in EXPRESSION_LINES,
            read=True,
        )

    def _open_help(
        self, place: helps.Place | HelpView, line: bool = False, read: bool = False
    ) -> None:
        """Show the help dialog at `place`, remembering what the screen was doing."""
        self._close_list()
        self.helping = Helping(self.mode, self.message)
        self.mode = MODE_HELP

        async def show_help() -> None:
            # The panes need their sizes to restore their scroll positions.
            # Keep the first layout off screen until both are in place.
            with self.batch_update():
                await self.push_screen(
                    HelpScreen(helps.document(), self.settings, place, line, read),
                    self._help_closed,
                )

        self.call_next(show_help)

    def _help_closed(self, closed: Closed | None) -> None:
        """Return to what help was opened from; the next Help opens where it left.

        Text help was closed to insert goes onto the line at the cursor, as a paste
        does.
        """
        if closed is not None:
            self.help_place = closed.view
        if self.helping is None:
            return
        resume, message = self.helping.resume, self.helping.message
        self.helping = None
        self.mode = resume
        if resume in PROMPT_MODES:
            # The line comes back exactly as it was left, cursor included.
            self._focus_line()
            if closed is not None and closed.insert is not None:
                self._paste_on_line(closed.insert)
        else:
            self._restart_menu()
        self.message = message
        self.refresh_screen()

    def _focus_line(self) -> None:
        """Give the line the keys back, once the dialog's screen is gone.

        The dialog's result arrives while its screen may still be the current one, and
        focus given then would go to that screen.
        """
        if self.screen is self.default_screen:
            self._line.focus()
        elif self.mode in PROMPT_MODES:
            self.call_after_refresh(self._focus_line)

    # -- Jump --------------------------------------------------------------

    def _command_jump(self) -> None:
        """Ask which expression to highlight.

        Nothing is offered on the line, since the current label would be useless. With
        an empty history it just beeps, as in Derive.
        """
        if not self.session.entries:
            self._beep()
            return
        self._prompt(MODE_JUMP, JUMP_PROMPT, "", menus.ENTER_LABEL)

    def _jumped(self, answer: str) -> None:
        """Enter on the Jump line.

        An empty line leaves the highlight in place. Anything other than an existing
        label number beeps and leaves the line up for correction.
        """
        answer = answer.strip()
        if not answer:
            self._end_prompt()
            return
        if not LABEL_NUMBER.fullmatch(answer) or not self.session.jump(int(answer)):
            self._beep()
            return
        self._end_prompt()

    # -- Remove and Unremove -----------------------------------------------

    def _command_remove(self) -> None:
        """Ask which block of expressions to remove, offering the highlighted one.

        With an empty history it just beeps, as in Derive. Highlighted prose, which has
        no label to offer, is removed without a question; a block of expressions takes
        the prose within it along. Several entries highlighted as a block, from an
        expression to an expression, are offered as the block.
        """
        block = self._highlighted_block()
        if block is not None:
            self._ask(menus.remove_block(*block), self._remove, self._both_labels)
            return
        if self.session.selected_note is not None:
            self.session.remove_highlighted()
            self._return_to_menu(ENTER_OPTION)
            return
        entry = self.session.selected_entry
        if entry is None:
            self._beep()
            return
        self._ask(
            menus.remove_block(entry.number), self._remove, self._both_labels, alone=True
        )

    def _both_labels(self, values: dict[str, str | int]) -> str | None:
        return self._names_nothing(values, "RemoveFirst", "RemoveLast")

    def _remove(self, values: dict[str, str | int]) -> None:
        self.session.remove(int(values["RemoveFirst"]), int(values["RemoveLast"]))
        self._return_to_menu(ENTER_OPTION)

    def _command_unremove(self) -> None:
        """Restore the last removal, asking where if there is a choice.

        An empty buffer is reported on the message line. With an empty history there's
        no choice, so the expressions are restored directly, as they are before
        highlighted prose, which has no label to offer.
        """
        if not self.session.removed:
            self._set_message(BUFFER_EMPTY)
            return
        entry = self.session.selected_entry
        if entry is None:
            self.session.unremove_highlighted()
            self._return_to_menu(ENTER_OPTION)
            return
        self._ask(
            menus.unremove_before(entry.number),
            self._unremove,
            self._one_label,
            alone=True,
        )

    def _one_label(self, values: dict[str, str | int]) -> str | None:
        return self._names_nothing(values, "UnremoveBefore")

    def _unremove(self, values: dict[str, str | int]) -> None:
        before = values["UnremoveBefore"]
        self.session.unremove(None if before == menus.END else int(before))
        self._return_to_menu(ENTER_OPTION)

    # -- moVe --------------------------------------------------------------

    def _command_move(self) -> None:
        """Ask which block to move and where.

        With an empty history it just beeps, as in Derive. Highlighted prose, which has
        no label, is moved alone, and only where to is asked, offering the label of the
        next expression, where it already is. Several entries highlighted as a block,
        from an expression to an expression, are offered as the block.
        """
        block = self._highlighted_block()
        if block is not None:
            self._ask(menus.move_block(*block), self._move, self._move_labels)
            return
        if self.session.selected_note is not None:
            following = self._label_below()
            self._ask(
                menus.move_note(menus.END if following is None else following),
                self._move_note,
                self._move_note_label,
            )
            return
        entry = self.session.selected_entry
        if entry is None:
            self._beep()
            return
        self._ask(
            menus.move_block(entry.number), self._move, self._move_labels, alone=True
        )

    def _highlighted_block(self) -> tuple[int, int] | None:
        """The labels of the first and the last of several highlighted entries, if
        they are adjacent and both ends are expressions; otherwise None."""
        session = self.session
        indices = session.selection
        if len(indices) < 2 or indices[-1] - indices[0] != len(indices) - 1:
            return None
        first, last = session.entries[indices[0]], session.entries[indices[-1]]
        if isinstance(first, sessions.Entry) and isinstance(last, sessions.Entry):
            return first.number, last.number
        return None

    def _label_below(self) -> int | None:
        """The label of the first expression below the highlight, or None if none is."""
        selected = self.session.selected
        assert selected is not None
        for entry in self.session.entries[selected + 1 :]:
            if isinstance(entry, sessions.Entry):
                return entry.number
        return None

    def _move_note_label(self, values: dict[str, str | int]) -> str | None:
        return self._names_nothing(values, "MoveBefore")

    def _move_note(self, values: dict[str, str | int]) -> None:
        before = values["MoveBefore"]
        self.session.move_highlighted(None if before == menus.END else int(before))
        self._return_to_menu(ENTER_OPTION)

    def _move_labels(self, values: dict[str, str | int]) -> str | None:
        return self._names_nothing(values, "MoveBefore", "MoveFirst", "MoveLast")

    def _move(self, values: dict[str, str | int]) -> None:
        before = values["MoveBefore"]
        self.session.move_block(
            None if before == menus.END else int(before),
            int(values["MoveFirst"]),
            int(values["MoveLast"]),
        )
        self._return_to_menu(ENTER_OPTION)

    # -- Factor and Expand -------------------------------------------------

    def _command_asking(self, command: Command) -> None:
        """Ask which expression to work on, offering the highlighted one."""
        self.asking = Asking(command)
        offered = self._offered_label()
        self._prompt(
            MODE_ASKING,
            EXPRESSION_PROMPT.format(word=command.word),
            offered,
            ENTER_TO_DERIVE,
            keep=1,
        )

    def _asked(self, request: str) -> None:
        """The expression is known; determine what else to ask.

        Variables are asked for only if there are at least two. The amount is asked for
        only where the command says it matters, so a number is factored and a sum
        expanded with no questions.

        The variables come from the engine, so this goes through the compute path, since
        converting a pathological expression can blow up here as in the command itself.
        Normally it takes well under a millisecond.
        """
        pending = self.asking
        assert pending is not None
        if not request.strip():
            self._end_prompt()
            return
        try:
            needs_amount = pending.command.needs_amount(self.session, request)
        except DeriveSyntaxError as error:
            self._refused(error)
            return
        pending.request = request
        self._compute(
            READING,
            partial(self.session.variables, request),
            partial(self._asked_variables, needs_amount),
        )

    def _asked_variables(self, needs_amount: bool, outcome: Outcome) -> None:
        """The variables are known: ask the next question, or run the command."""
        pending = self.asking
        assert pending is not None
        if isinstance(outcome.error, DeriveSyntaxError):
            self._refused(outcome.error)
            return
        if outcome.error is not None:
            self._end_prompt(_reported(outcome))
            return
        pending.remaining = outcome.value  # type: ignore[assignment]
        if len(pending.remaining) >= 2:
            self._ask_variable()
        elif needs_amount:
            self._ask_amount()
        else:
            self._answer()

    def _ask_variable(self) -> None:
        """Show the next variable question."""
        pending = self.asking
        assert pending is not None
        number = len(pending.chosen) + 1
        offer = FIRST_VARIABLE if number == 1 else NEXT_VARIABLE
        self._prompt(
            MODE_ASKING_VARIABLE,
            VARIABLE_PROMPT.format(word=pending.command.word, number=number),
            "",
            offer.format(variables=",".join(pending.remaining)),
        )

    def _asked_variable(self, answer: str) -> None:
        """One answer to a variable question.

        An empty line, or choosing the last remaining variable, ends the list. As in
        Derive, a name not on offer beeps and asks again.
        """
        pending = self.asking
        assert pending is not None
        answer = answer.strip()
        if not answer:
            self._variables_settled()
            return
        chosen = next(
            (name for name in pending.remaining if name.lower() == answer.lower()), None
        )
        if chosen is None:
            self._beep()
            self._ask_variable()
            return
        pending.chosen += (chosen,)
        pending.remaining = tuple(n for n in pending.remaining if n != chosen)
        if pending.remaining:
            self._ask_variable()
        else:
            self._variables_settled()

    def _variables_settled(self) -> None:
        """The variables are chosen: ask for the amount, or run the command."""
        pending = self.asking
        assert pending is not None
        if pending.command.needs_amount(self.session, pending.request):
            self._ask_amount()
        else:
            self._answer()

    def _ask_amount(self) -> None:
        """Hide the prompt band and push the amount menu, which opens on the last
        choice."""
        pending = self.asking
        assert pending is not None
        cursor = self.amounts[pending.command.amounts]
        self._hide_prompt()
        self.mode = MODE_MENU
        self.stack.append(cursor)
        self.message = cursor.menu.message
        self.refresh_screen()

    def _chose_amount(self, index: int) -> None:
        """Choosing the amount, the last question, runs the command.

        Any amount is tried on any expression: what a matrix amount can factor is for
        the engine to say, once the expression is simplified.
        """
        pending = self.asking
        assert pending is not None
        cursor = self.amounts[pending.command.amounts]
        highlighted, cursor.index = cursor.index, index
        self.stack.pop()
        self._answer(cursor.word, highlighted)

    def _answer(self, amount: str | None = None, highlighted: int = 0) -> None:
        """Run the command and report how long it took.

        `highlighted` is where the amount menu's highlight was before `amount` was
        chosen from it.
        """
        pending = self.asking
        assert pending is not None
        self.asking = None
        self._compute(
            pending.command.running,
            partial(
                pending.command.run,
                self.session,
                pending.request,
                Amount(amount or "Rational"),
                pending.chosen,
            ),
            partial(self._tried, pending, highlighted),
        )

    def _tried(self, pending: Asking, highlighted: int, outcome: Outcome) -> None:
        """Report the answer, or ask for another amount if this one was refused.

        A matrix amount that found nothing to factor says so over the amount menu, put
        back as it was before the choice.
        """
        if not isinstance(outcome.error, Unfactored):
            self._appended(outcome)
            return
        self._beep()
        self.asking = pending
        self.amounts[pending.command.amounts].index = highlighted
        self._ask_amount()
        self._set_message(str(outcome.error))

    def _appended(self, outcome: Outcome) -> None:
        """Report the answer, or the reason there is none.

        Errors are reported rather than corrected, since the input was already parsed
        and the prompt may be gone.
        """
        self._end_prompt(_reported(outcome))

    # -- Build -------------------------------------------------------------

    def _command_build(self) -> None:
        """Ask for the first operand, offering the highlighted expression."""
        self.building = Building()
        self._ask_operand(MODE_BUILD, BUILD_PROMPT)

    def _ask_operand(self, mode: str, label: str) -> None:
        """Show an operand line, offering the highlighted expression's label.

        The arrow keys change the label to another expression, and F6 allows selecting
        a subexpression, so operands usually need no typing.
        """
        offered = self._offered_label()
        self._prompt(mode, label, offered, ENTER_TO_DERIVE, keep=1)

    def _build_operand(self, text: str) -> None:
        """Resolve the first operand and ask for an operator."""
        pending = self.building
        assert pending is not None
        resolved = self._resolved(text)
        if resolved is None:
            return
        pending.node, pending.annotation = resolved
        self._ask_operator(0)

    def _build_next(self, text: str) -> None:
        """Resolve the right operand of the pending binary operator."""
        pending = self.building
        assert pending is not None
        operator = pending.operator
        assert operator is not None and pending.node is not None
        resolved = self._resolved(text)
        if resolved is None:
            return
        node, name = resolved
        pending.node = operator.build(pending.node, node)
        pending.annotation = operator.annotate(pending.annotation, name)
        pending.operator = None
        self._ask_operator(len(building.WORDS) - 1)

    def _resolved(self, text: str) -> tuple[Node, str] | None:
        """The expression an operand line names, and its name for the annotation.

        Returns None if an empty line abandoned the command, as on the author line, or
        if the line failed to parse and was left up for correction.
        """
        if not text.strip():
            self._end_prompt(done=False)
            return None
        try:
            return self.session.named_target(text)
        except DeriveSyntaxError as error:
            self._refused(error)
            return None

    def _ask_operator(self, index: int) -> None:
        """Hide the prompt band and show the operator menu.

        As in Derive, it opens on `+` the first time and on `Done` afterwards, the most
        likely next choice.
        """
        self._hide_prompt()
        self.mode = MODE_MENU
        cursor = self.top
        if isinstance(cursor, MenuCursor) and cursor.menu is menus.BUILD_OPERATOR:
            cursor.index = index
        else:
            self.stack.append(MenuCursor(menus.BUILD_OPERATOR, index))
        self.message = menus.BUILD_OPERATOR.message
        self.refresh_screen()

    def _chose_operator(self, word: str) -> None:
        """Apply an operator from the menu, or finish the expression.

        A unary operator is applied immediately, leaving the menu up. A binary one pops
        the menu and asks for its right operand, so Esc on that line abandons the
        command, as in Derive.
        """
        pending = self.building
        assert pending is not None and pending.node is not None
        operator = building.operator(word)
        if operator is None:
            self._built(pending)
            return
        if operator.arity == 1:
            pending.node = operator.build(pending.node)
            pending.annotation = operator.annotate(pending.annotation)
            self._ask_operator(len(building.WORDS) - 1)
            return
        pending.operator = operator
        self.stack.pop()
        self._ask_operand(MODE_BUILD_NEXT, BUILD_NEXT_PROMPT)

    def _built(self, pending: Building) -> None:
        """Done: append the built expression, unsimplified, and return to the menu."""
        assert pending.node is not None
        node, annotation = pending.node, pending.annotation
        self.building = None
        self._write(partial(self.session.build, node, annotation))

    # -- Calculus ----------------------------------------------------------

    def _command_calculus(self, command: Calculus) -> None:
        """Ask which expression to work on, offering the highlighted one."""
        self.calculating = Calculating(command)
        offered = self._offered_label()
        self._prompt(
            MODE_CALCULUS,
            CALCULUS_PROMPT.format(word=command.word),
            offered,
            ENTER_TO_DERIVE,
            keep=1,
        )

    def _calculus_expression(self, request: str) -> None:
        """The expression is known; find the variable to offer.

        As in Derive, this is the expression's primary variable, obtained from the
        engine through the compute path as in Factor. Without variables the line starts
        empty.
        """
        pending = self.calculating
        assert pending is not None
        if not request.strip():
            self._end_prompt(done=False)
            return
        try:
            self.session.reads(request)
        except DeriveSyntaxError as error:
            self._refused(error)
            return
        pending.request = request
        self._compute(
            READING,
            partial(self.session.variables, request),
            self._calculus_variables,
        )

    def _calculus_variables(self, outcome: Outcome) -> None:
        """The variables are known: ask which one, offering the primary one."""
        pending = self.calculating
        assert pending is not None
        if isinstance(outcome.error, DeriveSyntaxError):
            self._refused(outcome.error)
            return
        if outcome.error is not None:
            self._end_prompt(_reported(outcome))
            return
        variables: tuple[str, ...] = outcome.value  # type: ignore[assignment]
        self._prompt(
            MODE_CALCULUS_VARIABLE,
            CALCULUS_VARIABLE_PROMPT.format(word=pending.command.word),
            variables[0] if variables else "",
            ENTER_VARIABLE,
        )

    def _calculus_variable(self, text: str) -> None:
        """Accept the variable answer, which must be a variable.

        As in Derive, anything else is refused silently, with no message or beep, and
        the cursor moves to the start so the name can be typed over.
        """
        pending = self.calculating
        assert pending is not None
        if not self.session.is_variable(text):
            line = self.query_one("#prompt-input", Input)
            line.focus()
            line.cursor_position = 0
            return
        pending.variable = text.strip()
        self._hide_prompt()
        self.mode = MODE_MENU
        self._ask(
            pending.command.dialog,
            self._calculus_answered,
            self._calculus_refuses,
            alone=True,
        )

    def _calculus_refuses(self, values: dict[str, str | int]) -> str | None:
        """The field of the final dialog the current command refuses, if any."""
        pending = self.calculating
        assert pending is not None
        return pending.command.refuses(values)

    def _calculus_answered(self, values: dict[str, str | int]) -> None:
        """The final dialog is answered: wrap the head around the expression and append
        it, computing nothing."""
        pending = self.calculating
        assert pending is not None
        self.calculating = None
        command = pending.command
        arguments = (pending.variable, *command.arguments(values))
        self._write(
            partial(
                self.session.calculus,
                command.head,
                command.prefix,
                pending.request,
                arguments,
            )
        )

    # -- soLve -------------------------------------------------------------
    #
    # Up to three questions, depending on the answers: an expression, then variables
    # one at a time, then, only in Approximate precision (the one mode that searches),
    # the interval. See `_variables_wanted` for how many variables are asked for.

    def _command_solve(self) -> None:
        """Ask which expression to solve, offering the highlighted one."""
        self.solving = Solving()
        offered = self._offered_label()
        self._prompt(MODE_SOLVE, SOLVE_PROMPT, offered, ENTER_TO_DERIVE, keep=1)

    def _solve_expression(self, request: str) -> None:
        """The expression is known; determine what else to ask.

        The equation count comes cheaply from the tree; the variables come from the
        engine, through the compute path as in Factor.
        """
        pending = self.solving
        assert pending is not None
        if not request.strip():
            self._end_prompt()
            return
        try:
            equations = self.session.equations(request)
        except DeriveSyntaxError as error:
            self._refused(error)
            return
        pending.request = request
        self._compute(
            READING,
            partial(self.session.solve_variables, request),
            partial(self._solve_planned, equations),
        )

    def _solve_planned(self, equations: int, outcome: Outcome) -> None:
        """The variables are known: ask the next question, or run the command."""
        pending = self.solving
        assert pending is not None
        if isinstance(outcome.error, DeriveSyntaxError):
            self._refused(outcome.error)
            return
        if outcome.error is not None:
            self._end_prompt(_reported(outcome))
            return
        variables: tuple[str, ...] = outcome.value  # type: ignore[assignment]
        pending.remaining = variables
        pending.wanted = _variables_wanted(equations, len(variables))
        if pending.wanted:
            self._ask_solve_variable()
        else:
            self._solve_bounds()

    def _ask_solve_variable(self) -> None:
        """Show the variable line, offering the most significant remaining variable."""
        pending = self.solving
        assert pending is not None
        offered = pending.remaining[0] if pending.remaining else ""
        self._prompt(
            MODE_SOLVE_VARIABLE, SOLVE_VARIABLE_PROMPT, offered, ENTER_VARIABLE
        )

    def _solve_variable(self, text: str) -> None:
        """One answer to a variable question.

        Anything but a variable is refused silently, with the cursor moved to the start,
        as on other variable lines.
        """
        pending = self.solving
        assert pending is not None
        if not self.session.is_variable(text):
            line = self.query_one("#prompt-input", Input)
            line.focus()
            line.cursor_position = 0
            return
        chosen = text.strip()
        pending.chosen += (chosen,)
        pending.remaining = tuple(n for n in pending.remaining if n != chosen)
        if len(pending.chosen) < pending.wanted:
            self._ask_solve_variable()
        else:
            self._solve_bounds()

    def _solve_bounds(self) -> None:
        """Ask for the interval, only in Approximate precision."""
        if str(self.settings["Precision"]) != "Approximate":
            self._run_solve()
            return
        self._hide_prompt()
        self.mode = MODE_MENU
        self._ask(
            menus.SOLVE_BOUNDS, self._solve_bounded, self._solve_refuses, alone=True
        )

    def _solve_refuses(self, values: dict[str, str | int]) -> str | None:
        """Refuse a blank bound."""
        return _needed(values, "SolveLower", "SolveUpper")

    def _solve_bounded(self, values: dict[str, str | int]) -> None:
        self._run_solve((_text(values, "SolveLower"), _text(values, "SolveUpper")))

    def _run_solve(self, bounds: tuple[str, str] | None = None) -> None:
        pending = self.solving
        assert pending is not None
        self.solving = None
        self._compute(
            SOLVING,
            partial(self.session.solve, pending.request, pending.chosen, bounds),
            self._solved,
        )

    def _solved(self, outcome: Outcome) -> None:
        """Append the solutions, or report that there were none."""
        if outcome.error is None and not outcome.value:
            self._end_prompt(NO_SOLUTIONS)
            return
        self._appended(outcome)

    # -- Declare -----------------------------------------------------------
    #
    # All four commands pass what they collected to the session, which writes and
    # authors the expression, and then return to the command menu. They differ in
    # their questions.

    def _command_declare_variable(self) -> None:
        self._prompt(
            MODE_VARIABLE_NAME, VARIABLE_NAME_PROMPT, "", ENTER_VARIABLE_NAME, alone=False
        )

    def _variable_name(self, text: str) -> None:
        """The name is known; ask what to declare it as.

        A blank line abandons the command. A name that can't be declared (a predefined
        function or constant) is refused and asked again, as in Derive.
        """
        name = text.strip()
        if not name:
            self._end_prompt(done=False)
            return
        if not self.session.declarable(name):
            self._refuse_name()
            return
        self.declaring = Declaring(name)
        self._ask_domain()

    def _ask_domain(self) -> None:
        """Show the domain menu, opened on the variable's current domain."""
        pending = self.declaring
        assert pending is not None
        self._open_question(
            menus.DECLARE_VARIABLE,
            menus.domain_word(self.session.declared_as(pending.name)),
            menus.SELECT_DOMAIN.format(name=pending.name),
        )

    def _chose_domain(self, word: str) -> None:
        """Handle Value or one of the domains.

        Only Integer and Real take an interval; the others complete the command.
        """
        pending = self.declaring
        assert pending is not None
        self.stack.pop()
        if word == sessions.VALUE:
            self._prompt(
                MODE_VARIABLE_VALUE,
                VARIABLE_VALUE_PROMPT,
                "",
                ENTER_DEFINITION,
                alone=False,
            )
            return
        kind = menus.DOMAIN_OF_WORD.get(word, word)
        pending.kind = kind
        if kind not in menus.BOUNDED_DOMAINS:
            self._declared(lambda: self.session.declare_domain(pending.name, kind))
            return
        self._open_question(
            menus.DECLARE_INTERVAL,
            self.session.declared_interval(pending.name),
            menus.SELECT_INTERVAL.format(name=pending.name),
        )

    def _chose_interval(self, word: str) -> None:
        """Handle a named interval, All, or Interval (bounds to be entered)."""
        pending = self.declaring
        assert pending is not None
        self.stack.pop()
        if word == sessions.INTERVAL:
            self._ask(
                menus.variable_bounds(pending.name, self.session.bounds_of(pending.name)),
                self._chose_bounds,
                self._both_bounds,
            )
            return
        bounds = sessions.NAMED_INTERVALS.get(word)
        self._declared(
            lambda: self.session.declare_domain(pending.name, pending.kind, bounds)
        )

    def _both_bounds(self, values: dict[str, str | int]) -> str | None:
        return next(
            (
                setting
                for setting in ("BoundLow", "BoundHigh")
                if not self.session.is_bound(str(values[setting]))
            ),
            None,
        )

    def _chose_bounds(self, values: dict[str, str | int]) -> None:
        pending = self.declaring
        assert pending is not None
        bounds = sessions.Bounds(
            str(values["BoundLow"]),
            str(values["BoundHigh"]),
            menus.closed(values["StrictLow"]),
            menus.closed(values["StrictHigh"]),
        )
        self._declared(
            lambda: self.session.declare_domain(pending.name, pending.kind, bounds)
        )

    def _variable_value(self, text: str) -> None:
        """Assign the value; a blank line leaves the variable unassigned."""
        pending = self.declaring
        assert pending is not None
        self._declared(lambda: self.session.declare_value(pending.name, text))

    def _command_declare_function(self) -> None:
        self._prompt(
            MODE_FUNCTION_NAME, FUNCTION_NAME_PROMPT, "", ENTER_FUNCTION_NAME, alone=False
        )

    def _function_name(self, text: str) -> None:
        name = text.strip()
        if not name:
            self._end_prompt(done=False)
            return
        if not self.session.declarable(name):
            self._refuse_name()
            return
        self.defining = Defining(name)
        # A function the session defines offers its definition, to edit or replace.
        offered = self.session.function_definition(name)
        self._prompt(
            MODE_FUNCTION_VALUE,
            FUNCTION_VALUE_PROMPT,
            offered,
            ENTER_DEFINITION,
            alone=False,
        )

    def _function_value(self, text: str) -> None:
        """Define the function; a blank line declares an arbitrary function."""
        pending = self.defining
        assert pending is not None
        if not text.strip():
            self._ask_function_variable()
            return
        self._declared(lambda: self.session.declare_function(pending.name, text))

    def _ask_function_variable(self) -> None:
        self._prompt(
            MODE_FUNCTION_VARIABLE,
            FUNCTION_VARIABLE_PROMPT,
            "",
            ENTER_FUNCTION_VARIABLE,
            alone=False,
        )

    def _function_variable(self, text: str) -> None:
        """Add an arbitrary function's variable; a blank line ends the list.

        With no variables, Derive writes `g :=`, leaving the name an unassigned
        variable.
        """
        pending = self.defining
        assert pending is not None
        name = text.strip()
        if not name:
            self._declared(
                lambda: self.session.declare_arbitrary(pending.name, pending.variables)
            )
            return
        if not self.session.declarable(name):
            self._beep()
            self._ask_function_variable()
            return
        pending.variables += (name,)
        self._ask_function_variable()

    def _command_declare_matrix(self) -> None:
        self._ask(menus.matrix_size(*self.matrix_size), self._chose_size)

    def _chose_size(self, values: dict[str, str | int]) -> None:
        rows, columns = int(values["MatrixRows"]), int(values["MatrixColumns"])
        self.matrix_size = (rows, columns)
        self.entering = Entering(columns, rows)
        self._ask_element()

    def _command_declare_vector(self) -> None:
        self._ask(menus.vector_dimension(self.dimension), self._chose_dimension)

    def _chose_dimension(self, values: dict[str, str | int]) -> None:
        dimension = int(values["VectorDimension"])
        self.dimension = dimension
        self.entering = Entering(dimension)
        self._ask_element()

    def _ask_element(self) -> None:
        """Ask for the next element."""
        pending = self.entering
        assert pending is not None
        row, column = pending.place
        if pending.rows is None:
            message = ENTER_VECTOR_ELEMENT.format(number=column)
            self._prompt(MODE_ELEMENT, VECTOR_ELEMENT_PROMPT, "", message, alone=False)
            return
        message = ENTER_MATRIX_ELEMENT.format(row=row, column=column)
        self._prompt(
            MODE_ELEMENT, MATRIX_ELEMENT_PROMPT, MATRIX_ZERO, message, alone=False
        )

    def _element(self, text: str) -> None:
        """One element of the vector or matrix being entered.

        A blank line abandons the whole command, as in Derive, since elements can't be
        missing.
        """
        pending = self.entering
        assert pending is not None
        if not text.strip():
            self._end_prompt(done=False)
            return
        try:
            self.session.reads(text)
        except DeriveSyntaxError as error:
            self._refused(error)
            return
        pending.elements += (text.strip(),)
        if len(pending.elements) < pending.wanted:
            self._ask_element()
            return
        if pending.rows is None:
            self._declared(lambda: self.session.declare_vector(pending.elements))
        else:
            self._declared(lambda: self.session.declare_matrix(pending.grid))

    def _refuse_name(self) -> None:
        """Beep and clear the line to ask for the name again."""
        self._beep()
        self.query_one("#prompt-input", Input).value = ""

    def _declared(self, declare: Callable[[], object]) -> None:
        """Run a Declare command and return to the command menu.

        An unparsable line leaves the prompt up for correction, as with Author. Only
        commands that read a line can raise, since names and bounds were validated when
        entered.
        """
        try:
            declare()
        except DeriveSyntaxError as error:
            self._refused(error)
            return
        self._end_prompt()

    def _open_question(self, menu: Menu, word: str, asks: str) -> None:
        """Show a question menu, opened on the current answer `word`.

        The previous question was already popped, so Esc always abandons the whole
        command.
        """
        self._hide_prompt()
        self.mode = MODE_MENU
        index = menu.words.index(word) if word in menu.words else 0
        self.stack.append(MenuCursor(menu, index, asks))
        self.message = asks
        self.refresh_screen()

    # -- Manage ------------------------------------------------------------
    #
    # The four Manage commands that aren't settings screens. Renumber, Annotate and
    # Ordering modify the session without appending to the history. Substitute derives
    # an expression and asks like Factor and Expand.

    def _command_renumber(self) -> None:
        """Renumber the labels in sequence, immediately and without a message."""
        self.session.renumber()
        self._done_with_menu()

    def _command_annotate(self) -> None:
        """Ask which expression to annotate, offering the highlighted one.

        With an empty history it does nothing, and prose, which has no annotation, it
        beeps at.
        """
        entry = self.session.selected_entry
        if entry is None:
            if self.session.selected_note is not None:
                self._beep()
            self._done_with_menu()
            return
        self._ask(
            menus.annotate_entry(entry.number),
            self._annotating,
            self._annotated,
            alone=True,
        )

    def _annotated(self, values: dict[str, str | int]) -> str | None:
        return self._names_nothing(values, "AnnotateExpression")

    def _annotating(self, values: dict[str, str | int]) -> None:
        """The expression is chosen; ask for the annotation, offering the current one."""
        number = int(values["AnnotateExpression"])
        entry = self.session.numbered(number)
        assert entry is not None
        self.annotating = number
        self._prompt(
            MODE_ANNOTATION, ANNOTATION_PROMPT, entry.annotation, ENTER_ANNOTATION
        )

    def _annotate(self, text: str) -> None:
        """Set the entry's annotation from the line.

        A blank line sets a blank annotation, the only way to clear one. Esc abandons
        the command, as on any prompt line.
        """
        number, self.annotating = self.annotating, None
        assert number is not None
        self.session.annotate(number, text)
        self._end_prompt()

    def _command_ordering(self) -> None:
        """Ask for the variable order list, offering the current one."""
        self._prompt(
            MODE_ORDER,
            ORDER_PROMPT,
            " ".join(self.session.order),
            ENTER_ORDER,
            alone=False,
        )

    def _ordered(self, text: str) -> None:
        """Set the variable order from the line.

        Anything other than a list of variable names beeps and stays up for
        correction. Unlike the Manage settings screens, nothing is recorded in the
        history.
        """
        names = self.session.order_list(text)
        if names is None:
            self._beep()
            return
        self.session.order = names
        self._end_prompt()

    def _command_substitute(self) -> None:
        """Ask which expression to substitute into, offering the highlighted one."""
        self.substituting = Substituting()
        offered = self._offered_label()
        self._prompt(
            MODE_SUBSTITUTE, SUBSTITUTE_PROMPT, offered, ENTER_TO_DERIVE, keep=1
        )

    def _substitute_expression(self, request: str) -> None:
        """The expression is known; determine what else to ask.

        A highlighted subexpression needs one replacement. A whole expression needs a
        value per variable; without variables the command ends with the Manage menu up.
        """
        pending = self.substituting
        assert pending is not None
        if not request.strip():
            self._end_prompt()
            return
        try:
            pending.part = self.session.substitutes_part(request)
        except DeriveSyntaxError as error:
            self._refused(error)
            return
        pending.request = request
        if pending.part:
            self._ask_value()
            return
        self._compute(
            READING,
            partial(self.session.variables, request),
            self._substitute_variables,
        )

    def _substitute_variables(self, outcome: Outcome) -> None:
        """The variables are known: ask about the first, if any."""
        pending = self.substituting
        assert pending is not None
        if isinstance(outcome.error, DeriveSyntaxError):
            self._refused(outcome.error)
            return
        if outcome.error is not None:
            self._end_prompt(_reported(outcome))
            return
        pending.remaining = outcome.value  # type: ignore[assignment]
        if pending.remaining:
            self._ask_value()
        else:
            self._end_prompt(done=False)

    def _ask_value(self) -> None:
        """Ask for the next value.

        A variable's line offers its own name, so Enter leaves it unchanged. A
        subexpression's line starts empty, with the message line naming it.
        """
        pending = self.substituting
        assert pending is not None
        name = SUBEXPRESSION if pending.part else pending.remaining[0]
        self._prompt(
            MODE_SUBSTITUTE_VALUE,
            SUBSTITUTE_VALUE_PROMPT,
            "" if pending.part else name,
            ENTER_REPLACEMENT.format(name=name),
        )

    def _substitute_value(self, text: str) -> None:
        """One answer to a value question.

        An unparsable line stays up for correction, as with Author. A blank line leaves
        the variable unchanged and moves on; for a subexpression it abandons the
        command rather than appending a copy.
        """
        pending = self.substituting
        assert pending is not None
        blank = not text.strip()
        if not blank:
            try:
                self.session.reads(text)
            except DeriveSyntaxError as error:
                self._refused(error)
                return
        if pending.part:
            if blank:
                self._end_prompt(done=False)
            else:
                self.substituting = None
                self._write(partial(self.session.substitute_part, pending.request, text))
            return
        name, *rest = pending.remaining
        pending.values += ((name, text),)
        pending.remaining = tuple(rest)
        if pending.remaining:
            self._ask_value()
        else:
            self.substituting = None
            self._write(
                partial(self.session.substitute, pending.request, dict(pending.values))
            )

    def _write(self, run: Callable[[bool], Awaitable[object]]) -> None:
        """Append what Substitute, Build or Calculus wrote, and end the command.

        `run` is told whether the command was finished with Ctrl-Enter, whose mark is
        cleared so the general path doesn't simplify again. Plain Enter computes
        nothing, but goes through the compute path all the same, which Ctrl-Enter
        needs. An unparsable value is reported by the completion handler, since the
        prompt may be gone by then.
        """
        simplified = self.simplifying is not None
        self.simplifying = None
        self._compute(
            SIMPLIFYING if simplified else WRITING,
            partial(run, simplified),
            self._appended,
        )

    # -- Transfer ----------------------------------------------------------

    def _command_save(self) -> None:
        """Save the worksheet as a math file, asking for the block if Range is Some.

        A history without entries is saved when the session has hidden definitions,
        which are then all the file holds, as there is no block to ask for.
        """
        if not self.session.entries and self.session.hidden():
            self.block = (None, None)
            self._ask_file(SAVE_PROMPT, self._save, worksheet.SUFFIX)
            return
        self._begin_save(SAVE_PROMPT, self._save, worksheet.SUFFIX)

    def _chose_block(
        self,
        label: str,
        command: Callable[[str], None],
        suffix: str,
        values: dict[str, str | int],
    ) -> None:
        self.block = (int(values["SaveFirst"]), int(values["SaveLast"]))
        self._ask_file(label, command, suffix)

    def _command_save_source(self, language: Language) -> None:
        """Save the worksheet as source code, asking for the block if Range is Some.

        Same as `Transfer Save Derive` except for the notation and extension.
        """
        self._begin_save(
            SAVE_SOURCE_PROMPT.format(word=language.word.upper()),
            partial(self._save_source, language),
            language.suffix,
        )

    def _command_save_markdown(self) -> None:
        """Save the worksheet as a Markdown document, asking for the block if Range is
        Some."""
        self._begin_save(
            SAVE_SOURCE_PROMPT.format(word="MARKDOWN"),
            self._save_markdown,
            markdown.SUFFIX,
        )

    def _command_printer(self, preview: bool) -> None:
        """Print the worksheet, or with Range Selected, the highlighted entries,
        through the print dialog, after a preview if `preview`.

        The command is over once the dialog is asked for, and how the dialog went is
        shown when it closes.
        """
        chosen = self._printed()
        if chosen is None:
            return
        self.session.print_pages(self._print_reported, chosen, preview)
        del self.stack[1:]
        self._restart_menu()
        self._return_to_menu(PRINTING)

    def _print_reported(self, message: str) -> None:
        """Show how printing went, from whatever thread learned it."""
        if threading.get_ident() == self._on_loop:
            self.call_next(self._set_message, message)
            return
        self.call_from_thread(self._set_message, message)

    def _printed(self) -> Sequence[int] | None:
        """The indices of the entries to print: all of them, or with Range Selected,
        the highlighted ones. With none, beep, say why, and return None."""
        selected = self.settings["PrintRange"] == "Selected"
        entries = self.session.entries
        chosen = self.session.selection if selected else range(len(entries))
        if chosen:
            return chosen
        self._beep()
        self._set_message(NOTHING_SELECTED_TO_PRINT if entries else NOTHING_TO_PRINT)
        return None

    def _command_print(self) -> None:
        """Print the worksheet to a PDF document, or with Range Selected, the
        highlighted entries.

        The name offered is the worksheet's with the document's extension, so that
        accepting it never writes the document over the worksheet.
        """
        if self._printed() is None:
            return
        offered = None
        if self.session.file is not None:
            offered = str(self.session.file.with_suffix(printout.SUFFIX))
        self._ask_file(PRINT_PROMPT, self._print, printout.SUFFIX, offered)

    def _begin_save(
        self, label: str, command: Callable[[str], None], suffix: str
    ) -> None:
        """Ask for the block to save if Range is Some, then the file name.

        With an empty history it just beeps, as in Derive.
        """
        if not self.session.entries:
            self._beep()
            return
        if self.settings["SaveRange"] != "Some":
            self.block = (None, None)
            self._ask_file(label, command, suffix)
            return
        numbers = [
            entry.number
            for entry in self.session.entries
            if isinstance(entry, sessions.Entry)
        ] or [1]
        self._ask(
            menus.save_block(numbers[0], numbers[-1]),
            partial(self._chose_block, label, command, suffix),
        )

    def _command_load(self) -> None:
        self._read_file(LOAD_PROMPT, self._load, worksheet.READABLE)

    def _command_merge(self) -> None:
        self._read_file(MERGE_PROMPT, self._merge, worksheet.READABLE)

    def _command_load_data(self) -> None:
        self._read_file(LOAD_DATA_PROMPT, self._load_data, worksheet.DATA_SUFFIX)

    def _command_load_utility(self) -> None:
        self._read_file(LOAD_UTILITY_PROMPT, self._load_utility, worksheet.READABLE)

    def _command_save_state(self) -> None:
        self._ask_file(
            SAVE_STATE_PROMPT, self._save_state, state.SUFFIX, offered=self.state_file
        )

    def _command_load_state(self) -> None:
        self._read_file(
            LOAD_STATE_PROMPT, self._load_state, state.SUFFIX, offered=self.state_file
        )

    def _read_file(
        self,
        label: str,
        command: Callable[[str], None],
        suffix: str | tuple[str, ...] = worksheet.SUFFIX,
        offered: str | None = None,
    ) -> None:
        """Ask for the file a command reads: in the `chooser`'s dialog if there is one
        and it opens, else at the name prompt, as `_ask_file`.

        A file picked runs the command as if its name had been typed at the prompt, and
        a dismissed dialog abandons the command as Esc at the prompt does. Only the name
        of the file picked comes back, and the chooser stores the file where that name
        finds it.
        """
        if self.chooser is not None:
            choosing = partial(self._ask_name, label, command, suffix)
            suffixes = (suffix,) if isinstance(suffix, str) else suffix
            self.choosing = choosing
            if self.chooser(
                suffixes,
                partial(self._chose_file, choosing, suffixes[0]),
                partial(self._dismissed_file, choosing),
            ):
                self._set_message(CHOOSING_FILE)
                return
            self.choosing = None
        self._ask_file(label, command, suffix, offered)

    def _chose_file(
        self, choosing: Callable[[str], None], suffix: str, name: str
    ) -> str | None:
        """Take the name of the file picked in the dialog, returning the name the
        command reads it by, or None if the command no longer wants it.

        It doesn't once the program has moved on, which a dialog that never reported
        its dismissal allows. The chooser calls this from outside the app's loop, so the
        command is scheduled on the loop rather than run here.

        The name read by is the one picked, except that a name without an extension
        gets `suffix`: at the prompt such a name is one with the command's extension, so
        a file picked without one would otherwise not be found under its own name.
        """
        if self.choosing is not choosing or self.mode != MODE_MENU:
            return None
        self.choosing = None
        named = str(worksheet.path_of(name, suffix))
        self.call_next(self._picked, choosing, named)
        return named

    def _picked(self, choosing: Callable[[str], None], name: str) -> None:
        """Put the name of the file picked on the command's prompt, and enter it.

        A file that can't be read leaves the prompt up with its name, as a typed one
        does. Enter comes once the line has taken the focus, which it does after this
        returns, and which would otherwise outlast a command that hid the line.
        """
        choosing(name)
        self.call_later(self._enter_picked, name)

    def _enter_picked(self, name: str) -> None:
        if self.mode == MODE_FILE:
            self._named(name)

    def _dismissed_file(self, choosing: Callable[[str], None]) -> None:
        """Abandon the command whose dialog was dismissed, as Esc at its prompt does."""
        if self.choosing is not choosing:
            return
        self.choosing = None
        self.call_next(partial(self._end_prompt, done=False))

    def _ask_file(
        self,
        label: str,
        command: Callable[[str], None],
        suffix: str | tuple[str, ...] = worksheet.SUFFIX,
        offered: str | None = None,
    ) -> None:
        """Show the prompt band for a command that takes a file name.

        As in Derive, the session's last file is offered, so saving again is one
        keystroke. The State commands offer the last state file instead.

        The line completes files ending in `suffix`, or in any of several, and
        directories.
        """
        if offered is None:
            offered = "" if self.session.file is None else str(self.session.file)
        self._ask_name(label, command, suffix, offered)

    def _ask_name(
        self,
        label: str,
        command: Callable[[str], None],
        suffix: str | tuple[str, ...],
        offered: str,
    ) -> None:
        """Show the file prompt with `offered` on the line; see `_ask_file`."""
        self.file_command = command
        self.file_suffix = suffix
        self._close_list()
        self._prompt(MODE_FILE, label, offered, ENTER_FILE, alone=False)
        self.query_one("#prompt-input", Input).suggester = FileNames(suffix)

    # -- name completion and browsing -----------------------------------------

    def _author_key(self, key: str) -> bool:
        """Handle completion in order with the edits on the Author line."""
        if self.mode not in (MODE_AUTHOR, MODE_EDIT):
            return False
        self._filter_author()
        if self.browser is not None:
            return self._list_key(key)
        if key == "tab":
            return self._complete_author()
        if key in LIST_MOVES:
            movement = LIST_MOVES[key]
            if self._several_rows and movement in TEXT_MOVES:
                return False
            self._walk_prompt(movement)
            return True
        return False

    def _author_state(self) -> ParseState:
        """The state under which the Author or F2 line will be read."""
        editing = self.editing
        if isinstance(editing, sessions.Editing):
            return editing.state
        return self.session.state

    def _author_matches(self) -> tuple[str, list[str]]:
        """The name being typed and what it could denote on this line."""
        line = self.query_one(AuthorText)
        state = self._author_state()
        prefix = name_prefix(line.before_cursor, state.input_base)
        return prefix, state.completions(prefix) if prefix else []

    def _complete_author(self) -> bool:
        """Complete a name or let Tab indent where there is none."""
        line = self.query_one(AuthorText)
        if not line.selection.is_empty:
            return False
        prefix, matches = self._author_matches()
        if not prefix:
            return False
        if not matches:
            self._beep()
            return True
        browser = self.browser = AuthorNames(
            prefix,
            matches,
            before=line.before_cursor.removesuffix(prefix),
            after=line.text[line.cursor_position :],
            original=prefix,
            message=self.message,
        )
        if len(matches) == 1:
            self._take_name()
            return True
        shared = _shared_prefix(matches)
        if len(shared) > len(prefix):
            browser.prefix = shared
            line.complete(len(browser.before), shared)
        self._draw_list()
        return True

    def on_text_area_selection_changed(self, event: AuthorText.SelectionChanged) -> None:
        self._filter_author()

    def on_text_area_changed(self, event: AuthorText.Changed) -> None:
        self._filter_author()

    def _filter_author(self) -> None:
        """Follow edits of the prefix. Moving elsewhere ends completion."""
        browser = self.browser
        if not isinstance(browser, AuthorNames):
            return
        line = self.query_one(AuthorText)
        if (
            not line.selection.is_empty
            or line.text[line.cursor_position :] != browser.after
        ):
            self._close_list()
            return
        if line.before_cursor == browser.before + browser.insertion:
            return
        prefix, matches = self._author_matches()
        if not matches or line.before_cursor != browser.before + prefix:
            self._close_list()
            return
        browser.prefix = browser.original = prefix
        browser.matches = matches
        browser.at = None
        self._draw_list()

    def _file_key(self, key: str) -> bool:
        """Handle file keys on the prompt line, in order with the user's edits."""
        if self.mode != MODE_FILE:
            return False
        if self.browser is None and key in LIST_MOVES:
            self._walk_prompt(LIST_MOVES[key])
            return True
        # A preceding edit may still have its Input.Changed message in flight.
        if self.browser is not None:
            self._filter_files(self.query_one(PromptLine).value)
        if key == "tab":
            self._complete_file()
            return True
        return self.browser is not None and self._list_key(key)

    def _list_key(self, key: str) -> bool:
        """Keys shared by the Author and file completion lists."""
        browser = self.browser
        assert browser is not None
        if key == "escape":
            if isinstance(browser, AuthorNames):
                self.query_one(AuthorText).complete(len(browser.before), browser.original)
            else:
                self._put_file(browser.prefix)
            self._close_list()
        elif key == "enter" or (key == "tab" and browser.count == 1):
            self._take_name()
        elif key in ("down", "up", "tab", "shift+tab"):
            self._step_name(1 if key in ("down", "tab") else -1, tab=key.endswith("tab"))
        elif key in ("pageup", "pagedown"):
            rows = self.query_one(CompletionList).visible_rows(browser.count)
            by = rows if key == "pagedown" else -rows
            if browser.count:
                at = browser.first if browser.at is None else browser.at
                browser.at = max(0, min(at + by, browser.count - 1))
                self._preview()
        else:
            return False
        return True

    def _complete_file(self) -> None:
        """Complete a prefix, or browse on an empty line or an offered name."""
        line = self.query_one(PromptLine)
        value = line.value
        browser = self.browser
        if value == "~" or value.rpartition("/")[2] == "..":
            self._put_file(value + "/")
            self._list_files(value + "/")
            return
        if browser is not None:
            shared = _shared_prefix(browser.matches)
            if browser.at is None and len(shared) > len(value):
                self._put_file(shared)
                self._list_files(shared)
            else:
                self._step_name(1, tab=True)
            return
        if value and self.offering == (value, line.selection):
            # A prefilled path may use native separators on Windows.
            value = Path(value).as_posix()
            directory = value[: value.rfind("/") + 1]
            self._list_files(directory, choose=value)
            # Typing a sibling name replaces just the last component.
            line.selection = Selection(len(directory), len(line.value))
            return
        if not value or value.endswith("/"):
            self._list_files(value)
            return
        found = worksheet.matches(value, self.file_suffix)
        if len(found) == 1 and found[0] != value:
            self._put_file(found[0])
            if found[0].endswith("/"):
                self._list_files(found[0])
            return
        if found:
            value = _shared_prefix(found)
            self._put_file(value)
        else:
            self._beep()
        self._list_files(value, found=found)

    def _step_name(self, by: int, *, tab: bool = False) -> None:
        assert self.browser is not None
        self.browser.step(by, tab=tab)
        self._preview()

    def _preview(self) -> None:
        browser = self.browser
        assert browser is not None
        if isinstance(browser, AuthorNames):
            self.query_one(AuthorText).complete(len(browser.before), browser.insertion)
        else:
            self._put_file(browser.value)
        self._draw_list()

    def _take_name(self) -> None:
        """Take a name without submitting the line, or enter a chosen directory.

        On a file prompt with no selection, keep what was typed. Taking an implicit first
        match could overwrite an existing file when saving under a new name.
        """
        browser = self.browser
        assert browser is not None
        if isinstance(browser, AuthorNames):
            if browser.at is None:
                browser.at = 0
            line = self.query_one(AuthorText)
            line.complete(len(browser.before), browser.insertion)
            if browser.insertion != browser.value:
                line.cursor_position += browser.after.index("(") + 1
            self._close_list()
            return
        value = browser.value
        self._put_file(value)
        if browser.at is not None and (not value or value.endswith("/")):
            self._list_files(value)
        else:
            self._close_list()

    def _list_files(
        self, prefix: str, *, choose: str | None = None, found: list[str] | None = None
    ) -> None:
        """List the matches, including a way up even in an empty directory."""
        if found is None:
            found = worksheet.matches(prefix, self.file_suffix)
        parent = _parent(prefix) if not prefix or prefix.endswith("/") else None
        browser = self.browser = NameList(prefix, found, parent)
        value = prefix if choose is None else choose
        if value in found:
            browser.prefix = value
            browser.at = browser.first + found.index(value)
        if choose is not None:
            self._put_file(browser.value)
        self._draw_list()

    def _author_labels(self, matches: list[str]) -> tuple[list[str], dict[str, str]]:
        """Show the parameters in the list only. The line gets just `name(`."""
        state = self._author_state()
        help_text = helps.document()
        labels = []
        descriptions = {}
        for match in matches:
            if not match.endswith("("):
                labels.append(match)
                if match not in state.variables and match in help_text.value_descriptions:
                    descriptions[match] = help_text.value_descriptions[match]
                continue
            name = match[:-1]
            if name in state.functions:
                function = state.functions[name]
                parameters = "..." if function.variadic else ", ".join(function.params)
                description = "user-defined function"
            else:
                info = help_text.functions.get(name)
                if info is None:
                    labels.append(match)
                    continue
                parameters, description = info.parameters, info.description
            label = f"{match}{parameters})"
            labels.append(label)
            descriptions[label] = description
        return labels, descriptions

    def _draw_list(self) -> None:
        browser = self.browser
        assert browser is not None
        listing = self.query_one(CompletionList)
        listing.display = True
        listing.styles.height = listing.rows_for(browser.count)
        hint = "↑↓ choose   TAB/Shift-TAB cycle   ENTER select   ESC cancel"
        if isinstance(browser, AuthorNames):
            labels, descriptions = self._author_labels(browser.matches)
            listing.show(labels, browser.at, "Completions", descriptions)
            self._set_message(hint)
            return
        directory = browser.prefix[: browser.prefix.rfind("/") + 1]
        names = [name[len(directory) :] for name in browser.matches]
        if browser.parent is not None:
            names.insert(0, "..")
        listing.show(names, browser.at, directory or "./")
        if not browser.count:
            hint = "No matching files   ENTER keep typed name   ESC close"
        elif not browser.matches and browser.at is None:
            hint = "No matching files   ↑↓ choose parent   ESC close"
        elif browser.at is None:
            hint = "↑↓ choose   TAB complete   ENTER keep typed name   ESC close"
        self._set_message(hint)

    def _close_list(self) -> None:
        if self.browser is None:
            return
        self._set_message(self.browser.message)
        self.browser = None
        listing = self.query(CompletionList)
        if listing:
            listing.first().display = False

    def _put_file(self, name: str) -> None:
        """Put a name on the line without treating a preview as a typed prefix."""
        line = self.query_one(PromptLine)
        line.value = name
        line.cursor_position = len(name)

    def _save(self, name: str) -> None:
        path = worksheet.path_of(name)
        self._writing(path, lambda: self.session.save(path, *self.block))

    def _save_source(self, language: Language, name: str) -> None:
        path = worksheet.path_of(name, language.suffix)
        self._writing(path, lambda: self.session.save_source(path, language, *self.block))

    def _save_markdown(self, name: str) -> None:
        path = worksheet.path_of(name, markdown.SUFFIX)
        self._writing(path, lambda: self.session.save_markdown(path, *self.block))

    def _print(self, name: str) -> None:
        path = worksheet.path_of(name, printout.SUFFIX)
        chosen = self._printed()
        self._writing(path, lambda: self.session.print_document(path, chosen))

    def _save_state(self, name: str) -> None:
        path = worksheet.path_of(name, state.SUFFIX)
        owned = worksheet.absolute(path) in self.state_files
        self._writing(path, partial(self._write_state, path), owned)

    def _write_state(self, path: Path) -> None:
        """Write the state file, which the State commands offer from then on, and which
        is this run's own."""
        self.session.save_state(path)
        self.state_file = str(path)
        self.state_files.add(worksheet.absolute(path))

    def _writing(
        self, path: Path, write: Callable[[], object], owned: bool | None = None
    ) -> None:
        """Run a save to `path`, first asking whether to replace a file already there
        unless it is `owned`, which by default means the session's own (see
        `Session.owns`).

        Any answer but Y returns to the name, to be corrected. A directory is not asked
        about, since writing it fails anyway.
        """
        if owned is None:
            owned = self.session.owns(path)
        storage = platform.current().storage()
        if owned or not storage.exists(path) or storage.is_directory(path):
            self._written(write)
            return
        self._confirm_on_line(partial(self._written, write), REPLACE_PROMPT, ENTER_FILE)

    def _written(self, write: Callable[[], object]) -> None:
        """Run a save, leaving the name up for correction if writing fails."""
        try:
            write()
        except OSError:
            self._refuse_file(CANNOT_WRITE)
            return
        self._end_prompt(self.session.take_notice() or ENTER_OPTION)

    def _load(self, name: str) -> None:
        self._read(name, self.session.load)

    def _merge(self, name: str) -> None:
        self._read(name, self.session.merge)

    def _load_data(self, name: str) -> None:
        self._read(name, self.session.load_data, worksheet.DATA_SUFFIX)

    def _load_utility(self, name: str) -> None:
        self._read(name, self.session.load_utility)

    def _load_state(self, name: str) -> None:
        if self._read(name, self.session.load_state, state.SUFFIX, UNSET):
            path = worksheet.path_of(name, state.SUFFIX)
            self.state_file = str(path)
            self.state_files.add(worksheet.absolute(path))

    def _read(
        self,
        name: str,
        command: Callable[[Path], int | LoadReport],
        suffix: str = worksheet.SUFFIX,
        refused: str = UNREADABLE,
    ) -> bool:
        """Read a file into the session, leaving the line up if it can't be read.

        The message line says what the file held that could not be taken: a load report,
        or a count of what `refused` names.
        """
        path = worksheet.path_of(name, suffix)
        try:
            skipped = command(path)
        except FileNotFoundError:
            self._refuse_file(FILE_NOT_FOUND)
            return False
        except OSError:
            self._refuse_file(CANNOT_READ)
            return False
        if not skipped:
            self._end_prompt(ENTER_OPTION)
        elif isinstance(skipped, LoadReport):
            self._end_prompt(str(skipped))
        else:
            self._end_prompt(refused.format(count=skipped, s="" if skipped == 1 else "s"))
        return True

    def _refuse_file(self, message: str) -> None:
        """Report the error and leave the name up for correction."""
        self._beep()
        self._set_message(message)

    # -- Transfer Clear ----------------------------------------------------

    def _command_clear_expressions(self) -> None:
        self._clearing(self.session.clear_expressions)

    def _command_clear_all(self) -> None:
        self._clearing(self.session.clear_all)

    def _command_clear_variables(self) -> None:
        """Clear all variable values, without confirmation since no expressions go."""
        self.session.clear_variables()
        self._done_with_menu()

    def _command_clear_functions(self) -> None:
        self.session.clear_functions()
        self._done_with_menu()

    def _command_clear_hidden(self) -> None:
        """Forget the definitions no expression makes, without confirmation, as the
        expressions stay."""
        self.session.clear_hidden()
        self._done_with_menu()

    def _clearing(self, clear: Callable[[], None]) -> None:
        """Clear the history, after confirming as Quit does.

        An empty history needs no confirmation. Either way the pane is drawn empty,
        which also removes the opening notice, as Derive's Clear did.
        """
        self.greeting = False
        if not self.session.entries:
            clear()
            self._done_with_menu()
            return
        self._ask_confirm(lambda: (clear(), self._done_with_menu()))

    # -- Options Defaults --------------------------------------------------

    def _command_defaults(self) -> None:
        """Put the state variables back to their factory defaults, as Derive's Reset
        All button does, appending the assignment each change records."""

        def restore() -> None:
            self.session.restore_defaults()
            self._done_with_menu()

        self._ask_confirm(restore, DEFAULTS_PROMPT)

    # -- Transfer Demo -----------------------------------------------------

    def _command_demo(self) -> None:
        self._read_file(DEMO_PROMPT, self._demo, worksheet.DEMONSTRATED)

    def _command_demonstration(self, demo: catalogue.Demo) -> None:
        """Run one of Derive's demos, downloading it if needed.

        Sources, in order: a local file of that name (from Derive's own files or saved
        with `Transfer Save`), a download the environment kept, then the network.

        A plot gallery is refused before downloading if plotting is unavailable.
        """
        if self.fetching is not None:
            self._beep()
            self._set_message(STILL_FETCHING.format(name=self.fetching))
            return
        if demo.plotting and not available():
            self._plot_refused(UNAVAILABLE)
            return
        path = worksheet.path_of(demo.file)
        if platform.current().storage().exists(path):
            self.present(demo)
            return
        self.fetching = demo.file
        self._set_message(FETCHING.format(name=demo.file))
        self.run_worker(self._fetching(demo))

    async def _fetching(self, demo: catalogue.Demo) -> None:
        """Wait for a demo download, then run it.

        Runs on its own task, since downloads can take a while, so the screen stays
        responsive. `fetcher` handles where the bytes come from and how they're kept;
        this handles waiting, errors, and running the demo from the received bytes.
        """
        try:
            raw = await self.fetcher(demo)
        except OSError as trouble:
            self._beep()
            self._set_message(CANNOT_FETCH.format(name=demo.file, trouble=trouble))
            return
        finally:
            self.fetching = None
        self.present(demo, raw)

    async def _downloaded(self, demo: catalogue.Demo) -> bytes:
        """Download one of the demos, and the files it loads, and keep them.

        The default `fetcher`; a browser environment substitutes its own.

        The files are held by the storage for this run rather than written to the
        working directory, where a repeat viewing and the demo's `LOAD` find them. They
        are held as the bytes that came, since a worksheet is not text. When the whole
        DOS diskette has to be downloaded, the galleries on it are kept too, to avoid
        downloading them again. `Transfer Save` can save a demo's worksheet.
        """
        # Imported lazily because urllib pulls in http, email and ssl, which a browser
        # page (using its own `fetch`) would otherwise load for nothing.
        from rederive import fetch

        kept: list[tuple[str, bytes]] = []
        raw = await asyncio.to_thread(fetch.fetched, demo, _appending(kept))
        storage = platform.current().storage()
        for file, data in [*kept, (demo.file, raw)]:
            storage.keep(worksheet.path_of(file), data)
        return raw

    def present(self, demo: catalogue.Demo, contents: str | bytes | None = None) -> None:
        """Run one of the catalogue's demos in a worksheet of its own, from whatever
        state the program is in; see `demonstrate` and `_demo`."""
        self.demonstrate(
            demo.file,
            demo.plotting,
            contents,
            demo.approximate,
            own=True,
            picks=demo.picks,
        )

    def demonstrate(
        self,
        name: str,
        plotting: bool = False,
        contents: str | bytes | None = None,
        approximate: bool = False,
        own: bool = False,
        picks: Sequence[Pick] = (),
    ) -> None:
        """Run `name` as a demo, from whatever state the program is in; see `_demo`.

        A demo can be asked for at any time, as the web page's demo menu can be clicked
        whatever is on the screen: the program gets back to the command menu first, as
        `at_menu` does.

        A plot gallery is refused with the same message as Plot when plotting is
        unavailable.
        """
        self.greeting = False
        self.at_menu(
            partial(
                self._demonstrate, name, plotting, contents, approximate, own, picks
            )
        )

    def _demonstrate(
        self,
        name: str,
        plotting: bool,
        contents: str | bytes | None,
        approximate: bool,
        own: bool,
        picks: Sequence[Pick],
    ) -> None:
        if plotting and not available():
            self._plot_refused(UNAVAILABLE)
            return
        self._demo(name, plotting, contents, approximate, own, picks)

    def _demo(
        self,
        name: str,
        plotting: bool = False,
        contents: str | bytes | None = None,
        approximate: bool = False,
        own: bool = False,
        picks: Sequence[Pick] = (),
    ) -> None:
        """Start the demo in `name`, or resume the paused one.

        Naming the paused demo's file resumes it, as the manual describes for issuing
        another Demo command, if its steps would be the same: a worksheet paused as a
        whole is not the gallery of plots picked from it. Anything else starts from the
        first step. A name without an extension is a script's, `.dmo`, or a gallery's,
        `.mth`.

        A demo runs in the active worksheet, with the settings as they are, as in
        Derive, since a file of the user's may build on what was loaded before it. One
        of the catalogue's runs in a worksheet of its `own` instead, opened over the
        active window as Window Open opens one, unless the active worksheet is pristine,
        and from the default settings, as `Options Defaults` leaves them but without
        recording them, so that what an earlier demo defined or set can't change it.
        The user's worksheet is a Window Flip away, and the demo's definitions stay in
        its worksheet afterwards; nothing is restored when it ends, since its names
        need the modes it set. Such a demo resumes in its worksheet, which is brought
        back to the top, and starts afresh if that has been closed.

        The file is a script, or a gallery if `plotting`, whose steps are plotted rather
        than simplified; or a Derive for Windows worksheet, told apart by its contents,
        whatever its name. With `approximate`, a step that would be simplified is
        approximated instead: each of a script's, and of a worksheet's those that
        compute an expression without a saved answer, in a worksheet that has none (see
        `rederive.model.demonstration`). With `picks`, only those of a worksheet's
        expressions are shown, plotted if `plotting`.

        `contents` is the file's text or bytes, passed for a just-downloaded demo, which
        isn't stored under its name.
        """
        suffix = worksheet.SUFFIX if plotting else worksheet.DEMO_SUFFIX
        path = worksheet.path_of(name, suffix)
        if plotting:
            action = Action.PLOT
        else:
            action = Action.APPROXIMATE if approximate else Action.SIMPLIFY
        paused = (
            self.demo is not None
            and self.demo.repeats(path, action, picks)
            and not self.demo.done
        )
        if paused and own:
            # It resumes in its own worksheet, brought to the top, if that is still open.
            paused = self.demo_session is not None and self.windows.reveal(
                self.demo_session
            )
        if not paused:
            try:
                read = (
                    worksheet.read(path)
                    if contents is None
                    else worksheet.contents_of(contents)
                )
            except FileNotFoundError:
                self._refuse_file(FILE_NOT_FOUND)
                return
            except OSError:
                self._refuse_file(CANNOT_READ)
                return
            if own and not self.session.pristine:
                self.windows.open(windows.ALGEBRA, self._new_session())
            # The default settings are part of the first step, and so is the state a
            # worksheet restores.
            self.history.begin(self.session, DEMO_STEP)
            if own:
                self.session.restore_defaults(record=False)
            self.demo = self.session.begin_demonstration(path, read, action, picks)
            self.demo_session = self.session
            self.demo_windows = {}
            self.demo_ground = {}
            begun = True
        else:
            begun = False
        assert self.demo is not None
        # A resumed demo waits between steps again, even if End was pressed before it
        # was paused.
        self.demo.running = False
        # A demo simplifies each step anyway, so ignore Ctrl-Enter.
        self.simplifying = None
        self._hide_prompt()
        del self.stack[1:]
        self._restart_menu()
        # What is on the screen has been seen; the demo is read on from there. The
        # worksheet may have just been opened, and has no pane until it is placed.
        self.place_windows()
        self.work_area.read()
        pending = self.demo.pending
        if pending is not None:
            # Paused while the step's text was being read: its computation is still due.
            self._demo_compute(pending)
            return
        self._demo_step(begun)

    def _demo_step(self, begun: bool = False) -> None:
        """Make the next step, and start computing it once its text has been read.

        The session makes the moves of the step (see `Session.next_step`), which may
        append more than the pane shows: a worksheet's text can run to pages. The pane
        never moves past a row that hasn't been shown (see `WorkArea.read`), so if what
        was appended doesn't fit, it is shown from its top and the demo waits for a
        key, each paging on (see `_demo_on`); the step is computed once its
        expression, the last of it, is in view. After End nothing is waited for.

        Each step is a command that undo takes back, `begun` already if the demo has
        just started. Once the steps are out, the message line says what the file held
        that could not be taken as it was, as Load says it.
        """
        demo = self.demo
        assert demo is not None
        if not begun:
            self.history.begin(self.session, DEMO_STEP)
        # The closed-window flag applies only within one wait between steps.
        self.closed_window = False
        computation = self.session.next_step(demo)
        if computation is None:
            # Out of steps: the only ending that also closes the plot.
            self._end_demo(str(demo.report) or ENTER_OPTION, finished=True)
            return
        # Painted here so that the pane knows how many rows the step added.
        self.place_windows()
        if self.work_area.read_through:
            self._demo_compute(computation)
            return
        demo.pending = computation
        self.mode = MODE_DEMO
        self.message = PRESS_ANY_KEY
        self.refresh_screen()

    def _demo_on(self) -> None:
        """Any key while the demo waits: show the next page of what hasn't been read,
        or if all of it has been, make the next step.

        A step whose text was being read is computed once the page that ends it is
        shown, without waiting for another key, as a step that fits is.
        """
        demo = self.demo
        assert demo is not None
        pending = demo.pending
        if self.work_area.turn_page() and not (
            pending is not None and self.work_area.read_through
        ):
            return
        if pending is not None:
            self._demo_compute(pending)
        else:
            self._demo_step()

    def _demo_compute(self, computation: Computation) -> None:
        """Start computing a step the session has made.

        The computation is dispatched, so it can be aborted like any other, and
        `_demo_ready` handles the result. It is computed as a line of the
        demonstration's file, so that a `LOAD` evaluated in it looks beside the file.
        """
        demo = self.demo
        assert demo is not None
        demo.pending = None
        work: Callable[[], Awaitable[object]]
        if computation.action is Action.PLOT:
            label = PLOTTING
            work = partial(
                self._demo_plot,
                demo.path,
                computation.request,
                computation.camera,
                computation.frame,
                computation.over,
            )
        else:
            label = (
                APPROXIMATING if computation.action is Action.APPROXIMATE else SIMPLIFYING
            )
            work = partial(self.session.compute_step, demo, computation)
        self._compute(label, work, self._demo_ready)

    async def _demo_plot(
        self,
        path: Path,
        request: str,
        camera: plots.Camera | None = None,
        frame: plots.Frame | None = None,
        over: bool = False,
    ) -> object:
        """Plot a gallery step, as a line of the gallery in `path`, as
        `Session.compute_step` computes any other step.

        Classifies and draws in one computation, unlike the Plot command, since a demo
        has nothing to show in between. Each picture replaces the previous one, since
        gallery curves are unrelated, unless the step is drawn `over` it: then it
        replaces only what other such steps drew over the last picture that replaced
        one (see `Add`). Where the window of that picture has been closed, the picture
        is drawn again first in a new one. A 3D picture is looked at from `camera`, if
        the step has one, for this step only, and a 2D picture shown in `frame` (see
        `Add`).

        The expression chooses its kind of window, and the gallery draws in windows of
        its own: its first step of each kind opens one, and later steps of that kind go
        to it. So a window the user plotted in is never cleared, or closed when the
        gallery finishes.
        """
        with self.session.reading_file(path, typed=True):
            drawing = await self._classified(request)
        kind = plots.dimension(drawing.kind)
        ground = self.demo_ground.get(kind)
        if over and kind not in self.demo_windows and ground is not None:
            placed = await self.plots.add(replace(ground, window=kind))
            self.demo_windows[kind] = placed.window
        where = self.demo_windows.get(kind, kind)
        drawing = replace(
            drawing,
            window=where,
            demonstrating=True,
            camera=camera,
            frame=frame,
            over=over,
        )
        placed = await self.plots.add(drawing)
        self.demo_windows[kind] = placed.window
        if not over:
            self.demo_ground[kind] = drawing
        worded = REPLOTTED if placed.replaced else PLOTTED
        return worded.format(label=drawing.label)

    def _run_demo(self) -> None:
        """Run the remaining steps without waiting between them.

        The demo stops at the last step as usual, so its result, and a gallery's last
        picture, are shown until the next key ends the demo. Esc aborts the step being
        computed, pausing the demo there.
        """
        demo = self.demo
        assert demo is not None
        demo.running = True
        self.work_area.read(skipping=True)
        if demo.pending is not None:
            self._demo_compute(demo.pending)
        else:
            self._demo_step()

    def _demo_ready(self, outcome: Outcome) -> None:
        """Show the step's result and wait for a key.

        A refused step (unparsable or unplottable) is skipped. Any other error,
        notably an abort, pauses the demo at that point. After End, the next step runs
        at once unless this was the last.
        """
        if isinstance(outcome.error, (DeriveSyntaxError, PlotError, Unplottable)):
            self._demo_step()
            return
        if outcome.error is not None:
            self._end_demo(_reported(outcome))
            return
        demo = self.demo
        assert demo is not None
        if demo.running and demo.ahead:
            self._demo_step()
            return
        self.mode = MODE_DEMO
        self.message = PRESS_ANY_KEY
        self.refresh_screen()

    def _suspend_demo(self) -> None:
        """Esc pauses the demo, to be resumed later."""
        self._end_demo()

    def _end_demo(self, message: str = ENTER_OPTION, finished: bool = False) -> None:
        """Stop the demo, however it ended.

        A gallery's plot window is released here. If the demo `finished`, the window
        closes with it, since it was the demo's screen; if stopped early, it stays as an
        ordinary window, which is how a picture can be kept.

        The release runs on a worker because the host is another process and this loop
        mustn't wait for it: the key that ended the demo may have come from the plot
        window, and the thread that delivered it is blocked until this call returns.
        """
        if self.demo is not None and self.demo.plotting:
            self.run_worker(self.plots.release(finished))
        if self.demo_session is not None:
            for window, pane in self.panes.items():
                if window.session is self.demo_session:
                    pane.stop_reading()
        self.closed_window = False
        self.mode = MODE_MENU
        self.query_one("#menu").display = True
        self._return_to_menu(message)

    def _demo_comment(self) -> str:
        """The comment of the current step, shown on the menu band."""
        return "" if self.demo is None else self.demo.comment

    # -- Plot --------------------------------------------------------------
    #
    # Three commands, as in Derive, where a plot window is opened first and then worked
    # in: `2D` and `3D` open a new empty window of that kind, which becomes the active
    # one, and `Plot` classifies the highlighted expression and sends it to the active
    # window (the plot window last used), opening one of the kind the expression
    # suggests if none is open. Everything else is done in the plot window: right-click a curve or its legend
    # entry to remove it, and use the toolbar to clear.
    #
    # Everything goes through the compute path, even the non-computations. Getting the
    # variables is an engine call, and the first plot starts a process that imports Qt
    # and sympy, so the message line's clock keeps the wait from looking like a freeze.
    #
    # The app holds no plot state. The host owns which window is active and what it
    # contains, since only it sees the user interact with windows. So the app sends
    # how the expression is drawn where no window is open, and an open one reads it in
    # its own way.

    def _command_open(self, kind: plots.WindowKind) -> None:
        """Open a new empty plot window of `kind`, for the plots that follow."""
        if not available():
            self._plot_refused(UNAVAILABLE)
            return
        self._compute(OPENING, partial(self._open_window, kind), self._plot_done)

    async def _open_window(self, kind: plots.WindowKind) -> str:
        await self.plots.open(kind)
        return OPENED.format(kind=kind)

    def _command_plot(self) -> None:
        """Plot the highlighted expression into the active window.

        As with Simplify, a highlighted subexpression is plotted, otherwise the whole
        entry. It deliberately asks no questions.
        """
        if not available():
            self._plot_refused(UNAVAILABLE)
            return
        entry = self.session.selected_entry
        if entry is None:
            self._plot_refused(NOTHING_TO_PLOT)
            return
        request = f"#{entry.number}"
        self._compute(
            PLOTTING, partial(self._classified, request), self._plot_classified
        )

    async def _classified(self, request: str) -> plots.Add:
        """Classify `request` and build the plot request for it, without sending it.

        Runs on the compute path because the expression is simplified first, as Derive
        plots it (see `Session.plot_form`): what is classified and drawn is the answer,
        or the expression as written where it is evaluated point by point. It doesn't
        depend on window state (a window's coordinates, polar or not, are its own).
        """
        target, label = self.session.named_target(request)
        form = await self.session.plot_form(request)
        text = write_expression(target)
        context = self.session.context
        chosen = classify(
            form.exact,
            form.variables,
            text,
            form.relation,
            lambda name: context.assigned(name) is not None,
            context.order,
        ).chosen
        assert chosen is not None
        if chosen.kind not in plots.DRAWN:
            raise PlotError(plots.UNDRAWN.format(kind=chosen.kind.value))
        request = plots.Add(
            # Identify the worksheet by identity, since two overlays can each have a
            # `#3`; plots are keyed by the pair.
            worksheet=id(self.session),
            node=form.exact,
            context=context,
            kind=chosen.kind,
            # A window that is open reads the expression itself.
            subject=plots.Subject(
                form.exact, form.variables, form.relation, form.allowed
            ),
            label=label,
            text=text,
            # The parse state lets the window's fields (parameter range, surface
            # domain) parse typed bounds like the worksheet does.
            state=self.session.state,
            pointwise=form.pointwise,
        )
        return drawn(request, chosen)

    def _plot_classified(self, outcome: Outcome) -> None:
        """Send the classified plot, without asking anything.

        Parametric and polar plots are drawn over one turn; the range is adjusted from
        the plot window's toolbar.
        """
        if outcome.error is not None:
            self._plot_refused(_plot_reason(outcome.error))
            return
        request = outcome.value
        assert isinstance(request, plots.Add)
        self._send_plot(request)

    def _send_plot(self, request: plots.Add) -> None:
        self._compute(PLOTTING, partial(self._plot, request), self._plot_done)

    async def _plot(self, request: plots.Add) -> str:
        """Send a plot and return the confirmation message.

        Awaited like an engine command, so the loop keeps painting however the plotter
        waits. Only the host's answer says whether an existing curve was replaced, so
        the message (`Plotting` or `Replotting`) is made here.
        """
        placed = await self.plots.add(request)
        worded = REPLOTTED if placed.replaced else PLOTTED
        return worded.format(label=request.label)

    def _plot_done(self, outcome: Outcome) -> None:
        """Report the plot, or why it failed."""
        if outcome.error is not None:
            self._plot_refused(_plot_reason(outcome.error))
            return
        self._plot_finished(str(outcome.value))

    def _plot_finished(self, message: str) -> None:
        """Return to the command menu after a Plot command."""
        del self.stack[1:]
        self._restart_menu()
        self._return_to_menu(message)

    def _plot_refused(self, reason: str) -> None:
        """Report a plot refusal, with the common prefix."""
        self._plot_finished(f"{PREFIX}{reason}")

    def _plot_reported(self, event: plots.Event) -> None:
        """Pass an event from the plot windows to the event loop.

        Only the event loop may touch the screen. A host process reports on the proxy's
        reader thread and must cross to the loop; in-page panes already report on the
        loop, where `call_from_thread` would fail.
        """
        if threading.get_ident() == self._on_loop:
            self.call_next(self._plot_event, event)
            return
        self.call_from_thread(self._plot_event, event)

    def _plot_event(self, event: plots.Event) -> None:
        """Handle an event from the plot host, on the event loop.

        A closed window isn't reported, but during a demo it is noted, since the closing
        click is about to arrive and isn't a step cue. Evaluation trouble is reported
        rather than ignored. A traced point is authored into a worksheet.

        A changed sticky control is stored silently in the settings, where it outlives
        the host and is saved in state files; the settings watcher passes it back to the
        proxy for future hosts.
        """
        if isinstance(event, plots.Closed):
            # See `on_click`.
            self.closed_window = self.mode == MODE_DEMO
            # A gallery's next step of that kind opens a window again.
            self.demo_windows = {
                kind: number
                for kind, number in self.demo_windows.items()
                if number != event.window
            }
        elif isinstance(event, plots.Stepped):
            self._plot_stepped(event)
        elif isinstance(event, plots.Trouble):
            self._set_message(f"{PREFIX}{event.label}: {event.message}")
        elif isinstance(event, plots.Traced):
            self._plot_traced(event)
        elif isinstance(event, plots.Preferred):
            self.settings.apply(learned(event.preferences))

    def _plot_stepped(self, event: plots.Stepped) -> None:
        """Treat a key pressed in a demo's plot window as pressed here.

        The plot window likely has focus, so "any key to continue" must work there too.
        Only keys the window doesn't use arrive; Esc there closes the picture, while
        stopping the demo is this screen's Esc. A pane in a browser tab sends a click on
        its picture too, as a click here steps the demo.

        Keys arriving after the demo has ended are dropped.
        """
        if self.mode == MODE_DEMO:
            self._demo_on()

    def _plot_traced(self, event: plots.Traced) -> None:
        """Author a point sent back from a plot window as a new entry.

        It goes to the originating worksheet if it is still open, otherwise to the
        active one, rather than dropping a point the user asked for.

        While a command computes, it owns the worksheets, so the point is retried
        later. During a dialog or edit, appending is safe: the panes repaint and the
        selection moves to the new entry, so `F3` can copy it onto the line.
        """
        if self.mode == MODE_COMPUTE:
            self.set_timer(POINT_RETRY, partial(self._plot_traced, event))
            return
        session = next(
            (one for one in self.windows.sessions() if id(one) == event.worksheet),
            self.session,
        )
        try:
            with self.history.aside(session, TRACED_POINT):
                entry = session.author(event.text)
        except DeriveSyntaxError as error:
            # A point unparsable under the worksheet's settings (such as a digit invalid
            # in the input base) reports the parser's error, as Author would.
            self._set_message(f"{PREFIX}{error}")
            return
        self.place_windows()
        self._set_message(POINT_ENTERED.format(text=event.text, label=f"#{entry.number}"))

    # -- the popup menu ----------------------------------------------------
    #
    # A right-click on an expression opens Derive 6's menu on it, at the pointer: Edit,
    # Delete, Cut, Copy and Paste. Each does what a key does at the command menu, F2,
    # Delete, Ctrl-X, Ctrl-C and Ctrl-V, so the menu offers nothing the keyboard
    # doesn't, and it opens only where those keys apply. While it is up it has the keys
    # and the mouse: the arrows and Enter, the underlined letters, a click on a word,
    # and Esc or a click elsewhere to close it.

    @property
    def _at_command_menu(self) -> bool:
        """Whether the command menu is up with nothing over it, where commands start."""
        return self.mode == MODE_MENU and len(self.stack) == 1

    def _right_clicked(self, event: events.Click) -> None:
        """Highlight the expression clicked, as a left click would, and open the popup
        menu on it.

        Only on an expression, and at the command menu; in a window other than the
        active one, the click makes it active first, as a left click does.

        A right-click on one of several highlighted expressions keeps them highlighted,
        and Delete, Cut and Copy act on all of them, as their keys do; Edit, which
        edits one, is greyed.
        """
        if not self._at_command_menu:
            return
        pane = _pane_of(self._under(event))
        pointed = None if pane is None else pane.pointed(event.screen_offset)
        if pane is None or pointed is None:
            return
        session = self.session
        many = (
            self.panes.get(self.windows.active) is pane
            and bool(session.extra)
            and pointed[0] in session.selection
        )
        if not many:
            self._clicked_entry(pane, event)
        if self.session.selected_item is None:
            return
        enabled = {"Delete", "Cut", "Copy"}
        if not many and self._editable():
            enabled.add("Edit")
        pasting = self._clipboard_text()
        if pasting.strip():
            enabled.add("Paste")
        at = event.screen_offset
        self.popup = Popup(EXPRESSION_ITEMS, frozenset(enabled), (at.x, at.y), pasting)
        self.mode = MODE_POPUP
        self.refresh_screen()

    def _editable(self) -> bool:
        """Whether F2 can edit what is highlighted."""
        try:
            self.session.start_edit()
        except sessions.Uneditable:
            return False
        return True

    def _close_popup(self) -> None:
        self.popup = None
        self.mode = MODE_MENU
        self.refresh_screen()

    def _popup_key(self, key: str, character: str | None) -> None:
        """A key while the popup menu is up: Up and Down, Home and End move the
        highlight, Enter invokes the word highlighted and a letter the word it
        underlines, and Esc closes the menu."""
        popup = self.popup
        assert popup is not None
        if key == "escape":
            self._close_popup()
        elif key in ("up", "down"):
            popup.move(1 if key == "down" else -1)
            self.refresh_screen()
        elif key in ("home", "end"):
            popup.edge(last=key == "end")
            self.refresh_screen()
        elif key == "enter" and popup.word is not None:
            self._invoke_popup(popup.word)
        elif character and character.isalpha() and popup.picked(character):
            self._invoke_popup(popup.picked(character) or "")
        else:
            self._beep()

    def _clicked_popup(self, event: events.Click) -> None:
        """A click while the popup menu is up: on a word that can be invoked, invoke
        it; on a greyed word or a rule, nothing; anywhere else, close the menu."""
        popup = self.popup
        assert popup is not None
        menu = self.query_one(PopupMenu)
        if self._under(event) is not menu:
            self._close_popup()
            return
        index = menu.item_at(event.screen_offset)
        item = None if index is None else popup.items[index]
        if item is not None and popup.takes(index):
            self._invoke_popup(item.word)

    def _hovered_popup(self, at: Offset) -> None:
        """Highlight the word under the pointer, if it can be invoked."""
        popup = self.popup
        assert popup is not None
        index = self.query_one(PopupMenu).item_at(at)
        if popup.takes(index) and index != popup.index:
            popup.index = index
            self.refresh_screen()

    def _invoke_popup(self, word: str) -> None:
        """Close the popup menu and do what `word` does, as its key would."""
        popup = self.popup
        assert popup is not None
        self._close_popup()
        if word == "Edit":
            self.action_edit()
        elif word == "Delete":
            self._delete_highlighted()
        elif word == "Cut":
            self._cut_highlighted()
        elif word == "Copy":
            self.action_copy_highlighted()
        elif word == "Paste":
            self._paste_expression(popup.pasting)

    def _delete_highlighted(self, name: str = DELETE_COMMAND) -> bool:
        """Remove every highlighted expression whole, whatever part of it is
        highlighted, and renumber, as Derive 6's Delete does (see
        `Session.delete_highlighted`). Unremove puts them back. It is a step of its own
        for undo, named `name`. Returns whether there was one."""
        if self.session.selected_item is None:
            self._beep()
            return False
        self.history.begin(self.session, name)
        self.session.delete_highlighted()
        self.refresh_screen()
        return True

    def _cut_highlighted(self) -> None:
        """Copy the highlighted expressions whole, as Ctrl-C would with all of each
        highlighted, and remove them; one step for undo."""
        session = self.session
        if session.selected is None:
            self._beep()
            return
        if not session.extra:
            session.select_entry(session.selected)
        count = len(session.selection)
        prose = session.selected_note is not None
        self.action_copy_highlighted()
        if self._delete_highlighted(CUT_COMMAND):
            if count > 1:
                self._set_message(CUT_ENTRIES.format(count=count))
            else:
                self._set_message(CUT_PROSE if prose else CUT_EXPRESSION)

    def _paste_expression(self, text: str) -> None:
        """Enter what `text` holds, expressions and prose (see `Session.paste_items`),
        before the first highlighted entry, each expression as if typed on the Author
        line but read in Word input mode, and number the expressions again (see
        `Session.paste`); with nothing highlighted, after the last. What was pasted is
        left highlighted.

        It is a step of its own for undo. Text that doesn't read is reported, and
        nothing of it is entered. An expression with a trailing `=` is entered with its
        value, computed as Simplify computes, which makes the whole paste a computation.
        """
        if not text.strip():
            self._beep()
            return
        self.history.begin(self.session, PASTE_COMMAND)
        try:
            if self.session.pastes_values(text):
                run = partial(self.session.paste_value, text)
                self._compute(SIMPLIFYING, run, self._pasted)
                return
            self.session.paste(text)
        except DeriveSyntaxError as error:
            self._beep()
            self._set_message(str(error))
            return
        self._menu_again(self.session.take_notice() or ENTER_OPTION)

    def _pasted(self, outcome: Outcome) -> None:
        self._menu_again(_reported(outcome))

    # -- Undo --------------------------------------------------------------

    def action_undo(self) -> None:
        """Ctrl-Z: return to before the last command, in whichever window it ran."""
        self._stepped(self.history.undo(), UNDID, NOTHING_TO_UNDO)

    def action_redo(self) -> None:
        """Ctrl-Y: return to before the last Ctrl-Z."""
        self._stepped(self.history.redo(), REDID, NOTHING_TO_REDO)

    def _stepped(self, step: Step | None, done: str, nothing: str) -> None:
        """Say what was undone or redone, and in which window if not the active one, or
        beep if nothing was.

        The active window stays active, and the plot windows are left as they are,
        showing what they were sent.
        """
        if step is None:
            self._beep()
            self._set_message(nothing)
            return
        self.message = done.format(command=step.description)
        number = next(
            (
                number
                for number, window in enumerate(self.windows.windows, 1)
                if any(overlay.session is step.session for overlay in window.overlays)
            ),
            None,
        )
        if step.session is not self.session and number is not None:
            self.message = ELSEWHERE.format(done=self.message, number=number)
        self.refresh_screen()

    # -- Window ------------------------------------------------------------
    #
    # Seven commands over the window tree. The app handles only the screen side (each
    # window's pane and size); the tree, numbering and geometry are in `model.windows`.
    #
    # Close can discard a worksheet, so it asks first, with the dialog still shown.
    #
    # All tree windows are Algebra windows (plot windows are desktop windows), so
    # `Open` doesn't ask for a type. Splitting copies the worksheet, and the copies
    # evolve independently.

    def _command_window_split(self, vertical: bool) -> None:
        """Ask where to cut the active window in two."""
        size = self._active_size(vertical)
        low, high = windows.split_range(vertical, size)
        if high < low:
            # No room for a divider. Derive just beeps.
            self._beep()
            return
        self._ask(
            menus.window_split(vertical, windows.split_default(size), low, high),
            partial(self._split_window, vertical),
        )

    def _split_window(self, vertical: bool, values: dict[str, str | int]) -> None:
        self.windows.split(vertical, int(values["SplitAt"]), self.session.copy())
        self._done_with_menu()

    def _command_window_close(self) -> None:
        """Ask which window to close, offering the active one."""
        count = len(self.windows.windows)
        if count == 1 and not self.windows.active.stacked:
            # The last window can't be closed. Derive just beeps.
            self._beep()
            return
        self._ask(
            menus.window_number(menus.WINDOW_CLOSE, self.windows.number, count),
            self._close_window,
        )

    def _close_window(self, values: dict[str, str | int]) -> None:
        window = self.windows.numbered(int(values["WindowNumber"]))
        assert window is not None
        closing = partial(self._drop_window, window)
        if window.session.entries:
            self._confirm_over(values, closing)
            return
        closing()

    def _drop_window(self, window: Window) -> None:
        for dropped in self.windows.close(window):
            dropped.discard()
            self.history.forget(dropped)
        self._done_with_menu()

    def _command_window_goto(self) -> None:
        """Ask which window to make active, offering the next one."""
        count = len(self.windows.windows)
        self._ask(
            menus.window_number(
                menus.WINDOW_GOTO, self.windows.number % count + 1, count
            ),
            self._goto_window,
        )

    def _goto_window(self, values: dict[str, str | int]) -> None:
        self.windows.goto(int(values["WindowNumber"]))
        self._done_with_menu()

    def _command_window_step(self, direction: int) -> None:
        """Next and Previous, which run immediately."""
        self.windows.step(direction)
        self._done_with_menu()

    def _command_window_flip(self, direction: int = 1) -> None:
        """Flip: show the next overlay of the active window."""
        self.windows.active.flip(direction)
        self._done_with_menu()

    def _command_window_open(self) -> None:
        """Overlay a new worksheet on the active window.

        Derive asked for a window type, but plot windows are outside the tree here, so
        there's only one type and the command runs immediately.
        """
        self.windows.open(windows.ALGEBRA, self._new_session())
        self._done_with_menu()

    def _new_session(self) -> Session:
        """An empty worksheet for a new window, sharing the settings and the engine."""
        return Session(self.settings, self.session.runner)

    def _active_size(self, vertical: bool) -> int:
        """The current width or height of the active window's interior."""
        panes = self.query_one(Panes)
        rect = self.windows.interior(
            self.windows.active, panes.size.height, panes.size.width
        )
        return rect.width if vertical else rect.height

    def action_window_step(self, direction: int) -> None:
        """F1 and Shift-F1: go to the next or previous window."""
        self.windows.step(direction)
        self.refresh_screen()

    def action_window_flip(self, direction: int) -> None:
        """Ctrl-F2 and Ctrl-Shift-F2: show the next or previous overlay of this
        window."""
        self.windows.active.flip(direction)
        self.refresh_screen()

    # -- confirmations -----------------------------------------------------

    def _ask_confirm(
        self, confirmed: Callable[[], None], question: str = ABANDON_PROMPT
    ) -> None:
        """Ask a yes/no question, running `confirmed` on Y."""
        self.confirm = confirmed
        self.mode = MODE_CONFIRM
        self.message = question
        self.refresh_screen()

    def _confirm_over(
        self, values: dict[str, str | int], confirmed: Callable[[], None]
    ) -> None:
        """Ask a yes/no question with the just-answered dialog still shown.

        As in Derive, the band shows the entered value in parentheses (settled, not
        being edited) while the message line asks whether to discard the expressions.
        """
        assert self.asked is not None
        editor = DialogEditor(self.asked, self.settings)
        editor.values.update(values)
        # No active field, so every field prints as inactive.
        editor.active = -1
        self.stack.append(editor)
        self.confirmed_over = True
        self._ask_confirm(confirmed)

    def _confirm_on_line(
        self, confirmed: Callable[[], None], question: str, message: str
    ) -> None:
        """Ask a yes/no question about what was entered on the line, with the line still
        up as it was; `message` is what the message line says when it is back.

        The line is disabled while the question is up, so that neither a key nor a click
        reaches it: typing answers the question, and a click doesn't take the keys or
        move the cursor. The cursor and selection stay as they were for the answer to
        return to.
        """
        self.confirmed_on = (self.mode, message)
        self._close_list()
        self.set_focus(None)
        self.query_one(PromptLine).disabled = True
        self._ask_confirm(confirmed, question)

    def _answer_confirm(self, yes: bool) -> None:
        """Y runs the command; anything else returns to the menu it came from, or to the
        line the question was asked over, which stays up to be corrected."""
        confirmed, self.confirm = self.confirm, None
        on_line, self.confirmed_on = self.confirmed_on, None
        if on_line is not None:
            # Back on the line first, so that the command finds its prompt up as it
            # left it, and can leave it up.
            self.mode, self.message = on_line
            line = self.query_one(PromptLine)
            line.disabled = False
            # Focused at once: `focus()` would move the focus later, after a command
            # that ends its prompt has cleared it, leaving the keys on a hidden line.
            self.set_focus(line)
            self.refresh_screen()
            if yes and confirmed is not None:
                confirmed()
            return
        self.mode = MODE_MENU
        if self.confirmed_over:
            self.confirmed_over = False
            self.stack.pop()
        if yes and confirmed is not None:
            confirmed()
            return
        self._return_to_menu(ENTER_OPTION)

    def _done_with_menu(self) -> None:
        """Return to the command menu after a completed command."""
        del self.stack[1:]
        self._restart_menu()
        self._return_to_menu(ENTER_OPTION)

    def _command_quit(self) -> None:
        """Quit, confirming once for all windows if any have expressions."""
        if not any(session.entries for session in self.windows.sessions()):
            self.exit()
            return
        self._ask_confirm(self.exit)

    def on_input_changed(self, event: Input.Changed) -> None:
        """Refilter an open list, ignoring edits overtaken by later keystrokes."""
        if event.value == event.input.value:
            self._filter_files(event.value)

    def _filter_files(self, value: str) -> None:
        if (
            self.mode == MODE_FILE
            and self.browser is not None
            and value != self.browser.value
        ):
            self._list_files(value)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Enter on a prompt line submits the whole line."""
        event.stop()
        self._submitted(event.value)

    def on_author_text_submitted(self, event: AuthorText.Submitted) -> None:
        """Enter on a complete Author expression submits all its rows."""
        event.stop()
        self._submitted(event.value)

    def _submitted(self, value: str) -> None:
        """Dispatch the submitted line to the command for the current mode."""
        if self.mode == MODE_SIMPLIFY:
            self._simplify(value)
        elif self.mode == MODE_APPROX:
            self._approx(value)
        elif self.mode == MODE_ASKING:
            self._asked(value)
        elif self.mode == MODE_ASKING_VARIABLE:
            self._asked_variable(value)
        elif self.mode == MODE_BUILD:
            self._build_operand(value)
        elif self.mode == MODE_BUILD_NEXT:
            self._build_next(value)
        elif self.mode == MODE_CALCULUS:
            self._calculus_expression(value)
        elif self.mode == MODE_CALCULUS_VARIABLE:
            self._calculus_variable(value)
        elif self.mode == MODE_SOLVE:
            self._solve_expression(value)
        elif self.mode == MODE_SOLVE_VARIABLE:
            self._solve_variable(value)
        elif self.mode == MODE_JUMP:
            self._jumped(value)
        elif self.mode == MODE_FILE:
            self._named(value)
        elif self.mode == MODE_VARIABLE_NAME:
            self._variable_name(value)
        elif self.mode == MODE_VARIABLE_VALUE:
            self._variable_value(value)
        elif self.mode == MODE_FUNCTION_NAME:
            self._function_name(value)
        elif self.mode == MODE_FUNCTION_VALUE:
            self._function_value(value)
        elif self.mode == MODE_FUNCTION_VARIABLE:
            self._function_variable(value)
        elif self.mode == MODE_ELEMENT:
            self._element(value)
        elif self.mode == MODE_ANNOTATION:
            self._annotate(value)
        elif self.mode == MODE_ORDER:
            self._ordered(value)
        elif self.mode == MODE_SUBSTITUTE:
            self._substitute_expression(value)
        elif self.mode == MODE_SUBSTITUTE_VALUE:
            self._substitute_value(value)
        elif self.mode == MODE_EDIT:
            self._edit(value)
        elif self.mode == MODE_AUTHOR_TEXT:
            self._author_text(value)
        elif self.mode == MODE_EDIT_TEXT:
            self._edit_text(value)
        else:
            self._author(value)

    def _named(self, name: str) -> None:
        """Enter on a file prompt; an empty line abandons the command."""
        if not name.strip():
            self._end_prompt(done=False)
            return
        try:
            path = Path(name.strip()).expanduser()
        except RuntimeError:
            self._refuse_file(FILE_NOT_FOUND)
            return
        if name.endswith("/") or not path.name or path.name == "..":
            directory = name if name.endswith("/") else name + "/"
            self._put_file(directory)
            self._list_files(directory)
            return
        assert self.file_command is not None
        self.file_command(name)

    def _author(self, text: str) -> None:
        """Enter the line as a new expression.

        An empty line returns to the menu, like Esc. An unparsable line is not entered:
        as in Derive, it beeps, reports the error, and leaves the cursor where parsing
        stopped, which may be past the actual mistake.

        A line with a trailing `=` also enters its value, which must be computed, so it
        runs as a computation with the clock and Esc. Other lines are appended directly.
        """
        if not text.strip():
            self._end_prompt(done=False)
            return
        try:
            if self.session.shows_value(text):
                # Ignore Ctrl-Enter: the value is already computed, and simplifying the
                # resulting equation would just yield true.
                self.simplifying = None
                self._compute(
                    SIMPLIFYING, partial(self.session.show_value, text), self._derived
                )
                return
            self.session.author(text)
        except DeriveSyntaxError as error:
            self._refused(error)
            return
        self._end_prompt(self.session.take_notice() or ENTER_OPTION)

    def _author_text(self, text: str) -> None:
        """Enter the line as a new text, a paragraph per row, without the empty rows at
        its end, among them the one that ended it.

        A line with no text returns to the menu, as an empty Author line does.
        """
        if self.session.author_text(text) is None:
            self._end_prompt(done=False)
            return
        self._end_prompt(ENTER_OPTION)

    def action_edit(self) -> None:
        """F2: edit the highlighted expression in place, or the highlighted part of it,
        or the highlighted text.

        The edit line is the Author line, holding the text of what is edited, which
        stays marked while the highlight moves on to find text to copy. Enter replaces
        it by the line, Ctrl-Enter by the line simplified, and Esc leaves it as it was.
        A text comes up as the Author line takes text, a row per paragraph in the tags
        that style it, with the cursor at the end: there Enter starts a paragraph, Enter
        on an empty last row replaces the text by the line, and so does Ctrl-Enter from
        anywhere.
        """
        try:
            editing = self.session.start_edit()
        except sessions.Uneditable as refusal:
            self._beep()
            self._set_message(str(refusal))
            return
        self.history.begin(self.session, EDIT_COMMAND)
        self.editing = editing
        if isinstance(editing, sessions.EditingText):
            self._prompt(MODE_EDIT_TEXT, EDIT_TEXT_PROMPT, "", EDITING_TEXT)
            self._line.value = editing.text
        else:
            number = editing.entry.number
            self._prompt(MODE_EDIT, EDIT_PROMPT, "", EDITING.format(number=number))
            self._line.value = self.session.edit_layout(editing)
        self.refresh_screen()

    def _edit_text(self, text: str) -> None:
        """Replace the text being edited by the line.

        As with an expression, an empty line leaves it as it was, like Esc, and so does
        the text as offered, with or without the empty row that ends it, or a line of
        tags with no text in them.
        """
        editing = self.editing
        assert isinstance(editing, sessions.EditingText)
        if not text.strip():
            self._end_prompt(done=False)
            return
        self.session.edit_text(editing, text)
        self._end_prompt(ENTER_OPTION)

    def _edit(self, text: str, simplified: bool = False) -> None:
        """Replace the expression being edited by the line, or with `simplified`, by
        the line simplified.

        An empty line leaves it as it was, like Esc, and so does Enter on the text as
        offered. An unparsable line stays up to be corrected, as on the Author line.
        """
        editing = self.editing
        assert isinstance(editing, sessions.Editing)
        if not text.strip():
            self._end_prompt(done=False)
            return
        try:
            if self.session.shows_value(text, editing):
                run = partial(self.session.edit_shown, editing, text)
            elif simplified:
                run = partial(self.session.edit_simplified, editing, text)
            else:
                self.session.edit(editing, text)
                self._end_prompt(self.session.take_notice() or ENTER_OPTION)
                return
        except DeriveSyntaxError as error:
            self._refused(error)
            return
        self._compute(SIMPLIFYING, run, partial(self._edited, editing))

    def _edited(self, editing: sessions.Editing, outcome: Outcome) -> None:
        """Report the edit, or refuse an unparsable line while nothing is changed."""
        unchanged = any(item is editing.entry for item in self.session.entries)
        if isinstance(outcome.error, DeriveSyntaxError) and unchanged:
            self._refused(outcome.error)
            return
        self._end_prompt(_reported(outcome))

    def _simplify(self, request: str) -> None:
        """Simplify what the line asks for."""
        self._derive(request, self.session.simplify, SIMPLIFYING)

    def _approx(self, request: str) -> None:
        """Approximate what the line asks for."""
        self._derive(request, self.session.approx, APPROXIMATING)

    def _derive(
        self, request: str, run: Callable[[str], Awaitable[object]], label: str
    ) -> None:
        """Run `run` on the line's expression and report how long it took.

        An empty line does nothing. An unparsable line stays up for correction, as with
        Author; this is detected in `_derived`, since the line is only parsed when the
        command runs on its task.
        """
        if not request.strip():
            self._end_prompt()
            return
        self._compute(label, partial(run, request), self._derived)

    def _derived(self, outcome: Outcome) -> None:
        """Report the answer, or refuse an unparsable line."""
        if isinstance(outcome.error, DeriveSyntaxError):
            self._refused(outcome.error)
            return
        self._end_prompt(_reported(outcome))

    def _refused(self, error: DeriveSyntaxError) -> None:
        """Report a parse error and leave the line up with the cursor at the error.

        The line is refocused, since a running command took focus away.
        """
        self._beep()
        self._set_message(str(error))
        line = self._line
        line.focus()
        line.cursor_position = error.offset

    def _hide_prompt(self) -> None:
        """Hide the prompt band and show the menu band."""
        self._close_list()
        self.query_one(PromptLine).value = ""
        self.query_one(PromptLine).disabled = False
        self.query_one(AuthorText).value = ""
        self.query_one("#prompt-band").display = False
        self.query_one("#menu").display = True
        self.set_focus(None)

    def _end_prompt(self, message: str = ENTER_OPTION, done: bool = True) -> None:
        """End the command, completed or abandoned, and show a menu.

        A completed command (`done`) returns to the command menu: `Transfer Save Derive`
        doesn't return to the Transfer Save menu. Abandoning, like Esc, leaves the
        submenu up.
        """
        self.asking = None
        self.building = None
        self.calculating = None
        self.solving = None
        self.substituting = None
        self.declaring = None
        self.defining = None
        self.entering = None
        self.annotating = None
        self.editing = None
        self._hide_prompt()
        if done:
            del self.stack[1:]
            self._restart_menu()
        self._return_to_menu(message)

    def _entered_to_simplify(self) -> list[sessions.Entry]:
        """The entries the command added, if it was invoked with Ctrl-Enter.

        Empty if Enter was used or nothing was entered. A command that enters several,
        such as a Transfer that reads a file, has all of them simplified in order.

        New entries are found by identity rather than label, since `Transfer Load`
        restarts the numbering.
        """
        before, self.simplifying = self.simplifying, None
        if before is None:
            return []
        known = {id(entry) for entry in before}
        return [
            entry
            for entry in self.session.entries
            if id(entry) not in known and isinstance(entry, sessions.Entry)
        ]

    async def _simplify_entered(self, entered: list[sessions.Entry]) -> None:
        """Simplify each entry in turn.

        An abort keeps what has been simplified so far and skips the rest.
        """
        for entry in entered:
            await self.session.simplify(f"#{entry.number}")

    def _return_to_menu(self, message: str) -> None:
        entered = self._entered_to_simplify()
        if not entered:
            self._menu_again(message)
            return
        self._compute(
            SIMPLIFYING,
            partial(self._simplify_entered, entered),
            partial(self._simplified_entered, message),
        )

    def _simplified_entered(self, message: str, outcome: Outcome) -> None:
        # Report the simplification's compute time, unless the command has its own
        # message (such as unreadable lines in a file). Errors are always reported.
        if message == ENTER_OPTION or outcome.error is not None:
            message = _reported(outcome)
        self._menu_again(message)

    def _menu_again(self, message: str) -> None:
        """Return to the command menu with `message`."""
        self.mode = MODE_MENU
        self.message = message
        self.refresh_screen()


def _command_name(title: str, word: str = "") -> str:
    """A command as undo names it, from its menu's title and its word, or from its
    dialog's title: `Transfer Load Derive`, `Options Notation`, or just `Solve` for a
    word of the command menu."""
    words = [] if title == ALGEBRA.title else title.rstrip(":").split()
    if word:
        words.append(word)
    return " ".join(each.capitalize() for each in words)


def _color_index(editor: DialogEditor) -> int:
    """The color menu index of the field's current color, for opening the menu."""
    current = editor.value(editor.field)
    return next(
        (index for index in range(len(COLORS.words)) if menus.color_at(index) == current),
        0,
    )
