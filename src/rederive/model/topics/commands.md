# Commands

A command works on the highlighted expression unless another is named.

## Computing

| Command | What it does |
|---|---|
| Author | enter an expression as the next numbered entry, unsimplified, or with Ctrl-L, [text](help:entering/writing-text) |
| Simplify | work an expression out, exactly unless Precision says otherwise |
| approX | work an expression out as a number, to the precision now set |
| Expand | expand an expression over the variables named, into a sum |
| Factor | factor an expression over the variables named, into a product |
| soLve | solve an expression for its unknowns |
| Build | put an expression together from ones already on the screen |
| Manage Substitute | put a value in place of a variable, or of a subexpression |
| Plot | draw the highlighted expression in a [plot window](help:plotting) |
| Calculus | build a calculus expression; Simplify works it out |
| Calculus Differentiate | derivative of any order; a negative order integrates |
| Calculus Integrate | definite or indefinite integral |
| Calculus Limit | limit at a point, from the left, right or both sides |
| Calculus Product | product over a range of an index |
| Calculus Sum | sum over a range of an index |
| Calculus Taylor | Taylor polynomial about a point, to a given degree |
| Calculus Vector | vector of values over a range of an index |
| Calculus tAble | table of an index and the values over its range |

Factor asks how far to go: Trivial, Squarefree, Rational, raDical or Complex, each doing
what the one before it does and more. Its two other amounts, tUring and scHmidt, are for
a matrix, and write it as a [product of matrices](help:functions/vectors-and-matrices).
When Precision is Approximate, soLve asks for the interval to search.

## Declaring

| Command | What it does |
|---|---|
| Declare | give a name a meaning |
| Declare Function | define a function of any number of variables, or edit the definition of one |
| Declare Variable | give a variable a value, or a domain to simplify over |
| Declare Matrix | enter a matrix element by element |
| Declare vectoR | enter a vector element by element |

The domains are Integer, Real, Complex, vecTor, Set and Logical. An Integer or Real
variable can be limited to Positive, Negative, nonpoSitive, nonneGative or an Interval.
The same can be typed: `x :epsilon Real (0, inf)` declares x positive.

## Worksheet and windows

| Command | What it does |
|---|---|
| Jump | move the highlight to a numbered expression |
| Remove | take a block of expressions out of the worksheet, or the highlighted text |
| Unremove | put back the last block Remove took out, asking where, or before the highlighted text |
| moVe | move a block of expressions elsewhere in the worksheet, or the highlighted text |
| Manage Renumber | number the expressions again from one |
| Manage Annotate | attach a note to an expression, shown on the status line |
| Help | this help |
| Window | split the screen, and move between the pieces |
| Window Split Horizontal | divide this window in two, one above the other |
| Window Split Vertical | divide it in two, one beside the other |
| Window Open | open another worksheet over this one |
| Window Flip | show the next of the worksheets opened over this one |
| Window Close | close a window |
| Window Next | make the next window active |
| Window Previous | make the previous window active |
| Window Goto | make a numbered window the active one |

| Key | Action |
|---|---|
| F1, Shift-F1 | switch to the next, the previous window; while typing a line, F1 is this help |
| F2 | edit the highlighted expression or text in place, or only the highlighted part of an expression |
| Del | remove the highlighted expressions, and number the rest again; Unremove puts them back |
| Ctrl-F2, Ctrl-Shift-F2 | show the next, the previous of the worksheets opened over this window |
| Esc | abandon the question being asked; stop a running computation |

## Files and demos

| Command | What it does |
|---|---|
| Transfer | reading and writing files, and starting over |
| Transfer Load | read a worksheet, settings, data or definitions from a file |
| Transfer Merge | read a worksheet in after the expressions already there |
| Transfer Save | write the worksheet to a file, in the format you choose |
| Transfer Clear | start over, throwing away the expressions, the definitions, or both; or only the hidden definitions |
| Transfer Demo | run one of Derive's demonstrations or its users', or one of your own |
| Transfer Print | print the worksheet through the print dialog, with a preview first if you like, or write it to a PDF document |
| Quit | leave the program, after asking for confirmation |

Load, Merge and Load Utility read files written for Derive (.mth), and Derive for Windows
worksheets (.dfw) without their plots. The functions of Derive's own utility files need no
loading: they are [already defined](help:functions/utility-library).

A definition stays in effect when the expression that made it is removed, so a worksheet
can rely on definitions no expression on it makes, as a Derive for Windows worksheet with
hidden functions does. Transfer Save Derive writes these hidden definitions after the
expressions. If a call comes before its function definition, Save inserts a hidden
declaration just before the call. Load and Merge read both in order without showing
them. Transfer Clear Hidden forgets hidden definitions. If a hidden definition
overrode a definition on the page, the one on the page takes effect again.

Transfer Demo lists the demonstrations in four groups, each a menu of its own: Derive's
own, plot galleries, and the scripts and the worksheets Derive's users contributed.
The message line says what the highlighted one is. Each is downloaded from the Internet
Archive when first run; a file of the same name in the working directory is used
instead. Each runs in a worksheet of its own, opened over yours as Window Open opens
one, and from the default settings, so that one demonstration can't change the next.
Ctrl-F2 flips back to your worksheet, and the demonstration's definitions stay in its
own. An empty worksheet is used as it is.

Transfer Demo File runs a file you name in the worksheet you are in, with the settings
as they are. Besides a script, it steps through a Derive for Windows worksheet (.dfw),
putting Rederive's own answer where the worksheet shows Derive's, as it does for the
worksheets of Derive's users.
