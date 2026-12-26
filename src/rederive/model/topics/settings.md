# Settings

Use the Manage and Options menus or assign a value to a setting by name,
e.g. `Precision := Approximate`. See Current settings for names and values.

## Simplification

| Command | What it sets |
|---|---|
| Manage | worksheet and simplification preferences |
| Manage Branch | which root a radical represents |
| Manage Exponential | whether exponentials are collected or expanded |
| Manage Logarithm | whether logarithms are collected or expanded |
| Manage Trigonometry | angle sums, multiple angles, powers, and degrees or radians |
| Manage Ordering | which variables take priority |

**Branch** selects a root. Principal gives the usual principal value,
which can be complex. For example, `(-8)^(1/3)` gives `1 + SQRT(3) #i`.
Real takes the real root when possible, here `-2`. Any allows Simplify to
choose whichever root simplifies the expression, so `SQRT(x^2)` becomes
`x` even if x might be negative.

**Direction** controls how Simplify rewrites exponentials, logarithms and
trigonometric functions. For example, Collect combines `#e^x #e^y` into
`#e^(x + y)`. Expand does the reverse. Auto lets Simplify choose.

**Angle** sets the unit for displaying angles, plotting in
[polar coordinates](help:plotting/polar-coordinates) and choosing default
parameter ranges. SIN, COS and TAN always take radians. Write `SIN(30 deg)`
for the sine of 30 degrees.

**Ordering** lists the main variable first. Enter `y x` to have Calculus
suggest y first in expressions containing both x and y.

## Numbers, input and display

| Command | What it sets |
|---|---|
| Options | input, arithmetic and display preferences |
| Options Precision | exact, approximate or mixed arithmetic, and its digit count |
| Options Notation | number format and digits displayed |
| Options Radix | number bases for input and output |
| Options Input | one-letter or whole-word names, case sensitivity, arrow key mode |
| Options Output | built-up or compressed display, and which multiplication sign is printed |
| Options Mute | whether an invalid keypress beeps |
| Options Color | the colors of the menu bands and of the work area |
| Options Defaults | restore the default worksheet settings |

**Precision** controls the arithmetic. **Notation** controls how many
digits you see and whether numbers appear as fractions, decimals or in
scientific notation. Changing the precision also sets the corresponding
notation. You can then change the notation separately.

Try simplifying `[1/3, SQRT(2)]` in each mode with ten digits.

| Precision | Result |
|---|---|
| Exact | `[1/3, SQRT(2)]` |
| Approximate | `[0.3333333333, 1.414213562]` |
| Mixed | `[1/3, 1.414213562]` |

Use **approX** for a single decimal approximation without changing settings.

## Current settings

%settings
