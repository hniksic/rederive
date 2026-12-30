# Performance ideas for ordinary Python

These are experiments to try. Measure the helper in isolation, then time a
worksheet that reaches it. Run the same inputs in both orders, with a fresh
session for each run. Compare results and printed text before comparing times.
Keep the same symbolic transformations, work limits and tie breaking.

## Reuse circle remainders within one trigonometric choice

In `engine/trigonometry.py`, `_auto_forms` calls `_charts` twice when the
combined and joint series differ and the combined one exists. `_partition`
returns a joint series unchanged, so that happens only when there is no
joint series and the frequency groups supply one. Both calls compute
`_circles(value)`, and the second call returns nothing else. Record how
often that happens in `TensorAlgebra2.dmo`, particularly entry 50. Time
the repeated work before changing the interface.

Try computing those remainders once within this call. The first chart
needs its own list because it appends candidates and tests membership
locally. Keep the order and multiplicity of the concatenated candidates.
Compare the candidate lists for no series, a joint series and a combined
series alone, including a projection equal to the input. Exercise the
cases in `tests/test_trig_regions.py`.

## Count operations once before Laurent reduction

`_wave_form` in `engine/trigonometry.py` checks `WAVE_OPERATIONS` with
`count_ops`. For a nonempty wave map, `WaveRatio.from_waves` passes the
same expression to `laurent` in `engine/wave_values.py`, which repeats
the count. Try passing the count down through this call chain.
`WaveRatio.read` reaches `from_waves` without a count, and the other
callers of `laurent` still need the check.

Preserve the early exit in `_wave_form`. An oversized input must stop
before the independent-product fallback, whereas an in-budget expression
that fails reduction may still need that fallback. Test counts just below,
at and above the limit, an empty wave map and a failed reduction.

## Avoid empty work when pickling leaves

`model/expr.py` flattens trees for pickling. For each leaf, `_flattened`
builds an empty list of missing children and an empty generator for their
indices. `_unflattened` also builds a generator when there are no indices.
Try using the empty tuple directly on those paths. Keep the identity table
and postorder traversal, including the distinction between equal nodes and
a single node used twice.

Time both directions of a pickle round trip and a warm worker request for
`EXPAND((x+y+z+a+b+c)^10)`. The 3,003 terms of its answer, flattened in
the worker and rebuilt in the app, expose the per-leaf costs. Check source
spans, surface spelling, object sharing and deeply nested inputs. Keep a
small expression as a control for the cost of the new branch.
