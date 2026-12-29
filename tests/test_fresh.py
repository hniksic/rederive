"""Reusing mathematical results across commands must preserve worksheet answers."""

from rederive.engine.client import Context
from rederive.engine.remote import RemoteEngine
from rederive.syntax import parse_expression, ParseState


async def test_related_commands_in_either_order_match_fresh_workers():
    queries = [
        "INT(x^2*SIN(2*x),x)",
        "INT(x^2*SIN(3*x),x)",
        "SOLVE(x^3-6*x^2+11*x-6=0,x)",
        "SIN(x)^2+COS(x)^2+TAN(3*x)/TAN(x)",
        "APPROX(pi*SQRT(2),30)",
    ]

    async def replies(inputs):
        engine = RemoteEngine()
        try:
            answers = {}
            for text in inputs:
                node = parse_expression(text, ParseState()).node
                answer = (await engine.simplify(node, Context())).text
                assert answers.setdefault(text, answer) == answer
            return answers
        finally:
            engine.shutdown()

    fresh = {text: (await replies([text]))[text] for text in queries}
    assert await replies(queries * 2) == fresh
    assert await replies(reversed(queries)) == fresh
