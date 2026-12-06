"""HYBRID (neuro-symbolic) pipeline:

    problem text --(LLM formalizer)--> IR --(validation)--> Z3 solver --(presentation)--> answer

This is the main thing your team builds. The plumbing is here; the parts marked TODO(team) are yours.
Suggested order of work:
    1. write FORMALIZER_PROMPT and get formalize() returning sensible IR for one simple problem;
    2. implement validate_ir();
    3. add ONE retry with feedback in solve();
    4. fix run_solver() so that "unique" and "multiple" can be told apart;
    5. (extension) replace the LLM-based present() with deterministic code for some problem types.

See docs/ir.md for the IR format.
"""
import ast
import json
from typing import Any, Optional

from pydantic import BaseModel, Field

import ir_solver
import llm
from answer import Answer


class HybridError(Exception):
    """The hybrid pipeline could not produce an answer (recorded by run.py as an error, not as status "none")."""


class IRModel(BaseModel):
    """JSON schema the formalizer must follow. Keep it in sync with docs/ir.md."""
    variables: dict[str, Any]
    all_different: list[list[str]] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    objective: Optional[dict[str, str]] = None


# Compact IR description for the model. You may edit it, but keep it consistent with ir_solver.py.
IR_SPEC = """IR format (JSON):
{
  "variables": {"<name>": [lo, hi]  or  {"values": [1, 5, 7, ...]}},    integer variables; domains contain only integers
  "all_different": [["<name>", ...], ...],                                 groups whose values must all differ
  "constraints": ["<expression>", ...],                                    every expression must be true
  "objective": {"maximize": "<expression>"}  or  {"minimize": "<expression>"}   ONLY for optimisation problems
}
Expressions may use: integer numbers, variable names, + - * // %, == != < <= > >=, and, or, not, abs(), parentheses.
Inside arithmetic a comparison counts as 1 (true) or 0 (false), e.g. "(A == 1) + (B == 1) == 1".
Variable names must be identifiers: letters, digits and underscores only, no spaces."""

SYSTEM = "You translate logic puzzles into a formal constraint representation. You answer only with JSON."

# TODO(team): this prompt is the heart of the hybrid pipeline. Things worth considering:
#   * how should the model choose variables? (one variable per entity? per attribute value?)
#   * how should it encode positions, days, "morning/afternoon", "next to", "between", "at most"?
#   * facts that the text does not state but that the model must know (calendar, working week, ...);
#   * a worked example (few-shot) on a puzzle that is NOT in your set;
#   * how to encode knights and knaves: a statement S by person X becomes  X == (S).
FORMALIZER_PROMPT = """Translate the puzzle into the IR format. Do not solve the puzzle. Output only the IR.

{ir_spec}

STEP 1. VARIABLES
- Order puzzles (positions, places, slots, days): make one variable per VALUE from the answer format
  (every person, every item, also values no clue mentions). The variable holds the position.
  Domain [1, N], always two numbers. Two values belong together when their variables are equal.
- True/false puzzles (knights and knaves, yes/no): one variable per person, domain [0, 1], 1 = true.

STEP 2. all_different
- One group per category, only if each value in that category must be different.
- Not for [0, 1] variables. Not when several values may share a number (e.g. two things on one day).

STEP 3. CONSTRAINTS: one short constraint per clue.
  "X is in position k"             -> X == k
  "X is before / earlier than Y"   -> X < Y          (any gap)
  "X is immediately before Y"      -> X + 1 == Y     (only with "immediately" / "right")
  "X is next to Y"                 -> abs(X - Y) == 1
  "X is between Y and Z"           -> (Y < X < Z) or (Z < X < Y)
  "X is neither first nor last"    -> X != 1 and X != N
  "X has Y" / "X is Y"             -> X == Y
  "at most k of A, B, C"           -> (A == 1) + (B == 1) + (C == 1) <= k
  Knights and knaves: X says S     -> X == (S);   inside S: "Y is a knight" -> Y == 1, "Y is a knave" -> Y == 0

FACTS THE TEXT DOES NOT STATE
  Monday = 1, ..., Sunday = 7; a working week is Monday-Friday. Times: minutes after midnight (9:30 -> 570).
  Morning/afternoon: number half-days in order (Monday morning = 1, Monday afternoon = 2, Tuesday morning = 3).

DO NOT: write strings, use undeclared names, apply a clue to other variables, add facts the text does not
state, repeat a constraint, add "objective" unless the puzzle asks for the largest/smallest/best value.

WORKED EXAMPLE
Puzzle: Taras, Halyna, Pavlo and Zoya stand in a queue in places 1-4. Each holds a different fruit: apple,
pear, plum or banana.
1. Taras stands somewhere before Halyna.
2. The person with the pear stands immediately after Pavlo.
3. Zoya is neither first nor last.
4. Halyna has the plum.
5. The apple and the pear are next to each other.
6. Zoya has the apple.
Thinking: places 1-4, so N = 4. Categories: people (Taras, Halyna, Pavlo, Zoya) and fruits (Apple, Pear,
Plum, Banana). Banana is in no clue but is still a variable. All people and all fruits are different, so two
all_different groups. Six clues, six constraints.
IR:
{{"variables": {{"Taras": [1, 4], "Halyna": [1, 4], "Pavlo": [1, 4], "Zoya": [1, 4],
               "Apple": [1, 4], "Pear": [1, 4], "Plum": [1, 4], "Banana": [1, 4]}},
 "all_different": [["Taras", "Halyna", "Pavlo", "Zoya"], ["Apple", "Pear", "Plum", "Banana"]],
 "constraints": ["Taras < Halyna", "Pear == Pavlo + 1", "Zoya != 1 and Zoya != 4",
                 "Halyna == Plum", "abs(Apple - Pear) == 1", "Zoya == Apple"]}}

PUZZLE
{text}

ANSWER FORMAT (only to find all values; you still output IR)
{answer_format}
{feedback}"""


def formalize(problem: dict, feedback: Optional[str] = None) -> dict:
    """Ask the model for an IR encoding of the problem. `feedback` = error messages from a previous attempt."""
    fb = f"\nYour previous encoding was rejected:\n{feedback}\nFix these problems.\n" if feedback else ""
    prompt = FORMALIZER_PROMPT.format(ir_spec=IR_SPEC, text=problem["text"],
                                      answer_format=problem.get("answer_format", ""), feedback=fb)
    parsed, raw = llm.ask_json(prompt, IRModel, system=SYSTEM)
    return parsed.model_dump(exclude_none=True)


def validate_ir(ir: dict) -> list:
    """Return a list of human-readable error messages; an empty list means the IR is valid.

    TODO(team). Things to check:
      * every domain is [lo, hi] with lo <= hi, or {"values": [...]} with integers;
      * every name used in all_different / constraints / objective is a declared variable;
      * every constraint parses and uses only allowed syntax.
    Hint: ir_solver.build(ir) raises ValueError with a readable message for unknown variables and
    unsupported syntax - you can call it inside try/except and turn the exception into an error message.
    """
    errors = []
    variables = ir.get("variables", {})
    if not variables:
        return ["no variables declared"]

    for name, dom in variables.items():
        if isinstance(dom, dict):
            values = dom.get("values")
            if not values or not all(isinstance(v, int) for v in values):
                errors.append(f"variable {name}: 'values' must be a non-empty list of integers")
        elif isinstance(dom, list) and len(dom) == 2 and all(isinstance(v, int) for v in dom):
            if dom[0] > dom[1]:
                errors.append(f"variable {name}: domain [{dom[0]}, {dom[1]}] is empty (lo > hi)")
        else:
            errors.append(f"variable {name}: domain must be [lo, hi] or {{\"values\": [...]}} with integers")

    for group in ir.get("all_different", []):
        for name in group:
            if name not in variables:
                errors.append(f"all_different uses unknown variable: {name}")

    if errors:          # build() would crash on these, so stop here
        return errors

    try:
        _, _, conv = ir_solver.build(ir)
        for expr in (ir.get("objective") or {}).values():
            conv(ast.parse(expr, mode="eval"))
    except (ValueError, SyntaxError) as e:
        errors.append(f"bad expression: {e}")
    return errors


def run_solver(ir: dict) -> dict:
    """Run Z3 on the IR. Returns {"status": ..., "solutions": [...], "objective": ...}.

    TODO(team): with limit=1 the solver stops after the first solution, so it reports "unique" even when
    several solutions exist. Think about what limit you need to tell "unique" from "multiple".
    """
    # limit=2: if a second solution exists, the answer is "multiple", otherwise "unique"
    return ir_solver.solve(ir, limit=2)


PRESENT_PROMPT = """A puzzle has been solved by a constraint solver. Rewrite the solver's result in the required
answer format. Do NOT solve the puzzle again - only translate the solver's assignment.

Puzzle:
{text}

Encoding used by the solver:
{ir}

Solver assignment (variable -> value):
{assignment}

{answer_format}"""


def present(problem: dict, ir: dict, result: dict) -> dict:
    """Turn the solver result into the required answer format.

    Provided baseline: the model translates the assignment. This is a weak point - the model can
    introduce errors AFTER the solver. Status and objective are always taken from the solver, never
    from the model. Extension: write deterministic code for problem types where the mapping is obvious.
    """
    status = result["status"]
    if status == "none":
        return Answer(status="none").model_dump()
    prompt = PRESENT_PROMPT.format(text=problem["text"], ir=json.dumps(ir, ensure_ascii=False),
                                   assignment=json.dumps(result["solutions"][0], ensure_ascii=False),
                                   answer_format=problem["answer_format"])
    parsed, raw = llm.ask_json(prompt, Answer)
    return Answer(status=status, solution=parsed.solution, objective=result.get("objective")).model_dump()


def solve(problem: dict) -> dict:
    """Returns {"answer": <Answer as dict>, "trace": {...}}. Raise HybridError if no answer can be produced."""
    trace = {"attempts": []}

    ir = formalize(problem)
    errors = validate_ir(ir)
    trace["attempts"].append({"ir": ir, "errors": errors})

    if errors:      # one more attempt, telling the model what was wrong
        ir = formalize(problem, feedback="\n".join(errors))
        errors = validate_ir(ir)
        trace["attempts"].append({"ir": ir, "errors": errors})
    if errors:
        raise HybridError("invalid IR: " + "; ".join(errors))

    try:
        result = run_solver(ir)
    except ValueError as e:                      # the solver rejected the IR
        raise HybridError(f"solver rejected the IR: {e}") from e
    trace["solver"] = {"status": result["status"], "n_solutions": len(result["solutions"]),
                       "objective": result.get("objective"),
                       "first_solution": result["solutions"][0] if result["solutions"] else None}

    answer = present(problem, ir, result)
    return {"answer": answer, "trace": trace}
