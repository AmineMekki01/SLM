from collections import Counter

from muse_lm.stem import generate, verify


def test_stem_curriculum_is_deterministic_diverse_and_verified() -> None:
    first = generate(200, seed=7)
    second = generate(200, seed=7)
    tasks = Counter(example.task for example in first)

    assert first == second
    assert all(verify(example) for example in first)
    assert len({example.text for example in first}) == 200
    assert set(tasks) == {
        "addition",
        "subtraction",
        "multiplication",
        "fraction_addition",
        "percentage",
        "linear_equation",
        "speed",
        "density",
        "ohms_law",
        "force",
    }
    assert {example.subject for example in first} == {"math", "physics"}


def test_linear_equations_include_checkable_solutions() -> None:
    equations = [example for example in generate(500, seed=3) if example.task == "linear_equation"]

    assert equations
    for example in equations:
        values = example.values
        solution = int(example.answer_value)
        assert values["coefficient"] * solution + values["offset"] == values["total"]
