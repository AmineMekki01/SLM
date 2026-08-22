from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from fractions import Fraction
from json import dumps
from pathlib import Path
from random import Random


@dataclass(frozen=True)
class STEMExample:
    task: str
    subject: str
    difficulty: int
    question: str
    reasoning: str
    answer: str
    answer_value: str
    values: dict[str, int]

    @property
    def text(self) -> str:
        return f"Question: {self.question}\nReasoning: {self.reasoning}\nAnswer: {self.answer}"


def _format(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def _arithmetic(rng: Random) -> STEMExample:
    left, right = rng.randint(10, 999), rng.randint(10, 999)
    operation = rng.choice(("addition", "subtraction", "multiplication"))
    if operation == "addition":
        result = left + right
        symbol = "+"
    elif operation == "subtraction":
        left, right = max(left, right), min(left, right)
        result = left - right
        symbol = "-"
    else:
        left, right = rng.randint(2, 99), rng.randint(2, 99)
        result = left * right
        symbol = "×"
    return STEMExample(
        operation,
        "math",
        1,
        f"Calculate {left} {symbol} {right}.",
        f"Apply {operation}: {left} {symbol} {right} = {result}.",
        str(result),
        str(result),
        {"left": left, "right": right},
    )


def _fraction_addition(rng: Random) -> STEMExample:
    left_denominator, right_denominator = rng.randint(2, 12), rng.randint(2, 12)
    left_numerator = rng.randint(1, left_denominator - 1)
    right_numerator = rng.randint(1, right_denominator - 1)
    left = Fraction(left_numerator, left_denominator)
    right = Fraction(right_numerator, right_denominator)
    result = left + right
    common = left_denominator * right_denominator
    reasoning = (
        f"Use the common denominator {common}: "
        f"{left_numerator}/{left_denominator} = {left_numerator * right_denominator}/{common} and "
        f"{right_numerator}/{right_denominator} = {right_numerator * left_denominator}/{common}. "
        f"Their sum simplifies to {_format(result)}."
    )
    return STEMExample(
        "fraction_addition",
        "math",
        2,
        f"What is {_format(left)} + {_format(right)}?",
        reasoning,
        _format(result),
        _format(result),
        {
            "left_numerator": left_numerator,
            "left_denominator": left_denominator,
            "right_numerator": right_numerator,
            "right_denominator": right_denominator,
        },
    )


def _percentage(rng: Random) -> STEMExample:
    percent = rng.choice((5, 10, 15, 20, 25, 30, 40, 50, 60, 75))
    whole = rng.randint(2, 100) * 20
    result = Fraction(percent * whole, 100)
    return STEMExample(
        "percentage",
        "math",
        2,
        f"What is {percent}% of {whole}?",
        f"Convert {percent}% to {percent}/100 and multiply: {percent}/100 × {whole} = {_format(result)}.",
        _format(result),
        _format(result),
        {"percent": percent, "whole": whole},
    )


def _linear_equation(rng: Random) -> STEMExample:
    coefficient = rng.randint(2, 20)
    solution = rng.randint(-30, 30)
    offset = rng.randint(-30, 30)
    total = coefficient * solution + offset
    offset_text = f" + {offset}" if offset >= 0 else f" - {abs(offset)}"
    return STEMExample(
        "linear_equation",
        "math",
        3,
        f"Solve {coefficient}x{offset_text} = {total}.",
        f"Move the constant term: {coefficient}x = {total - offset}. Divide by {coefficient}: x = {solution}.",
        f"x = {solution}",
        str(solution),
        {"coefficient": coefficient, "offset": offset, "total": total},
    )


def _speed(rng: Random) -> STEMExample:
    speed, time = rng.randint(2, 40), rng.randint(2, 20)
    distance = speed * time
    return STEMExample(
        "speed",
        "physics",
        2,
        f"An object travels {distance} meters in {time} seconds. What is its average speed?",
        f"Average speed equals distance divided by time: {distance} ÷ {time} = {speed}.",
        f"{speed} meters per second",
        str(speed),
        {"distance": distance, "time": time},
    )


def _density(rng: Random) -> STEMExample:
    density, volume = rng.randint(1, 20), rng.randint(2, 50)
    mass = density * volume
    return STEMExample(
        "density",
        "physics",
        2,
        f"A sample has a mass of {mass} grams and a volume of {volume} cubic centimeters. What is its density?",
        f"Density equals mass divided by volume: {mass} ÷ {volume} = {density}.",
        f"{density} grams per cubic centimeter",
        str(density),
        {"mass": mass, "volume": volume},
    )


def _ohms_law(rng: Random) -> STEMExample:
    current, resistance = rng.randint(1, 20), rng.randint(1, 50)
    voltage = current * resistance
    return STEMExample(
        "ohms_law",
        "physics",
        3,
        f"A circuit has a current of {current} amperes and resistance of {resistance} ohms. What is its voltage?",
        f"Ohm's law gives V = I × R, so V = {current} × {resistance} = {voltage}.",
        f"{voltage} volts",
        str(voltage),
        {"current": current, "resistance": resistance},
    )


def _force(rng: Random) -> STEMExample:
    mass, acceleration = rng.randint(1, 100), rng.randint(1, 20)
    force = mass * acceleration
    return STEMExample(
        "force",
        "physics",
        3,
        f"An object of mass {mass} kilograms accelerates at {acceleration} meters per second squared. What net force acts on it?",
        f"Newton's second law gives F = m × a, so F = {mass} × {acceleration} = {force}.",
        f"{force} newtons",
        str(force),
        {"mass": mass, "acceleration": acceleration},
    )


GENERATORS = (_arithmetic, _fraction_addition, _percentage, _linear_equation, _speed, _density, _ohms_law, _force)


def verify(example: STEMExample) -> bool:
    values = example.values
    if example.task == "addition":
        result = values["left"] + values["right"]
    elif example.task == "subtraction":
        result = values["left"] - values["right"]
    elif example.task == "multiplication":
        result = values["left"] * values["right"]
    elif example.task == "fraction_addition":
        result = Fraction(values["left_numerator"], values["left_denominator"]) + Fraction(
            values["right_numerator"], values["right_denominator"]
        )
    elif example.task == "percentage":
        result = Fraction(values["percent"] * values["whole"], 100)
    elif example.task == "linear_equation":
        result = Fraction(values["total"] - values["offset"], values["coefficient"])
    elif example.task == "speed":
        result = Fraction(values["distance"], values["time"])
    elif example.task == "density":
        result = Fraction(values["mass"], values["volume"])
    elif example.task == "ohms_law":
        result = values["current"] * values["resistance"]
    elif example.task == "force":
        result = values["mass"] * values["acceleration"]
    else:
        return False
    return _format(Fraction(result)) == example.answer_value


def generate(count: int, seed: int = 42) -> list[STEMExample]:
    if count <= 0:
        raise ValueError("count must be positive")
    rng = Random(seed)
    examples = []
    seen = set()
    while len(examples) < count:
        example = rng.choice(GENERATORS)(rng)
        if example.text in seen:
            continue
        if not verify(example):
            raise ArithmeticError(f"verification failed for {example.task}")
        seen.add(example.text)
        examples.append(example)
    return examples


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--examples", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as output:
        for example in generate(args.examples, args.seed):
            record = asdict(example)
            record.update(
                {
                    "generator": "muse-solver-v1",
                    "license": "project-generated",
                    "source": "deterministic-symbolic-generator",
                    "text": example.text,
                    "verified": True,
                }
            )
            output.write(dumps(record, ensure_ascii=False) + "\n")
    temporary.replace(output_path)
    print(dumps({"examples": args.examples, "output": str(output_path), "seed": args.seed}, indent=2))


if __name__ == "__main__":
    main()
