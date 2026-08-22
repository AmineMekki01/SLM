from muse_lm.stem_sources import format_gsm8k, format_openbookqa


def test_gsm8k_formatter_removes_calculator_markup() -> None:
    records = [
        {
            "question": "What is two plus three?",
            "answer": "Add them: 2 + 3 = <<2+3=5>>5. #### 5",
        }
    ]

    result = list(format_gsm8k(records))[0]

    assert "<<" not in result["text"]
    assert result["text"].endswith("Answer: 5")
    assert result["license"] == "MIT"


def test_openbookqa_formatter_includes_fact_choices_and_answer() -> None:
    records = [
        {
            "question_stem": "Which material conducts electricity?",
            "choices": {"label": ["A", "B"], "text": ["metal", "rubber"]},
            "answerKey": "A",
            "fact1": "metals conduct electricity",
        }
    ]

    result = list(format_openbookqa(records))[0]

    assert "Science fact: metals conduct electricity" in result["text"]
    assert "A. metal" in result["text"]
    assert result["text"].endswith("Answer: A. metal")
    assert result["license"] == "Apache-2.0"
