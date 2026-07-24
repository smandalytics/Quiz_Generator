"""Dynamic quiz generator using OpenRouter's OpenAI-compatible Chat API."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    from openai import OpenAI

try:
    from dotenv import load_dotenv
except ImportError:  # Keep pure logic tests runnable without optional environment tooling.
    load_dotenv = None

if load_dotenv is not None:
    # Reload on Streamlit reruns so edits to .env take effect without requiring
    # the Python process to be recreated.
    load_dotenv(dotenv_path=Path(__file__).with_name(".env"), override=True)


OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
MODEL = "openai/gpt-4.1-mini"
API_KEY_ENV_VAR = "OPENROUTER_API_KEY"
QUESTION_COUNT = 5
OPTION_COUNT = 4


QUIZ_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "questions": {
            "type": "array",
            "minItems": QUESTION_COUNT,
            "maxItems": QUESTION_COUNT,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "id": {"type": "string"},
                    "question": {"type": "string"},
                    "options": {
                        "type": "array",
                        "minItems": OPTION_COUNT,
                        "maxItems": OPTION_COUNT,
                        "items": {"type": "string"},
                    },
                    "correct_answer": {"type": "string"},
                },
                "required": ["id", "question", "options", "correct_answer"],
            },
        }
    },
    "required": ["questions"],
}

EXPLANATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "explanations": {
            "type": "array",
            "minItems": QUESTION_COUNT,
            "maxItems": QUESTION_COUNT,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "question_id": {"type": "string"},
                    "explanation": {"type": "string"},
                },
                "required": ["question_id", "explanation"],
            },
        }
    },
    "required": ["explanations"],
}


QUIZ_SYSTEM_PROMPT = """You are a quiz-writing assistant for general learners at an intermediate difficulty level.
Create clear, factually accurate quizzes for the requested topic.

Output contract:
- Return exactly five questions.
- Each question must have exactly four distinct answer options.
- Each question must contain: id, question, options, and correct_answer.
- correct_answer must exactly match one string in that question's options.
- Return only JSON matching the supplied schema. Do not include markdown or commentary.

Few-shot example (included because showing the exact shape improves adherence to the
required field names and makes the correct-answer representation unambiguous compared
with a zero-shot request):
{
  "id": "q1",
  "question": "Which planet is known as the Red Planet?",
  "options": ["Earth", "Mars", "Jupiter", "Venus"],
  "correct_answer": "Mars"
}
"""

EXPLANATION_SYSTEM_PROMPT = """You explain quiz answers for general learners.
The quiz JSON supplied by the user is the source of truth. For every question, write
one concise explanation of why its existing correct_answer is correct. Do not change,
re-evaluate, or grade any answers. Return only JSON matching the supplied schema.
"""


def parse_json_response(content: str) -> dict[str, Any]:
    """Parse a JSON response, tolerating an optional markdown code fence."""
    cleaned = content.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("The model response must be a JSON object.")
    return parsed


def validate_quiz(quiz: dict[str, Any]) -> None:
    """Validate the quiz invariants needed by the CLI and deterministic grader."""
    questions = quiz.get("questions")
    if not isinstance(questions, list) or len(questions) != QUESTION_COUNT:
        raise ValueError(f"Quiz must contain exactly {QUESTION_COUNT} questions.")

    ids: set[str] = set()
    for index, item in enumerate(questions, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Question {index} must be an object.")
        question_id = item.get("id")
        prompt = item.get("question")
        options = item.get("options")
        correct_answer = item.get("correct_answer")
        if not all(isinstance(value, str) and value.strip() for value in (question_id, prompt, correct_answer)):
            raise ValueError(f"Question {index} has missing or invalid text fields.")
        if question_id in ids:
            raise ValueError(f"Duplicate question id: {question_id}")
        ids.add(question_id)
        if not isinstance(options, list) or len(options) != OPTION_COUNT:
            raise ValueError(f"Question {index} must contain exactly {OPTION_COUNT} options.")
        if not all(isinstance(option, str) and option.strip() for option in options):
            raise ValueError(f"Question {index} contains an invalid option.")
        if len({normalize_text(option) for option in options}) != OPTION_COUNT:
            raise ValueError(f"Question {index} contains duplicate options.")
        if normalize_text(correct_answer) not in {normalize_text(option) for option in options}:
            raise ValueError(f"Question {index}'s correct answer is not one of its options.")


def validate_explanations(explanations: dict[str, Any], question_ids: Sequence[str]) -> dict[str, str]:
    """Validate and index the explanation response by question id."""
    entries = explanations.get("explanations")
    if not isinstance(entries, list) or len(entries) != len(question_ids):
        raise ValueError("Explanation response does not contain one entry per question.")
    indexed: dict[str, str] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Each explanation must be an object.")
        question_id = entry.get("question_id")
        explanation = entry.get("explanation")
        if not isinstance(question_id, str) or not isinstance(explanation, str) or not explanation.strip():
            raise ValueError("Explanation entries must contain question_id and explanation.")
        if question_id in indexed or question_id not in question_ids:
            raise ValueError(f"Unexpected or duplicate explanation id: {question_id}")
        indexed[question_id] = explanation.strip()
    if set(indexed) != set(question_ids):
        raise ValueError("Explanation response is missing a question.")
    return indexed


def normalize_text(value: str) -> str:
    return " ".join(value.strip().casefold().split())


def is_placeholder_api_token(value: str | None) -> bool:
    """Return whether a token is absent or still an example placeholder."""
    return not value or value.strip() in {
        "your-key",
        "your_openai_api_key_here",
        "your_openrouter_api_key_here",
        "your_api_key_here",
    }


def create_client() -> Any:
    """Create the OpenAI SDK client configured to send requests through OpenRouter."""
    api_key = os.getenv(API_KEY_ENV_VAR)
    if is_placeholder_api_token(api_key):
        raise RuntimeError(f"Set a real {API_KEY_ENV_VAR} in .env before running the app.")
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("Missing dependency: install requirements.txt before running the app.") from exc
    return OpenAI(
        api_key=api_key,
        base_url=OPENROUTER_BASE_URL,
        default_headers={
            "HTTP-Referer": "http://localhost:8501",
            "X-Title": "Dynamic Quiz Generator",
        },
    )


def grade_answers(quiz: dict[str, Any], answers: Sequence[str]) -> tuple[int, list[dict[str, Any]]]:
    """Grade answers with plain code comparison; no model call is involved."""
    validate_quiz(quiz)
    questions = quiz["questions"]
    if len(answers) != len(questions):
        raise ValueError("There must be one submitted answer per question.")

    results: list[dict[str, Any]] = []
    score = 0
    for question, submitted in zip(questions, answers):
        correct = normalize_text(submitted) == normalize_text(question["correct_answer"])
        score += int(correct)
        results.append(
            {
                "question_id": question["id"],
                "question": question["question"],
                "submitted_answer": submitted,
                "correct_answer": question["correct_answer"],
                "is_correct": correct,
            }
        )
    return score, results


def render_results(score: int, results: Sequence[dict[str, Any]], explanations: dict[str, str]) -> str:
    lines = [f"\nScore: {score}/{len(results)}"]
    for number, result in enumerate(results, start=1):
        status = "Correct" if result["is_correct"] else "Incorrect"
        lines.extend(
            [
                f"\n{number}. {result['question']}",
                f"   Your answer: {result['submitted_answer']}",
                f"   Result: {status}",
                f"   Correct answer: {result['correct_answer']}",
                f"   Explanation: {explanations[result['question_id']]}" ,
            ]
        )
    return "\n".join(lines)


def generate_quiz(client: Any, topic: str) -> dict[str, Any]:
    messages = [
        {"role": "system", "content": QUIZ_SYSTEM_PROMPT},
        {"role": "user", "content": f"Generate a five-question quiz about: {topic}"},
    ]
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "quiz", "strict": True, "schema": QUIZ_SCHEMA},
        },
    )
    content = response.choices[0].message.content or ""
    quiz = parse_json_response(content)
    validate_quiz(quiz)
    return quiz


def generate_explanations(client: Any, quiz: dict[str, Any]) -> dict[str, str]:
    validate_quiz(quiz)
    quiz_json = json.dumps(quiz, ensure_ascii=False)
    # Chaining keeps quiz construction and explanation writing separate, while grading
    # remains deterministic code comparison instead of asking the model to judge answers.
    messages = [
        {"role": "system", "content": EXPLANATION_SYSTEM_PROMPT},
        {"role": "user", "content": f"Explain the correct answers in this quiz JSON:\n{quiz_json}"},
    ]
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "quiz_explanations",
                "strict": True,
                "schema": EXPLANATION_SCHEMA,
            },
        },
    )
    content = response.choices[0].message.content or ""
    explanation_data = parse_json_response(content)
    return validate_explanations(explanation_data, [q["id"] for q in quiz["questions"]])


def collect_answers(quiz: dict[str, Any], input_fn=input) -> list[str]:
    answers: list[str] = []
    for number, question in enumerate(quiz["questions"], start=1):
        print(f"\n{number}. {question['question']}")
        for option_number, option in enumerate(question["options"], start=1):
            print(f"   {option_number}. {option}")
        while True:
            choice = input_fn("Your answer (1-4): ").strip()
            if choice.isdigit() and 1 <= int(choice) <= OPTION_COUNT:
                answers.append(question["options"][int(choice) - 1])
                break
            print("Please enter a number from 1 to 4.")
    return answers


def main() -> int:
    topic = " ".join(sys.argv[1:]).strip() or input("Enter a quiz topic: ").strip()
    if not topic:
        print("A topic is required.", file=sys.stderr)
        return 2
    if is_placeholder_api_token(os.getenv(API_KEY_ENV_VAR)):
        print(f"Set a real {API_KEY_ENV_VAR} in .env before running the app.", file=sys.stderr)
        return 2
    try:
        client = create_client()
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 2
    try:
        quiz = generate_quiz(client, topic)
        answers = collect_answers(quiz)
        score, results = grade_answers(quiz, answers)
        explanations = generate_explanations(client, quiz)
        print(render_results(score, results, explanations))
    except KeyboardInterrupt:
        print("\nQuiz cancelled.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Quiz generation failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
