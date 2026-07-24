# Dynamic Quiz Generator

A Python CLI and Streamlit app that uses OpenRouter's OpenAI-compatible Chat Completions API to generate a five-question quiz, collect answers, grade them locally, and generate concise explanations for the known correct answers.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export OPENROUTER_API_KEY="your-openrouter-key"
```

Alternatively, create a `.env` file using the variable in `.env.example`. Do not commit API keys; `.env` is ignored.

## Run

```bash
python quiz_generator.py "Python decorators"
```

If no topic argument is supplied, the app prompts for one. The app routes two Chat Completions calls through OpenRouter using the `openai/gpt-4.1-mini` model: one for the quiz and one for concise correct-answer explanations. Scoring is performed entirely by Python code.

## Run the Streamlit front end locally

```bash
streamlit run streamlit_app.py
```

Open the local URL printed by Streamlit, enter a topic, answer all five questions, and submit. The browser UI displays the score, each submitted answer, the correct answer, and its concise explanation.

## Test

```bash
python -m unittest discover -s tests -v
```

RAG, agents, function calling, and vector databases are intentionally out of scope. OpenAI direct API keys are not used; OpenRouter is the configured provider.
