"""Local Streamlit front end for the dynamic quiz generator."""

import os

import streamlit as st

from quiz_generator import (
    API_KEY_ENV_VAR,
    MODEL,
    create_client,
    generate_explanations,
    generate_quiz,
    grade_answers,
    is_placeholder_api_token,
)


st.set_page_config(page_title="Dynamic Quiz Generator", page_icon="🧠")
st.title("🧠 Dynamic Quiz Generator")
st.caption(f"Powered by OpenAI Chat Completions and {MODEL}")


def reset_quiz() -> None:
    for key in ("quiz", "quiz_topic", "results", "score", "explanations"):
        st.session_state.pop(key, None)


if is_placeholder_api_token(os.getenv(API_KEY_ENV_VAR)):
    st.error(f"Set a real {API_KEY_ENV_VAR} in .env before generating a quiz.")
    st.code(f"{API_KEY_ENV_VAR}=sk-or-v1-...your-real-key...")
    st.stop()

try:
    client = create_client()
except RuntimeError as exc:
    st.error(str(exc))
    st.stop()

# Keep the topic input and submit button in one form so Streamlit commits the
# latest typed value before deciding whether to generate the quiz.
with st.form("generate_quiz_form"):
    topic = st.text_input(
        "Quiz topic",
        placeholder="For example: the French Revolution, Python decorators, or the water cycle",
    )
    generate_clicked = st.form_submit_button("Generate quiz", type="primary")

if generate_clicked:
    if not topic.strip():
        st.warning("Enter a topic before generating the quiz.")
    else:
        with st.spinner("Generating your quiz..."):
            try:
                st.session_state.quiz = generate_quiz(client, topic.strip())
                st.session_state.quiz_topic = topic.strip()
                for key in ("results", "score", "explanations"):
                    st.session_state.pop(key, None)
            except Exception as exc:
                st.error(f"Quiz generation failed: {exc}")

quiz = st.session_state.get("quiz")
if quiz:
    quiz_topic = st.session_state.get("quiz_topic", topic.strip())
    st.subheader(f"Quiz: {quiz_topic}")
    with st.form("quiz_answers"):
        submitted_answers = []
        for number, question in enumerate(quiz["questions"], start=1):
            st.markdown(f"**{number}. {question['question']}**")
            answer = st.radio(
                "Choose an answer",
                question["options"],
                key=f"answer_{question['id']}",
                label_visibility="collapsed",
            )
            submitted_answers.append(answer)

        submitted = st.form_submit_button("Submit answers")

    if submitted:
        with st.spinner("Checking answers and preparing explanations..."):
            try:
                score, results = grade_answers(quiz, submitted_answers)
                explanations = generate_explanations(client, quiz)
                st.session_state.score = score
                st.session_state.results = results
                st.session_state.explanations = explanations
            except Exception as exc:
                st.error(f"Could not finish the quiz: {exc}")

if "results" in st.session_state:
    st.divider()
    st.header(f"Score: {st.session_state.score}/{len(st.session_state.results)}")
    for number, result in enumerate(st.session_state.results, start=1):
        if result["is_correct"]:
            st.success(f"{number}. Correct")
        else:
            st.error(f"{number}. Incorrect")
        st.write(f"**Your answer:** {result['submitted_answer']}")
        st.write(f"**Correct answer:** {result['correct_answer']}")
        st.info(f"**Explanation:** {st.session_state.explanations[result['question_id']]}")

    if st.button("Start a new quiz"):
        reset_quiz()
        st.rerun()
