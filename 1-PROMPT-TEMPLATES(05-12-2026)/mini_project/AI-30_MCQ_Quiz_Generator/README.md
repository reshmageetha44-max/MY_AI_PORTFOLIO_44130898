# AI-Based MCQ Quiz Generator from Question Bank (AI-30)

Generative AI Mini-Project 30, T.I.M.E. Placement Training Programme.  
Tech stack: **Streamlit, Groq API, Pandas, JSON**.

**Live app:** TODO - paste your Streamlit Community Cloud link here

## 1. Problem and dataset source

Trainers keep short facts per topic but writing good multiple-choice questions by hand is slow.
This app takes a CSV of facts and generates one MCQ per fact, with four options, one correct
answer, a one-line explanation and a difficulty tag.

**Dataset:** `data/topic_facts.csv`, 105 rows, 7 subjects (DBMS, Operating Systems, Computer
Networks, Python Programming, Data Structures, Artificial Intelligence, Electronics), 15 facts
each, tagged Easy / Medium / Hard.
Source: **synthetic**, written for this project from standard textbook definitions. It contains
no personal or confidential data. Columns: `fact_id, subject, topic, fact, difficulty`.

`data/edge_cases.csv` is a small file for testing a very short fact and contradicting facts.

## 2. AI workflow and prompts

1. Upload the CSV (or use the bundled sample). Python validates columns, blank rows, difficulty
   values and duplicate IDs, and shows clear errors for an empty or wrong file.
2. The user filters by subject, topic and difficulty. **Filtering, counts and score statistics
   are all computed with pandas.** The LLM never counts or filters anything.
3. For each chosen fact, **only that fact's subject, topic, difficulty and text** are sent to the
   model (never the whole CSV).
4. The model returns JSON: `question, options[4], correct_answer, explanation`.
5. **Python validates every reply** (the critical AI rule):
   - valid JSON with all fields
   - exactly 4 options, all non-empty and unique (case and punctuation ignored)
   - no "All / None of the above"
   - `correct_answer` matches exactly one option
   - explanation present and one line
6. Optional second pass: a verifier prompt checks, using only the fact, that the answer is
   supported and that no other option is also correct.
7. Rejected questions are retried (default 2 attempts per fact) and every attempt is logged,
   so the app reports attempts, rejections and the rejection rate.
8. Accepted options are shuffled in Python so the correct answer is not biased to one letter.

Prompts (all in `prompts/`):

| File | Purpose |
|------|---------|
| `system_prompt.txt` | Rules and JSON format for question writing |
| `user_prompt_v1.txt` | Baseline user prompt |
| `user_prompt_v2.txt` | Same as v1 plus distractor guidance (the single prompt change) |
| `verifier_prompt.txt` | Second-pass check against the fact |

## 3. Model used

Default: `llama-3.3-70b-versatile` through the Groq API. You can change the model name in the
sidebar or set `GROQ_MODEL` in `.env`. (Model names change over time, so confirm the name in
your Groq console.)

## 4. Features

- **Dashboard:** dataset KPIs, subject distribution, difficulty balance, recent quiz activity and AI generation quality snapshot.
- **Question bank:** upload or use the bundled CSV, search facts, filter by subject and difficulty, preview and export filtered data.
- **AI question studio:** filter by subject, topic and difficulty; select batch size; generate MCQs with Groq; retry rejected outputs; optional second-pass verification.
- **Practice quiz:** answer selection, automatic scoring, unanswered/wrong counts, answer explanations and topic/difficulty accuracy charts.
- **Analytics & exports:** LMS-ready MCQ CSV, student question sheet, AI attempt/rejection log, performance history and dataset export.
- **Visual design:** professional dark navy interface with cyan, blue, teal and purple accents, responsive wide layout and custom Streamlit theme.

The dashboard and charts use pandas calculations on the loaded dataset and quiz results. The app does not claim to persist session history after the Streamlit session ends.

## 5. User interface

The upgraded UI is branded **QuizForge AI**. It contains five workspaces: Dashboard, Question bank, Generate MCQs, Practice quiz, and Analytics & exports. The theme is configured in `.streamlit/config.toml`; custom styling is in `app.py`.

## 6. Run locally

```bash
python -m venv venv
venv\Scripts\activate          # Windows   (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt

# add your key (use ONE of these; both files are git-ignored)
copy .env.example .env         # then edit .env
# or: copy .streamlit\secrets.toml.example .streamlit\secrets.toml

streamlit run app.py
```

Get a free key at https://console.groq.com. **Never commit your key.**

## 7. Deploy on Streamlit Community Cloud

1. Push this folder to a GitHub repository (`.env` and `secrets.toml` are in `.gitignore`).
2. Go to https://share.streamlit.io, choose "New app", select the repo, branch and `app.py`.
3. Open **Advanced settings -> Secrets** and paste: `GROQ_API_KEY = "your_key"`
4. Deploy, then open the app and run it end to end on the sample CSV.
5. Paste the live link at the top of this README.

## 8. Test results (pass / fail)

Full details are in [`test-log.md`](test-log.md).

- Offline validation tests: **22 / 22 passed** (`python -m unittest discover -s tests -v`).
- Live Groq tests (13 inputs including a very short fact and contradicting facts): TODO - fill in after running.

## 9. Improvement and re-test

One prompt change: v1 -> v2 (distractor guidance). Results of re-testing and an honest
conclusion on whether it helped: TODO - fill in from `test-log.md`.

## 10. Responsible AI checks

- Subject expert verified 10 generated questions: TODO - record name and result in `test-log.md`.
- Rejection count reported: the app shows attempts, rejected count and rejection rate; final
  numbers: TODO.
- No real personal or confidential data is used; the dataset is synthetic.
- Known limitations: the checks confirm that an answer is supported by the *given* fact. They
  cannot tell whether the fact itself is true, so a wrong fact in the CSV can still produce a
  wrong question. Contradicting facts are handled one fact at a time, so always review the
  question bank. The AI verifier is itself an LLM and can make mistakes; human review is needed
  before real exams.

## 11. Project structure

```
app.py               Streamlit interface
mcq_utils.py         Validation, filtering, Groq calls, MCQ rules, rejection tracking
data/                topic_facts.csv (105 rows), edge_cases.csv
prompts/             All prompts
tests/               Offline unit tests
test-log.md          Test log, prompt re-test, expert verification, rejection report
requirements.txt
.env.example
.streamlit/          secrets.toml.example, config.toml
```
