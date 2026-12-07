# Test Log - AI-30 MCQ Quiz Generator

Two kinds of tests are recorded here. **Part A** was already run (offline, no API key needed).
**Part B** needs your Groq key, so the result columns are blank. Run them, fill in the real
results, and do not copy numbers from anywhere else.

## Part A - Offline validation tests (automated)

Command: `python -m unittest discover -s tests -v`  
Result for this upgraded package: **22 tests run, 22 passed, 0 failed.**

| # | Input / scenario | Expected | Result |
|---|------------------|----------|--------|
| 1 | Bundled `topic_facts.csv` | 100+ rows, 7+ subjects, no cleaning warnings | Pass |
| 2 | Completely empty file | Clear "file is empty" error | Pass |
| 3 | Header row only | Clear "no data rows" error | Pass |
| 4 | CSV missing the `difficulty` column | Error names the missing column | Pass |
| 5 | Blank fact, duplicate `fact_id`, invalid difficulty | Rows removed, 3 warnings shown | Pass |
| 6 | Pandas filter by subject / topic / difficulty | Only matching rows returned | Pass |
| 7 | Valid MCQ JSON | Accepted | Pass |
| 8 | Duplicate options (even differing only by case / punctuation) | Rejected | Pass |
| 9 | Missing `correct_answer` | Rejected | Pass |
| 10 | Answer text not among the options | Rejected | Pass |
| 11 | 3 options and 5 options | Rejected | Pass |
| 12 | "All of the above" option | Rejected | Pass |
| 13 | Model replies `{"error": ...}` | Rejected, reason logged | Pass |
| 14 | Answer given as a letter | Accepted, mapped to the right option | Pass |
| 15 | Multi-line / very long explanation | Flattened / rejected | Pass |
| 16 | JSON in code fences, extra text, empty, broken | Parsed or clear error | Pass |
| 17 | Option shuffling | Correct answer preserved | Pass |
| 18 | Fake LLM: duplicate options, retry, invalid JSON, short fact | Rejections, retries and skips counted correctly | Pass |
| 19 | Fake verifier says fact does not support the answer | Rejected | Pass |
| 20 | Fake fatal API error (bad key) | Run stops cleanly with message | Pass |
| 21 | CSV export columns | LMS columns present | Pass |
| 22 | Prompt contents | Only the single fact's data is sent, not `fact_id` or the CSV | Pass |

Limit of Part A: it proves the Python rules work. It does not prove the real model writes
good questions. That is what Part B is for.

## Part B - Live tests with the Groq model (you must run these)

Settings: model `llama-3.3-70b-versatile` (or the one you chose), prompt **v1**,
verification **ON**, attempts per fact **2**. Use the sample CSV unless noted.

| # | Input | Expected | Actual result | Pass / Fail |
|---|-------|----------|---------------|-------------|
| B1 | DBMS, 5 Easy | 5 valid MCQs | | |
| B2 | OS, 5 Medium | 5 valid MCQs | | |
| B3 | Computer Networks, 5 Hard (only 1 Hard exists) | Warns / generates 1 | | |
| B4 | Python, 5 Easy | 5 valid MCQs | | |
| B5 | Data Structures, 5 Hard | 3 valid MCQs (3 Hard facts) | | |
| B6 | AI, 5 Medium | 5 valid MCQs | | |
| B7 | Electronics, 5 Hard | 2 valid MCQs (2 Hard facts) | | |
| B8 | All subjects, 10 mixed | 10 valid MCQs | | |
| B9 | **Edge case: very short fact** (`data/edge_cases.csv`, row E001) | Skipped with a "too short" message | | |
| B10 | **Edge case: two contradicting facts** (E002 vs E003, and E004 vs E005) | See note below | | |
| B11 | Wrong file (CSV without `fact` column) | Clear error in UI | | |
| B12 | Empty file | Clear error in UI | | |
| B13 | Wrong API key | "Invalid Groq API key" message, no crash | | |

Note for B10: each fact is sent to the model on its own, so the model never sees both. One of
each pair is false, and a question built on a false fact can still pass the checks because it
is "supported by its fact". The prompt tells the model to refuse facts it believes are wrong,
but that is not guaranteed. Record honestly what happened. This is a real limitation: the
question bank itself must be reviewed by a subject expert.

## Prompt improvement (make ONE change, re-test, report honestly)

- **Change made:** `prompts/user_prompt_v1.txt` -> `prompts/user_prompt_v2.txt`. The only
  difference is the added distractor guidance (same type and similar length as the correct
  option, realistic student mistakes, no negations or joke options).
- **Why:** to make wrong options plausible but still clearly wrong.
- **Re-test:** run the same set of 20 facts with v1, then the same 20 with v2 (same model,
  same verification setting). Use the same filters and "Attempts per fact" = 1 so the
  rejection numbers are comparable.

| Measure | v1 | v2 |
|---------|----|----|
| Facts sent | | |
| AI attempts | | |
| Rejected | | |
| Rejection rate (%) | | |
| Expert-rated "good distractors" out of 10 | | |

- **Did it help?** (write the honest conclusion here, even if it did not help or the sample
  was too small to tell)

## Subject-expert verification (10 questions)

Ask a faculty member or senior to check 10 generated questions.

| # | Fact ID | Question correct? | Exactly one right answer? | Distractors clearly wrong? | Comment |
|---|---------|-------------------|---------------------------|----------------------------|---------|
| 1 | | | | | |
| 2 | | | | | |
| 3 | | | | | |
| 4 | | | | | |
| 5 | | | | | |
| 6 | | | | | |
| 7 | | | | | |
| 8 | | | | | |
| 9 | | | | | |
| 10 | | | | | |

Verifier name / designation: ______________  Date: ____________

## Rejection report

Copy the numbers from the app's "Rejection report" (or the downloaded `rejection_log.csv`):

- Total facts sent: 
- Total AI attempts: 
- Accepted: 
- Rejected: 
- Rejection rate: 
- Most common rejection reasons: 
