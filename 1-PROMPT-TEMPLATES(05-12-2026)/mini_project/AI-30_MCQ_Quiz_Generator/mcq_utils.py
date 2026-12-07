"""Backend logic for the AI-Based MCQ Quiz Generator (AI-30).

Everything that is not UI lives here so it can be tested without Streamlit
or an API key.  Rules enforced:
  * All filters / counts / averages are computed with pandas, never by the LLM.
  * Only the single fact being used (subject, topic, difficulty, fact) is sent
    to the LLM - never the whole CSV.
  * Every AI answer is validated in Python before it is accepted.
"""
from __future__ import annotations

import json
import os
import random
import re
import time
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).parent
PROMPT_DIR = BASE_DIR / "prompts"

REQUIRED_COLUMNS = ["fact_id", "subject", "topic", "fact", "difficulty"]
VALID_DIFFICULTIES = ["Easy", "Medium", "Hard"]
DEFAULT_MODEL = "openai/gpt-oss-120b"
MIN_FACT_WORDS = 5          # facts shorter than this are skipped (too vague)
MAX_EXPLANATION_CHARS = 300  # "one-line" explanation limit
LETTERS = ["A", "B", "C", "D"]

_BANNED_OPTION = re.compile(r"\b(all|none|both)\s+of\s+(the\s+)?(above|these)\b", re.I)


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------
class DatasetError(Exception):
    """The uploaded CSV is empty, unreadable or has wrong columns."""


class MCQRejected(Exception):
    """An AI-generated MCQ failed validation."""


class FatalAPIError(Exception):
    """API problem that makes it pointless to continue (bad key, no network)."""


# --------------------------------------------------------------------------
# Dataset handling (pandas)
# --------------------------------------------------------------------------
def load_csv(file_or_path) -> pd.DataFrame:
    """Read a CSV from an uploaded file object or a path, with clear errors."""
    try:
        df = pd.read_csv(file_or_path)
    except pd.errors.EmptyDataError:
        raise DatasetError("The file is empty. Upload a CSV that has a header row and data rows.")
    except pd.errors.ParserError as exc:
        raise DatasetError(f"The file could not be parsed as CSV: {exc}")
    except UnicodeDecodeError:
        raise DatasetError("The file is not valid UTF-8 text. Save it as 'CSV UTF-8' and try again.")
    except Exception as exc:  # noqa: BLE001 - show any other read problem to the user
        raise DatasetError(f"Could not read the file: {exc}")
    return df


def validate_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Check columns, clean values and return (clean_df, warnings).

    Raises DatasetError for an empty file, missing columns or no usable rows.
    """
    warnings: list[str] = []
    if df is None or df.empty:
        raise DatasetError("The file has no data rows. Add at least one fact and try again.")

    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DatasetError(
            f"Missing required column(s): {', '.join(missing)}. "
            f"The CSV must have exactly these columns: {', '.join(REQUIRED_COLUMNS)}."
        )

    df = df[REQUIRED_COLUMNS]
    for col in REQUIRED_COLUMNS:
        df[col] = df[col].fillna("").astype(str).str.strip()

    blank = (df[["subject", "topic", "fact"]] == "").any(axis=1)
    if blank.sum():
        warnings.append(f"{int(blank.sum())} row(s) with a blank subject, topic or fact were removed.")
        df = df[~blank]

    df["difficulty"] = df["difficulty"].str.title()
    bad_diff = ~df["difficulty"].isin(VALID_DIFFICULTIES)
    if bad_diff.sum():
        warnings.append(
            f"{int(bad_diff.sum())} row(s) with difficulty other than Easy/Medium/Hard were removed."
        )
        df = df[~bad_diff]

    dup = df.duplicated(subset="fact_id", keep="first")
    if dup.sum():
        warnings.append(f"{int(dup.sum())} row(s) with a duplicate fact_id were removed.")
        df = df[~dup]

    if df.empty:
        raise DatasetError("No usable rows are left after cleaning. Check the values in your CSV.")
    return df.reset_index(drop=True), warnings


def filter_facts(
    df: pd.DataFrame,
    subjects: list[str] | None = None,
    topics: list[str] | None = None,
    difficulties: list[str] | None = None,
) -> pd.DataFrame:
    """Filter with pandas. An empty / None selection means 'all'."""
    mask = pd.Series(True, index=df.index)
    if subjects:
        mask &= df["subject"].isin(subjects)
    if topics:
        mask &= df["topic"].isin(topics)
    if difficulties:
        mask &= df["difficulty"].isin(difficulties)
    return df[mask]


def too_short(fact: str) -> bool:
    return len(str(fact).split()) < MIN_FACT_WORDS


# --------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------
def load_prompt(filename: str) -> str:
    return (PROMPT_DIR / filename).read_text(encoding="utf-8").strip()


def available_prompt_versions() -> list[str]:
    return sorted(p.stem.replace("user_prompt_", "") for p in PROMPT_DIR.glob("user_prompt_*.txt"))


def build_messages(row: pd.Series, version: str = "v2") -> list[dict]:
    """Only the four columns the prompt needs are sent for ONE fact."""
    user = load_prompt(f"user_prompt_{version}.txt")
    for key in ("subject", "topic", "difficulty", "fact"):
        user = user.replace("{" + key + "}", str(row[key]))
    return [
        {"role": "system", "content": load_prompt("system_prompt.txt")},
        {"role": "user", "content": user},
    ]


def build_verifier_messages(fact: str, mcq: dict) -> list[dict]:
    opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(mcq["options"]))
    correct = mcq["options"][mcq["correct_index"]]
    user = (
        f"FACT: {fact}\n\nQUESTION: {mcq['question']}\n\nOPTIONS:\n{opts}\n\nCORRECT: {correct}"
    )
    return [
        {"role": "system", "content": load_prompt("verifier_prompt.txt")},
        {"role": "user", "content": user},
    ]


# --------------------------------------------------------------------------
# JSON parsing and MCQ validation (the "AI rule")
# --------------------------------------------------------------------------
def extract_json(text: str) -> dict:
    """Parse the model reply into a dict; tolerate ```json fences and stray text."""
    if not text or not text.strip():
        raise ValueError("The model returned an empty response.")
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.I)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                pass
    raise ValueError("The model response was not valid JSON.")


def _clean(value) -> str:
    return " ".join(str(value).split())


def _norm(value: str) -> str:
    text = re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()
    return text or value.lower().strip()


def validate_mcq(raw) -> dict:
    """Validate the JSON structure. Returns a clean MCQ or raises MCQRejected.

    Enforces: question present, exactly 4 non-empty UNIQUE options, no
    'all/none of the above', correct answer present and matching exactly one
    option, one-line explanation present.
    """
    if not isinstance(raw, dict):
        raise MCQRejected("Response is not a JSON object")
    if raw.get("error"):
        raise MCQRejected(f"Model declined this fact: {_clean(raw['error'])}")

    for key in ("question", "options", "correct_answer", "explanation"):
        if raw.get(key) in (None, "", [], {}):
            raise MCQRejected(f"Missing field: {key}")

    question = _clean(raw["question"])
    explanation = _clean(raw["explanation"])

    options = raw["options"]
    if isinstance(options, dict):  # accept {"A": "...", ...}
        options = list(options.values())
    if not isinstance(options, list) or len(options) != 4:
        count = len(options) if isinstance(options, list) else "invalid"
        raise MCQRejected(f"Expected exactly 4 options, got {count}")
    if not all(isinstance(o, (str, int, float)) and not isinstance(o, bool) for o in options):
        raise MCQRejected("Options must be plain text")
    options = [_clean(o) for o in options]
    if any(not o for o in options):
        raise MCQRejected("An option is empty")

    norm = [_norm(o) for o in options]
    if len(set(norm)) != 4:
        raise MCQRejected("Duplicate options")
    if any(_BANNED_OPTION.search(o) for o in options):
        raise MCQRejected("Option uses 'all/none of the above'")

    answer = _clean(raw["correct_answer"])
    idx = None
    if _norm(answer) in norm:
        idx = norm.index(_norm(answer))
    elif re.fullmatch(r"[A-Da-d]", answer):
        idx = ord(answer.upper()) - ord("A")
    if idx is None:
        raise MCQRejected("correct_answer does not match any option")

    if len(question) < 10:
        raise MCQRejected("Question is too short")
    if len(explanation) < 10:
        raise MCQRejected("Explanation is too short")
    if len(explanation) > MAX_EXPLANATION_CHARS:
        raise MCQRejected("Explanation is longer than one line")

    return {
        "question": question,
        "options": options,
        "correct_index": idx,
        "explanation": explanation,
    }


def shuffle_options(mcq: dict, rng: random.Random | None = None) -> dict:
    """Shuffle in Python so the correct answer is not biased towards one letter."""
    rng = rng or random.Random()
    correct_text = mcq["options"][mcq["correct_index"]]
    options = mcq["options"][:]
    rng.shuffle(options)
    return {**mcq, "options": options, "correct_index": options.index(correct_text)}


# --------------------------------------------------------------------------
# Groq API
# --------------------------------------------------------------------------
def get_api_key() -> str | None:
    """Read GROQ_API_KEY from st.secrets first, then .env / environment."""
    key = None
    try:
        import streamlit as st

        key = st.secrets.get("GROQ_API_KEY")
    except Exception:  # noqa: BLE001 - no secrets file configured
        key = None
    if not key:
        try:
            from dotenv import load_dotenv

            load_dotenv(BASE_DIR / ".env")
        except ImportError:
            pass
        key = os.getenv("GROQ_API_KEY")
    return key.strip() if key else None


def get_client(api_key: str):
    from groq import Groq

    return Groq(api_key=api_key)


def _groq_error_code(exc) -> str:
    """Return a stable API error code when Groq provides one."""
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        error = body.get("error", body)
        if isinstance(error, dict):
            return str(error.get("code", ""))
    response = getattr(exc, "response", None)
    if response is not None:
        try:
            payload = response.json()
            error = payload.get("error", payload) if isinstance(payload, dict) else {}
            if isinstance(error, dict):
                return str(error.get("code", ""))
        except Exception:
            pass
    return ""


def _groq_error_message(exc) -> str:
    """Extract a useful, bounded error message from a Groq exception."""
    response = getattr(exc, "response", None)
    if response is not None:
        try:
            return response.text[:1200]
        except Exception:
            pass
    return str(exc)[:1200]


def call_llm(client, messages: list[dict], model: str, temperature: float = 0.3,
             max_tokens: int = 1200) -> str:
    """Call Groq with JSON-mode fallback and bounded retries.

    GPT-OSS can occasionally fail Groq's server-side JSON-mode validation.
    In that case, retry once without response_format and rely on the strict
    JSON-only prompt plus extract_json()/validate_mcq() on the client side.
    """
    import groq

    working_messages = [dict(message) for message in messages]
    json_mode = True
    json_retry_used = False
    rate_limit_retries = 0

    while True:
        request = {
            "model": model,
            "messages": working_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        # GPT-OSS reasoning controls supported by Groq. Keep reasoning hidden
        # so the returned content is the final answer expected by our parser.
        if "gpt-oss" in model.lower():
            request["reasoning_effort"] = "low"
            request["reasoning_format"] = "hidden"
        if json_mode:
            request["response_format"] = {"type": "json_object"}

        try:
            resp = client.chat.completions.create(**request)
            content = resp.choices[0].message.content
            if not content or not content.strip():
                raise ValueError("Groq returned an empty message. Try again or reduce the batch size.")
            return content.strip()

        except groq.AuthenticationError:
            raise FatalAPIError(
                "Invalid Groq API key. Check GROQ_API_KEY in Streamlit secrets or .env."
            )
        except groq.RateLimitError:
            if rate_limit_retries < 2:
                rate_limit_retries += 1
                time.sleep(3 * rate_limit_retries)
                continue
            raise FatalAPIError(
                "Groq rate limit reached. Wait a minute or generate fewer questions."
            )
        except groq.APIConnectionError:
            raise FatalAPIError(
                "Could not reach the Groq API. Check your internet connection."
            )
        except groq.NotFoundError:
            raise FatalAPIError(
                f"Model '{model}' was not found. Check the model ID in the Groq model catalogue."
            )
        except groq.APIStatusError as exc:
            code = _groq_error_code(exc)
            detail = _groq_error_message(exc)

            # Groq's JSON-mode validator sometimes rejects a generation before
            # returning content. Retry once in normal mode with an explicit
            # JSON-only instruction; local parsing/validation remains mandatory.
            if code == "json_validate_failed" and json_mode and not json_retry_used:
                json_mode = False
                json_retry_used = True
                working_messages.append({
                    "role": "user",
                    "content": (
                        "IMPORTANT: Return only one complete, syntactically valid JSON object. "
                        "Do not use Markdown fences, comments, or text before or after the JSON. "
                        "Follow the exact JSON keys and value types requested above."
                    ),
                })
                continue

            raise FatalAPIError(
                f"Groq API error (status {exc.status_code}, code {code or 'unknown'}): {detail}"
            )
        except ValueError:
            # Empty output is not a valid MCQ/verdict. The caller's generation
            # loop will record/retry it rather than accepting an empty answer.
            raise



def verify_mcq(client, model: str, fact: str, mcq: dict) -> None:
    """Second-pass AI check against the fact. Raises MCQRejected if it fails."""
    text = call_llm(
        client, build_verifier_messages(fact, mcq), model, temperature=0.0, max_tokens=800
    )
    try:
        verdict = extract_json(text)
    except ValueError:
        raise MCQRejected("Verifier returned invalid JSON")
    if verdict.get("correct_option_supported") is not True:
        raise MCQRejected(f"Fact does not support the answer: {_clean(verdict.get('reason', ''))}")
    if verdict.get("other_options_also_correct") is True:
        raise MCQRejected(f"More than one option could be correct: {_clean(verdict.get('reason', ''))}")


# --------------------------------------------------------------------------
# Generation loop with rejection tracking
# --------------------------------------------------------------------------
def generate_quiz(
    facts: pd.DataFrame,
    client,
    model: str = DEFAULT_MODEL,
    prompt_version: str = "v2",
    verify: bool = True,
    max_attempts: int = 2,
    progress_cb=None,
    seed: int | None = None,
) -> dict:
    """Generate one MCQ per fact.

    Returns a dict with:
      questions  - list of accepted MCQ dicts (with metadata)
      attempts   - DataFrame log of every attempt (fact_id, attempt, status, reason)
      skipped    - DataFrame of facts skipped because they were too short
      failed_ids - fact_ids for which no valid MCQ was produced
      fatal      - message if a fatal API error stopped the run, else None
    """
    rng = random.Random(seed)
    questions: list[dict] = []
    log: list[dict] = []
    skipped: list[dict] = []
    failed_ids: list[str] = []
    fatal = None
    total = len(facts)

    for n, (_, row) in enumerate(facts.iterrows(), start=1):
        if progress_cb:
            progress_cb(n - 1, total, f"Generating question {n} of {total}")
        if too_short(row["fact"]):
            skipped.append({"fact_id": row["fact_id"], "fact": row["fact"],
                            "reason": f"Fact has fewer than {MIN_FACT_WORDS} words"})
            continue

        accepted = False
        for attempt in range(1, max_attempts + 1):
            try:
                text = call_llm(client, build_messages(row, prompt_version), model)
                mcq = validate_mcq(extract_json(text))
                if verify:
                    verify_mcq(client, model, row["fact"], mcq)
            except FatalAPIError as exc:
                fatal = str(exc)
                break
            except (ValueError, MCQRejected) as exc:
                log.append({"fact_id": row["fact_id"], "attempt": attempt,
                            "status": "rejected", "reason": str(exc)})
                continue

            mcq = shuffle_options(mcq, rng)
            mcq.update({
                "fact_id": row["fact_id"], "subject": row["subject"], "topic": row["topic"],
                "difficulty": row["difficulty"], "source_fact": row["fact"],
            })
            questions.append(mcq)
            log.append({"fact_id": row["fact_id"], "attempt": attempt,
                        "status": "accepted", "reason": ""})
            accepted = True
            break

        if fatal:
            break
        if not accepted:
            failed_ids.append(row["fact_id"])

    if progress_cb:
        progress_cb(total, total, "Done")

    attempts = pd.DataFrame(log, columns=["fact_id", "attempt", "status", "reason"])
    return {
        "questions": questions,
        "attempts": attempts,
        "skipped": pd.DataFrame(skipped, columns=["fact_id", "fact", "reason"]),
        "failed_ids": failed_ids,
        "fatal": fatal,
    }


def rejection_summary(attempts: pd.DataFrame) -> dict:
    """Counts and rates, computed with pandas."""
    if attempts.empty:
        return {"attempts": 0, "accepted": 0, "rejected": 0, "rejection_rate": 0.0}
    counts = attempts["status"].value_counts()
    return {
        "attempts": int(len(attempts)),
        "accepted": int(counts.get("accepted", 0)),
        "rejected": int(counts.get("rejected", 0)),
        "rejection_rate": float((attempts["status"] == "rejected").mean() * 100),
    }


# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------
def questions_to_dataframe(questions: list[dict]) -> pd.DataFrame:
    """Flat table for LMS import."""
    rows = []
    for q in questions:
        rows.append({
            "fact_id": q["fact_id"], "subject": q["subject"], "topic": q["topic"],
            "difficulty": q["difficulty"], "question": q["question"],
            "option_a": q["options"][0], "option_b": q["options"][1],
            "option_c": q["options"][2], "option_d": q["options"][3],
            "correct_answer": LETTERS[q["correct_index"]],
            "correct_option_text": q["options"][q["correct_index"]],
            "explanation": q["explanation"], "source_fact": q["source_fact"],
        })
    return pd.DataFrame(rows)
