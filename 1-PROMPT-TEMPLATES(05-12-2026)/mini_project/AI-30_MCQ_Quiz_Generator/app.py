"""Professional Streamlit interface for AI-Based MCQ Quiz Generator."""
from __future__ import annotations
import html
from pathlib import Path
import pandas as pd
import streamlit as st

from mcq_utils import (
    DEFAULT_MODEL, LETTERS, REQUIRED_COLUMNS, VALID_DIFFICULTIES, DatasetError,
    available_prompt_versions, filter_facts, generate_quiz, get_api_key, get_client,
    load_csv, questions_to_dataframe, rejection_summary, validate_dataframe,
)

ROOT = Path(__file__).parent
SAMPLE_PATH = ROOT / "data" / "topic_facts.csv"
MAX_QUESTIONS = 40

st.set_page_config(page_title="QuizForge AI | MCQ Studio", page_icon="✦",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root {--bg:#081225;--panel:#101e35;--panel2:#142641;--line:#263b5b;--muted:#9aacc7;--text:#edf4ff;--cyan:#39d5e8;--blue:#5687ff;--purple:#a78bfa;--teal:#2dd4bf;}
.stApp {background: radial-gradient(ellipse at 10% 0%, #142a4b 0%, #081225 48%, #070f1e 100%); color:var(--text); font-family:'DM Sans',sans-serif;}
[data-testid="stHeader"] {background:rgba(8,18,37,.82);}
.block-container {max-width:1440px;padding-top:1.5rem;padding-bottom:3rem;}
h1,h2,h3 {font-family:'Space Grotesk',sans-serif!important;color:#f3f7ff!important;letter-spacing:-.4px;}
p, label, span, div { }
[data-testid="stSidebar"] {background:linear-gradient(180deg,#0e1b31,#091426);border-right:1px solid #243958;}
[data-testid="stSidebar"] * {color:#eaf1ff;}
[data-testid="stMetric"] {background:linear-gradient(145deg,#142743,#101d33);border:1px solid #294263;padding:17px 18px;border-radius:16px;box-shadow:0 8px 24px #02081755;}
[data-testid="stMetricLabel"] {color:#a9bad3!important;}
[data-testid="stMetricValue"] {color:#f4f8ff!important;font-family:'Space Grotesk',sans-serif;}
.stTabs [data-baseweb="tab-list"] {gap:8px;background:#0d1a2e;padding:8px;border:1px solid #243958;border-radius:14px;}
.stTabs [data-baseweb="tab"] {height:44px;border-radius:10px;color:#a9bad3;font-weight:600;}
.stTabs [aria-selected="true"] {background:linear-gradient(100deg,#2454a6,#164f73)!important;color:white!important;}
.stButton>button,.stDownloadButton>button {border-radius:11px;border:1px solid #3a679d;background:linear-gradient(100deg,#2863c7,#087f9c);color:white;font-weight:700;padding:.58rem 1.1rem;transition:.2s;}
.stButton>button:hover,.stDownloadButton>button:hover {border-color:#56d8ed;box-shadow:0 0 18px #2dd4bf44;transform:translateY(-1px);}
div[data-baseweb="input"]>div,div[data-baseweb="select"]>div, .stTextInput input {background:#12233d!important;border:1px solid #2b4264!important;border-radius:10px!important;color:#f4f8ff!important;}
.stRadio label,.stCheckbox label {color:#eaf1ff!important;}
[data-testid="stDataFrame"] {border:1px solid #294263;border-radius:12px;overflow:hidden;}
div[data-testid="stAlert"] {border-radius:12px;}
.hero {padding:27px 30px;border:1px solid #31527b;border-radius:20px;background:linear-gradient(112deg,#18345d 0%,#123d63 48%,#26315f 100%);box-shadow:0 16px 38px #02081766;margin-bottom:22px;position:relative;overflow:hidden;}
.hero:after {content:"✦";position:absolute;right:35px;top:-30px;font-size:150px;color:#ffffff12;}
.eyebrow {color:#72e4ee;text-transform:uppercase;letter-spacing:2px;font-size:11px;font-weight:700;}
.hero h1 {font-size:34px;margin:5px 0 4px;color:#fff!important;}
.hero p {color:#c6d9f4;margin:0;max-width:760px;}
.section-kicker {color:#69dbe9;font-size:12px;font-weight:700;letter-spacing:1.5px;text-transform:uppercase;margin-bottom:4px;}
.panel {background:linear-gradient(145deg,#142641,#0e1c32);border:1px solid #2a4162;border-radius:16px;padding:18px 20px;margin-bottom:14px;}
.panel-title {font-family:'Space Grotesk';font-size:17px;font-weight:700;color:#f2f6ff;margin-bottom:8px;}
.mini {color:#9fb2ce;font-size:13px;}
.qcard {background:linear-gradient(145deg,#152945,#101d32);border:1px solid #2c4568;border-radius:15px;padding:18px 20px;margin:12px 0;}
.qmeta {color:#93b4dc;font-size:12px;letter-spacing:.3px;margin-bottom:8px;}
.qtext {font-size:17px;font-weight:700;color:#f5f8ff;margin-bottom:12px;}
.pill {display:inline-block;padding:4px 10px;border-radius:99px;background:#203b5d;color:#b8d8ff;font-size:11px;margin-right:6px;}
.footer {color:#7388a8;font-size:12px;text-align:center;padding:24px 0 0;}
hr {border-color:#263b58!important;}
</style>
""", unsafe_allow_html=True)

defaults = {
    "questions": [], "attempts": None, "skipped": None, "failed_ids": [],
    "submitted": False, "answers": {}, "quiz_run": 0, "last_model": None,
    "history": [], "last_score": None, "last_dataset_name": "Sample dataset",
}
for k,v in defaults.items(): st.session_state.setdefault(k,v)

def safe(v): return html.escape(str(v))
def metric_row(items):
    cols=st.columns(len(items))
    for c,(label,value,delta) in zip(cols,items):
        c.metric(label,value,delta)

def difficulty_badge(level):
    color={"Easy":"#2dd4bf","Medium":"#fbbf24","Hard":"#fb7185"}.get(level,"#9fb2ce")
    return f'<span style="display:inline-block;background:{color}20;color:{color};border:1px solid {color}66;padding:3px 10px;border-radius:30px;font-size:11px;font-weight:700">{safe(level)}</span>'

st.markdown("""
<div class="hero">
 <div class="eyebrow">✦ AI-powered learning workspace</div>
 <h1>QuizForge <span style="color:#63e3ed">AI</span></h1>
 <p>Turn your topic-wise question bank into smart multiple-choice quizzes. Generate, practise, analyse and improve — all in one place.</p>
</div>
""",unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## ✦ QuizForge AI")
    st.caption("MCQ GENERATOR • LEARNING ANALYTICS")
    st.divider()
    st.markdown("### 01  ·  Question bank")
    uploaded=st.file_uploader("Upload facts dataset",type=["csv"])
    use_sample=st.checkbox("Use built-in sample dataset",value=uploaded is None,
                           disabled=uploaded is not None or not SAMPLE_PATH.exists())
    st.caption("Required: "+", ".join(REQUIRED_COLUMNS))
    st.divider()
    st.markdown("### 02  ·  AI configuration")
    api_key=get_api_key()
    if api_key: st.success("Groq key connected")
    else: st.warning("Groq key not configured")
    model=st.text_input("Model",value=DEFAULT_MODEL)
    versions=available_prompt_versions()
    prompt_version=st.selectbox("Prompt strategy",versions,index=versions.index("v2") if "v2" in versions else 0)
    verify=st.toggle("AI answer verification",value=True)
    max_attempts=st.slider("Retry attempts per fact",1,3,2)
    st.divider()
    st.markdown("### 03  ·  Quick guide")
    st.caption("1. Load a CSV dataset\n\n2. Filter your topics\n\n3. Generate MCQs\n\n4. Practise and review\n\n5. Track your progress")
    st.markdown('<div class="mini">Designed for academic practice and question-bank review.</div>',unsafe_allow_html=True)

df,warnings=None,[]
try:
    if uploaded is not None:
        df,warnings=validate_dataframe(load_csv(uploaded))
        st.session_state.last_dataset_name=uploaded.name
    elif use_sample and SAMPLE_PATH.exists():
        df,warnings=validate_dataframe(load_csv(SAMPLE_PATH))
        st.session_state.last_dataset_name="Bundled sample dataset"
except DatasetError as exc: st.error(f"Dataset issue: {exc}")
if df is None:
    st.info("Upload a CSV in the sidebar or select the built-in sample dataset to open your workspace.")
    st.stop()
for w in warnings: st.warning(w)

# Dataset-level analytics are pandas calculations.
subject_count=df["subject"].nunique()
topic_count=df["topic"].nunique()
diff_counts=df["difficulty"].value_counts().reindex(VALID_DIFFICULTIES,fill_value=0)
questions=st.session_state.questions
attempts=st.session_state.attempts
stats=rejection_summary(attempts) if attempts is not None else None

tabs=st.tabs(["◈  Dashboard","▤  Question bank","✧  Generate MCQs","◎  Practice quiz","▥  Analytics & exports"])

# DASHBOARD
with tabs[0]:
    st.markdown('<div class="section-kicker">Overview</div><h2 style="margin-top:0">Your learning dashboard</h2>',unsafe_allow_html=True)
    st.caption(f"Workspace: {st.session_state.last_dataset_name}  ·  Live dataset overview")
    metric_row([
        ("Total facts",f"{len(df):,}","Question bank"),
        ("Subjects",subject_count,"Learning areas"),
        ("Topics",topic_count,"Unique topics"),
        ("Generated MCQs",len(questions),"Current session"),
    ])
    st.write("")
    left,right=st.columns([1.35,1])
    with left:
        st.markdown('<div class="panel"><div class="panel-title">Dataset composition</div><div class="mini">Facts distributed across subjects</div></div>',unsafe_allow_html=True)
        subject_chart=df.groupby("subject").size().sort_values(ascending=False)
        st.bar_chart(subject_chart,color="#39d5e8",height=280)
    with right:
        st.markdown('<div class="panel"><div class="panel-title">Difficulty balance</div><div class="mini">Number of facts by difficulty</div></div>',unsafe_allow_html=True)
        st.bar_chart(diff_counts,color="#a78bfa",height=280)
    a,b=st.columns(2)
    with a:
        st.markdown('<div class="panel"><div class="panel-title">Recent quiz activity</div><div class="mini">Quiz sessions completed in this app session</div></div>',unsafe_allow_html=True)
        hist=st.session_state.history
        if hist:
            hdf=pd.DataFrame(hist)
            st.dataframe(hdf[["session","score","total","accuracy","date"]].tail(8),hide_index=True,use_container_width=True)
        else: st.info("Your completed quiz sessions will appear here.")
    with b:
        st.markdown('<div class="panel"><div class="panel-title">AI generation status</div><div class="mini">Quality-control snapshot</div></div>',unsafe_allow_html=True)
        if stats:
            metric_row([("Attempts",stats["attempts"],None),("Accepted",stats["accepted"],None),("Rejected",stats["rejected"],None)])
            st.progress(min(stats["rejection_rate"]/100,1),text=f"Rejection rate · {stats['rejection_rate']:.1f}%")
        else: st.info("Generate your first quiz to see acceptance and rejection statistics.")
    st.markdown('<div class="panel"><div class="panel-title">Getting started</div><span class="pill">Upload</span><span class="pill">Filter</span><span class="pill">Generate</span><span class="pill">Practise</span><span class="pill">Improve</span><p class="mini" style="margin-top:12px">Choose <b>Generate MCQs</b> to create questions from selected facts. Use Practice quiz to submit answers and review your performance.</p></div>',unsafe_allow_html=True)

# QUESTION BANK
with tabs[1]:
    st.markdown('<div class="section-kicker">Explore your content</div><h2 style="margin-top:0">Question bank</h2>',unsafe_allow_html=True)
    metric_row([("Facts",len(df),None),("Subjects",subject_count,None),("Topics",topic_count,None),("Difficult facts",int((df.difficulty=="Hard").sum()),None)])
    f1,f2,f3=st.columns(3)
    search=f1.text_input("Search facts or topics",placeholder="Type a keyword...")
    sfilter=f2.multiselect("Subject",sorted(df.subject.unique()))
    dfilter=f3.multiselect("Difficulty",VALID_DIFFICULTIES)
    view=filter_facts(df,sfilter,None,dfilter)
    if search:
        mask=(view.astype(str).apply(lambda col: col.str.contains(search,case=False,na=False))).any(axis=1)
        view=view[mask]
    st.caption(f"Showing {len(view)} of {len(df)} facts")
    st.dataframe(view,hide_index=True,use_container_width=True,height=430)
    st.download_button("↓ Download filtered question bank",view.to_csv(index=False).encode("utf-8"),"filtered_question_bank.csv","text/csv")

# GENERATE
with tabs[2]:
    st.markdown('<div class="section-kicker">AI question studio</div><h2 style="margin-top:0">Generate MCQs</h2>',unsafe_allow_html=True)
    st.caption("Each fact is sent individually to Groq. Python validates the returned JSON before a question is accepted.")
    f1,f2,f3=st.columns(3)
    subjects=f1.multiselect("Choose subject(s)",sorted(df.subject.unique()),key="gen_subjects")
    topic_pool=df[df.subject.isin(subjects)] if subjects else df
    topics=f2.multiselect("Choose topic(s)",sorted(topic_pool.topic.unique()),key="gen_topics")
    difficulties=f3.multiselect("Difficulty",VALID_DIFFICULTIES,key="gen_diff")
    pool=filter_facts(df,subjects,topics,difficulties)
    st.markdown(f'<div class="panel"><div class="panel-title">{len(pool)} matching facts available</div><div class="mini">Select a manageable batch for best results. Maximum {MAX_QUESTIONS} questions per run.</div></div>',unsafe_allow_html=True)
    if pool.empty: st.warning("No facts match these filters. Adjust your selections.")
    else:
        nmax=min(len(pool),MAX_QUESTIONS)
        n=st.slider("Number of questions",1,nmax,min(5,nmax),key="gen_n")
        st.caption(f"Estimated AI calls: up to {n * max_attempts * (2 if verify else 1)} including retries and verification.")
        if st.button("✧  Generate quiz now",type="primary",disabled=not api_key):
            chosen=pool.sample(n=n,random_state=None)
            progress=st.progress(0,text="Preparing your question set...")
            try:
                client=get_client(api_key)
                result=generate_quiz(chosen,client,model=model.strip() or DEFAULT_MODEL,
                    prompt_version=prompt_version,verify=verify,max_attempts=max_attempts,
                    progress_cb=lambda done,total,msg: progress.progress(done/max(total,1),text=msg))
            except Exception as exc:
                progress.empty(); st.error(f"Generation failed: {exc}")
            else:
                progress.empty()
                st.session_state.update(questions=result["questions"],attempts=result["attempts"],
                    skipped=result["skipped"],failed_ids=result["failed_ids"],submitted=False,
                    answers={},quiz_run=st.session_state.quiz_run+1,last_model=model)
                if result["fatal"]: st.error(result["fatal"])
                elif result["questions"]: st.success(f"Created {len(result['questions'])} validated MCQs. Open Practice quiz or Analytics & exports.")
                else: st.warning("No valid MCQs were produced. Review the rejection report.")
        if not api_key: st.info("Add GROQ_API_KEY in .env or Streamlit Secrets to enable AI generation.")
    if st.session_state.attempts is not None:
        st.markdown("#### Generation quality report")
        qstats=rejection_summary(st.session_state.attempts)
        metric_row([("AI attempts",qstats["attempts"],None),("Accepted",qstats["accepted"],None),("Rejected",qstats["rejected"],None),("Rejected %",f'{qstats["rejection_rate"]:.1f}%',None)])
        if st.session_state.failed_ids: st.warning("Facts with no accepted question: "+", ".join(st.session_state.failed_ids))
        if st.session_state.skipped is not None and not st.session_state.skipped.empty:
            st.warning(f'{len(st.session_state.skipped)} fact(s) skipped because they were too short.')
        rejected=st.session_state.attempts[st.session_state.attempts.status=="rejected"]
        if not rejected.empty:
            with st.expander("View rejected attempts and reasons"): st.dataframe(rejected,hide_index=True,use_container_width=True)

# PRACTICE
with tabs[3]:
    st.markdown('<div class="section-kicker">Test your knowledge</div><h2 style="margin-top:0">Practice quiz</h2>',unsafe_allow_html=True)
    qs=st.session_state.questions
    if not qs: st.info("Generate MCQs first. Your quiz will appear here.")
    elif not st.session_state.submitted:
        st.markdown(f'<div class="panel"><div class="panel-title">{len(qs)} questions ready</div><div class="mini">Select one answer for each question, then submit to see your score and explanations.</div></div>',unsafe_allow_html=True)
        with st.form(f"quiz_{st.session_state.quiz_run}"):
            answers={}
            for i,q in enumerate(qs):
                st.markdown(f'<div class="qcard"><div class="qmeta">QUESTION {i+1:02d} · {safe(q["subject"])} / {safe(q["topic"])} · {safe(q["difficulty"])}</div><div class="qtext">{safe(q["question"])}</div></div>',unsafe_allow_html=True)
                answers[i]=st.radio(f"Answer {i+1}",range(4),index=None,
                    format_func=lambda j,opts=q["options"]:f"{LETTERS[j]}. {opts[j]}",
                    key=f"ans_{st.session_state.quiz_run}_{i}",label_visibility="collapsed")
            submitted=st.form_submit_button("Submit answers  →",type="primary")
        if submitted:
            st.session_state.answers=answers
            st.session_state.submitted=True
            st.rerun()
    else:
        rows=[]
        for i,q in enumerate(qs):
            chosen=st.session_state.answers.get(i)
            rows.append({"question_no":i+1,"subject":q["subject"],"topic":q["topic"],
                "difficulty":q["difficulty"],"chosen":chosen,"correct":q["correct_index"],
                "answered":chosen is not None,"is_correct":chosen==q["correct_index"]})
        res=pd.DataFrame(rows)
        score=int(res.is_correct.sum()); total=len(res); pct=score/total*100 if total else 0
        unanswered=int((~res.answered).sum()); wrong=total-score-unanswered
        st.markdown('<div class="panel"><div class="panel-title">Your quiz result</div><div class="mini">Review your score and use the feedback below to strengthen weaker areas.</div></div>',unsafe_allow_html=True)
        metric_row([("Your score",f"{score}/{total}",None),("Accuracy",f"{pct:.1f}%",None),("Incorrect",wrong,None),("Unanswered",unanswered,None)])
        st.progress(pct/100,text=f"Overall accuracy · {pct:.1f}%")
        if pct>=80: st.success("Excellent work — strong performance!")
        elif pct>=50: st.info("Good effort. Review the explanations for questions you missed.")
        else: st.warning("Keep practising. Review the concepts and try another quiz.")
        st.session_state.last_score={"score":score,"total":total,"accuracy":round(pct,1)}
        from datetime import datetime
        if not st.session_state.history or st.session_state.history[-1].get("run")!=st.session_state.quiz_run:
            st.session_state.history.append({"run":st.session_state.quiz_run,"session":len(st.session_state.history)+1,
                "score":score,"total":total,"accuracy":round(pct,1),"date":datetime.now().strftime("%d %b %Y %H:%M")})
        c1,c2=st.columns(2)
        with c1:
            st.markdown("#### Accuracy by difficulty")
            bydiff=res.groupby("difficulty").is_correct.mean().mul(100).reindex(VALID_DIFFICULTIES).dropna()
            st.bar_chart(bydiff,color="#39d5e8")
        with c2:
            st.markdown("#### Accuracy by topic")
            bytopic=res.groupby("topic").is_correct.mean().mul(100).sort_values()
            st.bar_chart(bytopic,color="#a78bfa")
        st.markdown("#### Answer review")
        for i,q in enumerate(qs):
            chosen=st.session_state.answers.get(i)
            ok=chosen==q["correct_index"]
            status="Not answered" if chosen is None else ("Correct" if ok else "Incorrect")
            with st.expander(f"{'✓' if ok else '○'}  Q{i+1}. {q['question']}  ·  {status}"):
                st.write("**Your answer:** "+("Not answered" if chosen is None else q["options"][chosen]))
                st.write("**Correct answer:** "+q["options"][q["correct_index"]])
                st.write("**Explanation:** "+q["explanation"])
        if st.button("↻  Retake this quiz"):
            st.session_state.submitted=False; st.session_state.answers={}
            st.session_state.quiz_run+=1; st.rerun()

# ANALYTICS & EXPORTS
with tabs[4]:
    st.markdown('<div class="section-kicker">Insights and files</div><h2 style="margin-top:0">Analytics & exports</h2>',unsafe_allow_html=True)
    if qs:
        qdf=questions_to_dataframe(qs)
        st.markdown("#### Generated question set")
        metric_row([("Questions",len(qdf),None),("Subjects",qdf.subject.nunique(),None),("Topics",qdf.topic.nunique(),None),("Model",st.session_state.last_model or DEFAULT_MODEL,None)])
        st.dataframe(qdf,hide_index=True,use_container_width=True)
        st.download_button("↓  Download MCQs (LMS-ready CSV)",qdf.to_csv(index=False).encode("utf-8"),"generated_mcqs.csv","text/csv",type="primary")
        # printable study sheet without answer keys is useful for classroom practice.
        learner=qdf.drop(columns=["correct_answer"],errors="ignore")
        st.download_button("↓  Download student question sheet",learner.to_csv(index=False).encode("utf-8"),"student_question_sheet.csv","text/csv")
    else: st.info("Generated questions and their exports will appear here.")
    if st.session_state.attempts is not None:
        st.markdown("#### AI quality analytics")
        astats=rejection_summary(st.session_state.attempts)
        metric_row([("Attempts",astats["attempts"],None),("Accepted",astats["accepted"],None),("Rejected",astats["rejected"],None),("Rejection rate",f'{astats["rejection_rate"]:.1f}%',None)])
        st.dataframe(st.session_state.attempts,hide_index=True,use_container_width=True)
        st.download_button("↓  Download AI attempt log",st.session_state.attempts.to_csv(index=False).encode("utf-8"),"rejection_log.csv","text/csv")
    if st.session_state.history:
        st.markdown("#### Session history")
        hdf=pd.DataFrame(st.session_state.history)
        st.dataframe(hdf[["session","score","total","accuracy","date"]],hide_index=True,use_container_width=True)
        st.download_button("↓  Download performance history",hdf.to_csv(index=False).encode("utf-8"),"quiz_performance_history.csv","text/csv")
    st.markdown("#### Dataset report")
    st.download_button("↓  Download complete dataset",df.to_csv(index=False).encode("utf-8"),"topic_facts_dataset.csv","text/csv")

st.markdown('<div class="footer">QUIZFORGE AI · Academic practice workspace · Powered by Streamlit, Pandas and Groq</div>',unsafe_allow_html=True)
