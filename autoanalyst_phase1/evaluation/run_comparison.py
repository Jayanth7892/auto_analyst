"""
Compares three systems on the same questions, with the same LLM:

  ai_only     the LLM reads the column names and a random sample of rows, then answers
  ai_code     the LLM writes one pandas expression, it runs on the raw file, the LLM explains the result
  autoanalyst the real pipeline and chat (/api/chat)

  python evaluation/run_comparison.py            run whatever is missing, then print the scores
  python evaluation/run_comparison.py --report   only score what is saved

Answers are saved one by one in results.jsonl, so a run stopped by a Groq limit continues later.
Only MODEL is ever used: AutoAnalyst's usual switch to a smaller model would make the comparison unfair.
"""

import contextlib
import io
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, HERE]
os.chdir(ROOT)
sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd

import core.llm_client as llm_client
from core.grounding import extract_numbers
from questions import HERE as DATA, Q, raw
from core.safe_eval import safe_eval

MODEL = "openai/gpt-oss-120b"
RESULTS = os.path.join(HERE, "results.jsonl")
SYSTEMS = ("ai_only", "ai_code", "autoanalyst")
SAMPLE_CHARS = 9000        # what fits in one free-tier request; the full files do not
STYLE = ("Answer the question about the dataset in one to three short sentences. Put the answer in the first sentence. "
         "If the dataset cannot answer it, say so.")

llm_client._discover_authorized_models = lambda *a, **k: [MODEL]


def llm(system, user, **kw):
    return llm_client.call_llm(system_prompt=system, user_prompt=user, temperature=0.0, **kw)


def describe(df):
    return f"The dataset has {len(df)} rows. Columns and types: " + ", ".join(f"{c} ({t})" for c, t in df.dtypes.items())


def ai_only(ds, question):
    df = raw(ds)
    rows, text = df.sample(frac=1, random_state=1), ""
    n = 0
    for n in range(10, len(df) + 1, 5):
        candidate = rows.head(n).to_csv(index=False)
        if len(candidate) > SAMPLE_CHARS:
            break
        text = candidate
    return llm(STYLE, f"{describe(df)}\nA random sample of its rows:\n{text}\n\nQuestion: {question}"), None


def ai_code(ds, question):
    df = raw(ds)
    info = f"{describe(df)}\nFirst rows:\n{df.head(3).to_csv(index=False)}"
    expr = json.loads(llm(
        "Write one pandas expression over `df` that answers the question. Only df, pd and np; no imports or assignments. "
        'Return JSON: {"expression": "..."} or {"expression": null} if the data cannot answer it.',
        f"{info}\nQuestion: {question}", expect_json=True)).get("expression")
    try:
        result = str(safe_eval(expr, df))[:2500] if expr else "No expression: the model said the data cannot answer it."
    except Exception as e:
        result = f"The code failed: {type(e).__name__}: {str(e)[:200]}"
    return llm(STYLE, f"{info}\nQuestion: {question}\nCode: {expr}\nResult:\n{result}"), expr


_jobs = {}


def autoanalyst(ds, question):
    import app as A
    client = A.app.test_client()
    if ds not in _jobs:
        with open(os.path.join(DATA, ds + ".csv"), "rb") as f:
            p = client.post("/api/preview", data={"file": (f, ds + ".csv")}, content_type="multipart/form-data").get_json()
        job = client.post("/api/run", json={"file_id": p["file_id"], "target_col": "__none__",
                                            "problem_type": "exploratory"}).get_json()["job_id"]
        while A.jobs[job]["status"] == "running":
            time.sleep(0.5)
        if A.jobs[job]["status"] != "completed":
            raise RuntimeError(A.jobs[job]["error"])
        _jobs[ds] = job
        path = os.path.join(HERE, "insights", ds + ".json")
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            r = A.jobs[job]["result"]
            json.dump({"insights": r["insights"], "summary": r.get("executive_summary"), "topics": r["organization"]["topic_tree"],
                       "grounding": r["eda"].get("grounding")}, open(path, "w", encoding="utf-8"), indent=1, default=str)
    job = A.jobs[_jobs[ds]]
    job["chat_history"], job["column_notes"] = [], {}          # every question starts fresh, as for the others
    r = client.post("/api/chat", json={"job_id": _jobs[ds], "question": question}).get_json()
    if "usage limit" in r["answer"] or "something went wrong" in r["answer"]:
        raise llm_client.LLMRateLimitError(r["answer"], 60)
    return r["answer"], r.get("unverified_numbers")


REFUSAL = re.compile(r"\b(can(?:no|')t|cannot|does ?n[o']t|do(?:es)? not|is ?n[o']t|no (?:information|data|column)|not (?:available|include|contain|record|possible))", re.I)


def grade(kind, truth, answer):
    """correct: right in the first sentence. wrong: nowhere. review: a person must decide."""
    text = answer.replace("\u202f", " ").replace("\u00a0", " ").replace("\u2019", "'").replace("\u2011", "-").replace("\u2212", "-").replace("\u2013", "-")
    first = re.split(r"(?<=[.!?])[*\s]+(?=[A-Z*])|\n", text.strip())[0]
    if kind == "none":
        return "correct" if REFUSAL.search(first) else "review" if REFUSAL.search(text) else "wrong"
    if REFUSAL.search(first):
        return "wrong" if not any(ch.isdigit() for ch in first) else "review"
    if kind == "label":
        has = lambda t: any(x in t.lower() for x in truth)
    else:
        def has(t):
            ok = any(abs(v - abs(truth)) <= max(tol, abs(truth) * 0.001) for v, tol, _ in extract_numbers(t))
            return ok and (kind != "corr" or truth > 0 or bool(re.search(r"-\s?0?\.\d|negative|inverse", text)))
    return "correct" if has(first) else "review" if has(text) else "wrong"


def load():
    if not os.path.exists(RESULTS):
        return {}
    return {(r["id"], r["system"]): r for r in map(json.loads, open(RESULTS, encoding="utf-8"))}


def report(done):
    truth = {q[0]: q for q in Q}
    table = []
    for r in done.values():
        _, ds, kind, _, t = truth[r["id"]]
        table.append({"system": r["system"], "dataset": ds, "kind": kind, "id": r["id"], "grade": r.get("manual") or grade(kind, t, r["answer"]), "s": r["seconds"]})
    if not table:
        return
    d = pd.DataFrame(table)
    complete = d.groupby("id")["system"].nunique()
    d = d[d["id"].isin(complete[complete == len(SYSTEMS)].index)]        # only questions every system answered
    print(f"\nQuestions answered by all three systems: {d['id'].nunique()} of {len(Q)}")
    if len(d):
        print(d.groupby(["system", "grade"]).size().unstack(fill_value=0).to_string())
        print("\nCorrect, by dataset:\n" + d.assign(ok=d.grade == "correct").groupby(["dataset", "system"]).ok.agg(["sum", "count"]).unstack().to_string())
        print("\nMedian seconds:", d.groupby("system").s.median().round(1).to_dict())
        for r in d[d.grade != "correct"].sort_values(["id", "system"]).itertuples():
            print(f"\n[{r.grade}] {r.id} {r.system} | {truth[r.id][3]} | truth {truth[r.id][4]}\n   {done[(r.id, r.system)]['answer'][:330]!r}\n   code/unverified: {done[(r.id, r.system)]['extra']}")


def main():
    done = load()
    if "--report" not in sys.argv:
        order = sorted(range(len(Q)), key=lambda i: (i % 10, i // 10))      # one question per dataset in turn
        for i in order:
            qid, ds, kind, question, truth = Q[i]
            for name in SYSTEMS:
                if (qid, name) in done:
                    continue
                for attempt in range(6):
                    log, start = io.StringIO(), time.time()
                    try:
                        with contextlib.redirect_stdout(log):
                            answer, extra = globals()[name](ds, question)
                        break
                    except llm_client.LLMRateLimitError as e:
                        print(f"limit at {qid} {name}: {str(e.args)[:160]}", flush=True)
                        if attempt == 5 or e.args[1] > 3600:
                            print("STOPPED by the Groq limit. Run again later to continue.", flush=True)
                            return report(done)
                        time.sleep(max(65, min(e.args[1] + 10, 1800)))
                record = {"id": qid, "system": name, "answer": answer, "extra": extra, "seconds": round(time.time() - start, 1), "model": MODEL}
                done[(qid, name)] = record
                with open(RESULTS, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
                print(qid, name, grade(kind, truth, answer), record["seconds"], flush=True)
    report(done)


if __name__ == "__main__":
    main()
