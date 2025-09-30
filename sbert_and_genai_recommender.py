#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import html
import time
import json
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from ollama import chat as ollama_chat
    OLLAMA_AVAILABLE = True
except Exception:
    OLLAMA_AVAILABLE = False


# -----------------------------
# Konfiguration
# -----------------------------
BASE_DIR = Path("/Users/filip/Desktop/IU/Studium/7Semester/Bachelorarbeit/Vertrauliche Daten")
INPUT_PEOPLE_XLSX   = BASE_DIR / "people_anonymized_25022022.xlsx"
INPUT_PROJECTS_XLSX = BASE_DIR / "projects_anonymized_23022022.xlsx"

OUTPUT_DIR = BASE_DIR / "SBERT VS GenAI"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# SBERT
SBERT_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"  # deutschfähig
TOP_K = 5
SHORTLIST_K = 30

# GenAI (Ollama)
OLLAMA_MODEL = "llama3"
OLLAMA_TEMPERATURE = 0.0
OLLAMA_SLEEP_SEC = 0.5


# -----------------------------
# Utilities
# -----------------------------
TAG_RE = re.compile(r"<[^>]+>")

def strip_html(text: str) -> str:
    if text is None:
        return ""
    s = TAG_RE.sub(" ", str(text))
    s = html.unescape(s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def concat_person_text(row: pd.Series) -> str:
    parts = [row.get("Ich biete", ""), row.get("Ich suche", ""), row.get("Motivation", "")]
    parts = [strip_html(p) for p in parts if isinstance(p, str) and p.strip()]
    return " ".join(parts).strip()

def concat_project_text(row: pd.Series) -> str:
    parts = [row.get("Excerpt", ""), row.get("Content", "")]
    parts = [strip_html(p) for p in parts if isinstance(p, str) and p.strip()]
    return " ".join(parts).strip()

def topk_by_similarity(sim_row: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    idx = np.argsort(-sim_row)[:k]
    return idx, sim_row[idx]


# -----------------------------
# SBERT-Matching
# -----------------------------
def run_sbert(people_df: pd.DataFrame, projects_df: pd.DataFrame) -> pd.DataFrame:
    print(f"[SBERT] Lade Modell: {SBERT_MODEL_NAME}")
    model = SentenceTransformer(SBERT_MODEL_NAME)

    print("[SBERT] Embeddings ...")
    stu_emb = model.encode(people_df["student_text"].tolist(), convert_to_numpy=True, show_progress_bar=True)
    prj_emb = model.encode(projects_df["project_text"].tolist(), convert_to_numpy=True, show_progress_bar=True)

    sim = cosine_similarity(prj_emb, stu_emb)

    rows = []
    for i, proj in projects_df.iterrows():
        pid = proj["project_id"]
        idx, scores = topk_by_similarity(sim[i], max(TOP_K, SHORTLIST_K))
        for r, (sidx, sc) in enumerate(zip(idx, scores), start=1):
            rows.append({
                "project_id": pid,
                "student_id": people_df.iloc[sidx]["student_id"],
                "rank": r,
                "score": float(sc),
                "method": "SBERT_cosine"
            })
    sbert_full = pd.DataFrame(rows).sort_values(["project_id", "rank"]).reset_index(drop=True)

    # Top-K abspeichern
    sbert_topk = sbert_full[sbert_full["rank"] <= TOP_K].copy()
    sbert_topk_path = OUTPUT_DIR / "results_sbert_topk.csv"
    sbert_topk.to_csv(sbert_topk_path, index=False)
    print(f"[SBERT] Gespeichert: {sbert_topk_path}")

    return sbert_full


# -----------------------------
# GenAI-Matching
# -----------------------------
GENAI_SYS_PROMPT = """Du bist ein Matching-Assistent für Projektzuordnungen.
Analysiere die Projektbeschreibung und bewerte, welche Kandidat:innen am besten passen.
Gib NUR die angefragte JSON-Struktur zurück.
"""

def build_genai_prompt(project_text: str, candidates: List[Dict], top_k: int) -> str:
    cand_lines = []
    for c in candidates:
        cand_lines.append(f"- id: {c['student_id']}\n  text: {c['student_text']}\n  sbert_score: {c['sbert_score']:.4f}")
    cand_block = "\n".join(cand_lines)
    prompt = f"""
Projektbeschreibung:
\"\"\"
{project_text}
\"\"\"

Kandidaten:
{cand_block}

Aufgabe:
Bewerte die Kandidaten und gib die Top-{top_k} als JSON zurück.
Format:
{{
  "results": [
    {{"student_id": <int>, "score": <float>, "rationale": "<Begründung>"}}
  ]
}}
"""
    return prompt.strip()

def parse_genai_json(txt: str) -> List[Dict]:
    try:
        start, end = txt.find("{"), txt.rfind("}")
        if start != -1 and end != -1 and end > start:
            obj = json.loads(txt[start:end+1])
            if isinstance(obj, dict) and "results" in obj:
                return obj["results"]
    except Exception:
        pass
    return []

def run_genai(projects_df, people_df, sbert_full) -> pd.DataFrame:
    if not OLLAMA_AVAILABLE:
        raise RuntimeError("Ollama nicht verfügbar. Bitte 'pip install ollama' und ollama serve starten.")

    results = []
    by_project = sbert_full.groupby("project_id", sort=False)

    for _, proj in projects_df.iterrows():
        pid = proj["project_id"]
        ptext = proj["project_text"]

        shortlist = by_project.get_group(pid).head(SHORTLIST_K).copy()
        merged = shortlist.merge(people_df[["student_id","student_text"]], on="student_id", how="left")

        candidates = []
        for _, row in merged.iterrows():
            candidates.append({
                "student_id": int(row["student_id"]),
                "student_text": row["student_text"],
                "sbert_score": float(row["score"]),
            })

        prompt = build_genai_prompt(ptext, candidates, TOP_K)

        try:
            resp = ollama_chat(
                model=OLLAMA_MODEL,
                messages=[
                    {"role": "system", "content": GENAI_SYS_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                options={"temperature": OLLAMA_TEMPERATURE},
            )
            content = resp.get("message", {}).get("content", "")
        except Exception as e:
            print(f"[GenAI] Fehler bei {pid}: {e}")
            content = ""

        picks = parse_genai_json(content)
        if not picks:
            # Fallback
            for r, (_, row) in enumerate(merged.head(TOP_K).iterrows(), start=1):
                results.append({
                    "project_id": pid,
                    "student_id": row["student_id"],
                    "rank": r,
                    "score": float(row["score"]),
                    "method": "GenAI_fallback_SBERT"
                })
        else:
            for r, item in enumerate(picks[:TOP_K], start=1):
                results.append({
                    "project_id": pid,
                    "student_id": int(item.get("student_id")),
                    "rank": r,
                    "score": float(item.get("score", 0)),
                    "rationale": item.get("rationale", ""),
                    "method": f"GenAI_{OLLAMA_MODEL}"
                })

        time.sleep(OLLAMA_SLEEP_SEC)

    genai_df = pd.DataFrame(results).sort_values(["project_id","rank"]).reset_index(drop=True)
    genai_path = OUTPUT_DIR / "results_genai_topk.csv"
    genai_df.to_csv(genai_path, index=False)
    print(f"[GenAI] Gespeichert: {genai_path}")
    return genai_df


# -----------------------------
# Main
# -----------------------------
def load_inputs() -> Tuple[pd.DataFrame, pd.DataFrame]:
    people = pd.read_excel(INPUT_PEOPLE_XLSX)
    projects = pd.read_excel(INPUT_PROJECTS_XLSX)

    for c in ["Motivation", "Ich biete", "Ich suche"]:
        if c not in people.columns:
            people[c] = ""
    for c in ["Excerpt", "Content"]:
        if c not in projects.columns:
            projects[c] = ""

    people_df = pd.DataFrame({
        "student_id": people["Id"],
        "student_text": people.apply(concat_person_text, axis=1)
    }).reset_index(drop=True)

    projects_df = pd.DataFrame({
        "project_id": projects["Id"],
        "project_text": projects.apply(concat_project_text, axis=1)
    }).reset_index(drop=True)

    return people_df, projects_df


def main():
    people_df, projects_df = load_inputs()
    sbert_full = run_sbert(people_df, projects_df)
    run_genai(projects_df, people_df, sbert_full)
    print("[DONE] Ergebnisse gespeichert in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()