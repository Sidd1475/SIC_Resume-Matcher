"""
recommender.py
--------------
Recommends Udemy courses for each missing skill identified in the resume.

Dataset reality (udemy_courses.csv):
    3,678 courses across 4 subjects: Web Development, Business Finance,
    Musical Instruments, Graphic Design.

Strategy:
    1. Direct title keyword match  — search course_title for the skill name
    2. Subject fallback            — search the subject column
    3. Broad tech fallback         — return top Web Development courses
       (most tech skills map naturally to web/coding courses)

Courses are ranked by num_reviews (popularity proxy, more reliable than rating
when rating is not available in this dataset).
"""

import os
import pandas as pd

# ── Path to Udemy CSV ─────────────────────────────────────────────────────────
_BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_UDEMY_PATH = os.path.join(_BASE, "data", "udemy_courses.csv")

# ── Skill → search keyword override ───────────────────────────────────────────
# The Udemy dataset vocabulary differs from profession skill names.
# This map translates skill labels → better search keywords for title matching.
_SKILL_SEARCH_MAP = {
    "Machine Learning": "machine learning",
    "Deep Learning":    "deep learning",
    "TensorFlow":       "tensorflow",
    "PyTorch":          "pytorch",
    "ML Algorithms":    "machine learning algorithms",
    "Model Deployment": "machine learning deploy",
    "MLOps":            "mlops",
    "NLP":              "natural language processing",
    "Feature Engineering": "feature engineering",
    "Scikit-learn":     "scikit",
    "Data Visualization": "data visualization",
    "Power BI":         "power bi",
    "Tableau":          "tableau",
    "REST API":         "api",
    "Node.js":          "node",
    "MongoDB":          "mongodb",
    "CI/CD":            "devops",
    "Kubernetes":       "kubernetes",
    "Terraform":        "terraform",
    "GitHub Actions":   "github",
    "Monitoring Tools": "monitoring",
    "Talent Acquisition": "recruitment",
    "ATS Systems":      "recruitment",
    "Employee Relations": "human resources",
    "HR Policies":      "human resources",
    "Spring Boot":      "spring boot",
    "Microservices":    "microservices",
    "Swift":            "swift ios",
    "SwiftUI":          "swiftui",
    "UIKit":            "ios development",
    "GD&T":             "mechanical design",
    "STAAD Pro":        "structural",
    "FEA":              "finite element",
    "AutoCAD":          "autocad",
    "SolidWorks":       "solidworks",
}


def _load_courses(csv_path: str = _UDEMY_PATH) -> pd.DataFrame:
    """
    Load and clean the Udemy courses CSV.

    Returns:
        Cleaned DataFrame with columns:
            course_title, subject, url, num_reviews, level, price
    """
    df = pd.read_csv(csv_path)
    df = df[["course_title", "subject", "url", "num_reviews", "level", "price"]].copy()
    df["course_title"] = df["course_title"].fillna("").astype(str)
    df["subject"]      = df["subject"].fillna("").astype(str)
    df["url"]          = df["url"].fillna("").astype(str)
    df["num_reviews"]  = pd.to_numeric(df["num_reviews"], errors="coerce").fillna(0).astype(int)
    df["price"]        = pd.to_numeric(df["price"], errors="coerce").fillna(0)
    return df


# Load once at import time
try:
    _COURSES = _load_courses()
except Exception:
    _COURSES = pd.DataFrame(
        columns=["course_title", "subject", "url", "num_reviews", "level", "price"]
    )


def recommend_courses_for_skill(skill: str, top_n: int = 2) -> list:
    """
    Find top-N Udemy courses relevant to a given skill.

    Search order:
        1. course_title contains skill keyword (or override keyword)
        2. subject column contains skill keyword
        3. Top-rated Web Development courses (catch-all for tech skills)

    Args:
        skill: Missing skill string (e.g. "Docker", "Python").
        top_n: Number of courses to return.

    Returns:
        List of dicts with keys: course_title, subject, url, num_reviews, level, price
    """
    keyword = _SKILL_SEARCH_MAP.get(skill, skill).lower()
    df = _COURSES

    # ── Pass 1: Title keyword match ────────────────────────────────────────────
    title_mask = df["course_title"].str.lower().str.contains(keyword, na=False, regex=False)
    results = df[title_mask]

    # ── Pass 2: Subject match ──────────────────────────────────────────────────
    if results.empty:
        subj_mask = df["subject"].str.lower().str.contains(keyword, na=False, regex=False)
        results = df[subj_mask]

    # ── Pass 3: Fallback — Web Development catch-all for tech skills ───────────
    if results.empty:
        results = df[df["subject"] == "Web Development"]

    if results.empty:
        return []

    # Sort by popularity and return top N records as plain dicts
    top = results.sort_values("num_reviews", ascending=False).head(top_n)
    return top.to_dict(orient="records")


def recommend_all_missing_skills(missing_skills: list, top_n: int = 2) -> dict:
    """
    Generate course recommendations for every missing skill.

    Args:
        missing_skills: List of skills the candidate does not have.
        top_n:          Courses to return per skill.

    Returns:
        Dict mapping skill_name → list of course dicts.
        Empty list value means no courses were found for that skill.
    """
    return {
        skill: recommend_courses_for_skill(skill, top_n=top_n)
        for skill in missing_skills
    }
