"""
matcher.py
----------
Calculates skill match score between resume and required profession skills.

Formula:
    Match Score (%) = (Matched Skills / Total Required Skills) × 100

Returns a comprehensive match result dictionary used by both the
Streamlit UI and the course recommender.
"""

from src.skill_extractor import get_required_skills, extract_skills_from_text


def calculate_match(resume_text: str, profession: str) -> dict:
    """
    Compute the skill gap between a candidate's resume and the target profession.

    Args:
        resume_text: Raw text extracted from the resume PDF.
        profession:  Predicted profession label (from the classifier).

    Returns:
        dict with the following keys:
            profession      (str)   — the predicted profession
            required_skills (list)  — all skills expected for that profession
            matched_skills  (list)  — skills found in the resume
            missing_skills  (list)  — skills absent from the resume
            match_score     (float) — percentage 0–100
    """
    required = get_required_skills(profession)

    # Guard: if profession has no skill mapping, return empty result
    if not required:
        return {
            "profession":      profession,
            "required_skills": [],
            "matched_skills":  [],
            "missing_skills":  [],
            "match_score":     0.0,
        }

    # Only search for the skills that matter for THIS profession
    matched = extract_skills_from_text(resume_text, skill_list=required)
    missing = [s for s in required if s not in matched]

    score = round((len(matched) / len(required)) * 100, 2)

    return {
        "profession":      profession,
        "required_skills": required,
        "matched_skills":  matched,
        "missing_skills":  missing,
        "match_score":     score,
    }
