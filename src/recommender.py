"""
recommender.py
--------------
Recommends learning resources for skill gaps — bundled by profession, not skill-by-skill.

Key changes from v1:
  1. PROFESSION-AWARE: Recommends courses that cover the MOST missing skills for
     the target profession, ranked by coverage breadth + review count.
  2. BUNDLED OUTPUT: Returns top 3-5 courses that together cover the most gaps,
     instead of one mediocre course per isolated skill.
  3. YOUTUBE FALLBACK: When Udemy dataset has no relevant course for a cluster
     of missing skills, generates a curated YouTube search URL as fallback.
  4. SMART KEYWORD MAPPING: Expanded alias-aware search so "Statistics" for a
     Data Scientist never returns a CA exam course.

Dataset reality (udemy_courses.csv):
    3,678 courses across 4 subjects: Web Development, Business Finance,
    Musical Instruments, Graphic Design.
    Only Web Development is tech-relevant. Others used only for business roles.
"""

import os
import re
import pandas as pd
from urllib.parse import quote_plus

# ── Path to Udemy CSV ─────────────────────────────────────────────────────────
_BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_UDEMY_PATH = os.path.join(_BASE, "data", "udemy_courses.csv")

# ── Profession → Udemy search keywords (broad, cover multiple skills) ─────────
# These are profession-level search terms, not one-skill-at-a-time.
# Designed to find courses that cover the most ground for each role.
PROFESSION_SEARCH_TERMS: dict[str, list[str]] = {
    "Data Scientist":          ["machine learning", "data science", "python data", "deep learning",
                                 "scikit", "pandas", "tensorflow", "nlp", "statistics"],
    "Machine Learning Engineer":["machine learning", "deep learning", "mlops", "tensorflow",
                                 "pytorch", "python", "deploy", "docker"],
    "AI Engineer":             ["deep learning", "neural network", "tensorflow", "pytorch",
                                 "computer vision", "nlp", "machine learning"],
    "Data Analyst":            ["python", "sql", "excel", "data analysis", "power bi",
                                 "tableau", "pandas", "visualization"],
    "Full Stack Developer":    ["web developer", "react", "node", "javascript", "django",
                                 "python", "mongodb", "rest api", "full stack"],
    "Software Engineer":       ["python", "java", "c++", "data structures", "system design",
                                 "backend", "api", "programming"],
    "Web Developer":           ["web developer", "javascript", "html", "css", "react",
                                 "node", "bootstrap", "angular"],
    "DevOps Engineer":         ["devops", "docker", "kubernetes", "ci/cd", "aws",
                                 "linux", "terraform", "jenkins"],
    "Python Developer":        ["python", "django", "flask", "rest api", "pandas",
                                 "python web", "pytest"],
    "Java Developer":          ["java", "spring", "spring boot", "microservices",
                                 "backend", "hibernate", "maven"],
    "iOS Developer":           ["ios", "swift", "xcode", "swiftui", "objective",
                                 "mobile", "apple"],
    "Database Administrator":  ["sql", "mysql", "postgresql", "oracle", "database",
                                 "mongodb", "nosql"],
    "System Administrator":    ["linux", "windows server", "networking", "shell",
                                 "virtualization", "active directory"],
    "Network Engineer":        ["networking", "cisco", "ccna", "tcp", "network",
                                 "routing", "switching", "firewall"],
    "HR":                      ["human resources", "recruitment", "talent", "hr management",
                                 "payroll", "communication"],
    "Mechanical Engineer":     ["autocad", "solidworks", "mechanical", "cad", "ansys",
                                 "manufacturing", "engineering design"],
    "Civil Engineer":          ["autocad", "structural", "civil engineering", "construction",
                                 "project management", "staad"],
}

# ── YouTube search URL templates per profession (fallback when Udemy fails) ───
# Searches for comprehensive playlists/courses, not individual skill videos.
PROFESSION_YOUTUBE_SEARCHES: dict[str, list[dict]] = {
    "Data Scientist": [
        {"title": "Complete Data Science Roadmap 2024 (Free Full Course)",
         "url": "https://www.youtube.com/results?search_query=data+science+complete+course+2024+free",
         "channel": "YouTube Search", "coverage": "Python, ML, Stats, Pandas, Visualization"},
        {"title": "Machine Learning Full Course — StatQuest, 3Blue1Brown, sentdex",
         "url": "https://www.youtube.com/results?search_query=machine+learning+full+course+free+2024",
         "channel": "YouTube Search", "coverage": "ML Algorithms, Statistics, Deep Learning"},
        {"title": "Natural Language Processing (NLP) Complete Playlist",
         "url": "https://www.youtube.com/results?search_query=nlp+natural+language+processing+full+course+free",
         "channel": "YouTube Search", "coverage": "NLP, Text Mining, Transformers, BERT"},
        {"title": "TensorFlow / PyTorch Deep Learning Full Course",
         "url": "https://www.youtube.com/results?search_query=tensorflow+pytorch+deep+learning+full+course",
         "channel": "YouTube Search", "coverage": "TensorFlow, PyTorch, Neural Networks"},
    ],
    "Machine Learning Engineer": [
        {"title": "MLOps Full Course — Model Deployment, Docker, CI/CD",
         "url": "https://www.youtube.com/results?search_query=mlops+full+course+model+deployment+docker",
         "channel": "YouTube Search", "coverage": "MLOps, Docker, Model Deployment, AWS"},
        {"title": "Complete ML Engineer Roadmap 2024",
         "url": "https://www.youtube.com/results?search_query=machine+learning+engineer+roadmap+2024",
         "channel": "YouTube Search", "coverage": "ML, Deep Learning, Cloud, Production"},
    ],
    "AI Engineer": [
        {"title": "Deep Learning & Computer Vision Full Course",
         "url": "https://www.youtube.com/results?search_query=deep+learning+computer+vision+full+course+free",
         "channel": "YouTube Search", "coverage": "DL, CNN, Object Detection, NLP"},
        {"title": "LLM / Generative AI Engineering Course 2024",
         "url": "https://www.youtube.com/results?search_query=llm+generative+ai+full+course+free+2024",
         "channel": "YouTube Search", "coverage": "Transformers, LLMs, Prompt Engineering"},
    ],
    "Data Analyst": [
        {"title": "Data Analytics Full Course — SQL, Excel, Power BI, Python",
         "url": "https://www.youtube.com/results?search_query=data+analytics+full+course+sql+excel+power+bi",
         "channel": "YouTube Search", "coverage": "SQL, Excel, Power BI, Tableau, Python"},
        {"title": "Statistics for Data Science — Free Full Course",
         "url": "https://www.youtube.com/results?search_query=statistics+for+data+science+full+course+free",
         "channel": "YouTube Search", "coverage": "Statistics, Probability, Hypothesis Testing"},
    ],
    "Full Stack Developer": [
        {"title": "Full Stack Web Development Bootcamp — HTML to React to Node",
         "url": "https://www.youtube.com/results?search_query=full+stack+web+development+complete+course+2024",
         "channel": "YouTube Search", "coverage": "HTML, CSS, JS, React, Node, MongoDB"},
        {"title": "Django & React Full Stack Project Course",
         "url": "https://www.youtube.com/results?search_query=django+react+full+stack+project+2024",
         "channel": "YouTube Search", "coverage": "Django, React, REST API, Database"},
    ],
    "DevOps Engineer": [
        {"title": "Complete DevOps Bootcamp — Docker, Kubernetes, CI/CD, AWS",
         "url": "https://www.youtube.com/results?search_query=devops+full+course+docker+kubernetes+cicd+aws+2024",
         "channel": "YouTube Search", "coverage": "Docker, K8s, CI/CD, Terraform, Linux"},
        {"title": "AWS Cloud Practitioner Full Course — Free",
         "url": "https://www.youtube.com/results?search_query=aws+cloud+practitioner+full+course+free+2024",
         "channel": "YouTube Search", "coverage": "AWS, Cloud, EC2, S3, Lambda"},
    ],
    "Software Engineer": [
        {"title": "Data Structures & Algorithms Full Course",
         "url": "https://www.youtube.com/results?search_query=data+structures+algorithms+full+course+free",
         "channel": "YouTube Search", "coverage": "DSA, Sorting, Trees, Graphs, DP"},
        {"title": "System Design Interview Course",
         "url": "https://www.youtube.com/results?search_query=system+design+complete+course+free+2024",
         "channel": "YouTube Search", "coverage": "System Design, Scalability, Databases"},
    ],
    "iOS Developer": [
        {"title": "iOS Development Full Course — Swift & SwiftUI 2024",
         "url": "https://www.youtube.com/results?search_query=ios+swift+swiftui+full+course+free+2024",
         "channel": "YouTube Search", "coverage": "Swift, SwiftUI, UIKit, Core Data, Xcode"},
    ],
    "Java Developer": [
        {"title": "Java Spring Boot Full Course — REST API, Microservices",
         "url": "https://www.youtube.com/results?search_query=java+spring+boot+full+course+microservices+2024",
         "channel": "YouTube Search", "coverage": "Java, Spring Boot, REST API, JPA"},
    ],
    "Database Administrator": [
        {"title": "SQL & Database Administration Full Course",
         "url": "https://www.youtube.com/results?search_query=sql+database+administration+full+course+free",
         "channel": "YouTube Search", "coverage": "SQL, PostgreSQL, MySQL, Performance Tuning"},
    ],
    "System Administrator": [
        {"title": "Linux System Administration Full Course",
         "url": "https://www.youtube.com/results?search_query=linux+system+administration+full+course+free",
         "channel": "YouTube Search", "coverage": "Linux, Bash, Networking, Security"},
    ],
    "Network Engineer": [
        {"title": "CCNA Network Engineering Full Course — Free",
         "url": "https://www.youtube.com/results?search_query=ccna+networking+full+course+free+2024",
         "channel": "YouTube Search", "coverage": "Routing, Switching, TCP/IP, Cisco, VPN"},
    ],
    "HR": [
        {"title": "Human Resources Management Full Course",
         "url": "https://www.youtube.com/results?search_query=human+resources+management+full+course+free",
         "channel": "YouTube Search", "coverage": "Recruitment, Payroll, Employee Relations, HR Law"},
    ],
    "Mechanical Engineer": [
        {"title": "AutoCAD & SolidWorks Full Course for Beginners",
         "url": "https://www.youtube.com/results?search_query=autocad+solidworks+full+course+free+2024",
         "channel": "YouTube Search", "coverage": "AutoCAD, SolidWorks, CAD, FEA"},
    ],
    "Civil Engineer": [
        {"title": "Civil Engineering Full Course — AutoCAD, STAAD Pro, Design",
         "url": "https://www.youtube.com/results?search_query=civil+engineering+autocad+staad+pro+full+course",
         "channel": "YouTube Search", "coverage": "AutoCAD, Structural Analysis, STAAD Pro"},
    ],
    "Web Developer": [
        {"title": "Full Web Development Bootcamp — HTML CSS JS React",
         "url": "https://www.youtube.com/results?search_query=web+development+full+course+html+css+javascript+react+2024",
         "channel": "YouTube Search", "coverage": "HTML, CSS, JavaScript, React, Node"},
    ],
    "Python Developer": [
        {"title": "Python Full Course — Django, Flask, REST API, Testing",
         "url": "https://www.youtube.com/results?search_query=python+django+flask+rest+api+full+course+2024",
         "channel": "YouTube Search", "coverage": "Python, Django, Flask, OOP, REST API"},
    ],
}

# ── Profession → skills that Udemy covers well vs poorly ─────────────────────
# Helps decide when to suggest YouTube instead of a bad Udemy match.
_UDEMY_POOR_COVERAGE: dict[str, list[str]] = {
    "Data Scientist":        ["Statistics", "NLP", "Feature Engineering", "MLOps", "PyTorch"],
    "Machine Learning Engineer": ["MLOps", "GCP", "Model Deployment", "Kubernetes"],
    "AI Engineer":           ["Computer Vision", "NLP", "MLOps"],
    "DevOps Engineer":       ["Kubernetes", "Terraform", "GitHub Actions", "Monitoring Tools"],
    "iOS Developer":         ["Swift", "SwiftUI", "UIKit", "Core Data", "App Store"],
}


def _load_courses(csv_path: str = _UDEMY_PATH) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df[["course_title", "subject", "url", "num_reviews", "level", "price"]].copy()
    df["course_title"] = df["course_title"].fillna("").astype(str)
    df["subject"]      = df["subject"].fillna("").astype(str)
    df["url"]          = df["url"].fillna("").astype(str)
    df["num_reviews"]  = pd.to_numeric(df["num_reviews"], errors="coerce").fillna(0).astype(int)
    df["price"]        = pd.to_numeric(df["price"], errors="coerce").fillna(0)
    return df


try:
    _COURSES = _load_courses()
except Exception:
    _COURSES = pd.DataFrame(
        columns=["course_title", "subject", "url", "num_reviews", "level", "price"]
    )


def _score_course_coverage(course_title: str, missing_skills: list) -> int:
    """
    Count how many missing skills a course title appears to cover.
    Used to rank bundled recommendations.
    """
    title_lower = course_title.lower()
    count = 0
    for skill in missing_skills:
        aliases = [skill.lower()] + [
            a.lower() for a in _get_aliases(skill)
        ]
        if any(a in title_lower for a in aliases):
            count += 1
    return count


def _get_aliases(skill: str) -> list:
    """Get alias list for a skill — avoids circular import by using local mapping."""
    from src.skill_extractor import SKILL_ALIASES
    return SKILL_ALIASES.get(skill, [])


def _is_relevant_for_profession(course_title: str, profession: str) -> bool:
    """
    Check that a course is appropriate for the profession context.
    Prevents "Statistics for CA/CFA exams" being shown to Data Scientists.
    """
    title_lower = course_title.lower()
    # Negative filters — courses that are wrong context for tech roles
    wrong_context = [
        "ca exam", "cs exam", "cfa exam", "cfa ", "ca/cs", "ca / cs",
        "investment banking", "chartered accountant",
        "gst", "tax ", "finance for", "stock market", "forex", "trading",
        "piano", "guitar", "music", "graphic design", "photoshop",
        "illustrator", "logo design", "drawing", "painting",
        # Generic beginner stats that are for finance/accounting students
        "for ca", "for cs ", "for cfa", "for beginners step by step",
        "business statistics", "college level",
    ]
    tech_professions = {
        "Data Scientist", "Machine Learning Engineer", "AI Engineer",
        "Software Engineer", "Full Stack Developer", "Web Developer",
        "DevOps Engineer", "Python Developer", "Java Developer",
        "iOS Developer", "Database Administrator", "System Administrator",
        "Network Engineer", "Data Analyst",
    }
    if profession in tech_professions:
        if any(bad in title_lower for bad in wrong_context):
            return False
    return True


def get_bundled_recommendations(
    profession: str,
    missing_skills: list,
    top_udemy: int = 3,
) -> dict:
    """
    Generate profession-aware, bundled course recommendations.

    Instead of one course per skill, returns:
      - Top Udemy courses covering the MOST missing skills for this profession
      - YouTube search links for areas not well covered by Udemy
      - A coverage summary showing which missing skills each course addresses

    Args:
        profession:     The user's selected profession.
        missing_skills: List of skills absent from their resume.
        top_udemy:      How many Udemy courses to return (default 3).

    Returns:
        dict with keys:
          "udemy_courses"   — list of course dicts with coverage info
          "youtube_links"   — list of YouTube resource dicts
          "skills_covered"  — set of missing skills addressed by recommendations
          "skills_uncovered"— missing skills with no good resource found
    """
    if not missing_skills:
        return {
            "udemy_courses": [], "youtube_links": [],
            "skills_covered": [], "skills_uncovered": [],
        }

    df = _COURSES

    # ── Find profession-relevant Udemy courses ────────────────────────────────
    search_terms = PROFESSION_SEARCH_TERMS.get(profession, [])

    # Collect all courses matching any profession-level keyword
    candidate_mask = pd.Series([False] * len(df), index=df.index)
    for term in search_terms:
        candidate_mask |= df["course_title"].str.lower().str.contains(
            term, na=False, regex=False
        )

    candidates = df[candidate_mask].copy()

    # Filter out contextually wrong courses
    if not candidates.empty:
        candidates = candidates[
            candidates["course_title"].apply(
                lambda t: _is_relevant_for_profession(t, profession)
            )
        ]

    # Score each candidate by how many missing skills it covers
    if not candidates.empty:
        candidates = candidates.copy()
        candidates["coverage_score"] = candidates["course_title"].apply(
            lambda t: _score_course_coverage(t, missing_skills)
        )
        # Sort: coverage first, then reviews as tiebreaker
        candidates = candidates.sort_values(
            ["coverage_score", "num_reviews"], ascending=[False, False]
        )

    # Take top Udemy picks, deduplicate by title similarity
    udemy_results = []
    seen_titles = set()
    for _, row in candidates.iterrows():
        title_key = re.sub(r"[^a-z0-9]", "", row["course_title"].lower())[:40]
        if title_key in seen_titles:
            continue
        seen_titles.add(title_key)

        # Figure out which missing skills this course covers
        skills_this_covers = [
            sk for sk in missing_skills
            if any(
                a.lower() in row["course_title"].lower()
                for a in ([sk] + _get_aliases(sk))
            )
        ]

        udemy_results.append({
            "course_title":   row["course_title"],
            "subject":        row["subject"],
            "url":            row["url"],
            "num_reviews":    int(row["num_reviews"]),
            "level":          row["level"],
            "price":          row["price"],
            "skills_covered": skills_this_covers,
            "coverage_score": int(row.get("coverage_score", 0)),
            "source":         "udemy",
        })

        if len(udemy_results) >= top_udemy:
            break

    # ── If Udemy results are thin (< 2 courses), add top Web Dev fallbacks ────
    if len(udemy_results) < 2 and profession not in ("HR", "Business"):
        top_webdev = (
            df[df["subject"] == "Web Development"]
            .sort_values("num_reviews", ascending=False)
            .head(2)
        )
        for _, row in top_webdev.iterrows():
            title_key = re.sub(r"[^a-z0-9]", "", row["course_title"].lower())[:40]
            if title_key not in seen_titles:
                seen_titles.add(title_key)
                udemy_results.append({
                    "course_title":   row["course_title"],
                    "subject":        row["subject"],
                    "url":            row["url"],
                    "num_reviews":    int(row["num_reviews"]),
                    "level":          row["level"],
                    "price":          row["price"],
                    "skills_covered": [],
                    "coverage_score": 0,
                    "source":         "udemy",
                })

    # ── YouTube recommendations ───────────────────────────────────────────────
    youtube_links = PROFESSION_YOUTUBE_SEARCHES.get(profession, [])

    # Also generate a dynamic search link for remaining uncovered skills
    poorly_covered = _UDEMY_POOR_COVERAGE.get(profession, [])
    uncovered_missing = [s for s in missing_skills if s in poorly_covered]
    if uncovered_missing:
        search_q = profession + " " + " ".join(uncovered_missing[:4]) + " full course free 2024"
        youtube_links = list(youtube_links)  # copy
        youtube_links.append({
            "title":    f"YouTube: {profession} — {', '.join(uncovered_missing[:4])} (search)",
            "url":      f"https://www.youtube.com/results?search_query={quote_plus(search_q)}",
            "channel":  "YouTube Search",
            "coverage": ", ".join(uncovered_missing),
        })

    # ── Track which missing skills are addressed ──────────────────────────────
    skills_covered = set()
    for c in udemy_results:
        skills_covered.update(c.get("skills_covered", []))
    for yt in youtube_links:
        cov_str = yt.get("coverage", "")
        for sk in missing_skills:
            if sk.lower() in cov_str.lower():
                skills_covered.add(sk)

    skills_uncovered = [s for s in missing_skills if s not in skills_covered]

    return {
        "udemy_courses":    udemy_results,
        "youtube_links":    youtube_links[:4],  # max 4 YouTube links
        "skills_covered":   sorted(skills_covered),
        "skills_uncovered": skills_uncovered,
    }


# ── Legacy compat: still works if old code calls recommend_all_missing_skills ──
def recommend_courses_for_skill(skill: str, top_n: int = 2) -> list:
    """Legacy single-skill lookup. Prefer get_bundled_recommendations() instead."""
    df = _COURSES
    keyword = skill.lower()
    from src.skill_extractor import SKILL_ALIASES
    aliases = SKILL_ALIASES.get(skill, [])

    mask = df["course_title"].str.lower().str.contains(keyword, na=False, regex=False)
    for alias in aliases:
        mask |= df["course_title"].str.lower().str.contains(alias.lower(), na=False, regex=False)

    results = df[mask]
    if results.empty:
        results = df[df["subject"] == "Web Development"]

    if results.empty:
        return []

    top = results.sort_values("num_reviews", ascending=False).head(top_n)
    return top.to_dict(orient="records")


def recommend_all_missing_skills(missing_skills: list, top_n: int = 2) -> dict:
    """Legacy interface — returns per-skill dict. Prefer get_bundled_recommendations()."""
    return {
        skill: recommend_courses_for_skill(skill, top_n=top_n)
        for skill in missing_skills
    }
