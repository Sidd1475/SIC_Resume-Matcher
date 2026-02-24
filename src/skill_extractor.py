"""
skill_extractor.py
------------------
Central module containing:
  1. PROFESSION_SKILLS  — industry-standard skill requirements per profession
  2. LABEL_MAP          — maps raw dataset job titles → canonical profession names
  3. extract_skills_from_text() — keyword-based skill extraction from resume text
  4. get_required_skills()      — returns required skills list for a profession

No ML is used here; keyword matching is intentional for interpretability.
"""

# ─────────────────────────────────────────────────────────────────────────────
# PROFESSION → REQUIRED SKILLS DICTIONARY
# Industry-standard, comprehensive skill requirements per role.
# ─────────────────────────────────────────────────────────────────────────────
PROFESSION_SKILLS = {
    "Data Scientist": [
        "Python", "Machine Learning", "Deep Learning", "Pandas", "NumPy",
        "Scikit-learn", "TensorFlow", "PyTorch", "SQL", "Statistics",
        "Data Visualization", "NLP", "Feature Engineering",
    ],
    "Data Analyst": [
        "SQL", "Excel", "Power BI", "Tableau", "Python", "Pandas",
        "Data Cleaning", "EDA", "Statistics", "Reporting",
    ],
    "Software Engineer": [
        "DSA", "OOP", "Java", "C++", "Python", "Git",
        "REST API", "Databases", "System Design", "Debugging",
    ],
    "Web Developer": [
        "HTML", "CSS", "JavaScript", "React", "Angular",
        "Node.js", "Express", "MongoDB", "MySQL", "Git",
    ],
    "Machine Learning Engineer": [
        "Python", "ML Algorithms", "Deep Learning", "TensorFlow", "PyTorch",
        "Model Deployment", "Docker", "MLOps", "AWS", "GCP",
    ],
    "DevOps Engineer": [
        "Linux", "Docker", "Kubernetes", "CI/CD", "AWS", "Azure",
        "GitHub Actions", "Terraform", "Monitoring Tools",
    ],
    "HR": [
        "Recruitment", "Talent Acquisition", "Interviewing", "Communication",
        "Employee Relations", "HR Policies", "Onboarding", "Payroll", "ATS Systems",
    ],
    "Java Developer": [
        "Java", "Spring Boot", "OOP", "Maven", "Hibernate",
        "SQL", "REST API", "Git", "Microservices", "JUnit",
    ],
    "Python Developer": [
        "Python", "Django", "Flask", "REST API", "SQL",
        "Git", "OOP", "Pandas", "NumPy", "Unit Testing",
    ],
    "iOS Developer": [
        "Swift", "Objective-C", "Xcode", "UIKit", "SwiftUI",
        "Core Data", "REST API", "Git", "App Store", "Testing",
    ],
    "Database Administrator": [
        "SQL", "MySQL", "PostgreSQL", "Oracle", "MongoDB",
        "Database Design", "Performance Tuning", "Backup & Recovery", "Linux", "Scripting",
    ],
    "System Administrator": [
        "Linux", "Windows Server", "Networking", "Active Directory", "Shell Scripting",
        "Virtualization", "Security", "Monitoring", "Backup", "Troubleshooting",
    ],
    "Network Engineer": [
        "Networking", "Cisco", "Routing", "Switching", "Firewalls",
        "VPN", "TCP/IP", "DNS", "DHCP", "Network Security",
    ],
    "AI Engineer": [
        "Python", "Deep Learning", "TensorFlow", "PyTorch", "Computer Vision",
        "NLP", "MLOps", "Docker", "Cloud", "Model Deployment",
    ],
    "Mechanical Engineer": [
        "CAD", "AutoCAD", "SolidWorks", "Thermodynamics", "Fluid Mechanics",
        "Manufacturing", "Material Science", "FEA", "GD&T", "Project Management",
    ],
    "Civil Engineer": [
        "AutoCAD", "Structural Analysis", "Surveying", "Concrete Design",
        "Project Management", "STAAD Pro", "Construction Management", "Quality Control",
    ],
    "Full Stack Developer": [
        "HTML", "CSS", "JavaScript", "React", "Node.js",
        "Python", "Django", "MongoDB", "SQL", "REST API", "Git",
    ],
}

# ─────────────────────────────────────────────────────────────────────────────
# LABEL MAP: Raw dataset job_position_name → Canonical profession label
# Covers all 28 unique values found in the actual resume_data.csv
# ─────────────────────────────────────────────────────────────────────────────
LABEL_MAP = {
    "senior software engineer":         "Software Engineer",
    "machine learning (ml) engineer":   "Machine Learning Engineer",
    "ai engineer":                       "AI Engineer",
    "intern (generative ai engineering - 2d/3d image generation)": "AI Engineer",
    "data science engineer":            "Data Scientist",
    "data engineer":                    "Data Analyst",
    "full stack developer (python,react js)": "Full Stack Developer",
    "devops engineer":                  "DevOps Engineer",
    "senior ios engineer":              "iOS Developer",
    "database administrator (dba)":     "Database Administrator",
    "system administrator (operation & maintenance of server, storage & service desk system)": "System Administrator",
    "network support engineer":         "Network Engineer",
    "hr officer":                       "HR",
    "manager- human resource management (hrm)": "HR",
    "mechanical engineer":              "Mechanical Engineer",
    "mechanical designer":              "Mechanical Engineer",
    "management trainee - mechanical":  "Mechanical Engineer",
    "civil engineer":                   "Civil Engineer",
    "project coordinator (civil)":      "Civil Engineer",
    "site engineer":                    "Civil Engineer",
    "executive/ senior executive- trade marketing, hygiene products": "Marketing",
    "business development executive":   "Business",
    "marketing officer":                "Marketing",
    "executive - vat":                  "Business",
    "sr.officer / executive - internal audit": "Business",
    "head of internal control & compliance (icc) - sevp/dmd": "Business",
    "asst. manager/ manger (administrative)": "HR",
    "executive/ sr. executive -it":     "System Administrator",
}

# Flat list of every distinct skill across all professions (for general extraction)
ALL_SKILLS = sorted(set(
    skill
    for skills in PROFESSION_SKILLS.values()
    for skill in skills
))


def map_label(raw_title: str) -> str:
    """
    Convert a raw job_position_name string to a canonical profession label.

    Args:
        raw_title: String from the dataset's job_position_name column.

    Returns:
        Canonical profession label string, or 'Other' if unmapped.
    """
    if not isinstance(raw_title, str):
        return "Other"
    key = raw_title.strip().lower()
    return LABEL_MAP.get(key, "Other")


def extract_skills_from_text(text: str, skill_list: list = None) -> list:
    """
    Extract skills present in resume text using case-insensitive keyword matching.

    Args:
        text:       Raw or preprocessed resume text.
        skill_list: Which skills to search for. Defaults to ALL_SKILLS.

    Returns:
        Sorted list of matched skill strings.
    """
    if skill_list is None:
        skill_list = ALL_SKILLS

    text_lower = text.lower()
    found = []

    for skill in skill_list:
        if skill.lower() in text_lower:
            found.append(skill)

    return sorted(set(found))


def get_required_skills(profession: str) -> list:
    """
    Return the required skill list for a given profession.

    Args:
        profession: Canonical profession label.

    Returns:
        List of skill strings, or empty list if profession not found.
    """
    return PROFESSION_SKILLS.get(profession, [])
