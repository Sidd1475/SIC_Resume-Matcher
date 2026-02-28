"""
skill_extractor.py
------------------
Central module containing:
  1. PROFESSION_SKILLS  — industry-standard skill requirements per profession
  2. SKILL_ALIASES      — multi-phrase aliases per skill (fixes NLP ≠ 'Natural Language Processing')
  3. SKILL_INFERENCE    — skills implied by other skills (Machine Learning → Statistics)
  4. LABEL_MAP          — maps raw dataset job titles → canonical profession names
  5. extract_skills_from_text() — semantic skill extraction using aliases + inference
  6. get_required_skills()      — returns required skills list for a profession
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
# SKILL ALIASES
# Maps each canonical skill name → list of all acceptable alternate phrasings.
# The extractor matches ANY alias → credits the canonical skill.
# This fixes: "Natural Language Processing" in resume → NLP detected ✓
# ─────────────────────────────────────────────────────────────────────────────
SKILL_ALIASES: dict[str, list[str]] = {
    # Data Science / ML
    "NLP":                    ["nlp", "natural language processing", "text mining",
                                "text analytics", "computational linguistics"],
    "Machine Learning":       ["machine learning", "ml ", "ml,", "ml\n", "supervised learning",
                                "unsupervised learning", "classification", "regression model",
                                "ml algorithms", "predictive modeling", "predictive modelling"],
    "Deep Learning":          ["deep learning", "neural network", "neural networks",
                                "cnn", "rnn", "lstm", "transformer", "bert"],
    "Statistics":             ["statistics", "statistical analysis", "statistical modeling",
                                "probability", "hypothesis testing", "bayesian",
                                "regression analysis", "anova", "descriptive statistics",
                                "inferential statistics", "stochastic"],
    "Feature Engineering":    ["feature engineering", "feature selection", "feature extraction",
                                "dimensionality reduction", "pca", "feature importance"],
    "Data Visualization":     ["data visualization", "data visualisation", "visualization",
                                "matplotlib", "seaborn", "plotly", "ggplot", "charts", "dashboards"],
    "Scikit-learn":           ["scikit-learn", "scikit learn", "sklearn"],
    "TensorFlow":             ["tensorflow", "tensor flow", "tf ", "tf."],
    "PyTorch":                ["pytorch", "torch"],
    "Pandas":                 ["pandas", "dataframe", "data frame", "data wrangling"],
    "NumPy":                  ["numpy", "num py", "numerical python"],
    "EDA":                    ["eda", "exploratory data analysis", "data exploration",
                                "data analysis", "data profiling"],
    "SQL":                    ["sql", "mysql", "postgresql", "postgres", "sqlite",
                                "oracle sql", "t-sql", "structured query language"],
    "Python":                 ["python", "python3", "python 3", "py "],

    # Software Engineering
    "REST API":               ["rest api", "restful", "rest services", "api development",
                                "web services", "api integration", "http api", "json api",
                                "built rest", "developed api"],
    "System Design":          ["system design", "software architecture", "distributed systems",
                                "high level design", "hld", "low level design", "lld",
                                "microservices architecture", "scalable systems"],
    "OOP":                    ["oop", "object oriented", "object-oriented", "classes and objects",
                                "encapsulation", "inheritance", "polymorphism"],
    "DSA":                    ["dsa", "data structures", "algorithms", "data structures and algorithms",
                                "leetcode", "competitive programming"],
    "Git":                    ["git", "github", "gitlab", "version control", "source control"],
    "Debugging":              ["debugging", "troubleshooting", "bug fixing", "unit testing",
                                "test driven", "tdd"],
    "Databases":              ["database", "databases", "db", "rdbms", "nosql"],
    "Unit Testing":           ["unit testing", "pytest", "unittest", "test driven", "tdd",
                                "integration testing", "testing"],

    # DevOps
    "CI/CD":                  ["ci/cd", "ci cd", "continuous integration", "continuous deployment",
                                "continuous delivery", "pipeline", "jenkins", "github actions",
                                "gitlab ci", "circleci"],
    "Docker":                 ["docker", "containerization", "containerisation", "containers"],
    "Kubernetes":             ["kubernetes", "k8s", "container orchestration"],
    "Terraform":              ["terraform", "infrastructure as code", "iac"],
    "AWS":                    ["aws", "amazon web services", "ec2", "s3 ", "lambda",
                                "cloudformation", "rds"],
    "Azure":                  ["azure", "microsoft azure", "azure devops"],
    "GCP":                    ["gcp", "google cloud", "bigquery", "google cloud platform"],
    "Cloud":                  ["cloud", "cloud computing", "aws", "azure", "gcp"],
    "Linux":                  ["linux", "ubuntu", "centos", "bash", "shell", "unix"],
    "Monitoring Tools":       ["monitoring", "prometheus", "grafana", "datadog", "nagios",
                                "elk stack", "splunk", "newrelic"],
    "GitHub Actions":         ["github actions", "github ci", "ci/cd", "actions workflow"],
    "MLOps":                  ["mlops", "ml ops", "model deployment", "model monitoring",
                                "ml pipeline", "airflow", "kubeflow", "mlflow"],
    "Model Deployment":       ["model deployment", "deploy model", "serving", "flask api",
                                "fastapi", "mlops", "bentoml", "torchserve"],

    # Web Dev
    "HTML":                   ["html", "html5"],
    "CSS":                    ["css", "css3", "sass", "scss", "tailwind", "bootstrap"],
    "JavaScript":             ["javascript", "js ", "js,", "es6", "typescript"],
    "React":                  ["react", "reactjs", "react.js", "react js"],
    "Node.js":                ["node.js", "nodejs", "node js", "express"],
    "Angular":                ["angular", "angularjs"],
    "Django":                 ["django"],
    "Flask":                  ["flask"],
    "MongoDB":                ["mongodb", "mongo", "nosql database"],
    "MySQL":                  ["mysql", "sql server", "mariadb"],

    # iOS
    "Swift":                  ["swift", "swift programming"],
    "SwiftUI":                ["swiftui", "swift ui"],
    "UIKit":                  ["uikit", "ui kit"],
    "Xcode":                  ["xcode", "x code"],
    "Objective-C":            ["objective-c", "objective c", "objc"],
    "Core Data":              ["core data", "coredata"],
    "App Store":              ["app store", "appstore", "ios deployment", "testflight"],

    # Java
    "Spring Boot":            ["spring boot", "springboot", "spring framework"],
    "Java":                   ["java", "java8", "java 8", "java 11"],
    "Maven":                  ["maven", "gradle"],
    "Hibernate":              ["hibernate", "jpa", "java persistence"],
    "Microservices":          ["microservices", "micro services", "service mesh"],
    "JUnit":                  ["junit", "mockito", "java testing"],

    # DB Admin
    "PostgreSQL":             ["postgresql", "postgres"],
    "Oracle":                 ["oracle", "oracle db", "pl/sql"],
    "Database Design":        ["database design", "schema design", "erd", "normalization"],
    "Performance Tuning":     ["performance tuning", "query optimization", "indexing",
                                "query optimisation"],
    "Backup & Recovery":      ["backup", "recovery", "disaster recovery", "replication"],

    # Engineering
    "CAD":                    ["cad", "computer aided design", "autocad", "solidworks",
                                "catia", "inventor"],
    "AutoCAD":                ["autocad", "auto cad"],
    "SolidWorks":             ["solidworks", "solid works"],
    "FEA":                    ["fea", "finite element", "ansys", "abaqus"],
    "GD&T":                   ["gd&t", "geometric dimensioning", "tolerancing"],
    "STAAD Pro":              ["staad", "staad pro", "structural software"],
    "Project Management":     ["project management", "pmp", "agile", "scrum", "kanban",
                                "jira", "confluence"],

    # HR
    "Recruitment":            ["recruitment", "recruiting", "talent acquisition", "sourcing",
                                "headhunting", "hiring"],
    "Talent Acquisition":     ["talent acquisition", "recruitment", "hiring", "sourcing"],
    "Interviewing":           ["interviewing", "interview", "candidate assessment",
                                "screening"],
    "Employee Relations":     ["employee relations", "employee engagement", "hr management",
                                "workforce management"],
    "HR Policies":            ["hr policies", "human resource policy", "hr compliance",
                                "labor law", "labour law", "employment law"],
    "Onboarding":             ["onboarding", "induction", "new hire"],
    "ATS Systems":            ["ats", "applicant tracking", "workday", "greenhouse",
                                "lever", "bamboohr"],
    "Payroll":                ["payroll", "compensation", "salary processing"],
    "Communication":          ["communication", "stakeholder management", "presentation"],

    # ML Algorithms (alias for ML-adjacent terms)
    "ML Algorithms":          ["ml algorithms", "machine learning algorithms", "classification",
                                "clustering", "random forest", "xgboost", "gradient boosting",
                                "svm", "support vector", "naive bayes", "k-means"],

    # General tech
    "Networking":             ["networking", "network", "tcp/ip", "osi model", "lan", "wan"],
    "Cisco":                  ["cisco", "ccna", "ccnp"],
    "Routing":                ["routing", "ospf", "bgp", "eigrp"],
    "Switching":              ["switching", "vlan", "stp", "switch"],
    "Firewalls":              ["firewall", "firewalls", "palo alto", "fortinet", "iptables"],
    "VPN":                    ["vpn", "virtual private network", "ipsec", "ssl vpn"],
    "DNS":                    ["dns", "domain name", "bind"],
    "DHCP":                   ["dhcp", "ip addressing", "ip management"],
    "Network Security":       ["network security", "cybersecurity", "intrusion detection",
                                "ids", "ips", "penetration testing"],
    "Active Directory":       ["active directory", "ldap", "ad ", "group policy"],
    "Windows Server":         ["windows server", "iis", "active directory"],
    "Shell Scripting":        ["shell scripting", "bash scripting", "powershell",
                                "bash script", "shell script"],
    "Virtualization":         ["virtualization", "virtualisation", "vmware", "hyper-v",
                                "virtualbox", "kvm"],
    "Security":               ["security", "cybersecurity", "infosec", "ssl", "tls",
                                "encryption", "oauth"],
    "Backup":                 ["backup", "bacula", "veeam", "rsync"],
    "Troubleshooting":        ["troubleshooting", "problem solving", "root cause analysis",
                                "incident response"],
    "Scripting":              ["scripting", "bash", "python script", "automation script",
                                "shell script", "powershell"],

    # Civil / Mechanical
    "Structural Analysis":    ["structural analysis", "structural engineering",
                                "structural design", "steel design"],
    "Surveying":              ["surveying", "land survey", "gps survey", "total station"],
    "Concrete Design":        ["concrete design", "rcc", "reinforced concrete", "beam design"],
    "Construction Management":["construction management", "site management", "construction"],
    "Quality Control":        ["quality control", "qc", "quality assurance", "qa"],
    "Thermodynamics":         ["thermodynamics", "heat transfer", "thermal analysis"],
    "Fluid Mechanics":        ["fluid mechanics", "fluid dynamics", "cfd"],
    "Manufacturing":          ["manufacturing", "production", "cnc", "machining", "fabrication"],
    "Material Science":       ["material science", "materials engineering", "metallurgy"],

    # Misc
    "Computer Vision":        ["computer vision", "cv ", "image processing", "object detection",
                                "opencv", "yolo", "image recognition"],
    "Reporting":              ["reporting", "report", "dashboard", "analytics report"],
    "Data Cleaning":          ["data cleaning", "data cleansing", "data preprocessing",
                                "missing values", "data quality"],
    "Excel":                  ["excel", "ms excel", "spreadsheet", "pivot table", "vlookup"],
    "Power BI":               ["power bi", "powerbi"],
    "Tableau":                ["tableau"],
}

# ─────────────────────────────────────────────────────────────────────────────
# SKILL INFERENCE
# If a person mentions skill A, they almost certainly have skill B too.
# Used to credit implied skills without requiring exact keyword match.
# Example: "Machine Learning" mentioned → "Statistics" and "Python" implied.
# ─────────────────────────────────────────────────────────────────────────────
SKILL_INFERENCE: dict[str, list[str]] = {
    "Machine Learning":    ["Statistics", "Python", "NumPy", "Pandas"],
    "Deep Learning":       ["Machine Learning", "Statistics", "Python", "NumPy"],
    "NLP":                 ["Machine Learning", "Python", "Statistics", "Text Mining"],
    "TensorFlow":          ["Deep Learning", "Python", "Machine Learning"],
    "PyTorch":             ["Deep Learning", "Python", "Machine Learning"],
    "Scikit-learn":        ["Machine Learning", "Python", "Statistics"],
    "Computer Vision":     ["Deep Learning", "Python", "Machine Learning"],
    "MLOps":               ["Docker", "CI/CD", "Machine Learning", "Model Deployment"],
    "Spring Boot":         ["Java", "REST API", "OOP"],
    "Django":              ["Python", "REST API", "OOP"],
    "Flask":               ["Python", "REST API"],
    "React":               ["JavaScript", "HTML", "CSS"],
    "Angular":             ["JavaScript", "HTML", "CSS", "TypeScript"],
    "Node.js":             ["JavaScript", "REST API"],
    "Kubernetes":          ["Docker", "Linux"],
    "Docker":              ["Linux"],
    "CI/CD":               ["Git"],
    "Microservices":       ["REST API", "Docker"],
    "Data Visualization":  ["Python", "Pandas"],
    "Feature Engineering": ["Machine Learning", "Python", "Pandas", "Statistics"],
    "EDA":                 ["Python", "Pandas", "Statistics", "Data Visualization"],
    "SQL":                 ["Databases"],
    "PostgreSQL":          ["SQL", "Database Design"],
    "MySQL":               ["SQL"],
    "Oracle":              ["SQL"],
    "Swift":               ["Xcode", "OOP"],
    "SwiftUI":             ["Swift"],
    "AWS":                 ["Cloud", "Linux"],
    "Azure":               ["Cloud"],
    "GCP":                 ["Cloud"],
    "AutoCAD":             ["CAD"],
    "SolidWorks":          ["CAD"],
    "FEA":                 ["CAD"],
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
    Extract skills from resume text using:
      1. Alias matching — any known alternate phrase for a skill counts
         (e.g. "Natural Language Processing" → NLP credited ✓)
      2. Inference — skills strongly implied by other detected skills
         (e.g. "Machine Learning" → Statistics, NumPy, Pandas inferred ✓)

    Args:
        text:       Raw resume text (any case).
        skill_list: Which canonical skills to search for. Defaults to ALL_SKILLS.

    Returns:
        Sorted list of matched canonical skill strings.
    """
    if skill_list is None:
        skill_list = ALL_SKILLS

    text_lower = text.lower()
    found = set()

    # ── Pass 1: Alias-based matching ─────────────────────────────────────────
    for skill in skill_list:
        # Check canonical skill name directly
        if skill.lower() in text_lower:
            found.add(skill)
            continue

        # Check every known alias for this skill
        aliases = SKILL_ALIASES.get(skill, [])
        for alias in aliases:
            if alias.lower() in text_lower:
                found.add(skill)
                break  # one alias hit is enough

    # ── Pass 2: Inference — skills implied by what was found ─────────────────
    # Iterate until stable (handles transitive inference: TensorFlow→DeepLearning→Statistics)
    for _ in range(3):  # max 3 inference hops
        inferred = set()
        for detected_skill in found:
            implied = SKILL_INFERENCE.get(detected_skill, [])
            for imp_skill in implied:
                if imp_skill in skill_list and imp_skill not in found:
                    inferred.add(imp_skill)
        if not inferred:
            break
        found.update(inferred)

    return sorted(found)


def get_required_skills(profession: str) -> list:
    """
    Return the required skill list for a given profession.

    Args:
        profession: Canonical profession label.

    Returns:
        List of skill strings, or empty list if profession not found.
    """
    return PROFESSION_SKILLS.get(profession, [])
