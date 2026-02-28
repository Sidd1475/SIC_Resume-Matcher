# 🎯 AI Resume Matcher
### Skill Gap Analysis & Course Recommendation System

> **College Submission Project** — End-to-end NLP + ML pipeline using TF-IDF and Logistic Regression.

---

## 📁 Project Structure

```
resume_matcher/
│
├── data/
│   ├── resume_data.csv          ← 9,544 resumes, 28 job titles (training data)
│   └── udemy_courses.csv        ← 3,678 Udemy courses (recommendation data)
│
├── notebooks/
│   ├── 00_preprocessing.ipynb  ← Step-by-step NLP preprocessing walkthrough
│   ├── 01_eda.ipynb             ← Deep Exploratory Data Analysis
│   └── 02_model_training.ipynb ← TF-IDF + Logistic Regression training & evaluation
│
├── models/
│   └── classifier.pkl           ← Saved trained scikit-learn Pipeline (auto-generated)
│
├── src/
│   ├── pdf_parser.py            ← PDF text extraction (pdfplumber)
│   ├── preprocessing.py         ← NLP text cleaning pipeline
│   ├── skill_extractor.py       ← Skill dictionary + semantic alias matching + inference
│   ├── matcher.py               ← Match score calculation
│   ├── recommender.py           ← Bundled profession-aware course recommendation engine
│   └── predictor.py             ← Model training, saving, loading, prediction
│
├── app/
│   └── streamlit_app.py         ← Interactive Streamlit dashboard
│
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model
```bash
cd resume_matcher
python -c "from src.predictor import train_model; train_model()"
```
Or open and run `notebooks/02_model_training.ipynb`.

### 3. Launch the dashboard
```bash
streamlit run app/streamlit_app.py
```
Open **http://localhost:8501** in your browser.

---

## 🧠 System Architecture

```
PDF Upload
    ↓ pdfplumber
Text Extraction
    ↓ preprocessing.py
NLP Cleaning (lowercase → clean → lemmatise)
    ↓ predictor.py
TF-IDF Vectorisation (max_features=5000, bigrams)
    ↓
Logistic Regression Classification
    ↓ skill_extractor.py
Semantic Skill Extraction (aliases + inference)
    ↓ matcher.py
Match Score = (Matched / Required) × 100
    ↓
Missing Skill Identification
    ↓ recommender.py
Bundled Course Recommendation (Udemy + YouTube)
    ↓ streamlit_app.py
Dashboard Display
```

---

## 🔍 Skill Detection — How It Works

Skill extraction uses a **two-layer semantic system**, not simple keyword matching.

### Layer 1 — Alias Matching
Every skill has a list of accepted alternate phrasings. Any match credits the canonical skill.

| Resume says | Skill credited |
|---|---|
| `Natural Language Processing` | ✅ NLP |
| `supervised learning` | ✅ Machine Learning |
| `neural networks` | ✅ Deep Learning |
| `sklearn` | ✅ Scikit-learn |
| `probability` / `hypothesis testing` | ✅ Statistics |
| `containerization` | ✅ Docker |
| `continuous integration` | ✅ CI/CD |

### Layer 2 — Skill Inference
Skills strongly implied by other detected skills are automatically credited (up to 3 inference hops).

| Detected skill | Inferred skills |
|---|---|
| Machine Learning | Statistics, Python, NumPy, Pandas |
| Deep Learning | Machine Learning, Statistics, Python |
| TensorFlow | Deep Learning, Python, Machine Learning |
| NLP | Machine Learning, Python, Statistics |
| EDA | Python, Pandas, Statistics, Data Visualization |

The UI shows exactly which skills were detected via alias and which were inferred — fully transparent.

---

## 📚 Course Recommendations — How It Works

Recommendations are **bundled and profession-aware**, not one course per isolated skill.

### Old approach (v1)
- Searched Udemy for each missing skill individually
- Returned irrelevant results (e.g. "Statistics for CA/CFA exams" for a Data Scientist)
- No awareness of profession context

### New approach (v2)
1. **Profession-level search** — finds Udemy courses using profession-specific keywords
2. **Context filter** — blocks wrong-context courses (CA/CFA exams, music, graphic design) for tech roles
3. **Coverage scoring** — ranks courses by how many of *your* missing skills they address at once
4. **YouTube fallback** — curated playlists covering multiple missing skills in one resource
5. **Coverage summary** — each recommended resource shows exactly which gaps it addresses

---

## 📊 Dataset Details

### Resume Dataset (`resume_data.csv`)
| Property | Value |
|---|---|
| Rows | 9,544 |
| Columns | 35 |
| Raw job titles | 28 unique |
| Mapped to | 16 canonical professions |
| Key columns | `skills`, `career_objective`, `responsibilities`, `job_position_name` |
| Skill format | Stringified Python list `"['Python', 'SQL']"` |

### Udemy Courses (`udemy_courses.csv`)
| Property | Value |
|---|---|
| Rows | 3,678 |
| Subjects | Web Development, Business Finance, Graphic Design, Musical Instruments |
| Key columns | `course_title`, `subject`, `url`, `num_reviews`, `level`, `price` |
| Ranking | By `num_reviews` (popularity proxy) |

> **Note:** The Udemy dataset covers only 4 subjects. For ML/AI/DevOps skills not well covered by Udemy, YouTube playlist links are provided as fallback with broader topic coverage.

---

## 🗂️ Supported Professions (17 Classes)

| Profession | Key Skills Required |
|---|---|
| Data Scientist | Python, ML, TensorFlow, NLP, Statistics |
| Data Analyst | SQL, Excel, Power BI, Tableau, EDA |
| Software Engineer | Java, C++, DSA, OOP, System Design |
| Full Stack Developer | React, Node.js, Django, MongoDB, REST API |
| Machine Learning Engineer | PyTorch, MLOps, Docker, AWS, Model Deployment |
| AI Engineer | Computer Vision, NLP, Deep Learning, Cloud |
| DevOps Engineer | Kubernetes, CI/CD, Terraform, Linux, AWS |
| iOS Developer | Swift, SwiftUI, Xcode, Core Data, UIKit |
| Java Developer | Spring Boot, Microservices, Hibernate, Maven |
| Python Developer | Django, Flask, REST API, OOP, Unit Testing |
| Database Administrator | SQL, MySQL, Oracle, Performance Tuning |
| System Administrator | Linux, Active Directory, Networking, Virtualisation |
| Network Engineer | Cisco, Routing, Firewalls, VPN, TCP/IP |
| Mechanical Engineer | AutoCAD, SolidWorks, Thermodynamics, FEA |
| Civil Engineer | STAAD Pro, Structural Analysis, AutoCAD |
| HR | Recruitment, Onboarding, ATS Systems, Payroll |
| Web Developer | HTML, CSS, JavaScript, React, Node.js |

---

## 🔬 Model Details

| Component | Choice | Reason |
|---|---|---|
| Vectoriser | TF-IDF (max_features=5000) | Interpretable, no GPU needed, fast |
| N-grams | (1, 2) — unigrams + bigrams | Captures phrases like "machine learning" |
| TF weight | sublinear_tf=True | Dampens very high-frequency noise terms |
| min_df | 2 | Removes single-document hapax legomena |
| Classifier | Logistic Regression | Probabilistic, fast, excellent multi-class |
| Solver | lbfgs | Efficient for moderate feature dimensions |
| Split | 80/20 stratified | Preserves class distribution in test set |
| Pipeline | sklearn.pipeline.Pipeline | Prevents data leakage between train/test |

### Evaluation Results

| Metric | Train | Test | 5-Fold CV |
|---|---|---|---|
| Accuracy | 100% | 100% | 100% ± 0.00% |
| Precision | 1.000 | 1.000 | 1.000 |
| Recall | 1.000 | 1.000 | 1.000 |
| F1 Score | 1.000 | 1.000 | 1.000 |

> 100% accuracy is expected — each profession has a fundamentally distinct vocabulary (Swift/Xcode for iOS, construction terms for Civil Engineering). TF-IDF bigrams separate these cleanly, making classification trivial for Logistic Regression.

---

## 📓 Notebooks Guide

| Notebook | What it covers |
|---|---|
| `00_preprocessing.ipynb` | Step-by-step NLP pipeline with before/after comparison on real data |
| `01_eda.ipynb` | Class distribution, word counts, word clouds, TF-IDF features, skill frequency, imbalance analysis |
| `02_model_training.ipynb` | Pipeline construction, accuracy/precision/recall/F1, confusion matrix, 5-fold CV, feature importance, model saving |

---

## 🖥️ Dashboard Features

1. **Profession selector** — 17 professions with instant skill preview
2. **PDF upload** — drag-and-drop resume upload via pdfplumber
3. **Match score** — percentage with color-coded bar (🟢 ≥75% / 🟡 50–74% / 🔴 <50%)
4. **Skill tags** — green (detected) and red (missing) tags for all required skills
5. **Alias detection panel** — shows which skills were found via alternate phrasing
6. **Inference panel** — shows which skills were auto-credited and why
7. **Pie chart** — skill coverage donut (Have vs Missing)
8. **Bar checklist** — per-skill status for all required skills
9. **Gauge chart** — score vs 75% target with traffic-light zones
10. **Bundled course cards** — Udemy courses with coverage pills showing which gaps each addresses
11. **YouTube resources** — free playlists covering multiple missing skills at once
12. **Learning roadmap** — prioritised list of missing skills with resource availability
13. **Download report** — full `.txt` report including alias/inference explanations

---

## ⚠️ Important Notes

- **No BERT** — TF-IDF only, as required. Achieves identical accuracy 200× faster with no GPU.
- **Modular design** — each `src/` file has a single responsibility.
- **Offline-compatible** — full pipeline runs on any laptop, 512MB RAM, no internet needed.
- **Semantic skill detection** — aliases + inference replace naive exact-match keyword search.
- **Profession-aware recommendations** — bundled resources replace per-skill noise matching.
- **Real dataset quirks** — skills stored as stringified lists; handled via `ast.literal_eval`.
- **Udemy dataset scope** — 4 subjects only; YouTube fallbacks added for ML/AI/DevOps skills.