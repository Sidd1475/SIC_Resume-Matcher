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
│   ├── skill_extractor.py       ← Skill dictionary + keyword extraction
│   ├── matcher.py               ← Match score calculation
│   ├── recommender.py           ← Udemy course recommendation engine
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
Skill Keyword Extraction
    ↓ matcher.py
Match Score = (Matched / Required) × 100
    ↓
Missing Skill Identification
    ↓ recommender.py
Udemy Course Recommendation (by num_reviews)
    ↓ streamlit_app.py
Dashboard Display
```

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

---

## 🗂️ Supported Professions (16 Classes)

| Profession | Key Skills Required |
|---|---|
| Data Scientist | Python, ML, TensorFlow, NLP, Statistics |
| Data Analyst | SQL, Excel, Power BI, Tableau, EDA |
| Software Engineer | Java, C++, DSA, OOP, System Design |
| Full Stack Developer | React, Node.js, Django, MongoDB, PostgreSQL |
| Machine Learning Engineer | PyTorch, MLOps, Docker, AWS, Model Deployment |
| AI Engineer | Computer Vision, NLP, Deep Learning, Cloud |
| DevOps Engineer | Kubernetes, CI/CD, Terraform, Linux, AWS |
| iOS Developer | Swift, SwiftUI, Xcode, Core Data, UIKit |
| Database Administrator | SQL, MySQL, Oracle, Performance Tuning |
| System Administrator | Linux, Active Directory, Networking, Virtualisation |
| Network Engineer | Cisco, Routing, Firewalls, VPN, TCP/IP |
| Mechanical Engineer | AutoCAD, SolidWorks, Thermodynamics, FEA |
| Civil Engineer | STAAD Pro, Structural Analysis, AutoCAD |
| HR | Recruitment, Onboarding, ATS Systems, Payroll |
| Marketing | SEO, Google Analytics, Brand Management |
| Business | Financial Analysis, Audit, Reporting |

---

## 🔬 Model Details

| Component | Choice | Reason |
|---|---|---|
| Vectoriser | TF-IDF (max_features=5000) | Interpretable, no GPU needed, fast |
| N-grams | (1, 2) — unigrams + bigrams | Captures phrases like "machine learning" |
| TF weight | sublinear_tf=True | Dampens very high-frequency noise terms |
| Classifier | Logistic Regression | Probabilistic, fast, excellent multi-class |
| Solver | lbfgs | Efficient for moderate feature dimensions |
| Pipeline | sklearn.pipeline.Pipeline | Prevents data leakage between train/test |

---

## 📓 Notebooks Guide

| Notebook | What it covers |
|---|---|
| `00_preprocessing.ipynb` | Step-by-step NLP pipeline with before/after comparison on real data |
| `01_eda.ipynb` | Class distribution, word counts, word clouds, TF-IDF features, skill frequency, imbalance analysis |
| `02_model_training.ipynb` | Pipeline construction, accuracy/precision/recall/F1, confusion matrix, 5-fold CV, feature importance, model saving |

---

## ⚠️ Important Notes

- **No BERT** — TF-IDF only, as required.
- **Modular design** — each `src/` file has a single responsibility.
- **Offline-compatible** — preprocessing works without NLTK (built-in fallback).
- **Real dataset quirks** — skills are stored as stringified lists; the parser handles this.
- **Udemy dataset scope** — 4 subjects only; recommender uses keyword-to-title matching with tech fallbacks.
