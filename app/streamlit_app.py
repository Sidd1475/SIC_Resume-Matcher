import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.pdf_parser import extract_text_from_uploaded_file
from src.skill_extractor import PROFESSION_SKILLS, get_required_skills
from src.matcher import calculate_match
from src.recommender import recommend_all_missing_skills

# PAGE CONFIG
st.set_page_config(page_title="AI Resume Matcher", page_icon="🎯",
                   layout="wide", initial_sidebar_state="expanded")

# CSS
st.markdown("""
<style>
.block-container{padding-top:1.5rem}
.main-title{font-size:2.4rem;font-weight:800;color:#0f172a;letter-spacing:-0.5px}
.subtitle{font-size:1.05rem;color:#64748b;margin-bottom:1.8rem}
.step-card{background:#f8fafc;border:1px solid #e2e8f0;border-radius:12px;padding:1.2rem 1.4rem;margin-bottom:1rem}
.step-num{background:#6366f1;color:white;border-radius:50%;width:28px;height:28px;display:inline-flex;align-items:center;justify-content:center;font-weight:700;font-size:.85rem;margin-right:8px}
.step-title{font-size:1.05rem;font-weight:700;color:#1e293b}
.section-hdr{font-size:1.15rem;font-weight:700;color:#1e293b;border-left:4px solid #6366f1;padding-left:.6rem;margin:1.4rem 0 .8rem 0}
.tag-matched{display:inline-block;background:#dcfce7;color:#14532d;border-radius:999px;padding:4px 14px;margin:4px;font-size:.82rem;font-weight:600;border:1px solid #bbf7d0}
.tag-missing{display:inline-block;background:#fee2e2;color:#7f1d1d;border-radius:999px;padding:4px 14px;margin:4px;font-size:.82rem;font-weight:600;border:1px solid #fecaca}
.score-strong{color:#16a34a}.score-moderate{color:#d97706}.score-weak{color:#dc2626}
.course-card{background:#f0f9ff;border-left:4px solid #0284c7;border-radius:8px;padding:.8rem 1rem;margin:.4rem 0;line-height:1.6}
.course-card a{color:#0369a1;text-decoration:none;font-weight:600}
.course-meta{color:#475569;font-size:.8rem;margin-top:3px}
.prof-badge{display:inline-block;background:linear-gradient(135deg,#6366f1,#8b5cf6);color:white;border-radius:8px;padding:.4rem 1.1rem;font-weight:700;font-size:1rem}
.info-box{background:#eff6ff;border:1px solid #bfdbfe;border-radius:10px;padding:1rem 1.2rem;margin:.8rem 0;color:#1e40af;font-size:.92rem}
</style>
""", unsafe_allow_html=True)

# SIDEBAR
with st.sidebar:
    st.header("Settings")
    top_n = st.slider("Courses per missing skill", 1, 5, 2)
    show_raw = st.checkbox("Show extracted PDF text", value=False)
    st.markdown("---")
    st.markdown("### How It Works")
    st.markdown("1. **Select** your target profession\n2. **Upload** your resume PDF\n3. Skills are **matched** against requirements\n4. **Missing skills** identified\n5. **Courses recommended** for each gap")
    st.markdown("---")
    st.markdown("### Supported Professions")
    for p in sorted(PROFESSION_SKILLS.keys()):
        st.markdown(f"- **{p}** ({len(PROFESSION_SKILLS[p])} skills)")
    st.markdown("---")
    st.caption("Built with Streamlit · pdfplumber · Plotly")

# HEADER
st.markdown('<div class="main-title">🎯 AI Resume Matcher</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Select your target profession, upload your resume, and get an instant skill gap analysis with course recommendations.</div>', unsafe_allow_html=True)
st.markdown("---")

# STEP 1 — PROFESSION
st.markdown('<div class="step-card"><span class="step-num">1</span><span class="step-title">Select Your Target Profession</span></div>', unsafe_allow_html=True)

profession_list = sorted(PROFESSION_SKILLS.keys())
selected = st.selectbox("Profession", options=["— Choose a profession —"] + profession_list, index=0, label_visibility="collapsed")

if selected != "— Choose a profession —":
    req = get_required_skills(selected)
    st.markdown(f'<div class="info-box">📋 <b>{selected}</b> requires <b>{len(req)} skills</b>: {", ".join(req)}</div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# STEP 2 — UPLOAD
st.markdown('<div class="step-card"><span class="step-num">2</span><span class="step-title">Upload Your Resume (PDF)</span></div>', unsafe_allow_html=True)
uploaded = st.file_uploader("Resume", type=["pdf"], label_visibility="collapsed",
                             help="Text-based PDFs only. Scanned PDFs may give incomplete results.")

# GATE
if selected == "— Choose a profession —" and uploaded is None:
    st.markdown("---")
    st.info("👆 Complete both steps above to start your skill gap analysis.")
    overview = pd.DataFrame({
        "Profession": list(PROFESSION_SKILLS.keys()),
        "Skills Required": [len(v) for v in PROFESSION_SKILLS.values()],
        "Key Skills (Sample)": [", ".join(v[:4]) + "..." for v in PROFESSION_SKILLS.values()],
    }).sort_values("Profession").reset_index(drop=True)
    st.dataframe(overview, use_container_width=True, hide_index=True)
    st.stop()
elif selected == "— Choose a profession —":
    st.warning("⬆️ Please select a profession first.")
    st.stop()
elif uploaded is None:
    st.warning("⬆️ Please upload your resume PDF.")
    st.stop()

# ANALYSIS
st.markdown("---")

with st.spinner("Extracting text from your resume..."):
    try:
        resume_text = extract_text_from_uploaded_file(uploaded)
    except Exception as exc:
        st.error(f"Could not read PDF: {exc}")
        st.stop()

if len(resume_text.strip()) < 50:
    st.warning("Very little text extracted. Please use a text-selectable PDF.")

if show_raw:
    with st.expander("Raw extracted text"):
        st.text_area("", resume_text, height=200, disabled=True)

with st.spinner("Analysing your skills..."):
    match_data = calculate_match(resume_text, selected)
    recommendations = recommend_all_missing_skills(match_data["missing_skills"], top_n=top_n)

score         = match_data["match_score"]
matched_count = len(match_data["matched_skills"])
missing_count = len(match_data["missing_skills"])
total_count   = len(match_data["required_skills"])

# RESULTS HEADER
st.markdown(f'<div class="section-hdr">Results for <span style="color:#6366f1">{selected}</span></div>', unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown("**🎯 Target Profession**")
    st.markdown(f'<div class="prof-badge">{selected}</div>', unsafe_allow_html=True)
with c2:
    st.metric("📋 Required Skills", total_count)
with c3:
    st.metric("✅ Skills You Have", matched_count)
with c4:
    st.metric("❌ Skills Missing", missing_count)

st.markdown("<br>", unsafe_allow_html=True)

# SCORE
st.markdown('<div class="section-hdr">🏆 Skill Match Score</div>', unsafe_allow_html=True)
if score >= 75:
    cls, lbl, advice = "score-strong", "Strong Match 🟢", "Great profile! Focus on the missing skills to become fully job-ready."
elif score >= 50:
    cls, lbl, advice = "score-moderate", "Moderate Match 🟡", "Good foundation. Upskill in the missing areas to stand out."
else:
    cls, lbl, advice = "score-weak", "Needs Improvement 🔴", "Several key skills are missing. Use the courses below to build them up."

st.markdown(f'<h2 class="{cls}" style="margin:0;">{score:.1f}%</h2>'
            f'<p style="color:#64748b;margin-top:4px;"><b>{lbl}</b> — {matched_count} of {total_count} required skills found.<br><i>{advice}</i></p>',
            unsafe_allow_html=True)
st.progress(int(score))
st.markdown("<br>", unsafe_allow_html=True)

# SKILL TAGS
col_l, col_r = st.columns(2)
with col_l:
    st.markdown('<div class="section-hdr">✅ Skills You Have</div>', unsafe_allow_html=True)
    if match_data["matched_skills"]:
        st.markdown("".join(f'<span class="tag-matched">{s}</span>' for s in match_data["matched_skills"]), unsafe_allow_html=True)
    else:
        st.info("None of the required skills were detected in your resume.")

with col_r:
    st.markdown('<div class="section-hdr">❌ Skills You Need to Learn</div>', unsafe_allow_html=True)
    if match_data["missing_skills"]:
        st.markdown("".join(f'<span class="tag-missing">{s}</span>' for s in match_data["missing_skills"]), unsafe_allow_html=True)
    else:
        st.success("🎉 You have all required skills for this role!")

st.markdown("<br>", unsafe_allow_html=True)

# CHARTS
st.markdown('<div class="section-hdr">📈 Visual Breakdown</div>', unsafe_allow_html=True)
v1, v2 = st.columns(2)

with v1:
    pie_df = pd.DataFrame({"Status": ["Have ✅", "Missing ❌"], "Count": [matched_count, missing_count]})
    fig_pie = px.pie(pie_df, values="Count", names="Status",
                     title=f"Skill Coverage — {selected}",
                     color="Status", color_discrete_map={"Have ✅": "#22c55e", "Missing ❌": "#ef4444"},
                     hole=0.45)
    fig_pie.update_layout(margin=dict(t=45, b=5, l=5, r=5), legend_orientation="h")
    st.plotly_chart(fig_pie, use_container_width=True)

with v2:
    required = match_data["required_skills"]
    matched_set = set(match_data["matched_skills"])
    bar_df = pd.DataFrame({
        "Skill": required,
        "Status": ["✅ Have" if s in matched_set else "❌ Need" for s in required],
        "Value": [1] * len(required),
    })
    fig_bar = px.bar(bar_df, y="Skill", x="Value", color="Status", orientation="h",
                     title=f"Required Skills Checklist",
                     color_discrete_map={"✅ Have": "#22c55e", "❌ Need": "#ef4444"})
    fig_bar.update_layout(margin=dict(t=45,b=5,l=5,r=5),
                          xaxis=dict(showticklabels=False, title=""),
                          yaxis=dict(title="", categoryorder="total ascending"))
    st.plotly_chart(fig_bar, use_container_width=True)

fig_gauge = go.Figure(go.Indicator(
    mode="gauge+number+delta",
    value=score,
    delta={"reference": 75, "suffix": "%", "valueformat": ".1f"},
    title={"text": "Match Score vs 75% Target", "font": {"size": 14}},
    gauge={
        "axis": {"range": [0, 100]},
        "bar": {"color": "#6366f1"},
        "steps": [{"range": [0, 50], "color": "#fee2e2"},
                  {"range": [50, 75], "color": "#fef3c7"},
                  {"range": [75, 100], "color": "#dcfce7"}],
        "threshold": {"line": {"color": "#16a34a", "width": 3}, "thickness": 0.8, "value": 75},
    },
    number={"suffix": "%", "valueformat": ".1f"},
))
fig_gauge.update_layout(height=280, margin=dict(t=40, b=10, l=20, r=20))
st.plotly_chart(fig_gauge, use_container_width=True)

# COURSE RECOMMENDATIONS
st.markdown('<div class="section-hdr">📚 Recommended Courses for Missing Skills</div>', unsafe_allow_html=True)

if not match_data["missing_skills"]:
    st.success(f"🌟 You already have all required skills for **{selected}**!")
else:
    has_courses = any(courses for courses in recommendations.values())
    if not has_courses:
        st.info("No matching Udemy courses found in the dataset for your missing skills.")
    else:
        st.markdown(f"Top courses to bridge your skill gaps for **{selected}**:")
        for skill, courses in recommendations.items():
            if not courses:
                continue
            st.markdown(f"##### 🔧 {skill}")
            for c in courses:
                price = f"Rs.{int(c['price'])}" if c.get("price") and c["price"] > 0 else "Free"
                revs  = f"{int(c.get('num_reviews', 0)):,} reviews"
                level = c.get("level", "All Levels")
                title = c.get("course_title", "Unknown")
                url   = c.get("url", "#")
                subj  = c.get("subject", "")
                st.markdown(
                    f'<div class="course-card">'
                    f'<a href="{url}" target="_blank">🎓 {title}</a>'
                    f'<div class="course-meta">📂 {subj} &nbsp;|&nbsp; 🎯 {level} &nbsp;|&nbsp; ⭐ {revs} &nbsp;|&nbsp; 💰 {price}</div>'
                    f'</div>', unsafe_allow_html=True)
            st.markdown("")

# ROADMAP
if match_data["missing_skills"]:
    st.markdown('<div class="section-hdr">🗺️ Your Learning Roadmap</div>', unsafe_allow_html=True)
    st.markdown(f"To become fully job-ready as a **{selected}**, acquire these **{missing_count} skill(s)**:")
    for i, skill in enumerate(match_data["missing_skills"], 1):
        n = len(recommendations.get(skill, []))
        note = f"({n} course{'s' if n!=1 else ''} available)" if n else "(no courses found)"
        st.markdown(f"&nbsp;&nbsp;**{i}.** {skill} {note}")

# DOWNLOAD
st.markdown("---")
st.markdown('<div class="section-hdr">⬇️ Download Your Report</div>', unsafe_allow_html=True)

lines = [
    "="*60,
    "   AI RESUME MATCHER — SKILL GAP ANALYSIS REPORT",
    "="*60,
    f"Target Profession    : {selected}",
    f"Total Skills Required: {total_count}",
    f"Skills You Have      : {matched_count}",
    f"Skills Missing       : {missing_count}",
    f"Match Score          : {score:.1f}%",
    "",
    "-"*60,
    "SKILLS YOU HAVE:",
    "  " + (", ".join(match_data["matched_skills"]) or "None detected"),
    "",
    "SKILLS YOU NEED:",
    "  " + (", ".join(match_data["missing_skills"]) or "None — great job!"),
    "",
    "-"*60,
    "COURSE RECOMMENDATIONS:",
]
for skill, courses in recommendations.items():
    lines.append(f"\n  [{skill}]")
    for c in courses:
        lines.append(f"    * {c.get('course_title','')}  ->  {c.get('url','')}")
lines += ["", "="*60]

st.download_button(
    label="📥 Download Report (.txt)",
    data="\n".join(lines),
    file_name=f"skill_gap_{selected.replace(' ','_')}.txt",
    mime="text/plain",
)