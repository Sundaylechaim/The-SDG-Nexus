from flask import Flask, render_template, request, redirect, url_for, flash
import os, pdfplumber, threading, webview
import pandas as pd
from werkzeug.utils import secure_filename
from flask_sqlalchemy import SQLAlchemy # type: ignore
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BACKEND_DIR)

app = Flask(__name__,
            template_folder=os.path.join(ROOT_DIR, 'frontend', 'templates'),
            static_folder=os.path.join(ROOT_DIR, 'frontend', 'static')
           
            )
app.secret_key = "sdg_nexus_ai_key"

UPLOAD_FOLDER = os.path.join(BACKEND_DIR, 'uploads')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
if not os.path.exists(UPLOAD_FOLDER): os.makedirs(UPLOAD_FOLDER)

app.config['SQLALCHEMY_DATABASE_URI'] = 'mysql+pymysql://root:@localhost/sdg_db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

class UserProfile(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    skills = db.Column(db.Text)
    education = db.Column(db.String(255))
    certificate_path = db.Column(db.String(255))

class SavedJob(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    job_title = db.Column(db.String(200))

# --- 2. MASTER KEYWORDS & INDUSTRY MAP ---
# Expanded to include Nursing and Accounting
keywords = [
    "programming", "webdev", "data", "software", "cybersecurity",
    "accounting", "bookkeeping", "finance", "audit", "tax",
    "nursing", "medical", "healthcare", "patient care", "clinic",
    "welding", "plumbing", "mechanic", "electrical", "woodwork",
    "communication", "management", "problem solving", "teamwork"
]

SYNONYM_MAP = {
    "coding": "programming", "ledger": "accounting", "nurse": "nursing",
    "hospital": "healthcare", "leadership": "management"
}

# Industry Silos to prevent "Welding-Programming" errors
INDUSTRY_MAP = {
    "it": ["programming", "webdev", "data", "software", "it support", "cybersecurity"],
    "medical": ["nursing", "medical", "healthcare", "patient care", "clinic"],
    "finance": ["accounting", "bookkeeping", "finance", "tax", "audit"],
    "vocational": ["welding", "plumbing", "mechanic", "woodwork", "electrical", "carpenter"]
}

# --- 3. AI & DATA INITIALIZATION ---
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = None

def load_all_datasets():
    global tfidf_matrix
    try:
        main_path = os.path.join(BACKEND_DIR, 'Skill_Job_Matching_Dataset.csv')
        df_main = pd.read_csv(main_path)
        df_main = df_main.rename(columns={'Job_Title': 'title', 'Location': 'location'}).fillna("N/A")
        
        nlp_path = os.path.join(BACKEND_DIR, 'all_job_post.csv')
        if os.path.exists(nlp_path):
            df_nlp = pd.read_csv(nlp_path)
            df_nlp['ai_text'] = df_nlp['job_skill_set'].str.replace(r"[\[\]']", "", regex=True)
            tfidf_matrix = tfidf.fit_transform(df_nlp['ai_text'])
            
        return df_main.to_dict('records')
    except Exception as e:
        print(f"Dataset Loading Error: {e}")
        return []

jobs_list = load_all_datasets()

# --- 4. HELPER FUNCTIONS ---
def clean_skill(s):
    s = str(s).lower().strip()
    return SYNONYM_MAP.get(s, s)

def standardize_text(text):
    text = text.lower()
    for extra, master in SYNONYM_MAP.items():
        text = text.replace(extra, master)
    found = [kw for kw in keywords if kw in text]
    return ", ".join(list(set(found)))

def get_granular_score(user_skills_list, job_row):
    required = [clean_skill(job_row.get(f'Required_Skill_{i}')) for i in range(1, 6)]
    required = [s for s in required if s and s not in ['nan', '0', 'N/A']]
    if not required: return 0.0, [], []
    matches = [s for s in required if s in user_skills_list]
    score = (len(matches) / len(required)) * 100
    return round(score, 2), matches, list(set(required) - set(matches))

# --- 5. ROUTES ---

@app.route("/")
def dashboard():
    profile = UserProfile.query.first()
    user_skills = [clean_skill(s) for s in profile.skills.split(",") if s.strip()]
    user_text = profile.skills.lower()
    user_edu = profile.education.lower() if profile.education else ""

    # Identify User's Industry Silo
    user_industries = [ind for ind, kws in INDUSTRY_MAP.items() if any(k in user_text for k in kws)]

    # AI Similarity
    ai_scores = []
    if tfidf_matrix is not None and user_text.strip():
        user_vec = tfidf.transform([user_text])
        ai_scores = cosine_similarity(user_vec, tfidf_matrix).flatten()

    recommendations = []
    for i, j in enumerate(jobs_list):
        job_title = j.get('title', '').lower()
        
        # Determine Job Industry Silo
        job_industry = "other"
        for ind, kws in INDUSTRY_MAP.items():
            if any(k in job_title for k in kws):
                job_industry = ind
                break

        # --- THE INDUSTRY FIREWALL ---
        if user_industries and job_industry != "other":
            if job_industry not in user_industries:
                continue # Hide the job if it doesn't match the user's category

        # Scoring Logic
        granular, matched, missing = get_granular_score(user_skills, j)
        boost = (ai_scores[i % len(ai_scores)] * 30) if len(ai_scores) > 0 else 0
        final_score = min(granular + boost, 100.0)

        # Education Alignment
        if "college" in user_edu and job_industry in ["it", "finance", "medical"]:
            final_score = min(final_score + 15, 100.0)

        if not user_text.strip() or final_score > 5:
            recommendations.append({
                **j, 
                "score": round(final_score, 2), 
                "missing": ",".join(missing)
            })
            
    sorted_recs = sorted(recommendations, key=lambda x: x['score'], reverse=True)
    return render_template("jobs.html", recommendations=sorted_recs)

@app.route("/verify", methods=["GET", "POST"])
def verify_credentials():
    user = UserProfile.query.first()
    if request.method == "POST":
        user.education = request.form.get("education")
        input_text = request.form.get("skills", "").lower()
        
        file = request.files.get('credentials')
        if file and file.filename != '':
            fname = secure_filename(file.filename)
            path = os.path.join(app.config['UPLOAD_FOLDER'], fname)
            file.save(path)
            try:
                with pdfplumber.open(path) as pdf:
                    input_text += " " + (pdf.pages[0].extract_text() or "").lower()
            except: pass
            
        user.skills = standardize_text(input_text)
        db.session.commit()
        return redirect(url_for('dashboard'))
    return render_template("profile.html", profile=user)

@app.route("/save_job/<job_title>")
def save_job(job_title):
    if not SavedJob.query.filter_by(job_title=job_title).first():
        db.session.add(SavedJob(job_title=job_title))
        db.session.commit()
    return redirect(url_for("dashboard"))

@app.route("/saved_jobs")
def view_saved_jobs():
    saved_titles = [s.job_title for s in SavedJob.query.all()]
    display_jobs = [j for j in jobs_list if j["title"] in saved_titles]
    return render_template("saved_jobs.html", jobs=display_jobs)

@app.route("/upskilling")
def upskilling():
    profile = UserProfile.query.first()
    user_skills = profile.skills.lower() if profile.skills else ""
    skill_query = request.args.get("need", "")
    missing = skill_query.split(",") if skill_query else []
    
    recs = []
    if "accounting" in user_skills:
        recs.append({"name": "AccountingCoach", "url": "https://www.accountingcoach.com/", "desc": "Free bookkeeping tutorials."})
    if "nursing" in user_skills:
        recs.append({"name": "Caring4You", "url": "https://www.caring4you.net/", "desc": "Nursing education resources."})

    pathways = [{"skill": s, "link": f"https://www.google.com/search?q={s}+training+courses"} for s in missing if s.strip()]
    return render_template("upskilling.html", pathways=pathways, recs=recs)

# --- 6. STARTUP ---
if __name__ == "__main__":
    with app.app_context():
        db.create_all()
        if not UserProfile.query.first():
            db.session.add(UserProfile(skills="", education=""))
            db.session.commit()
    
    threading.Thread(target=lambda: app.run(host='127.0.0.1', port=5000, debug=False, use_reloader=False), daemon=True).start()
    webview.create_window('SDG AI Matchmaker', 'http://127.0.0.1:5000')
    webview.start()