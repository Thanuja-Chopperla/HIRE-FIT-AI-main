from flask import Flask, request, jsonify
from flask_cors import CORS
import fitz
import re
import pickle
import numpy as np

app = Flask(__name__)
CORS(app)

class SMOTEPipeline:
    def __init__(self, tfidf, model):
        self.tfidf = tfidf
        self.model = model
    def predict(self, X):
        return self.model.predict(self.tfidf.transform(X))
    def predict_proba(self, X):
        return self.model.predict_proba(self.tfidf.transform(X))

ML_READY = False
svm_model = None
lr_model = None
le = None

try:
    with open("svm_model.pkl", "rb") as f:
        svm_model = pickle.load(f)
    with open("lr_model.pkl", "rb") as f:
        lr_model = pickle.load(f)
    with open("label_encoder.pkl", "rb") as f:
        le = pickle.load(f)
    ML_READY = True
    print("✅ ML Models loaded!")
except Exception as e:
    print(f"❌ ML Model load failed: {e}")

@app.route("/")
def home():
    return "HireFit AI Backend Running"

roles = {
    "Software Engineer": {
        "core": ["python", "java", "c", "c++", "data structures", "algorithms", "git", "sql"],
        "bonus": ["docker", "kubernetes", "aws", "system design", "rest api", "linux", "agile", "unit testing"],
        "certifications": ["AWS Certified Developer", "Oracle Java Certification", "Google Associate Cloud Engineer", "Microsoft Azure Fundamentals", "GitHub Actions Certification"],
        "suggested_projects": ["Build a REST API with Flask / FastAPI","Implement a simple compiler / interpreter","Create a CLI tool using Python or Go","Build a real-time chat app with WebSockets","Contribute to an open-source project on GitHub"]
    },
    "Data Analyst": {
        "core": ["python", "sql", "excel", "pandas", "data visualization", "statistics"],
        "bonus": ["power bi", "tableau", "numpy", "matplotlib", "machine learning", "r", "spark"],
        "certifications": ["Google Data Analytics Certificate", "Microsoft Power BI Certification", "Tableau Desktop Specialist", "IBM Data Analyst Certificate", "SQL for Data Science (Coursera)"],
        "suggested_projects": ["Sales dashboard using Power BI / Tableau","EDA on Kaggle dataset using pandas + matplotlib","COVID-19 data visualization project","SQL-based inventory analysis report","Customer churn prediction using Excel + Python"]
    },
    "Frontend Developer": {
        "core": ["html", "css", "javascript", "react", "responsive design"],
        "bonus": ["typescript", "next.js", "vue", "tailwind", "figma", "git", "webpack", "accessibility"],
        "certifications": ["Meta Frontend Developer Certificate", "freeCodeCamp Responsive Web Design", "Google UX Design Certificate", "JavaScript Algorithms (freeCodeCamp)", "React Developer Certification"],
        "suggested_projects": ["Portfolio website with animations (GSAP / Framer Motion)","E-commerce UI clone (Amazon / Flipkart)","Weather app using OpenWeatherMap API","Build a component library in React","Responsive admin dashboard"]
    },
    "Backend Developer": {
        "core": ["python", "node.js", "sql", "rest api", "git", "databases"],
        "bonus": ["docker", "aws", "redis", "mongodb", "postgresql", "microservices", "authentication", "linux"],
        "certifications": ["AWS Certified Solutions Architect", "MongoDB Developer Certificate", "Node.js Certification (OpenJS)", "Docker Certified Associate", "PostgreSQL Certification"],
        "suggested_projects": ["JWT Auth system with Node.js + MongoDB","URL shortener with Redis caching","RESTful blog API with CRUD + pagination","Real-time chat backend with Socket.io","Microservices demo with Docker Compose"]
    },
    "Machine Learning Engineer": {
        "core": ["python", "machine learning", "deep learning", "tensorflow", "pytorch", "statistics"],
        "bonus": ["nlp", "computer vision", "scikit-learn", "pandas", "numpy", "docker", "mlops", "aws"],
        "certifications": ["TensorFlow Developer Certificate", "AWS Machine Learning Specialty", "Google Professional ML Engineer", "Deep Learning Specialization (Coursera)", "IBM AI Engineering Certificate"],
        "suggested_projects": ["Image classifier using CNN (TensorFlow / PyTorch)","Sentiment analysis on Twitter data","House price prediction (regression model)","Resume parser using NLP + spaCy","Deploy ML model as REST API using FastAPI"]
    },
    "DevOps Engineer": {
        "core": ["linux", "docker", "kubernetes", "ci/cd", "git", "aws"],
        "bonus": ["terraform", "ansible", "jenkins", "monitoring", "python", "bash", "azure", "security"],
        "certifications": ["AWS DevOps Engineer Professional", "CKA - Certified Kubernetes Administrator", "HashiCorp Terraform Associate", "Docker Certified Associate", "Red Hat RHCSA"],
        "suggested_projects": ["CI/CD pipeline with GitHub Actions","Dockerize a full-stack app","Kubernetes deployment of microservices","Infrastructure as Code using Terraform","Set up monitoring with Grafana + Prometheus"]
    }
}

STRONG_RESUME_SIGNALS = [
    "name", "email", "phone", "address", "linkedin", "github",
    "education", "university", "college", "degree", "b.tech", "m.tech", "cgpa", "gpa",
    "experience", "internship", "work", "skills", "python", "java", "c++", "html",
    "css", "javascript", "sql", "react", "projects", "project",
    "objective", "summary", "profile", "achievements", "certifications", "declaration"
]

SECTION_HEADINGS = {
    "education", "experience", "skills", "projects", "internship",
    "summary", "objective", "hobbies", "languages", "declaration",
    "references", "achievements", "awards", "certifications",
    "certificates", "courses", "work experience", "technical skills",
    "personal details", "contact", "about me",
    "positions of responsibility", "position of responsibility",
    "extracurricular", "extracurricular activities", "co-curricular",
    "volunteer", "volunteering", "publications", "research",
    "leadership", "activities", "interests", "additional information",
    "professional experience", "academic background", "core competencies",
    "key skills", "soft skills", "hard skills", "tools", "technologies",
    "personal information", "career objective", "professional summary",
    "areas of interest", "workshops", "seminars", "training"
}

def extract_text(file):
    try:
        pdf = fitz.open(stream=file.read(), filetype="pdf")
        text = ""
        for page in pdf:
            text += page.get_text()
        return text
    except Exception:
        return ""

def is_valid_resume(text):
    if not text or len(text.strip()) < 100:
        return False, "This file appears to be blank or has no readable text."
    if len(text.split()) < 50:
        return False, "Too little content found. This does not look like a resume."
    text_lower = text.lower()
    matched = sum(1 for sig in STRONG_RESUME_SIGNALS if sig in text_lower)
    if matched < 5:
        return False, "This does not look like a resume. Please upload your actual resume PDF."
    return True, "ok"

def is_section_heading(line):
    clean = line.strip().lower().rstrip(':').strip()
    if clean in SECTION_HEADINGS:
        return True
    for h in SECTION_HEADINGS:
        if clean.startswith(h):
            return True
    return False

def is_noise_line(text):
    t = text.strip()
    if not t or len(t) < 4:
        return True
    if re.match(r'^[\d\s\.\-\|\/]+$', t):
        return True
    noise_prefixes = ["team size", "role", "duration", "technology used", "tech stack",
        "tools used", "platform", "domain", "type", "status", "category",
        "team", "technologies used", "tools", "tech"]
    t_lower = t.lower()
    for prefix in noise_prefixes:
        if t_lower.startswith(prefix) and (":" in t or "-" in t):
            return True
    date_pattern = re.compile(
        r'(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|'
        r'january|february|march|april|june|july|august|september|october|november|december|'
        r'20\d{2}|19\d{2}|present|ongoing|current|now)', re.IGNORECASE)
    if date_pattern.search(t):
        words = t.split()
        date_words = sum(1 for w in words if date_pattern.search(w))
        if date_words >= len(words) * 0.5:
            return True
    if len(t.split()) > 8:
        return True
    desc_verbs = r'^\b(implemented|developed|built|created|designed|used|integrated|handled|managed|automated|performed|worked|applied|utilized|achieved|improved|reduced|delivered|deployed|analyzed|collaborated|maintained|optimized|contributed|responsible|led|enabled|enhanced|leveraged|ensured|supported|streamlined|conducted|provided|prepared|completed|gained|learned|trained|assisted|participated|interacted)\b'
    if re.search(desc_verbs, t.lower()):
        return True
    if re.search(r'https?://|www\.|@gmail|@yahoo|@outlook', t.lower()):
        return True
    return False

def detect_certifications(resume_text):
    found = []
    seen = set()
    cert_trigger_words = ["certificate", "certified", "certification", "completion",
        "credential", "specialization", "nanodegree", "diploma", "bootcamp", "course"]
    cert_section_starts = ["certifications", "certificates", "certification",
        "courses & certifications", "licenses & certifications",
        "licenses and certifications", "professional development",
        "achievements & certifications", "awards & certifications", "courses"]
    stop_sections = ["education", "experience", "projects", "skills", "internship",
        "work", "summary", "objective", "hobbies", "languages", "declaration",
        "references", "volunteer", "publication", "personal", "contact", "about",
        "positions of responsibility", "extracurricular", "leadership", "activities",
        "workshops", "seminars", "training", "areas of interest"]
    lines = resume_text.split("\n")
    in_cert_section = False
    for line in lines:
        raw = line.strip()
        lower = raw.lower().rstrip(':').strip()
        if not raw:
            continue
        if any(lower == h or lower.startswith(h) for h in cert_section_starts):
            in_cert_section = True
            continue
        if in_cert_section and len(raw) < 60:
            if any(h in lower for h in stop_sections) and is_section_heading(raw):
                in_cert_section = False
                continue
        if is_section_heading(raw):
            continue
        if any(cw in lower for cw in cert_trigger_words):
            if lower.strip() in {"certifications","certification","certificates","certificate","courses","course"}:
                continue
            clean = re.sub(r'^[\-\•\*\>\d\.\)]+\s*', '', raw).strip()
            if clean and 8 < len(clean) < 160 and clean not in seen:
                if len(clean.split()) >= 2:
                    found.append(clean)
                    seen.add(clean)
            continue
        if in_cert_section:
            if is_noise_line(raw):
                continue
            clean = re.sub(r'^[\-\•\*\>\d\.\)]+\s*', '', raw).strip()
            words = clean.split()
            if 2 <= len(words) <= 8 and not clean.endswith('.') and clean not in seen:
                found.append(clean)
                seen.add(clean)
    return found[:10]

def detect_projects(resume_text):
    found = []
    seen = set()
    lines = resume_text.split("\n")
    project_section_starts = ["projects", "project", "academic projects", "personal projects",
        "key projects", "major project", "minor project", "notable projects",
        "academic project", "personal project", "my projects"]
    stop_sections = ["education", "experience", "certification", "skills", "achievement",
        "award", "declaration", "reference", "objective", "summary", "hobbies",
        "languages", "volunteer", "publication", "internship", "contact", "personal",
        "about", "work experience", "positions of responsibility", "extracurricular", "leadership"]
    in_projects_section = False
    for line in lines:
        raw = line.strip()
        lower = raw.lower().rstrip(':').strip()
        if any(lower == h or lower.startswith(h) for h in project_section_starts):
            in_projects_section = True
            continue
        if in_projects_section and len(raw) < 60:
            if any(h in lower for h in stop_sections) and is_section_heading(raw):
                in_projects_section = False
                continue
        if not raw or not in_projects_section:
            continue
        if is_section_heading(raw):
            continue
        if is_noise_line(raw):
            continue
        clean = re.sub(r'^[\-\•\*\>\d\.\)]+\s*', '', raw).strip()
        if not clean or len(clean) < 5:
            continue
        words = clean.split()
        if 2 <= len(words) <= 6 and not clean.endswith('.') and clean not in seen:
            found.append(clean)
            seen.add(clean)
    if len(found) == 0:
        tech_kw = ["system", "application", "app", "website", "portal", "tool", "bot",
            "analyzer", "detector", "classifier", "manager", "management", "tracker",
            "dashboard", "chatbot", "recommender", "scraper", "monitor"]
        for line in lines:
            raw = line.strip()
            lower = raw.lower()
            if is_noise_line(raw) or is_section_heading(raw):
                continue
            clean = re.sub(r'^[\-\•\*\>\d\.\)]+\s*', '', raw).strip()
            wc = len(clean.split())
            if any(kw in lower for kw in tech_kw):
                if 5 < len(clean) < 70 and 2 <= wc <= 6 and clean not in seen:
                    found.append(clean)
                    seen.add(clean)
                    if len(found) >= 6:
                        break
    return found[:8]

def calculate_ats_score(resume_text, role_data):
    breakdown = {}
    core_skills  = role_data["core"]
    bonus_skills = role_data["bonus"]
    core_matched  = [s for s in core_skills if s in resume_text]
    bonus_matched = [s for s in bonus_skills if s in resume_text]
    core_score  = int((len(core_matched) / len(core_skills)) * 25) if core_skills else 0
    bonus_score = int((len(bonus_matched) / len(bonus_skills)) * 10) if bonus_skills else 0
    breakdown["Keyword Match"] = {"score": core_score + bonus_score, "max": 35}
    word_count = len(resume_text.split())
    length_score = 15 if word_count >= 400 else 10 if word_count >= 250 else 5 if word_count >= 100 else 2
    breakdown["Resume Length"] = {"score": length_score, "max": 15}
    contact_keywords = ["email", "phone", "linkedin", "github", "portfolio", "@"]
    contact_found = sum(1 for k in contact_keywords if k in resume_text)
    breakdown["Contact & Links"] = {"score": min(int((contact_found / 3) * 10), 10), "max": 10}
    exp_keywords = ["experience","worked","developed","built","led","managed","implemented",
        "designed","created","achieved","improved","intern","deployed","optimized",
        "integrated","collaborated","maintained","automated","reduced","delivered"]
    exp_found = sum(1 for k in exp_keywords if k in resume_text)
    breakdown["Experience Keywords"] = {"score": min(int((exp_found / 8) * 20), 20), "max": 20}
    project_indicators = ["project","built","developed","created","implemented","designed"]
    project_found = sum(1 for k in project_indicators if k in resume_text)
    breakdown["Projects"] = {"score": min(int((project_found / 3) * 10), 10), "max": 10}
    edu_keywords = ["bachelor","master","degree","university","college","b.tech","m.tech","bsc","msc","cgpa","gpa","graduated"]
    edu_found = any(k in resume_text for k in edu_keywords)
    breakdown["Education"] = {"score": 10 if edu_found else 0, "max": 10}
    total = sum(v["score"] for v in breakdown.values())
    return min(total, 100), breakdown

def ml_predict(resume_text):
    if not ML_READY:
        return None, None, None
    try:
        text = str(resume_text).lower()
        text = re.sub(r'http\S+|www\S+', '', text)
        text = re.sub(r'[^a-z\s\+\#]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        svm_proba = np.array(svm_model.predict_proba([text])[0])
        lr_proba  = np.array(lr_model.predict_proba([text])[0])
        avg_proba = (svm_proba * 0.6) + (lr_proba * 0.4)
        pred_idx  = avg_proba.argmax()
        role      = le.inverse_transform([pred_idx])[0]
        confidence = round(float(avg_proba[pred_idx]) * 100, 2)
        all_scores = {
            le.inverse_transform([i])[0]: round(float(p) * 100, 2)
            for i, p in enumerate(avg_proba)
        }
        all_scores = dict(sorted(all_scores.items(), key=lambda x: x[1], reverse=True))
        return role, confidence, all_scores
    except Exception as e:
        print(f"ML predict error: {e}")
        return None, None, None

@app.route("/upload", methods=["POST"])
def upload_resume():
    if "resume" not in request.files:
        return jsonify({"error": "❌ No file uploaded."}), 400
    file = request.files["resume"]
    if not file.filename.lower().endswith(".pdf"):
        return jsonify({"error": "❌ Invalid file! Please upload a PDF resume only."}), 400
    text = extract_text(file)
    if not text or len(text.strip()) < 10:
        return jsonify({"error": "❌ This PDF appears to be blank or is a scanned image."}), 400
    valid, reason = is_valid_resume(text)
    if not valid:
        return jsonify({"error": f"❌ {reason}"}), 400
    return jsonify({"resume_text": text, "word_count": len(text.split()), "message": "Resume uploaded successfully"})

@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.json
    if not data or "resume_text" not in data or "role" not in data:
        return jsonify({"error": "Missing resume_text or role."}), 400
    resume_text_raw = data["resume_text"]
    resume_text     = data["resume_text"].lower()
    role = data["role"]
    if role not in roles:
        return jsonify({"error": f"Unknown role '{role}'"}), 400
    role_data     = roles[role]
    core_skills   = role_data["core"]
    bonus_skills  = role_data["bonus"]
    core_matched  = [s for s in core_skills  if s in resume_text]
    core_missing  = [s for s in core_skills  if s not in resume_text]
    bonus_matched = [s for s in bonus_skills if s in resume_text]
    bonus_missing = [s for s in bonus_skills if s not in resume_text]
    certs_found           = detect_certifications(resume_text_raw)
    resume_projects_found = detect_projects(resume_text_raw)
    fit = int((len(core_matched) / len(core_skills)) * 100) if core_skills else 0
    if fit >= 70:
        result = "FIT"
        result_message = "Strong match! You are a great candidate for this role."
    elif fit >= 40:
        result = "PARTIALLY FIT"
        result_message = "Decent match. Work on the missing core skills to improve."
    else:
        result = "UNFIT"
        result_message = "Low match. Improve your skills before applying for this role."
    ats_score, ats_breakdown = calculate_ats_score(resume_text, role_data)
    suggestions = []
    if core_missing:
        suggestions.append(f"Add these core skills: {', '.join(core_missing)}")
    if bonus_missing:
        suggestions.append(f"Consider learning bonus skills: {', '.join(bonus_missing[:3])}")
    if len(resume_text.split()) < 300:
        suggestions.append("Add more project or experience details to increase resume length.")
    if "@" not in resume_text and "email" not in resume_text:
        suggestions.append("Add your contact email.")
    if "github" not in resume_text and "linkedin" not in resume_text:
        suggestions.append("Add your GitHub or LinkedIn profile link.")
    if not resume_projects_found:
        suggestions.append("Add a dedicated Projects section with project names and descriptions.")
    return jsonify({
        "role": role, "fit_percentage": fit, "result": result, "result_message": result_message,
        "ats_score": ats_score, "ats_breakdown": ats_breakdown,
        "matched_skills": core_matched, "missing_skills": core_missing,
        "bonus_matched": bonus_matched, "bonus_missing": bonus_missing,
        "certifications_found": certs_found,
        "certifications_todo": role_data["certifications"],
        "resume_projects_found": resume_projects_found,
        "suggested_projects": role_data["suggested_projects"],
        "suggestions": suggestions
    })

@app.route("/predict-role", methods=["POST"])
def predict_role():
    data = request.json
    if not data or "resume_text" not in data:
        return jsonify({"error": "Missing resume_text"}), 400
    role, confidence, all_scores = ml_predict(data["resume_text"])
    if not role:
        return jsonify({"error": "ML model not ready"}), 500
    return jsonify({
        "predicted_role": role,
        "confidence": confidence,
        "all_scores": all_scores
    })

@app.route("/roles", methods=["GET"])
def get_roles():
    return jsonify({"roles": list(roles.keys())})

if __name__ == "__main__":
    app.run(debug=True)