import io
import re
from idlelib.iomenu import encoding
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException,UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from pypdf import PdfReader

app = FastAPI(title="AI Resume Analyzer - Phase 2")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


SKILL_ALIASES: dict[str, list[str]] = {
    "Python": ["python"],
    "SQL": ["sql"],
    "PostgreSQL": ["postgresql", "postgres"],
    "FastAPI": ["fastapi", "fast api"],
    "REST API": ["rest api", "restful"],
    "Docker": ["docker"],
    "AWS": ["aws", "amazon web services"],
    "Git": ["git", "github"],
    "NLP": ["nlp", "natural language processing"],
    "Java": ["java"],
    "C": ["c language", "c programming"],
    "C++": ["c++", "cpp"],
    "C#": ["c#", "csharp"],
    "JavaScript": ["javascript", "js"],
    "TypeScript": ["typescript", "ts"],
    "PHP": ["php"],
    "Go": ["golang", "go"],
    "Rust": ["rust"],
    "Kotlin": ["kotlin"],
    "Swift": ["swift"],
    "R": ["r programming", "r language"],

    "MySQL": ["mysql"],
    "MongoDB": ["mongodb", "mongo"],
    "Oracle": ["oracle database", "oracle sql"],
    "SQLite": ["sqlite"],
    "Redis": ["redis"],

    "HTML": ["html", "html5"],
    "CSS": ["css", "css3"],
    "Bootstrap": ["bootstrap"],
    "Tailwind CSS": ["tailwind", "tailwind css"],

    "React": ["react", "reactjs", "react.js"],
    "Angular": ["angular", "angularjs"],
    "Vue.js": ["vue", "vuejs", "vue.js"],
    "Node.js": ["node", "nodejs", "node.js"],
    "Express.js": ["express", "expressjs", "express.js"],

    "Django": ["django"],
    "Flask": ["flask"],


    "GraphQL": ["graphql"],
    "Microservices": ["microservices", "microservice"],


    "Kubernetes": ["kubernetes", "k8s"],
    "Jenkins": ["jenkins"],
    "Terraform": ["terraform"],
    "Ansible": ["ansible"],

    "Azure": ["azure", "microsoft azure"],
    "GCP": ["gcp", "google cloud", "google cloud platform"],


    "GitHub": ["github"],
    "GitLab": ["gitlab"],
    "Bitbucket": ["bitbucket"],

    "Linux": ["linux"],
    "Unix": ["unix"],
    "Shell Scripting": ["shell scripting", "bash", "bash scripting"],

    "Machine Learning": ["machine learning", "ml"],
    "Deep Learning": ["deep learning", "dl"],
    "Artificial Intelligence": ["artificial intelligence", "ai"],

    "Computer Vision": ["computer vision", "cv"],

    "TensorFlow": ["tensorflow"],
    "PyTorch": ["pytorch"],
    "Scikit-learn": ["scikit-learn", "sklearn"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],

    "Data Analysis": ["data analysis", "data analytics"],
    "Data Science": ["data science"],
    "Data Visualization": ["data visualization"],
    "Power BI": ["power bi"],
    "Tableau": ["tableau"],
    "Excel": ["excel", "microsoft excel"],

    "Selenium": ["selenium"],
    "Manual Testing": ["manual testing"],
    "Automation Testing": ["automation testing"],
    "API Testing": ["api testing", "postman"],

    "Cybersecurity": ["cybersecurity", "cyber security"],
    "Ethical Hacking": ["ethical hacking"],
    "Penetration Testing": ["penetration testing", "pentesting"],
    "Network Security": ["network security"],

    "Computer Networks": ["computer networks", "networking"],
    "Operating Systems": ["operating systems", "os"],
    "DBMS": ["dbms", "database management system"],
    "OOP": ["oops", "oop", "object oriented programming"],
    "Data Structures": ["data structures", "dsa"],
    "Algorithms": ["algorithms"],

    "Agile": ["agile"],
    "Scrum": ["scrum"],
    "Project Management": ["project management"],

    "Communication": ["communication", "communication skills"],
    "Leadership": ["leadership"],
    "Problem Solving": ["problem solving"],
    "Critical Thinking": ["critical thinking"],
    "Teamwork": ["teamwork", "team player"],
    "Time Management": ["time management"]
}



# class AnalyzeRequest(BaseModel):
#     resume_text: str = Field(..., min_length=1)
#     job_description: str = Field(..., min_length=1)


class AnalyzeResponse(BaseModel):
    match_score: int
    matched_skills: list[str]
    missing_skills: list[str]
    suggestions: list[str]
    extracted_characters: int

def clean_text(text: str) -> str:

    return re.sub(r"\s+", " ", text).strip().lower()


def extract_skills(text: str) -> list[str]:
    normalized_text = clean_text(text)
    found_skills: set[str] = set()

    for skill, aliases in SKILL_ALIASES.items():
        for alias in aliases:
            pattern = r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])"
            if re.search(pattern, normalized_text):
                found_skills.add(skill)
                break

    return sorted(found_skills)

async def parse_resume(resume:UploadFile) -> str:
    filename = resume.filename or "resume"
    extension = Path(filename).suffix.lower()
    content = await resume.read()

    if not content:
        raise HTTPException(status_code=400, detail="Resume file is being parsing")
    if extension not in {".txt", ".pdf"}:
        raise HTTPException(status_code=400, detail="Only TXT and Pdf files are allowed")

    if extension == ".txt":
        return content.decode("utf-8", errors="ignore")
    try:
        reader = PdfReader(io.BytesIO(content))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="could not read PDF resume.") from exc

def build_suggestions(missing_skills: list[str]) -> list[str]:
    if not missing_skills:
        return ["Your resume covers the key skills. Add measurable project impact next."]

    return [
        f"Add {skill} if you have used it in a project, internship, or coursework."
        for skill in missing_skills[:5]
    ]


@app.get("/")
def health_check() -> dict[str, str]:
    return {"message": "Phase 1 keyword API is running"}


@app.post("/api/analyze", response_model=AnalyzeResponse)
async def analyze_resume(
        resume: UploadFile = File(...),
        job_description: str = Form(""),

) -> AnalyzeResponse:
    if not job_description.strip():
        raise HTTPException(status_code=400, detail="Job description cannot be empty.")

    resume_text = clean_text(await parse_resume(resume))

    if len(resume_text) < 40:
        raise HTTPException(status_code=400, detail="Resume is too short to analyze.")

    resume_skills = set(extract_skills(resume_text))
    jd_skills = set(extract_skills(job_description))
    matched_skills = sorted(resume_skills.intersection(jd_skills))
    missing_skills = sorted(jd_skills.difference(resume_skills))

    match_score = 0
    if jd_skills:
        match_score = round((len(matched_skills) / len(jd_skills)) * 100)

    return AnalyzeResponse(
        match_score=match_score,
        matched_skills=matched_skills,
        missing_skills=missing_skills,
        suggestions=build_suggestions(missing_skills),
        extracted_characters=len(resume_text),
    )

# pip install fastapi
# pip install pydantic
# uvicorn main:app --reload