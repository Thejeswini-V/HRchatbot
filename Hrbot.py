import os
import io
import json
import boto3
import psycopg2
import numpy as np
from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename
from docx import Document
from pypdf import PdfReader
from dotenv import load_dotenv
from strands import Agent
from strands.models import BedrockModel
load_dotenv()
app = Flask(__name__)
AWS_ACCESS_KEY = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
AWS_REGION = os.getenv("AWS_REGION")
JD_BUCKET = os.getenv("S3_BUCKET_JDS")
RESUME_BUCKET = os.getenv("S3_BUCKET_RESUMES")
POSTGRES_HOST = os.getenv("DB_HOST")
POSTGRES_PORT = os.getenv("DB_PORT")
POSTGRES_DB = os.getenv("DB_NAME")
POSTGRES_USER = os.getenv("DB_USER")
POSTGRES_PASSWORD = os.getenv("DB_PASSWORD")
s3_client = boto3.client(
    "s3",
    aws_access_key_id=AWS_ACCESS_KEY,
    aws_secret_access_key=AWS_SECRET_KEY,
    region_name=AWS_REGION,
)
conn = psycopg2.connect(
    host=POSTGRES_HOST,
    port=POSTGRES_PORT,
    database=POSTGRES_DB,
    user=POSTGRES_USER,
    password=POSTGRES_PASSWORD,
)
bedrock_model = BedrockModel(
    model_id="us.anthropic.claude-3-7-sonnet-20250219-v1:0",
    region_name=AWS_REGION,
    temperature=0.5,
)
agent = Agent(model=bedrock_model)
def upload_file_to_s3(file, bucket, key):
    try:
        s3_client.upload_fileobj(file, bucket, key)
        return True
    except Exception as e:
        print(f"S3 upload error: {e}")
        return False
def extract_text(file_stream, extension):
    if extension == "pdf":
        reader = PdfReader(file_stream)
        return "".join(page.extract_text() or "" for page in reader.pages)
    elif extension == "docx":
        doc = Document(file_stream)
        return "\n".join(p.text for p in doc.paragraphs)
    return ""
def generate_embedding(text):
    if not text.strip():
        print("Empty text, no embedding generated.")
        return None
    try:
        bedrock_client = boto3.client(
            "bedrock-runtime",
            aws_access_key_id=AWS_ACCESS_KEY,
            aws_secret_access_key=AWS_SECRET_KEY,
            region_name=AWS_REGION,
        )
        payload = json.dumps({"inputText": text})
        response = bedrock_client.invoke_model(
            modelId="amazon.titan-embed-text-v2:0",
            body=payload,
            contentType="application/json",
            accept="application/json",
        )
        response_body = json.loads(response["body"].read())
        embedding = response_body.get("embedding")
        if embedding is None:
            print(f"Embedding missing in response: {response_body}")
        else:
            print(f"Embedding generated length: {len(embedding)}")
        return embedding
    except Exception as e:
        print(f"Error generating embedding: {e}")
        return None
def cosine_similarity(vec1, vec2):
    v1, v2 = np.array(vec1), np.array(vec2)
    if np.linalg.norm(v1) == 0 or np.linalg.norm(v2) == 0:
        return 0
    return float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
def safe_json_loads(val):
    if isinstance(val, str):
        return json.loads(val)
    return val 
@app.route("/upload_jd", methods=["POST"])
def upload_jd():
    file = request.files.get("file")
    department = request.form.get("department", "").lower().strip()
    hr_email = request.form.get("hr_email", "").strip()
    job_title = request.form.get("job_title", "").strip()
    job_location = request.form.get("job_location", "").strip()
    if not file or not file.filename or not department or not hr_email or not job_title:
        return jsonify({"error": "Missing required fields"}), 400
    with conn.cursor() as cur:
        cur.execute(
            "SELECT job_id FROM job_descriptions WHERE hr_email=%s AND department=%s AND job_title=%s",
            (hr_email, department, job_title),
        )
        if cur.fetchone():
            return jsonify({"error": "Job Description already uploaded for this HR, department, and job title"}), 400
    filename = secure_filename(file.filename)
    s3_path = f"jds/{filename}"
    content = file.read()
    if not upload_file_to_s3(io.BytesIO(content), JD_BUCKET, s3_path):
        return jsonify({"error": "Failed to upload JD file to S3"}), 500
    ext = filename.rsplit(".", 1)[-1].lower()
    jd_text = extract_text(io.BytesIO(content), ext) if ext in ("pdf", "docx") else request.form.get("jd_text", "").strip()
    embedding = generate_embedding(jd_text)
    if not embedding:
        return jsonify({"error": "Failed to generate embedding for JD"}), 500
    embedding_json = json.dumps(embedding)
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO job_descriptions (department, hr_email, job_title, job_location, jd_text, s3_path, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING job_id
                """,
                (department, hr_email, job_title, job_location, jd_text, s3_path, embedding_json),
            )
            job_id = cur.fetchone()[0]
            conn.commit()
        print(f"JD uploaded and stored with job_id: {job_id}")
        return jsonify({"message": "JD uploaded successfully", "job_id": job_id}), 201
    except Exception as e:
        conn.rollback()
        print(f"DB insert error: {e}")
        return jsonify({"error": f"DB Insert error: {str(e)}"}), 500
@app.route("/upload_resume", methods=["POST"])
def upload_resume():
    file = request.files.get("file")
    candidate_email = request.form.get("candidate_email", "").strip()
    job_id_str = request.form.get("job_id", "").strip()
    hr_email = request.form.get("hr_email", "").strip()

    if not file or not file.filename or not candidate_email or not job_id_str or not hr_email:
        return jsonify({"error": "Missing required data or file"}), 400

    try:
        job_id = int(job_id_str.replace("job", ""))
    except Exception:
        return jsonify({"error": "Invalid job_id format"}), 400

    with conn.cursor() as cur:
        cur.execute(
            "SELECT candidate_id FROM candidate_resumes WHERE candidate_email=%s AND job_id=%s AND hr_email=%s",
            (candidate_email, job_id, hr_email),
        )
        if cur.fetchone():
            return jsonify({"error": "Resume already uploaded for candidate, job, and HR email"}), 400

    filename = secure_filename(file.filename)
    s3_key = f"resumes/{filename}"

    content = file.read()
    if not upload_file_to_s3(io.BytesIO(content), RESUME_BUCKET, s3_key):
        return jsonify({"error": "Failed to upload resume file to S3"}), 500

    ext = filename.rsplit(".", 1)[-1].lower()
    resume_text = extract_text(io.BytesIO(content), ext) if ext in ("pdf", "docx") else request.form.get("resume_text", "")

    with conn.cursor() as cur:
        cur.execute("SELECT jd_text FROM job_descriptions WHERE job_id=%s AND hr_email=%s", (job_id, hr_email))
        jd_row = cur.fetchone()
    if not jd_row:
        return jsonify({"error": "Job description not found"}), 404

    jd_text = jd_row[0]

    prompt = (
        "You are an expert HR assistant. Analyze candidate resume with respect to job description.\n"
        "Return JSON with keys: score, strengths, concerns, projects, certifications, skills, education, experience, stickiness_score.\n\n"
        f"Job Description:\n{jd_text}\n\nCandidate Resume:\n{resume_text}"
    )
    agent_response = agent(prompt)
    agent_response_text = getattr(agent_response, "text", str(agent_response))
    try:
        summary_json = json.loads(agent_response_text)
    except Exception:
        summary_json = {"raw_summary": agent_response_text}

    embedding = generate_embedding(resume_text)
    if not embedding:
        return jsonify({"error": "Failed to generate embedding for resume"}), 500
    embedding_json = json.dumps(embedding)

    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO candidate_resumes (candidate_email, job_id, hr_email, resume_text, llm_result, embedding)
                VALUES (%s, %s, %s, %s, %s, %s)
                RETURNING candidate_id
                """,
                (candidate_email, job_id, hr_email, resume_text, json.dumps(summary_json), embedding_json),
            )
            candidate_id = cur.fetchone()[0]
            conn.commit()
    except Exception as e:
        conn.rollback()
        print(f"DB insert failed: {e}")
        return jsonify({"error": f"DB insert failed: {str(e)}"}), 500

    print(f"Resume uploaded and analyzed with candidate_id: {candidate_id}")
    return jsonify(
        {
            "message": "Resume uploaded and analyzed successfully",
            "candidate_id": candidate_id,
            "analysis": summary_json,
            "embedding_size": len(embedding),
            "s3_path": s3_key,
        }
    )
@app.route("/match_candidates/<int:job_id>", methods=["GET"])
def match_candidates(job_id):
    hr_email = request.args.get("hr_email")
    if not hr_email:
        return jsonify({"error": "Missing required query parameter: hr_email"}), 400
    with conn.cursor() as cur:
        cur.execute("SELECT embedding FROM job_descriptions WHERE job_id=%s AND hr_email=%s", (job_id, hr_email))
        job_row = cur.fetchone()
        if not job_row or not job_row[0]:
            return jsonify({"error": "Job embedding not found"}), 404
        job_embedding = safe_json_loads(job_row[0])
        cur.execute("SELECT candidate_id, resume_text, embedding FROM candidate_resumes WHERE job_id=%s AND hr_email=%s",
                    (job_id, hr_email))
        candidates = cur.fetchall()
    results = []
    for candidate_id, resume_text, embedding_json in candidates:
        candidate_embedding = embedding_json if embedding_json else None
        score = cosine_similarity(job_embedding, candidate_embedding) if candidate_embedding else 0
        results.append({"candidate_id": candidate_id, "resume_text": resume_text, "score": score})
    results.sort(key=lambda x: x["score"], reverse=True)
    return jsonify({"job_id": job_id, "candidates": results})
@app.errorhandler(Exception)
def handle_exception(e):
    import traceback
    tb = traceback.format_exc()
    print(f"Exception occurred: {tb}")
    return jsonify({"error": str(e), "traceback": tb}), 500
@app.route("/")
def home():
    return "HR Platform API Running"
if __name__ == "__main__":
    app.run(debug=True)
