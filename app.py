import os
import sqlite3
import fitz  # PyMuPDF
from flask import Flask, render_template, request, redirect, url_for, flash
import nltk
import google.generativeai as genai
from dotenv import load_dotenv
from werkzeug.utils import secure_filename
import uuid
import re

# --- SETUP ---
load_dotenv()  # Load environment variables from .env file

# Configure the Gemini API
try:
    genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
    model = genai.GenerativeModel('gemini-1.5-flash-latest')
except Exception as e:
    print(f"Error configuring Gemini API: {e}")
    model = None

# Download NLTK data
try:
    nltk.download('punkt', quiet=True)
except Exception as e:
    print(f"Failed to download NLTK 'punkt': {e}")

app = Flask(__name__)
app.secret_key = "supersecret"
UPLOAD_FOLDER = os.path.join(app.root_path, "uploads")
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# --- DATABASE HELPER ---
def get_db_connection():
    """Establishes a connection to the SQLite database."""
    try:
        conn = sqlite3.connect("papers.db")
        conn.row_factory = sqlite3.Row
        return conn
    except sqlite3.Error as e:
        flash(f"Database error: {e}", "error")
        return None


# --- PARSING AND EXTRACTION HELPERS ---
def parse_llm_response(text):
    """Parses the LLM's structured response to extract analysis sections."""
    sections = {
        'contributions': 'Not found',
        'limitations': 'Not found',
        'future_work': 'Not found',
        'methodology': 'Not found'
    }
    lines = text.strip().split('\n')
    start_index = next((i for i, l in enumerate(lines) if l.strip().startswith("METHODOLOGY:")), -1)
    if start_index == -1:
        return sections

    current_section = None
    for line in lines[start_index:]:
        line_stripped = line.strip()
        if line_stripped.startswith("METHODOLOGY:"):
            current_section = 'methodology'
            sections[current_section] = line_stripped.replace("METHODOLOGY:", "").strip()
        elif line_stripped.startswith("CONTRIBUTIONS:"):
            current_section = 'contributions'
            sections[current_section] = line_stripped.replace("CONTRIBUTIONS:", "").strip()
        elif line_stripped.startswith("LIMITATIONS:"):
            current_section = 'limitations'
            sections[current_section] = line_stripped.replace("LIMITATIONS:", "").strip()
        elif line_stripped.startswith("FUTURE WORK:"):
            current_section = 'future_work'
            sections[current_section] = line_stripped.replace("FUTURE WORK:", "").strip()
        elif current_section and line_stripped:
            sections[current_section] += "; " + line_stripped
    return sections

# --- LLM ANALYSIS HELPERS ---
def generate_summary_for_paper(paper_text):
    """Generates a summary using the LLM."""
    if model is None: return "LLM service not configured."
    try:
        prompt = f"Generate a concise, one-paragraph summary of the following research paper text. Focus on the core objective, methodology, and key findings.\n\n---\nPAPER TEXT:\n{paper_text}"
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        return f"Error generating summary: {e}"

def generate_gaps_for_paper(paper_text):
    """Generates research gaps analysis using the LLM."""
    if model is None: return {}
    try:
        prompt = f"""You are an expert academic research assistant. Analyze the following research paper text and provide a structured analysis. Format your response EXACTLY as follows, with each point on a new line and items separated by semicolons:

METHODOLOGY: [Briefly describe the research methodology in one sentence]
CONTRIBUTIONS: [List 2-3 main contributions of this work as semicolon-separated points]
LIMITATIONS: [Identify 2-3 potential limitations of this study as semicolon-separated points]
FUTURE WORK: [Propose 2-3 specific research questions for future work as semicolon-separated points]

---
PAPER TEXT:
{paper_text}"""
        response = model.generate_content(prompt)
        return parse_llm_response(response.text)
    except Exception as e:
        print(f"Error in gap analysis: {e}")
        return {}

# --- CORE FLASK ROUTES ---
@app.route("/")
def index():
    """Renders the homepage, displaying a list of uploaded papers."""
    conn = get_db_connection()
    if conn is None:
        return render_template("error.html", message="Failed to connect to the database.")
    papers = conn.execute("SELECT id, filename, title FROM papers ORDER BY id DESC").fetchall()
    conn.close()
    return render_template("index.html", papers=papers)


@app.route("/upload", methods=["POST"])
def upload():
    """Handles the PDF file upload, text extraction, and database insertion."""
    if "paper" not in request.files:
        flash("No file part in the request.", "error")
        return redirect(url_for('index'))
    file = request.files["paper"]
    if file.filename == "":
        flash("No file selected for upload.", "error")
        return redirect(url_for('index'))

    if file and file.filename.endswith(".pdf"):
        filename = secure_filename(file.filename)
        base, ext = os.path.splitext(filename)
        unique_filename = f"{base}_{uuid.uuid4().hex[:8]}{ext}"
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], unique_filename)
        file.save(filepath)

        try:
            with fitz.open(filepath) as doc:
                full_text = "".join(page.get_text("text") for page in doc)
                metadata = doc.metadata
                title = metadata.get("title", "") or "Unknown Title"
                authors = metadata.get("author", "Unknown Authors")

            conn = get_db_connection()
            if conn is None:
                return render_template("error.html", message="Failed to connect to the database.")
            conn.execute(
                "INSERT INTO papers (filename, title, authors, full_text) VALUES (?, ?, ?, ?)",
                (unique_filename, title, authors, full_text)
            )
            conn.commit()
            conn.close()
            flash("Paper uploaded and extracted successfully!", "success")
        except Exception as e:
            flash(f"Error processing PDF: {e}", "error")
    else:
        flash("Invalid file type. Please upload a PDF.", "error")
    return redirect(url_for("index"))


@app.route("/paper/<int:paper_id>")
def paper_detail(paper_id):
    """Displays the detailed view, generating analysis if it's missing."""
    conn = get_db_connection()
    if conn is None:
        return redirect(url_for('index'))
    
    paper = conn.execute("SELECT * FROM papers WHERE id = ?", (paper_id,)).fetchone()

    # --- AUTOMATIC ANALYSIS LOGIC ---
    needs_update = not paper['summary'] or not paper['contributions']
    if needs_update and model:
        flash("First time viewing: Generating summary and analysis...", "success")
        paper_text = paper['full_text'][:15000]
        
        # Generate Summary
        summary = generate_summary_for_paper(paper_text)
        
        # Generate Gaps Analysis
        parsed_data = generate_gaps_for_paper(paper_text)

        # Update database
        conn.execute(
            """UPDATE papers SET summary = ?, contributions = ?, limitations = ?, 
               future_work = ?, methodology = ? WHERE id = ?""",
            (
                summary,
                parsed_data.get('contributions', paper['contributions']),
                parsed_data.get('limitations', paper['limitations']),
                parsed_data.get('future_work', paper['future_work']),
                parsed_data.get('methodology', paper['methodology']),
                paper_id
            )
        )
        conn.commit()
        # Fetch the newly updated record to display
        paper = conn.execute("SELECT * FROM papers WHERE id = ?", (paper_id,)).fetchone()

    conn.close()
    if paper is None:
        flash("Paper not found.", "error")
        return redirect(url_for('index'))
    
    return render_template("paper_detail.html", paper=paper)


@app.route("/search")
def search():
    """Handles keyword-based search across papers."""
    query = request.args.get('query', '').strip()
    if not query:
        return redirect(url_for('index'))

    conn = get_db_connection()
    if conn is None:
        return render_template("error.html", message="Failed to connect to the database.")

    search_term = f"%{query}%"
    papers = conn.execute(
        "SELECT id, filename, title, authors FROM papers WHERE LOWER(title) LIKE LOWER(?) OR LOWER(full_text) LIKE LOWER(?)",
        (search_term, search_term)
    ).fetchall()
    conn.close()
    return render_template("search_results.html", papers=papers, query=query)


@app.route("/delete/<int:paper_id>", methods=["POST"])
def delete(paper_id):
    """Deletes a paper from the database and the filesystem."""
    conn = get_db_connection()
    if conn is None:
        return redirect(url_for('index'))
    
    paper = conn.execute("SELECT filename FROM papers WHERE id = ?", (paper_id,)).fetchone()
    
    if paper:
        conn.execute("DELETE FROM papers WHERE id = ?", (paper_id,))
        conn.commit()
        try:
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], paper['filename'])
            if os.path.exists(filepath):
                os.remove(filepath)
            flash("Paper deleted successfully!", "success")
        except Exception as e:
            flash(f"Error deleting file: {e}", "error")
    else:
        flash("Paper not found.", "error")
        
    conn.close()
    return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(debug=True)

