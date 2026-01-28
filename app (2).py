from sentence_transformers import SentenceTransformer, util
import gradio as gr
import re

# ================= MODEL =================
model = SentenceTransformer("all-MiniLM-L6-v2")

# ================= QUESTION BANK =================
QUESTION_BANK = {
    "Behavioral": {
        "Beginner": [
            "Tell me about a challenge you overcame.",
            "Describe influencing a decision."
        ],
        "Advanced": [
            "Describe a transformational change you led."
        ]
    },
    "Technical": {
        "Beginner": [
            "Explain overfitting in ML."
        ],
        "Advanced": [
            "How do you handle model drift?"
        ]
    }
}

# ================= IDEAL SIGNALS =================
IDEAL_ANSWERS = {
    "Behavioral": "situation task action result impact leadership",
    "Technical": "model data algorithm monitoring evaluation retraining drift"
}
ideal_embeddings = {
    k: model.encode(v, convert_to_tensor=True)
    for k, v in IDEAL_ANSWERS.items()
}

STAR_KEYS = ["situation", "task", "action", "result"]
TECH_KEYS = ["model", "data", "algorithm", "monitor", "drift", "training"]

# ================= STATE =================
class Session:
    def __init__(self):
        self.questions = []
        self.index = 0
        self.memory = []

session = Session()

# ================= UTIL =================
def split_lines(txt):
    return [l.strip() for l in re.split(r"[.\n]", txt) if len(l.strip()) > 4]

def line_score(line):
    s = 0
    if any(k in line.lower() for k in STAR_KEYS): s += 3
    if any(k in line.lower() for k in TECH_KEYS): s += 3
    if re.search(r"\d+|%", line): s += 2
    return s

def star_bar(ans):
    c = sum(1 for k in STAR_KEYS if k in ans.lower())
    return f"STAR: {'█'*c}{'░'*(4-c)} ({c*25}%)"

def detect_drift(ans):
    if len(ans.split()) < 40:
        return "⚠️ High drift: answer too shallow."
    if sum(1 for k in TECH_KEYS if k in ans.lower()) < 2:
        return "⚠️ Concept drift: lacks domain signals."
    return "✅ No drift detected."

def rewrite_to_ideal(question, qtype):
    if qtype == "Technical":
        return (
            "I monitor model drift by tracking feature distributions, prediction confidence, "
            "and live performance metrics. When drift is detected, I identify whether it is "
            "data or concept drift, retrain using recent data, validate via A/B testing, "
            "and redeploy to restore accuracy while controlling risk."
        )
    return (
        "I identified the situation, defined my responsibility, took clear actions, "
        "and delivered measurable impact. I reflected on learnings and scaled the outcome."
    )

def follow_up(ans, qtype):
    if qtype == "Technical" and "monitor" in ans.lower():
        return "How do you decide drift thresholds in production?"
    if qtype == "Behavioral" and "impact" in ans.lower():
        return "How did stakeholders react to your decision?"
    return "Can you go deeper into your reasoning?"

# ================= CORE EVAL =================
def evaluate(qtype, question, answer):
    if not answer.strip():
        return "⚠️ Please answer the question."

    session.memory.append(answer)

    sem = int(util.cos_sim(
        model.encode(answer, convert_to_tensor=True),
        ideal_embeddings[qtype]
    ).item() * 50)

    star = sum(1 for k in STAR_KEYS if k in answer.lower()) * 10
    tech = sum(1 for k in TECH_KEYS if k in answer.lower()) * 6
    clarity = min(20, len(answer.split()) // 5)

    final = min(100, sem + star + tech + clarity)

    lines = split_lines(answer)
    worst = min(lines, key=line_score, default="N/A")
    best = max(lines, key=line_score, default="N/A")

    return f"""
FINAL SCORE: {final}/100

BERT Semantic: {sem}
STAR Score: {star}
Technical Depth: {tech}
Clarity: {clarity}

{star_bar(answer)}

🟢 Best Line:
{best}

🔴 Worst Line:
{worst}

Drift Check:
{detect_drift(answer)}

100/100 Answer:
{rewrite_to_ideal(question, qtype)}

Suggested Follow-up:
{follow_up(answer, qtype)}

Memory Stored: {len(session.memory)}
"""

# ================= MOCK =================
def start_mock(qtype, level):
    session.questions = QUESTION_BANK[qtype][level]
    session.index = 0
    return session.questions[0], "0%"

def next_q():
    session.index = min(len(session.questions)-1, session.index+1)
    return session.questions[session.index], f"{int((session.index+1)/len(session.questions)*100)}%"

def prev_q():
    session.index = max(0, session.index-1)
    return session.questions[session.index], f"{int((session.index+1)/len(session.questions)*100)}%"

# ================= UI =================
with gr.Blocks() as demo:
    gr.Markdown("## 🧠 AI Interview Coach")

    with gr.Tab("General Q&A"):
        qtype1 = gr.Dropdown(["Behavioral","Technical"], value="Technical")
        question1 = gr.Textbox(label="Question")
        answer1 = gr.Textbox(lines=5, label="Your Answer")
        out1 = gr.Textbox(lines=15)
        with gr.Row():
            gr.Button("Previous").click(lambda: None, None, None)
            gr.Button("Evaluate").click(evaluate,[qtype1,question1,answer1],out1)
            gr.Button("Next").click(lambda: None, None, None)

    with gr.Tab("Mock Interview"):
        qtype2 = gr.Dropdown(["Behavioral","Technical"])
        level = gr.Dropdown(["Beginner","Advanced"])
        start = gr.Button("Start")
        question2 = gr.Textbox(label="Question", interactive=False)
        progress = gr.Markdown("0%")
        answer2 = gr.Textbox(lines=5)
        feedback = gr.Textbox(lines=15)

        with gr.Row():
            gr.Button("Previous").click(prev_q,None,[question2,progress])
            gr.Button("Evaluate").click(evaluate,[qtype2,question2,answer2],feedback)
            gr.Button("Next").click(next_q,None,[question2,progress])

        start.click(start_mock,[qtype2,level],[question2,progress])

demo.launch()
