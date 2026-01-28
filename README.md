AI Interview Coach

A Research-Driven Mock Interview & Answer Evaluation System

📌 Overview

AI Interview Coach is an NLP-powered interview preparation platform designed to evaluate, improve, and simulate real interview answers for Behavioral (STAR) and Technical (ML / Data Science) interviews.

Unlike simple keyword checkers, this system combines semantic understanding, structural analysis, and interviewer-style feedback to replicate how real interviewers evaluate candidates.

🎯 Key Features
🔹 Dual Mode System

General Q&A Mode – Ask any interview question and get detailed evaluation

Mock Interview Mode – Structured interview flow with predefined questions, levels, and progress tracking

🔹 Intelligent Answer Evaluation

Each answer is evaluated using multiple dimensions:

Semantic Relevance (BERT embeddings)

STAR Structure Completeness

Technical Depth

Clarity & Conciseness

Signal-to-Noise Ratio

Final output includes:

Overall score (0–100)

Metric-wise breakdown

Clear verdict (Strong Hire / Borderline / No Hire)

🔹 Advanced Feedback (Differentiator)
❌ Worst Sentence Detector

Identifies the lowest-impact sentence that weakens the answer.

✂️ Adaptive Rewrite Engine

Generates a high-impact rewritten answer optimized for:

Interviewer attention

Conciseness

Measurable impact
(Targets a 100/100 style response)

🎯 STAR Completeness Gauge

Visual indicator showing how well Situation, Task, Action, and Result are covered.

🔹 Interview Drift Detection

Detects where the answer goes off-topic by comparing each sentence with the question semantically.

Example:

“Attention likely dropped after sentence 4.”

🔹 Interviewer Memory Trace

Simulates what an interviewer is likely to:

✅ Remember

⚠️ Hold against you

This mirrors real human interview behavior.

🔹 Dynamic Follow-Up Questions

Automatically generates context-aware follow-up questions based on:

Missing metrics

Vague language

Weak STAR structure

Over-explaining

🔹 Mock Interview System

Beginner / Intermediate / Advanced levels

Behavioral & Technical tracks

Next / Previous question navigation

Cumulative performance tracking

🧪 Research-Oriented Design

The scoring logic is inspired by human interviewer evaluation patterns and validated using:

Semantic similarity models (Sentence-BERT)

Heuristic scoring for structure and clarity

Signal vs noise analysis for communication quality

The goal is not just correctness — but conviction and clarity, which is how real interviews work.

📊 Why This Is Different from ChatGPT
Feature	AI Interview Coach	ChatGPT
STAR structure validation	✅	❌
Sentence-level feedback	✅	❌
Drift detection	✅	❌
Interviewer memory simulation	✅	❌
Mock interview flow	✅	❌
Hiring verdict simulation	✅	❌

This tool is purpose-built for interviews, not general conversation.

🛠️ Tech Stack

Python

Sentence-Transformers (BERT embeddings)

Gradio (UI)

Matplotlib

FPDF

Torch

🚀 Deployment

The project is deployed using Hugging Face Spaces with Gradio UI.

To run locally:

pip install -r requirements.txt
python app.py
