import gradio as gr
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import pandas as pd
import re

# -------------------------
# Load model and tokenizer
# -------------------------
model_name = "ibm-granite/granite-3.2-2b-instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto" if torch.cuda.is_available() else None
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

def generate_response(prompt, max_length=1024):
    """
    Generates a text response from the loaded language model based on a prompt.
    """
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    if torch.cuda.is_available():
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    response = response.replace(prompt, "").strip()  # remove repeated prompt
    return response

# -------------------------
# Quiz Generation
# -------------------------
def generate_quiz(topic, difficulty):
    """
    Generates a multiple-choice quiz on a given topic and difficulty.
    """
    prompt = (
        f"Generate a 5-question multiple-choice quiz about '{topic}' "
        f"at a '{difficulty}' difficulty level. "
        "For each question, provide 4 options (A, B, C, D) "
        "and specify the correct answer. "
        "Format clearly with 'Correct Answer: X'."
    )
    quiz_text = generate_response(prompt, max_length=1500)
    return quiz_text, quiz_text   # return for display + state

# -------------------------
# Quiz Submission & Scoring
# -------------------------
def submit_quiz(student_name, topic, difficulty, q1_ans, q2_ans, q3_ans, q4_ans, q5_ans, quiz_history_state, quiz_text):
    """
    Evaluates the student's submitted quiz and updates the dashboard state.
    """
    student_answers = [q1_ans, q2_ans, q3_ans, q4_ans, q5_ans]
    correct_answers = []
    questions = []
    feedback_list = []

    try:
        lines = quiz_text.split("\n")
        for line in lines:
            # Match questions
            if re.match(r"^\d+\.", line.strip()):
                questions.append(line.strip())
            # Match correct answers flexibly
            match = re.search(r"(Correct\s*Answer|Answer|Correct)\s*[:\-]\s*([A-D])", line, re.I)
            if match:
                correct_answers.append(match.group(2).strip())
    except Exception:
        return "❌ Error parsing the quiz. Please try again.", quiz_history_state

    if len(questions) != 5 or len(correct_answers) != 5:
        return "⚠️ Could not extract all questions/answers. Please generate a new quiz.", quiz_history_state

    # Scoring
    score = 0
    for i, ans in enumerate(student_answers):
        if ans.strip().upper() == correct_answers[i].upper():
            score += 1
            feedback_list.append(f"Q{i+1}: ✅ Correct!")
        else:
            feedback_list.append(f"Q{i+1}: ❌ Incorrect. Correct answer is {correct_answers[i]}.")

    score_percentage = (score / len(correct_answers)) * 100 if len(correct_answers) > 0 else 0

    # Update history
    current_history = quiz_history_state if quiz_history_state else []
    new_entry = {
        "student": student_name,
        "topic": topic,
        "difficulty": difficulty,
        "score": f"{score}/{len(correct_answers)}",
        "percentage": f"{score_percentage:.2f}%"
    }
    current_history.append(new_entry)

    feedback_string = "\n\n".join(feedback_list)
    return feedback_string, current_history

# -------------------------
# Educator Dashboard
# -------------------------
def get_educator_dashboard(quiz_history_state):
    """
    Displays the educator dashboard with quiz history.
    """
    if not quiz_history_state:
        return "No quiz data available yet.", None
    df = pd.DataFrame(quiz_history_state)
    return "Dashboard updated successfully.", df

# -------------------------
# Gradio Interface
# -------------------------
with gr.Blocks(css=".gradio-container { max-width: 1000px; margin: auto; padding: 20px; }") as app:
    gr.Markdown("# 🎓 EduTutor AI: Personalized Learning Platform")
    gr.Markdown("AI-powered platform for dynamic quiz generation, student assessment, and performance insights.")

    quiz_history_state = gr.State([])
    quiz_text_state = gr.State("")

    with gr.Tabs():
        # -------------------------
        # Student Portal
        # -------------------------
        with gr.TabItem("Student Portal"):
            gr.Markdown("### Personalized Learning Experience")
            with gr.Row():
                with gr.Column():
                    gr.Markdown("#### Google Classroom Sync")
                    gr.Textbox(label="Classroom Name", value="Mock Class 101", interactive=True)
                    gr.Textbox(label="Subject", value="Science", interactive=True)
                    difficulty_dropdown = gr.Dropdown(["Easy", "Medium", "Hard"], label="Quiz Difficulty", value="Medium")
                    topic_input = gr.Textbox(
                        label="Quiz Topic",
                        placeholder="e.g., Photosynthesis, The Solar System, Cellular Respiration",
                        lines=2
                    )
                    generate_btn = gr.Button("Generate Quiz")
                with gr.Column():
                    quiz_output = gr.Textbox(label="Generated Quiz", interactive=False, lines=20)

            with gr.Row():
                gr.Markdown("### Take the Quiz")
            student_name_input = gr.Textbox(label="Your Name", placeholder="Enter your name to submit your score")
            with gr.Row():
                q1_ans = gr.Textbox(label="Q1 Answer")
                q2_ans = gr.Textbox(label="Q2 Answer")
                q3_ans = gr.Textbox(label="Q3 Answer")
                q4_ans = gr.Textbox(label="Q4 Answer")
                q5_ans = gr.Textbox(label="Q5 Answer")

            submit_btn = gr.Button("Submit Answers")
            feedback_output = gr.Textbox(label="Your Feedback", lines=10, interactive=False)

        # -------------------------
        # Educator Dashboard
        # -------------------------
        with gr.TabItem("Educator Dashboard"):
            gr.Markdown("### Real-time Performance Insights")
            refresh_dashboard_btn = gr.Button("Refresh Dashboard")
            dashboard_output_text = gr.Textbox(label="Dashboard Status", interactive=False)
            dashboard_output_df = gr.DataFrame(
                headers=["Student", "Topic", "Difficulty", "Score", "Percentage"],
                interactive=False
            )

    # -------------------------
    # Event Handlers
    # -------------------------
    generate_btn.click(
        generate_quiz,
        inputs=[topic_input, difficulty_dropdown],
        outputs=[quiz_output, quiz_text_state]
    )

    submit_btn.click(
        submit_quiz,
        inputs=[
            student_name_input,
            topic_input,
            difficulty_dropdown,
            q1_ans,
            q2_ans,
            q3_ans,
            q4_ans,
            q5_ans,
            quiz_history_state,
            quiz_text_state
        ],
        outputs=[feedback_output, quiz_history_state]
    )

    refresh_dashboard_btn.click(
        get_educator_dashboard,
        inputs=[quiz_history_state],
        outputs=[dashboard_output_text, dashboard_output_df]
    )

app.launch(share=True)
