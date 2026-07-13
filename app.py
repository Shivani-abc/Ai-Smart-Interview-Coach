import os
import streamlit as st
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

# ----------------------------------------------------
# 1. Initialize Gemini Client & Models
# ----------------------------------------------------
# The SDK automatically looks for the GEMINI_API_KEY environment variable.
try:
    client = genai.Client()
except Exception as e:
    st.error("Please set the GEMINI_API_KEY environment variable.")
    st.stop()

# Using the recommended model for general text tasks
MODEL_ID = 'gemini-2.5-flash'

# ----------------------------------------------------
# 2. Define Pydantic Schemas for Structured Output
# ----------------------------------------------------
class InterviewQuestion(BaseModel):
    question: str = Field(description="The interview question generated for the candidate.")
    intent: str = Field(description="What the interviewer is trying to look for or evaluate with this question.")

class EvaluationResult(BaseModel):
    score: int = Field(description="An overall score out of 10 for the user's response.")
    strengths: list[str] = Field(description="List of positive aspects observed in the answer.")
    weaknesses: list[str] = Field(description="List of areas needing improvement or missing points.")
    star_evaluation: str = Field(description="Analysis of how well the user applied the STAR method (Situation, Task, Action, Result).")
    better_alternative: str = Field(description="An example of how the user could have phrased or structured a much better answer.")

# ----------------------------------------------------
# 3. App State Initialization
# ----------------------------------------------------
if "question_data" not in st.session_state:
    st.session_state.question_data = None
if "evaluation_data" not in st.session_state:
    st.session_state.evaluation_data = None

# ----------------------------------------------------
# 4. Streamlit UI Layout
# ----------------------------------------------------
st.set_page_config(page_title="AI Smart Interview Coach", layout="centered")
st.title("🤖 AI Smart Interview Coach")
st.caption("Perfect your interviewing skills with structured AI feedback.")

st.sidebar.header("📋 Setup Interview")
role = st.sidebar.text_input("Job Role", placeholder="e.g., Frontend Engineer, Product Manager")
experience = st.sidebar.selectbox("Experience Level", ["Intern / Entry-level", "Junior", "Mid-level", "Senior"])
job_desc = st.sidebar.text_area("Job Description / Core Skills (Optional)", placeholder="Paste key requirements or skills here...")

# Action: Generate Question
if st.sidebar.button("✨ Generate Interview Question", use_container_width=True):
    if not role:
        st.sidebar.error("Please provide a Job Role first!")
    else:
        with st.spinner("Formulating a realistic interview question..."):
            prompt = f"""
            Generate a realistic, role-specific interview question based on the following:
            Role: {role}
            Experience Level: {experience}
            Context/Skills: {job_desc if job_desc else 'Standard interview expectations'}
            
            Provide a blend of technical capability testing or behavioral situational testing fitting for this role.
            """
            
            # Enforce structured output via Pydantic
            response = client.models.generate_content(
                model=MODEL_ID,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=InterviewQuestion,
                    temperature=0.7
                ),
            )
            
            # Parse response into session state
            st.session_state.question_data = InterviewQuestion.model_validate_json(response.text)
            st.session_state.evaluation_data = None  # Reset previous evaluation

# ----------------------------------------------------
# 5. Main Screen Workflow
# ----------------------------------------------------
if st.session_state.question_data:
    st.info(f"🎯 **Target Intent:** {st.session_state.question_data.intent}")
    
    st.subheader("📝 Interview Question:")
    st.markdown(f"### {st.session_state.question_data.question}")
    
    st.write("---")
    
    # User Response Capture
    user_answer = st.text_area(
        "Type your response below:", 
        height=200, 
        placeholder="Structure your answer clearly. Try using the STAR methodology for behavioral questions..."
    )
    
    if st.button("🚀 Submit Answer for Evaluation", type="primary"):
        if not user_answer.strip():
            st.warning("Please type an answer before submitting.")
        else:
            with st.spinner("Analyzing your response with the AI Feedback Engine..."):
                eval_prompt = f"""
                You are a strict and elite hiring manager interviewing a candidate for a {role} role ({experience} level).
                
                Interview Question Asked: {st.session_state.question_data.question}
                Candidate's Response: {user_answer}
                
                Evaluate the candidate's answer thoroughly. Look for technical accuracy, structure, clarity, and whether they addressed the question's core intent. 
                Specifically evaluate how well they followed the STAR (Situation, Task, Action, Result) methodology if applicable.
                """
                
                # Enforce structured output for evaluation metrics
                eval_response = client.models.generate_content(
                    model=MODEL_ID,
                    contents=eval_prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=EvaluationResult,
                        temperature=0.2 # Lower temperature for analytical reliability
                    )
                )
                
                st.session_state.evaluation_data = EvaluationResult.model_validate_json(eval_response.text)

# ----------------------------------------------------
# 6. Display Performance Dashboard
# ----------------------------------------------------
if st.session_state.evaluation_data:
    st.success("📊 Evaluation Complete!")
    
    # Score Display
    score = st.session_state.evaluation_data.score
    st.metric(label="Overall Performance Score", value=f"{score} / 10")
    st.progress(score * 10) # 0-100 scale for progress bar
    
    # Columns for Strengths & Weaknesses
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### 👍 What Went Well")
        for strength in st.session_state.evaluation_data.strengths:
            st.markdown(f"- {strength}")
            
    with col2:
        st.markdown("### ⚠️ Areas to Improve")
        for weakness in st.session_state.evaluation_data.weaknesses:
            st.markdown(f"- {weakness}")
            
    st.write("---")
    
    # Methodology & Perfect Answer Review
    st.markdown("### 🗺️ Structure & STAR Methodology Review")
    st.write(st.session_state.evaluation_data.star_evaluation)
    
    st.markdown("### 💡 Ideal Response Alternative")
    st.info(st.session_state.evaluation_data.better_alternative)

else:
    if not st.session_state.question_data:
        st.info("Please configure the job role in the sidebar and click **Generate Interview Question** to begin.")

