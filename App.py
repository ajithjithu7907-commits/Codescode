import os
import json
import streamlit as st
import requests
from typing import Optional

# Streamlit GenAI Study Material App
# ---------------------------------
# This app sends prompts to a Hugging Face model (inference API) and provides
# multiple utilities for study material: summarization, quiz generation,
# flashcards, explanations, and notes expansion.
#
# Usage:
# 1. Set your Hugging Face API token in the sidebar or export HF_TOKEN env var.
# 2. Set the model ID. The user-provided model id is "ibm 3.2 2 b" —
#    this app will try that string as-is and also a common slug fallback
#    (e.g. "ibm/3.2-2b") if the first attempt fails.
# 3. Enter or upload study material and choose a task.

# ---------- Configuration ----------
DEFAULT_MODEL_GUESS = "ibm 3.2 2 b"  # user-provided string (kept verbatim)
COMMON_MODEL_FALLBACK = "ibm/3.2-2b"  # a likely slug version
HF_API_URL_TEMPLATE = "https://api-inference.huggingface.co/models/{model_id}"

# ---------- Helper functions ----------

def get_hf_api_token() -> Optional[str]:
    # Priority: Streamlit session input -> environment variable
    token = st.session_state.get("hf_token") if "hf_token" in st.session_state else None
    if not token:
        token = os.environ.get("HF_TOKEN")
    return token


def call_hf_inference(model_id: str, prompt: str, hf_token: str, max_tokens: int = 512, temperature: float = 0.2) -> str:
    """Call the Hugging Face inference API using the text generation endpoint.
    Returns the raw text output (best-effort parsing).
    """
    url = HF_API_URL_TEMPLATE.format(model_id=model_id)
    headers = {"Authorization": f"Bearer {hf_token}", "Accept": "application/json"}
    payload = {
        "inputs": prompt,
        "parameters": {"max_new_tokens": max_tokens, "temperature": temperature},
        "options": {"wait_for_model": True}
    }

    resp = requests.post(url, headers=headers, json=payload, timeout=120)
    if resp.status_code == 200:
        try:
            data = resp.json()
            # HF sometimes returns a list of generations or a dict with 'generated_text'
            if isinstance(data, list):
                # Common structure: [{'generated_text': '...'}]
                if len(data) > 0 and isinstance(data[0], dict) and "generated_text" in data[0]:
                    return data[0]["generated_text"]
                # otherwise flatten
                return json.dumps(data, indent=2)
            elif isinstance(data, dict):
                if "generated_text" in data:
                    return data["generated_text"]
                # sometimes text is nested in 'outputs'
                if "outputs" in data:
                    return json.dumps(data["outputs"], indent=2)
                return json.dumps(data, indent=2)
            else:
                return str(data)
        except ValueError:
            return resp.text
    else:
        raise RuntimeError(f"Hugging Face API error {resp.status_code}: {resp.text}")


# ---------- Prompt templates ----------

PROMPTS = {
    "Summarize": (
        "Summarize the following study material into a concise, well-structured summary with headings and bullet points:\n\n{content}"
    ),

    "Generate Quiz (MCQ)": (
        "Create 10 multiple-choice questions (with 4 options each and the correct answer indicated) from the following study material. Keep questions varied in difficulty and include brief explanations for the correct answers:\n\n{content}"
    ),

    "Create Flashcards": (
        "Generate flashcards for the following study material. Output as Q: ... \nA: ... pairs, one pair per line. Aim for 20 concise flashcards focusing on key facts and concepts.\n\n{content}"
    ),

    "Explain Like I'm 5": (
        "Explain the core ideas of the following study material as if to a curious 5-year-old, using simple analogies and short sentences:\n\n{content}"
    ),

    "Expand Notes": (
        "Expand the following terse notes into full, textbook-style explanatory notes with examples and small diagrams described in text (no images). Use clear headings and numbered lists where helpful:\n\n{content}"
    ),
}


# ---------- Streamlit UI ----------

def main():
    st.set_page_config(page_title="GenAI Study Helper (Streamlit)", layout="wide")
    st.title("GenAI Study Helper — Streamlit")

    with st.sidebar:
        st.header("Settings")
        hf_token_input = st.text_input("Hugging Face API token (or set HF_TOKEN env var)", type="password")
        if hf_token_input:
            st.session_state["hf_token"] = hf_token_input
        model_id = st.text_input("Model ID", value=DEFAULT_MODEL_GUESS)
        max_tokens = st.slider("Max tokens (response length)", min_value=64, max_value=2048, value=512, step=64)
        temperature = st.slider("Temperature (creativity)", min_value=0.0, max_value=1.0, value=0.2, step=0.05)
        task = st.selectbox("Task", options=list(PROMPTS.keys()))

        st.markdown("---")
        st.markdown("**Notes**:\n- Provide a valid Hugging Face token if you want to use the hosted inference API.\n- If the provided model id fails, the app will attempt a fallback guess.\n- For offline/self-hosted usage, see the README instructions below.")

    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("Study material input")
        text_input = st.text_area("Paste textbook excerpt, lecture notes or upload a file (pdf/txt).", height=300)
        uploaded_file = st.file_uploader("Upload a text file (txt, md) or small PDF", type=["txt", "md", "pdf"])

        if uploaded_file is not None:
            # Try to extract text simply for txt/md; for pdf we read bytes and attempt simple extraction
            try:
                if uploaded_file.type == "application/pdf":
                    # simple PDF handling: attempt to read text via PyPDF2 if available later when running
                    import io
                    from PyPDF2 import PdfReader
                    reader = PdfReader(io.BytesIO(uploaded_file.getvalue()))
                    pages = [p.extract_text() for p in reader.pages]
                    file_text = "\n\n".join([p for p in pages if p])
                else:
                    file_text = uploaded_file.getvalue().decode("utf-8")
                # append to text area content
                if text_input:
                    text_input = text_input + "\n\n" + file_text
                else:
                    text_input = file_text
                st.success("File loaded into input area")
            except Exception as e:
                st.warning(f"Could not automatically extract file text: {e}")

        example_shortcuts = st.expander("Examples / quick paste")
        with example_shortcuts:
            st.markdown("- Paste a chapter excerpt or lecture transcript.\n- Tip: keep each request under ~10,000 words for best results.")

        run = st.button("Generate")

    with col2:
        st.subheader("Output")
        output_holder = st.empty()

    if run:
        hf_token = get_hf_api_token()
        if not hf_token:
            st.error("Hugging Face API token not provided. Set it in the sidebar or as HF_TOKEN environment variable.")
            return

        content = (text_input or "").strip()
        if not content:
            st.error("Please provide some study material (paste or upload a file).")
            return

        prompt_template = PROMPTS.get(task)
        prompt = prompt_template.format(content=content)

        # Attempt primary model id, else fallback
        model_attempts = [model_id]
        if model_id != COMMON_MODEL_FALLBACK:
            model_attempts.append(COMMON_MODEL_FALLBACK)

        last_err = None
        result = None
        for mid in model_attempts:
            try:
                with st.spinner(f"Calling model {mid} ..."):
                    result_text = call_hf_inference(mid, prompt, hf_token, max_tokens=max_tokens, temperature=temperature)
                    result = result_text
                    st.success(f"Generated using model: {mid}")
                    break
            except Exception as e:
                last_err = e
                st.warning(f"Model {mid} failed: {e}")

        if result is None:
            st.error(f"All model attempts failed. Last error: {last_err}")
            return

        # Display result and provide a download
        with col2:
            st.markdown("### Generated Output")
            st.code(result)
            st.download_button("Download output as .txt", data=result, file_name="genai_output.txt")

        # Optionally create short action items
        st.markdown("---")
        st.markdown("**Quick actions**:")
        if st.button("Create PDF of output"):
            try:
                from fpdf import FPDF
                pdf = FPDF()
                pdf.set_auto_page_break(auto=True, margin=15)
                pdf.add_page()
                pdf.set_font("Arial", size=12)
                for line in result.splitlines():
                    pdf.multi_cell(0, 8, line)
                out_path = "genai_output.pdf"
                pdf.output(out_path)
                with open(out_path, "rb") as f:
                    st.download_button("Download PDF", f, file_name=out_path)
            except Exception as e:
                st.warning(f"Could not create PDF: {e}. Try installing fpdf (pip install fpdf).")


if __name__ == "__main__":
    main()
  
