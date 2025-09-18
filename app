# ==============================================================
# EchoVerse: Tone-Adaptive Rewriting with Granite + gTTS Narration
# ==============================================================
# Features:
# 1) Tone-Adaptive Rewriting (Neutral / Suspenseful / Inspiring)
# 2) Natural-sounding Audio Narration (gTTS)
# 3) Play & Download MP3 in Colab
# 4) Side-by-Side Original vs Rewritten
# ==============================================================

# -----------------------
# 0) Install Dependencies
# -----------------------
!pip install -q transformers accelerate safetensors
!pip install -q torch
!pip install -q pandas
!pip install -q gTTS
!pip install -q sentencepiece
!pip install -q huggingface_hub

# -----------------------
# 1) Imports
# -----------------------
import os, textwrap
import torch
import pandas as pd
from gtts import gTTS
from pathlib import Path
from IPython.display import display, HTML, Audio
from google.colab import files
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, pipeline, GenerationConfig
)

# -----------------------
# 2) Helpers
# -----------------------
def is_gpu():
    return torch.cuda.is_available()

def device_str():
    return "cuda" if is_gpu() else "cpu"

def chunk_text(text, max_chars=1500):
    """Split long text into safe chunks for generation"""
    text = text.strip()
    if len(text) <= max_chars:
        return [text]
    return [text[i:i+max_chars] for i in range(0, len(text), max_chars)]

# -----------------------
# 3) Load Granite Model
# -----------------------
MODEL_ID = "ibm-granite/granite-3.3-2b-instruct"

def load_model():
    print(f"Loading {MODEL_ID} on {device_str()} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        device_map="auto" if is_gpu() else None,
        torch_dtype=torch.float16 if is_gpu() else None,
        low_cpu_mem_usage=True,
    )
    gen_cfg = GenerationConfig(
        max_new_tokens=512,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.05,
        eos_token_id=tokenizer.eos_token_id,
    )
    txt_pipe = pipeline("text-generation", model=model, tokenizer=tokenizer,
                        device=0 if is_gpu() else -1) # Removed generation_config here
    print("✅ Granite model loaded.")
    return txt_pipe, tokenizer

txt_pipe, tokenizer = load_model()

# -----------------------
# 4) Tone-Adaptive Rewriting
# -----------------------
TONE_GUIDE = {
    "Neutral": "Rewrite the text in a clear, neutral, professional tone.",
    "Suspenseful": "Rewrite the text with a suspenseful tone, building tension while keeping meaning intact.",
    "Inspiring": "Rewrite the text in an inspiring and motivational tone while keeping the meaning intact."
}

def rewrite_chunk(pipe, text, tone):
    """Rewrite one chunk with prompt chaining"""
    inst = TONE_GUIDE[tone]
    prompt = f"{inst}\n\nOriginal:\n{text}\n\nRewritten:"
    out = pipe(prompt, max_new_tokens=400)[0]["generated_text"]
    return out.replace(prompt, "").strip()

def rewrite_text(pipe, text, tone):
    """Rewrite full text in chunks"""
    chunks = chunk_text(text)
    out_chunks = [rewrite_chunk(pipe, c, tone) for c in chunks]
    return "\n\n".join(out_chunks)

# -----------------------
# 5) Text-to-Speech (gTTS)
# -----------------------
def text_to_speech(text, filename="echoverse.mp3"):
    tts = gTTS(text, lang="en")
    tts.save(filename)
    return filename

def play_audio(file_path):
    display(Audio(file_path, autoplay=False))
    display(HTML(f'<a href="{file_path}" download>⬇ Download MP3</a>'))

# -----------------------
# 6) Interface
# -----------------------
DEFAULT_TEXT = """EchoVerse is a generative AI system that transforms text into expressive audio.
It ensures accessibility and convenience by rewriting content in different tones and narrating it into speech."""

def run_echoverse():
    print("Options: [1] Upload .txt  [2] Paste text  [3] Use sample text")
    choice = input("Enter choice (1/2/3): ").strip() or "3"

    if choice == "1":
        uploaded = files.upload()
        fname = list(uploaded.keys())[0]
        with open(fname, "r", encoding="utf-8") as f:
            text = f.read()
    elif choice == "2":
        print("Paste text (finish with Enter):")
        lines = []
        while True:
            try:
                line = input()
            except EOFError:
                break
            if not line: break
            lines.append(line)
        text = "\n".join(lines)
    else:
        text = DEFAULT_TEXT

    print("\nChoose tone: Neutral / Suspenseful / Inspiring")
    tone = input("Tone: ").strip().capitalize() or "Neutral"
    if tone not in TONE_GUIDE:
        tone = "Neutral"

    print(f"\n--- Rewriting text in {tone} tone ---")
    rewritten = rewrite_text(txt_pipe, text, tone)
    print("✅ Rewrite complete.\n")

    # Side-by-side comparison
    df = pd.DataFrame({"Original": [text], "Rewritten": [rewritten]})
    display(HTML("<h3>Comparison: Original vs Rewritten</h3>"))
    display(df.style.set_properties(**{'white-space':'pre-wrap'}))

    # Generate audio
    print("\n🔊 Generating audio...")
    mp3_file = text_to_speech(rewritten)
    play_audio(mp3_file)

    print("\n=== Done! ===")
    print(f"Tone: {tone}\nMP3 saved at: {mp3_file}")

# -----------------------
# 7) 🔥 Test Run
# -----------------------
run_echoverse()

!pip install gradio gTTS
import gradio as gr
import os

# Dummy rewrite function (replace with Granite model call)
def rewrite_text(pipe, text, tone):
    return f"[{tone}] {text}"

# Simple TTS with gTTS
def text_to_speech(text):
    from gtts import gTTS
    filename = "output.mp3"
    tts = gTTS(text=text, lang="en")
    tts.save(filename)
    return filename

DEFAULT_TEXT = "This is a sample default text."
TONE_GUIDE = ["Neutral", "Suspenseful", "Inspiring"]

def echoverse_interface(text, file, tone):
    # If file is uploaded, read from it
    if file is not None:
        with open(file.name, "r", encoding="utf-8") as f:
            text = f.read()

    # If no text, use default
    if not text.strip():
        text = DEFAULT_TEXT

    # Fallback for invalid tone
    if tone not in TONE_GUIDE:
        tone = "Neutral"

    # Rewrite text
    rewritten = rewrite_text(None, text, tone)

    # Convert to audio
    mp3_file = text_to_speech(rewritten)

    return rewritten, mp3_file

with gr.Blocks() as demo:
    gr.Markdown("## 🎙️ EchoVerse: Tone-Adaptive Rewriting + Narration")

    with gr.Row():
        with gr.Column():
            text_input = gr.Textbox(
                label="Enter Text",
                placeholder="Paste or type your text here...",
                lines=8
            )
            file_input = gr.File(
    label="Upload .txt File",
    type="filepath",
    file_types=[".txt"]

            )
            tone_input = gr.Radio(
                choices=TONE_GUIDE,
                value="Neutral",
                label="Select Tone"
            )
            run_btn = gr.Button("✨ Rewrite & Narrate")

        with gr.Column():
            rewritten_output = gr.Textbox(
                label="Rewritten Text",
                lines=8
            )
            audio_output = gr.Audio(
                label="Generated Narration",
                type="filepath"
            )

    run_btn.click(
        fn=echoverse_interface,
        inputs=[text_input, file_input, tone_input],
        outputs=[rewritten_output, audio_output]
    )

demo.launch(debug=True, share=True)
