import spaces  # MUST be imported before torch and transformers
import time
import torch
import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

MODEL_PATH = "bhai2000/RoleExtract-gemma-3-270m-v1"

# 1. Load model and tokenizer at module scope for ZeroGPU
loaded_model = AutoModelForCausalLM.from_pretrained(
    pretrained_model_name_or_path=MODEL_PATH,
    torch_dtype=torch.bfloat16,
    attn_implementation="eager"
).to("cuda")
loaded_model.eval()

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
eot_token_id = tokenizer.convert_tokens_to_ids("<end_of_turn>")

pipe = pipeline(
    "text-generation",
    model=loaded_model,
    tokenizer=tokenizer
)

# 2. Exact schema & parser functions used during training (prevents train/serving skew)
LIST_FIELDS = ["locations", "countries", "hiring_countries", "technologies"]
INT_FIELDS = ["salary_min", "salary_max", "experience_years_min"]
BOOL_FIELDS = ["salary_gross", "visa_sponsorship", "relocation_package", "has_equity"]

ALL_FIELDS = [
    "role", "role_family", "seniority", "employment_type",
    "work_mode", "remote_scope", "locations", "countries",
    "hiring_countries", "salary_min", "salary_max",
    "salary_currency", "salary_period", "salary_gross",
    "experience_years_min", "visa_sponsorship",
    "relocation_package", "has_equity", "technologies"
]


def format_input(title: str, text: str) -> str:
    clean_title = (title or "").strip()
    clean_text = (text or "").strip()
    return f"Title: {clean_title}\n\nDescription:\n{clean_text}"


def uncondense_output(text: str) -> dict:
    result = {key: ([] if key in LIST_FIELDS else None) for key in ALL_FIELDS}
    if not text:
        return result

    for line in text.strip().splitlines():
        if ":" not in line:
            continue
        key, val = [x.strip() for x in line.split(":", 1)]
        if key not in result or val == "":
            continue

        if key in LIST_FIELDS:
            result[key] = [item.strip() for item in val.split("|") if item.strip()]
        elif key in BOOL_FIELDS:
            if val in ("1", "true", "True"):
                result[key] = True
            elif val in ("0", "false", "False"):
                result[key] = False
        elif key in INT_FIELDS:
            try:
                result[key] = int(float(val))
            except ValueError:
                result[key] = None
        else:
            result[key] = val

    return result


# 3. GPU-decorated inference function
@spaces.GPU(duration=15)
def extract_job_fields(job_title: str, job_description: str):
    if not (job_title or "").strip() and not (job_description or "").strip():
        return "", {}, 0.0

    prompt_text = format_input(job_title, job_description)
    messages = [{"role": "user", "content": prompt_text}]

    start_time = time.perf_counter()
    raw_output = pipe(
        text_inputs=messages,
        max_new_tokens=256,
        do_sample=False,
        eos_token_id=[tokenizer.eos_token_id, eot_token_id],
        pad_token_id=tokenizer.eos_token_id,
        disable_compile=True
    )
    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    condensed_text = raw_output[0]["generated_text"][-1]["content"].strip()
    parsed_json = uncondense_output(condensed_text)

    return condensed_text, parsed_json, latency_ms


# 4. Gradio UI with side-by-side outputs
EXAMPLES = [
    [
        "Working Student - Applied AI / ML Engineering (m/f/d)",
        "We are looking for a Master's student to join our Applied AI team in Berlin (hybrid, 20 hours/week). You will build agentic workflows and fine-tune open-source LLMs using Python, PyTorch, Hugging Face Transformers, Docker, and AWS. Fluency in English is required."
    ],
    [
        "Senior Backend Engineer (Python / Distributed Systems)",
        "Location: Munich, Germany (Remote within EU allowed). Compensation: €85,000 - €105,000 gross per year plus equity package. Requirements: 5+ years of production experience with Python, FastAPI, PostgreSQL, Kubernetes, and Kafka. Full visa sponsorship and relocation package available."
    ],
    [
        "Data Analyst (Werkstudent)",
        "Standort: Frankfurt am Main (Vor Ort). Wir suchen einen Werkstudenten im Bereich Business Intelligence. Du arbeitest täglich mit SQL, Python, pandas und Tableau. Erste Praxiserfahrung von mindestens 1 Jahr ist von Vorteil."
    ]
]

with gr.Blocks(title="RoleExtract-270M | Job Posting Structured Extractor") as demo:
    gr.Markdown(
        """
        # RoleExtract-270M: Structured Job Posting Extractor
        Fine-tuned **[Gemma 3 270M](https://huggingface.co/bhai2000/RoleExtract-gemma-3-270m-v1)** trained on `alion-io/job-posting-extraction` to convert unstructured multilingual job postings into **19 typed employment fields** (`100%` schema parse rate, `84.74%` macro exact match).
        """
    )

    with gr.Row():
        title_input = gr.Textbox(
            label="Job Title",
            placeholder="e.g., Working Student - Machine Learning Engineer (m/f/d)",
            scale=1
        )
        desc_input = gr.TextArea(
            label="Job Description",
            placeholder="Paste the full job posting description here...",
            lines=6,
            scale=2
        )

    extract_btn = gr.Button("Extract Structured Fields", variant="primary")

    with gr.Row():
        condensed_output = gr.TextArea(
            label="1. Raw Condensed Output (key: value)",
            lines=20,
            interactive=False,
            scale=1
        )
        json_output = gr.JSON(
            label="2. Parsed Structured JSON (uncondense_output)",
            scale=1
        )
        latency_output = gr.Number(
            label="3. Inference Latency (ms)",
            precision=2,
            scale=1
        )

    extract_btn.click(
        fn=extract_job_fields,
        inputs=[title_input, desc_input],
        outputs=[condensed_output, json_output, latency_output]
    )

    gr.Examples(
        examples=EXAMPLES,
        inputs=[title_input, desc_input],
        cache_examples=False
    )

if __name__ == "__main__":
    demo.launch(share=False)