# RoleExtract-gemma-3-270m-v1

[![Hugging Face Model](https://img.shields.io/badge/🤗%20Model-bhai2000%2FRoleExtract--gemma--3--270m--v1-yellow)](https://huggingface.co/bhai2000/RoleExtract-gemma-3-270m-v1)
[![Hugging Face Spaces](https://img.shields.io/badge/🤗%20Demo-Hugging%20Face%20Spaces-blue)](https://huggingface.co/spaces/bhai2000/RoleExtract-gemma-3-270m-v1)
[![Base Model](https://img.shields.io/badge/Base%20Model-google%2Fgemma--3--270m--it-green)](https://huggingface.co/google/gemma-3-270m-it)
[![Framework](https://img.shields.io/badge/Trained%20with-TRL%20SFTTrainer-orange)](https://github.com/huggingface/trl)

A compact, fine-tuned **270M-parameter Small Language Model (SLM)** built on `google/gemma-3-270m-it` that converts unstructured, multilingual job descriptions into **19 structured employment fields** using a deterministic, token-efficient key-value schema.

Designed for high-throughput recruitment pipelines and job-board ingestion, **RoleExtract** eliminates fragile regex rules and expensive frontier LLM API calls while fitting comfortably within ~536 MB (`bfloat16`) for low-latency deployment.

---

## Benchmark Performance

Evaluated on a held-out benchmark of **500 test job postings**:

| Metric | Score | Description |
| :--- | :---: | :--- |
| **Schema Parse Rate** | **100.00%** | Percentage of model outputs parsed cleanly into all 19 expected schema keys without formatting failures |
| **Macro Field Exact Match** | **84.74%** | Unweighted average exact-match accuracy across all 19 structured fields |
| **Technologies Item F1** | **0.7455** | Item-level F1 score on extracted technical skills, frameworks, and tools |

---

## Extraction Schema (19 Fields)

Rather than verbose JSON—which wastes context tokens and increases structural syntax errors in small models—RoleExtract generates a **line-delimited key-value representation** that parses deterministically into structured records:

| Category | Extracted Fields |
| :--- | :--- |
| **Role & Organization** | Job title, normalized role category, company name, industry/domain, employment type (full-time, part-time, working student, internship, contract) |
| **Seniority & Experience** | Seniority level, minimum/preferred years of experience, education requirements |
| **Location & Work Mode** | Work arrangement (`onsite`, `hybrid`, `remote`), city/region, country, relocation/visa support |
| **Compensation & Benefits** | Minimum salary, maximum salary, currency, pay period, benefits/perks |
| **Skills & Requirements** | Technical stack / technologies list, spoken language requirements |

---

## Training & Data Pipeline

* **Base Model:** `google/gemma-3-270m-it`
* **Dataset Split:** `7,500` training examples (`train.jsonl`) and `500` held-out test examples (`test.jsonl`)
* **Fine-Tuning Framework:** Hugging Face `transformers` + `trl` (`SFTTrainer`)
* **Context Window & Filtering:** Configured with a **1,408-token** maximum sequence length and pre-filtered to prevent mid-schema truncation on long job postings
* **Inference Footprint:** ~536 MB model weights (`safetensors`)

---

## Quickstart

### Installation

```bash
pip install torch transformers accelerate
```

### Run Inference in Python

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "bhai2000/RoleExtract-gemma-3-270m-v1"

tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

job_posting = """
Working Student – Applied AI & NLP (m/f/d)
Acme AI GmbH | Berlin (Hybrid, 2 days/week onsite)
We are looking for a Master's student in Computer Science or Data Science (15–20 hrs/week).
You will build LLM extraction pipelines using Python, PyTorch, Hugging Face Transformers, and Docker.
Compensation: €18–€20/hour. Fluent English required; German B1 is a plus.
"""

messages = [
    {
        "role": "user",
        "content": f"Extract the structured job fields from the following posting:\n\n{job_posting.strip()}",
    }
]

prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=512,
        do_sample=False,
    )

generated_tokens = outputs[0][inputs["input_ids"].shape[-1]:]
print(tokenizer.decode(generated_tokens, skip_special_tokens=True))
```

---

## Interactive Demo

An interactive **Gradio** web application is hosted on Hugging Face Spaces with **ZeroGPU** acceleration, enabling live testing on raw English and multilingual job descriptions alongside automatic parsing into structured JSON/table views.

To run the demo locally:

```bash
pip install gradio
python app.py
```

---

## Repository Structure

```text
├── notebooks/
│   └── modified_SLM_finetuned.ipynb   # Dataset preprocessing, SFT training, and 500-row benchmark evaluation
├── app.py                             # Gradio web interface for Hugging Face Spaces
├── parser.py                          # Deterministic key-value output parser and schema validator
├── requirements.txt                   # Python dependencies
└── README.md
```

---

## Limitations

* **Long-Form Postings (>1,408 tokens):** Extremely long enterprise postings exceeding the 1,408-token training budget may require upstream section filtering (e.g., removing boilerplate EEO footers) before inference.
* **Implicit Compensation:** When salary ranges are omitted from a posting, the model outputs null/unspecified markers rather than estimating market rates.