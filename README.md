<div align="center">
  <img src="assets/thumbnail.png" alt="Buzy AI" width="200"/>
  <h1>🧠 Buzy AI</h1>
  <p><strong>AI-Powered Document Intelligence for African Organizations</strong></p>
  <p>Transform messy business documents into structured, explainable decisions — powered by Gemma 4 + LoRA.</p>

  <p>
    <a href="#-the-problem">Problem</a> •
    <a href="#-solution">Solution</a> •
    <a href="#-architecture">Architecture</a> •
    <a href="#-features">Features</a> •
    <a href="#-quickstart">Quickstart</a> •
    <a href="#-notebook">Notebook</a> •
    <a href="#-tech-stack">Tech Stack</a>
  </p>

  <br>

  <p>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="License"></a>
    <a href="https://huggingface.co/spaces/DestinBir/buzy-ai"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Space-FF6F00?logo=huggingface" alt="HF Space"></a>
    <a href="https://www.kaggle.com/code/destinbir1/buzy-ai-gemma4-lora"><img src="https://img.shields.io/badge/kaggle-notebook-20BEFF?logo=kaggle" alt="Kaggle"></a>
    <a href="https://huggingface.co/DestinBir/buzy-ai-gemma4-lora"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-model-FF6F00" alt="HF Model"></a>
  </p>
</div>

---

## 🚨 The Problem

Across Africa, **80% of SMEs and cooperatives** operate without formal document management systems. Contracts, invoices, meeting minutes, and financial reports exist in isolation — scattered across paper, PDFs, images, and audio recordings.

In the DRC specifically:
- **French and local languages** (Lingala, Swahili) mix in daily operations
- **Unreliable internet** makes cloud-only solutions impractical
- **Meeting decisions are lost** when only recorded as audio
- **Manual document review** costs hours of productive time

Answering simple questions like:
- *"Which supplier represents the highest operational risk?"*
- *"Why did our expenses exceed the budget?"*
- *"Should we renew this supplier contract?"*

…takes hours or days of cross-referencing documents across multiple formats.

## 💡 Solution — AI for Local Impact

**Buzy AI** is a multimodal document intelligence system that brings enterprise-grade document analysis to African organizations — no expensive ERP, no cloud subscription, no constant internet required.

1. **Ingests** documents (PDF, DOCX, TXT), images (receipts, dashboards), and audio (meeting recordings)
2. **Extracts** structured facts using Gemma 4's Vision-Language capabilities
3. **Builds** a lightweight, searchable knowledge base
4. **Retrieves** relevant evidence for each business question
5. **Generates** structured, source-attributed recommendations — in English and French

All powered by a **Gemma 4 model fine-tuned with LoRA** on a structured reasoning dataset.

> **Local Impact:** A cooperative in Bukavu can upload supplier contracts in French, record meeting minutes as audio in Lingala, photograph paper receipts — and get the same structured intelligence a multinational gets from expensive ERP systems.

---

## 🏗 Architecture

| Pipeline | Description |
|---|---|
| <img src="assets/architecture.png" width="400"/> | **End-to-end pipeline**: document ingestion → multimodal understanding → fact extraction → knowledge base → reasoning |
| <img src="assets/business_decision_pipeline.png" width="400"/> | **Business decision flow**: from raw data to structured recommendations |
| <img src="assets/knowledge_extraction_pipeline.png" width="400"/> | **Knowledge extraction**: entities, risks, financial indicators from heterogeneous docs |
| <img src="assets/business_knowledge_graph.png" width="400"/> | **Knowledge graph**: relationships between suppliers, projects, contracts, invoices |
| <img src="assets/ai_agent_workflow.png" width="400"/> | **AI agent workflow**: tool use for autonomous business queries |
| <img src="assets/retrieval_augmented_reasoning.png" width="400"/> | **Retrieval-augmented reasoning**: evidence → reasoning → confidence → actions |
| <img src="assets/LoRa_finetuning.png" width="400"/> | **LoRA fine-tuning**: efficient model adaptation |

---

## ✨ Features

### 🖥️ Streamlit Web App ([Live Demo](https://huggingface.co/spaces/DestinBir/buzy-ai))
Upload documents, images, and audio — ask a business question — get a structured Markdown report with citations. Runs on Hugging Face Spaces or locally.

### 📓 Kaggle Notebook (`notebooks/`)
Complete pipeline from scratch:
- **1.** Load Gemma 4 (4-bit quantized via Unsloth)
- **2.** Multimodal document understanding (Vision-Language)
- **3.** Structured fact extraction (JSON)
- **4.** Knowledge base construction (pandas)
- **5.** LoRA fine-tuning for structured reasoning
- **6.** Retrieval-augmented business reasoning
- **7.** AI agent with tool use
- **8.** Multilingual reasoning support

### 🧩 What makes Buzy AI different
- **Source-attributed outputs** — every claim cites the exact document
- **Explainable reasoning** — evidence → reasoning → confidence → impact → actions
- **Multimodal** — text, scanned images, and audio in a single pipeline
- **LoRA-efficient** — only 0.25% of parameters trained (12.6M of 5.1B)
- **Local-first** — runs on a laptop, no internet required after setup
- **Multilingual** — French and English for DRC's bilingual context
- **AI for Local Impact** — designed for African organizations with unreliable infrastructure

---

## 🚀 Quickstart

### 1. Try the live demo

**[Launch on Hugging Face Spaces](https://huggingface.co/spaces/DestinBir/buzy-ai)** — no installation needed.

### 2. Clone & install (for local use)

```bash
git clone https://github.com/DestinBir/Buzy_Multimodal_Gemma.git
cd Buzy_Multimodal_Gemma
pip install -r requirements.txt
```

### 3. Run locally

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

> **Requires a CUDA GPU.** Gemma 4 is loaded in 4-bit and the app refuses to start on CPU. A T4 (Kaggle, Colab or a Hugging Face Space) is enough. OCR on scanned PDFs and images also needs the `tesseract-ocr` system package with the `fra` and `eng` language data.

### 4. Use cases

| What to upload | Example question |
|---|---|
| 📄 Contract PDF | "What are the key obligations and risks in this contract?" |
| 🧾 Invoice image | "Summarize this invoice and flag any anomalies." |
| 🎙️ Meeting recording | "Summarize the key decisions and action items." |
| 📊 Dashboard screenshot | "What's the trend in Q2 spending by department?" |

### 5. Or use the notebook

Open [`notebooks/buzy-ai-gemma4-lora.ipynb`](notebooks/buzy-ai-gemma4-lora.ipynb) on [Kaggle](https://www.kaggle.com/code/destinbir1/buzy-ai-gemma4-lora) or locally.

---

## 📓 Notebook Highlights

The notebook (`notebooks/buzy-ai-gemma4-lora.ipynb`) walks through the full pipeline with 6 synthetic business documents from a fictional company dealing with supplier risk at **Atlas Components Ltd.**

**Scenario**: A procurement team managing:
- A contract expiring in 27 days
- Repeated late payments (18 days avg)
- Delivery instability flagged in 2 meetings
- 2 projects (Phoenix, Nova) dependent on this supplier
- An 18% Q2 budget overrun due to penalties

The model is fine-tuned on 4 structured reasoning examples using LoRA (r=8, 20 epochs) and demonstrates:
- Evidence-based answers
- Confidence scoring
- Multilingual reasoning (French)
- Tool-calling agent behavior

---

## 🛠 Tech Stack

| Layer | Technology |
|---|---|
| **Model** | [Gemma 4 (E2B-it)](https://huggingface.co/unsloth/gemma-4-E2B-it-unsloth-bnb-4bit) — 4-bit quantized |
| **Fine-tuning** | LoRA via [Unsloth](https://github.com/unslothai/unsloth) |
| **Fine-tuned weights** | [DestinBir/buzy-ai-gemma4-lora](https://huggingface.co/DestinBir/buzy-ai-gemma4-lora) |
| **App** | [Streamlit](https://streamlit.io/) |
| **ASR** | [Whisper](https://github.com/openai/whisper) (openai/whisper-small) |
| **Document parsing** | PyMuPDF, python-docx |
| **Training** | [TRL (SFTTrainer)](https://huggingface.co/docs/trl/en/sft_trainer) |
| **Platform** | Kaggle (2x T4 GPUs for training) |

---

## 📁 Project Structure

```
buzy-ai/
├── app.py                      # Streamlit web application
├── requirements.txt            # Python dependencies
├── pyproject.toml              # Package metadata
├── LICENSE                     # Apache 2.0
├── .gitignore
├── KAGGLE_WRITEUP.md           # Kaggle submission writeup
├── VIDEO_SCRIPT.md             # 3-minute demo video script
├── SPACE_README.md             # Hugging Face Space metadata
├── presentation.tex            # LaTeX slide deck (PDF)
├── notebooks/
│   └── buzy-ai-gemma4-lora.ipynb   # Full pipeline notebook
├── assets/                     # Architecture diagrams & images
│   ├── architecture.png
│   ├── business_decision_pipeline.png
│   ├── knowledge_extraction_pipeline.png
│   ├── business_knowledge_graph.png
│   ├── ai_agent_workflow.png
│   ├── retrieval_augmented_reasoning.png
│   ├── LoRa_finetuning.png
│   └── thumbnail.png
├── src/                        # Reusable Python modules
│   ├── __init__.py
│   ├── model.py                # Model loading (Gemma + LoRA)
│   ├── loaders.py              # Document/image/audio loaders
│   ├── prompt.py               # Prompt templates
│   ├── rag.py                  # TF-IDF knowledge base and retrieval
│   ├── agent.py                # Tool definitions and tool-call parsing
│   └── inference.py            # Core inference logic
└── sample_assets/              # Example files (optional)
    └── ...
```

---

## 📊 Results

After 20 epochs of LoRA fine-tuning on 4 structured reasoning examples:

| Metric | Value |
|---|---|
| Trainable parameters | 12.6M / 5.1B (0.25%) |
| Final training loss | 0.299 |
| Training time | ~57s (2x T4) |
| LoRA rank | 8 |
| Inference device | CPU or CUDA |

The fine-tuned model consistently produces structured JSON outputs with evidence citations, reasoning chains, confidence scores, business impact assessments, and actionable recommendations.

---

## 🤝 Contributing

This project was built for the **GDG on Campus UCB — Build with Gemma 2026 Hackathon**. Contributions, issues, and feature requests are welcome!

- [Kaggle Writeup](KAGGLE_WRITEUP.md) — detailed technical report
- [Demo Video Script](VIDEO_SCRIPT.md) — 3-minute walkthrough
- [LaTeX Presentation](presentation.tex) — slide deck (PDF)

---

## 📄 License

[Apache 2.0](LICENSE)

## 📺 Demo Video

Watch the 3-minute demo: [Link to YouTube/Loom]

---

<p align="center">
  Built with ❤️ using <a href="https://ai.google.dev/gemma">Gemma 4</a> by Google<br>
  <sub>GDG on Campus UCB — Build with Gemma 2026</sub>
</p>
