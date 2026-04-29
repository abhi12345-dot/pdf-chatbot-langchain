# 📄 PDF Chatbot — Powered by Ollama + LangChain

A fully local, free PDF Question-Answering chatbot.
Ask questions from any PDF — no internet, no API key, no cost.

---

## 🖥️ How It Works

```
Your PDF  →  Split into chunks  →  Embeddings  →  FAISS Vector Store
                                                           ↓
Your Question  →  Find relevant chunks  →  Ollama (local LLM)  →  Answer
```

---

## ⚙️ Requirements

- Python 3.9 or higher
- [Ollama](https://ollama.com) installed on your machine

---

## 🚀 Quick Start

### Step 1 — Install Ollama

Download from: https://ollama.com/download

Then pull a model (choose one):
```bash
ollama pull llama3          # Recommended — smart and fast
ollama pull mistral         # Lighter, good for low-RAM machines
ollama pull phi3            # Very light, runs on any machine
```

### Step 2 — Clone the project
```bash
git clone https://github.com/YOUR_USERNAME/pdf-chatbot.git
cd pdf-chatbot
```

### Step 3 — Install Python dependencies
```bash
pip install -r requirements.txt
```

### Step 4 — Configure (optional)
Copy `.env.example` to `.env` and edit if needed:
```bash
cp .env.example .env
```

### Step 5 — Add your PDF
Put your PDF file inside the `pdfs/` folder.

### Step 6 — Ingest (index) your PDF
```bash
python ingest.py --pdf pdfs/your_file.pdf
```

### Step 7 — Start chatting!
```bash
python app.py
```

---

## 💬 Chat Commands

| Command      | What it does                          |
|--------------|---------------------------------------|
| `quit`       | Exit the chatbot                      |
| `clear`      | Clear the conversation history        |
| `sources`    | Show sources used in the last answer  |
| `help`       | Show available commands               |

---

## 📁 Project Structure

```
pdf-chatbot/
├── app.py              ← Main chatbot (run this to chat)
├── ingest.py           ← Load and index your PDF
├── config.py           ← All settings in one place
├── utils/
│   ├── __init__.py
│   ├── loader.py       ← PDF loading and splitting
│   ├── vectorstore.py  ← FAISS vector store helpers
│   └── chain.py        ← LangChain RAG chain setup
├── pdfs/               ← Put your PDF files here
│   └── .gitkeep
├── vectorstore/        ← Auto-created when you run ingest.py
│   └── .gitkeep
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## 🛠️ Changing the Model

Open `config.py` and change `OLLAMA_MODEL`:

```python
OLLAMA_MODEL = "llama3"    # or "mistral", "phi3", "gemma2"
```

---

## 📦 Tech Stack

| Library              | Purpose                        |
|----------------------|--------------------------------|
| LangChain            | AI pipeline framework          |
| Ollama               | Run LLMs locally (free)        |
| FAISS                | Fast vector similarity search  |
| HuggingFace          | Free local text embeddings     |
| PyPDF                | Read PDF files                 |
| Rich                 | Beautiful terminal output      |

---

## 🙋 Troubleshooting

**"Connection refused" error**
→ Make sure Ollama is running: `ollama serve`

**"Model not found" error**
→ Pull the model first: `ollama pull llama3`

**Slow responses**
→ Switch to a lighter model in config.py: `OLLAMA_MODEL = "phi3"`

**Out of memory**
→ Use `phi3` or `mistral` — they use less RAM than llama3

---