# 💬 Offline RAG Chatbot

**Project Overview:**  
This project is an **Offline Retrieval-Augmented Generation (RAG) Chatbot**.  
It allows users to ask questions based on **local PDF documents**, without internet.  
The system uses **HuggingFace embeddings** for semantic search and **ChromaDB** as a local vector database.

Think of it like:  
❌ ChatGPT alone = Memory only  
✅ RAG = Memory + Google Search (based on your documents)

---

## 🏗 Architecture

1. **Document Ingestion** – Load PDFs from `data/` folder  
2. **Text Splitting** – Split PDFs into smaller chunks (300 chars with 100 overlap)  
3. **Embedding** – Convert chunks into vectors using HuggingFace MiniLM-L6-v2  
4. **Vector Store** – Store embeddings in **ChromaDB** for similarity search  
5. **Retrieval** – Retrieve top-k relevant chunks for user query  
6. **Chat Interface** – Gradio UI to interact with the chatbot  

---

## ⚡ Features

- Fully offline — no API keys required  
- Upload your own PDFs dynamically  
- Uses local semantic search for fast retrieval  
- Simple and user-friendly Gradio interface  
- Each chunk has a **unique ID** for easy tracking  

---

## 🛠 Installation & Setup

1. **Clone the repo**

```bash
git clone https://github.com/Sumanasri02/Offline-RAG-Chatbot.git
cd Offline-RAG-Chatbot

2. **Create virtual environment**

python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Mac/Linux
3. ** Install dependencies **

pip install -r requirements.txt

4. Add your PDFs
Place all PDF files in the data/ folder.

5. Run ingestion
python ingest_database.py

6. Launch chatbot
python chatbot.py


