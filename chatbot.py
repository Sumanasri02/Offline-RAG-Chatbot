from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import gradio as gr
from uuid import uuid4
import os

# 🔧 Configuration
DATA_PATH = r"data"
CHROMA_PATH = r"chroma_db"

# Ensure directories exist
os.makedirs(DATA_PATH, exist_ok=True)
os.makedirs(CHROMA_PATH, exist_ok=True)

# ✅ Load offline embedding model
embeddings_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Initialize Chroma vector store
vector_store = Chroma(
    collection_name="example_collection",
    embedding_function=embeddings_model,
    persist_directory=CHROMA_PATH,
)
retriever = vector_store.as_retriever(search_kwargs={'k': 5})

# 🔁 Function to reindex PDFs dynamically
def ingest_pdfs():
    loader = PyPDFDirectoryLoader(DATA_PATH)
    raw_docs = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=100)
    chunks = text_splitter.split_documents(raw_docs)
    uuids = [str(uuid4()) for _ in range(len(chunks))]
    vector_store.add_documents(chunks, ids=uuids)
    return f"✅ Successfully added {len(chunks)} chunks to the database!"

# 🧠 Chatbot logic
def chat_response(message, history):
    docs = retriever.invoke(message)
    knowledge = "\n\n".join(doc.page_content for doc in docs)
    reply = f"🧠 **Based on your PDFs:**\n\n{knowledge[:700]}\n\n✨ _Most relevant information found._"
    yield reply

# 🎨 Minimal Gradio UI
with gr.Blocks(theme=gr.themes.Soft(), title="Offline RAG Chatbot") as demo:
    gr.Markdown(
        """
        <div style='text-align:center'>
            <h1>💬 Offline RAG Chatbot</h1>
            <p>Ask questions based on your locally stored PDFs in the <b>data/</b> folder.</p>
        </div>
        """
    )

    chatbot = gr.ChatInterface(
        fn=chat_response,
        textbox=gr.Textbox(
            placeholder="Ask something based on your PDFs...",
            container=False,
            autoscroll=True,
        )
    )

# 🚀 Launch app
demo.launch(server_name="127.0.0.1", server_port=7860)
