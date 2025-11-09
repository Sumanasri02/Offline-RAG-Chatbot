from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from uuid import uuid4

# Configuration
DATA_PATH = r"data"
CHROMA_PATH = r"chroma_db"

# ✅ Use offline HuggingFace embeddings
embeddings_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Initialize Chroma vector store
vector_store = Chroma(
    collection_name="example_collection",
    embedding_function=embeddings_model,
    persist_directory=CHROMA_PATH,
)

# Load PDF documents
loader = PyPDFDirectoryLoader(DATA_PATH)
raw_documents = loader.load()

# Split into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=100,
    length_function=len,
)

chunks = text_splitter.split_documents(raw_documents)

# Create unique IDs
uuids = [str(uuid4()) for _ in range(len(chunks))]

# Add to Chroma vector store
vector_store.add_documents(documents=chunks, ids=uuids)

print("✅ Embeddings successfully stored in Chroma (offline mode)!")
