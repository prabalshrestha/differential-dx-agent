import os
from dotenv import load_dotenv

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
LANGCHAIN_API_KEY = os.getenv("LANGCHAIN_API_KEY", "")
ENTREZ_EMAIL = os.getenv("ENTREZ_EMAIL", "user@example.com")

INTAKE_MODEL = os.getenv("INTAKE_MODEL", "gemini-2.5-flash-lite-preview")
DIAGNOSTICIAN_MODEL = os.getenv("DIAGNOSTICIAN_MODEL", "gemini-2.5-flash-preview")
ATTENDING_MODEL = os.getenv("ATTENDING_MODEL", "gemini-2.5-flash-preview")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "models/text-embedding-004")

INTAKE_PROVIDER = os.getenv("INTAKE_PROVIDER", "gemini")  # "gemini" or "ollama"
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma3:4b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

VECTORSTORE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "vectorstore")
CORPUS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "corpus")
CHROMA_COLLECTION = "medical_literature"

RAG_TOP_K = 5
CHUNK_SIZE = 400
CHUNK_OVERLAP = 50
MAX_HITL_ITERATIONS = 3
