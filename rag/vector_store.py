# Gestion de la base vectorielle ChromaDB persistante
import os
from typing import List

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document


CHROMA_DIR = os.path.join(os.path.dirname(__file__), "..", "chroma_db")


class VectorStore:
    """Encapsule ChromaDB avec embeddings OpenAI text-embedding-3-small."""

    def __init__(self):
        self.embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        self.db: Chroma | None = None

    def create_from_documents(self, documents: List[Document]) -> None:
        """Crée (ou écrase) la base vectorielle à partir d'une liste de chunks."""
        try:
            self.db = Chroma.from_documents(
                documents=documents,
                embedding=self.embeddings,
                persist_directory=CHROMA_DIR,
            )
        except Exception as e:
            raise RuntimeError(f"Erreur lors de la création du vector store : {e}") from e

    def load_existing(self) -> bool:
        """Charge une base ChromaDB existante. Retourne True si réussie."""
        try:
            if not os.path.exists(CHROMA_DIR):
                return False
            self.db = Chroma(
                persist_directory=CHROMA_DIR,
                embedding_function=self.embeddings,
            )
            # Vérifie qu'il y a bien des documents stockés
            return self.db._collection.count() > 0
        except Exception:
            return False

    def as_retriever(self, k: int = 6):
        """Retourne un retriever vectoriel standard (top-k)."""
        if self.db is None:
            raise RuntimeError("Vector store non initialisé. Appelez create_from_documents() d'abord.")
        return self.db.as_retriever(search_kwargs={"k": k})

    def similarity_search(self, query: str, k: int = 6) -> List[Document]:
        """Recherche les k documents les plus similaires à la requête."""
        if self.db is None:
            raise RuntimeError("Vector store non initialisé.")
        return self.db.similarity_search(query, k=k)
