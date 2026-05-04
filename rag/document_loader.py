# Chargement et découpage des documents PDF et TXT
import os
from typing import List

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


class DocumentLoader:
    """Charge des fichiers PDF ou TXT et les découpe en chunks."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def load(self, file_path: str) -> List[Document]:
        """Charge un fichier et retourne une liste de chunks Document."""
        ext = os.path.splitext(file_path)[1].lower()
        try:
            if ext == ".pdf":
                loader = PyPDFLoader(file_path)
            elif ext == ".txt":
                loader = TextLoader(file_path, encoding="utf-8")
            else:
                raise ValueError(f"Format non supporté : {ext}. Utilisez PDF ou TXT.")

            raw_docs = loader.load()

            # Ajout du nom de fichier dans les métadonnées pour les citations
            for doc in raw_docs:
                doc.metadata["source_file"] = os.path.basename(file_path)

            chunks = self.splitter.split_documents(raw_docs)
            return chunks

        except Exception as e:
            raise RuntimeError(f"Erreur lors du chargement de '{file_path}' : {e}") from e

    def load_multiple(self, file_paths: List[str]) -> List[Document]:
        """Charge plusieurs fichiers et retourne tous les chunks combinés."""
        all_chunks: List[Document] = []
        for path in file_paths:
            chunks = self.load(path)
            all_chunks.extend(chunks)
        return all_chunks
