# Retriever hybride : 60 % vectoriel + 40 % BM25
from typing import List

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from .vector_store import VectorStore


class HybridRetriever:
    """
    Combine la recherche vectorielle (dense) et BM25 (sparse).
    Pondération : alpha * score_vectoriel + (1 - alpha) * score_BM25.
    """

    def __init__(self, vector_store: VectorStore, all_documents: List[Document], alpha: float = 0.6, k: int = 5):
        self.vector_store = vector_store
        self.all_documents = all_documents
        self.alpha = alpha          # poids du vectoriel
        self.k = k                  # nombre de résultats finaux

        # Préparation du corpus BM25 (tokenisation simple par mots)
        corpus = [doc.page_content.lower().split() for doc in all_documents]
        self.bm25 = BM25Okapi(corpus)

    def _normalize(self, scores: List[float]) -> List[float]:
        """Normalise une liste de scores entre 0 et 1."""
        min_s, max_s = min(scores), max(scores)
        if max_s == min_s:
            return [0.0] * len(scores)
        return [(s - min_s) / (max_s - min_s) for s in scores]

    def retrieve(self, query: str) -> List[Document]:
        """
        Retourne les k documents les mieux classés selon le score hybride.
        """
        try:
            # --- Scores BM25 sur l'ensemble du corpus ---
            tokens = query.lower().split()
            bm25_raw = self.bm25.get_scores(tokens).tolist()
            bm25_norm = self._normalize(bm25_raw)

            # --- Scores vectoriels : on récupère plus de candidats pour le ré-ranking ---
            vec_docs = self.vector_store.similarity_search(query, k=min(len(self.all_documents), 20))

            # Carte : contenu → index dans all_documents
            content_to_idx = {doc.page_content: i for i, doc in enumerate(self.all_documents)}

            # Score vectoriel normalisé : rang décroissant → score décroissant
            vec_scores = [0.0] * len(self.all_documents)
            for rank, doc in enumerate(vec_docs):
                idx = content_to_idx.get(doc.page_content)
                if idx is not None:
                    # Score linéaire basé sur le rang (1er = 1.0, dernier ≈ 0)
                    vec_scores[idx] = 1.0 - rank / len(vec_docs)

            vec_norm = self._normalize(vec_scores)

            # --- Score hybride pondéré ---
            hybrid = [
                self.alpha * vec_norm[i] + (1 - self.alpha) * bm25_norm[i]
                for i in range(len(self.all_documents))
            ]

            # Tri décroissant et sélection des k meilleurs
            ranked_idx = sorted(range(len(hybrid)), key=lambda i: hybrid[i], reverse=True)
            return [self.all_documents[i] for i in ranked_idx[: self.k]]

        except Exception as e:
            raise RuntimeError(f"Erreur lors de la récupération hybride : {e}") from e
