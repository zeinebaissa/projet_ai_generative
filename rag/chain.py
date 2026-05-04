# Orchestration du pipeline RAG : retrieval → prompt → LLM → réponse avec citations
from typing import List, Tuple

from langchain_openai import ChatOpenAI
from langchain_core.documents import Document

from .retriever import HybridRetriever
from .memory import ConversationMemory


SYSTEM_PROMPT = """Tu es un assistant expert qui répond aux questions en te basant UNIQUEMENT sur les documents fournis.

Règles :
- Réponds en français de manière claire et structurée.
- Cite toujours tes sources à la fin sous le format : [Source: nom_fichier, page X].
- Si la réponse n'est pas dans les documents, dis-le honnêtement.
- Utilise l'historique de conversation pour maintenir la cohérence.
"""

USER_PROMPT_TEMPLATE = """{historique}

Contexte extrait des documents :
{contexte}

Question de l'utilisateur : {question}

Réponds en citant les sources utilisées."""


class RAGChain:
    """Orchestre le pipeline complet : récupération → génération → citation de sources."""

    def __init__(self, retriever: HybridRetriever, memory: ConversationMemory):
        self.retriever = retriever
        self.memory = memory
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)

    def _format_context(self, docs: List[Document]) -> Tuple[str, List[str]]:
        """
        Formate les documents récupérés en bloc de contexte et produit la liste des sources.
        Retourne (texte_contexte, liste_de_sources).
        """
        context_parts = []
        sources = []

        for doc in docs:
            meta = doc.metadata
            source_file = meta.get("source_file", "inconnu")
            page = meta.get("page", None)

            # Ligne de source pour le contexte injecté dans le prompt
            if page is not None:
                source_label = f"[Source: {source_file}, page {page + 1}]"
            else:
                source_label = f"[Source: {source_file}]"

            context_parts.append(f"{source_label}\n{doc.page_content}")
            if source_label not in sources:
                sources.append(source_label)

        return "\n\n---\n\n".join(context_parts), sources

    def run(self, question: str) -> Tuple[str, List[str]]:
        """
        Exécute le pipeline RAG pour une question.
        Retourne (réponse_texte, liste_des_sources_utilisées).
        """
        try:
            # 1. Récupération hybride des documents pertinents
            docs = self.retriever.retrieve(question)

            if not docs:
                return "Je n'ai trouvé aucun document pertinent pour répondre à votre question.", []

            # 2. Formatage du contexte et extraction des sources
            context, sources = self._format_context(docs)

            # 3. Construction du prompt avec historique de conversation
            historique = self.memory.format_for_prompt()
            historique_section = f"Historique de conversation :\n{historique}\n" if historique else ""

            user_message = USER_PROMPT_TEMPLATE.format(
                historique=historique_section,
                contexte=context,
                question=question,
            )

            # 4. Appel au LLM
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ]
            response = self.llm.invoke(messages)
            answer = response.content

            # 5. Mémorisation de l'échange
            self.memory.add(question, answer)

            return answer, sources

        except Exception as e:
            raise RuntimeError(f"Erreur dans le pipeline RAG : {e}") from e
