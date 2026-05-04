# Interface Gradio pour le système RAG avancé
import os
import tempfile
from typing import List, Tuple

import gradio as gr
from dotenv import load_dotenv

from rag import DocumentLoader, VectorStore, HybridRetriever, ConversationMemory, RAGChain

# Chargement de la clé API depuis le fichier .env
load_dotenv()

# ──────────────────────────────────────────────
# État global de l'application (partagé entre les callbacks Gradio)
# ──────────────────────────────────────────────
_loader = DocumentLoader(chunk_size=1000, chunk_overlap=200)
_vector_store = VectorStore()
_memory = ConversationMemory(window_size=5)
_rag_chain: RAGChain | None = None
_all_documents = []          # corpus complet (nécessaire pour BM25)
_initialized = False

QUESTIONS_EXEMPLES = [
    "Quels sont les points clés abordés dans ce document ?",
    "Résume les informations principales en 5 points.",
    "Quelles sont les conclusions ou recommandations présentées ?",
]


# ──────────────────────────────────────────────
# Fonctions principales
# ──────────────────────────────────────────────

def initialiser_rag(files) -> str:
    """Charge les fichiers uploadés, crée le vector store et instancie le pipeline RAG."""
    global _rag_chain, _all_documents, _initialized

    if not os.getenv("OPENAI_API_KEY"):
        return "❌ Clé API OpenAI manquante. Créez un fichier .env avec OPENAI_API_KEY=..."

    if not files:
        return "⚠️ Veuillez d'abord uploader au moins un fichier PDF ou TXT."

    try:
        # Copie des fichiers temporaires Gradio vers des chemins avec la bonne extension
        file_paths = []
        for f in files:
            original_name = os.path.basename(f.name)
            ext = os.path.splitext(original_name)[1].lower()
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
            with open(f.name, "rb") as src:
                tmp.write(src.read())
            tmp.close()
            file_paths.append(tmp.name)

        # Chargement et découpage des documents
        _all_documents = _loader.load_multiple(file_paths)

        if not _all_documents:
            return "❌ Aucun contenu extrait des fichiers. Vérifiez qu'ils ne sont pas vides ou protégés."

        # Création du vector store ChromaDB
        _vector_store.create_from_documents(_all_documents)

        # Instanciation du retriever hybride et du pipeline RAG
        retriever = HybridRetriever(_vector_store, _all_documents, alpha=0.6, k=5)
        _memory.clear()
        _rag_chain = RAGChain(retriever, _memory)
        _initialized = True

        noms = [os.path.basename(f.name) for f in files]
        return (
            f"✅ RAG initialisé avec succès !\n"
            f"📄 {len(_all_documents)} chunks extraits depuis {len(files)} fichier(s) : {', '.join(noms)}"
        )

    except Exception as e:
        _initialized = False
        return f"❌ Erreur lors de l'initialisation : {e}"


def chat(message: str, history: List[Tuple[str, str]]) -> Tuple[str, List[Tuple[str, str]], str]:
    """
    Traite un message utilisateur et retourne :
    - la réponse
    - l'historique mis à jour
    - le bloc de sources utilisées
    """
    global _rag_chain, _initialized

    if not message.strip():
        return "", history, ""

    if not _initialized or _rag_chain is None:
        msg = "⚠️ Le système RAG n'est pas encore initialisé. Uploadez des fichiers puis cliquez sur « Initialiser le RAG »."
        return "", history + [(message, msg)], ""

    try:
        answer, sources = _rag_chain.run(message)
        history = history + [(message, answer)]

        # Formatage du panneau Sources
        if sources:
            sources_text = "**Sources utilisées :**\n" + "\n".join(f"- {s}" for s in sources)
        else:
            sources_text = "Aucune source identifiée."

        return "", history, sources_text

    except Exception as e:
        error_msg = f"❌ Erreur : {e}"
        return "", history + [(message, error_msg)], ""


def effacer_conversation():
    """Réinitialise l'historique de conversation (sans toucher au RAG)."""
    global _memory
    _memory.clear()
    return [], ""


def remplir_question(question: str) -> str:
    """Injecte une question pré-remplie dans le champ de saisie."""
    return question


# ──────────────────────────────────────────────
# Construction de l'interface Gradio
# ──────────────────────────────────────────────

with gr.Blocks(title="RAG Avancé") as demo:

    gr.Markdown("# 🔍 RAG Avancé — Assistant documentaire intelligent")
    gr.Markdown(
        "Uploadez vos fichiers PDF ou TXT, initialisez le système, puis posez vos questions. "
        "Le système combine recherche vectorielle **et** BM25 pour des réponses précises avec citations."
    )

    with gr.Row():
        # ── Panneau gauche : configuration ──────────────────────
        with gr.Column(scale=1):
            gr.Markdown("### 📁 Documents")
            file_upload = gr.File(
                label="Uploader des fichiers PDF / TXT",
                file_types=[".pdf", ".txt"],
                file_count="multiple",
            )
            btn_init = gr.Button("🚀 Initialiser le RAG", variant="primary")
            status_box = gr.Textbox(label="Statut", lines=3, interactive=False)

            gr.Markdown("### 💡 Questions suggérées")
            for q in QUESTIONS_EXEMPLES:
                gr.Button(q, size="sm").click(
                    fn=remplir_question,
                    inputs=gr.State(q),
                    outputs=gr.Textbox(visible=False),  # placeholder — voir outputs réel ci-dessous
                )

        # ── Panneau droit : chat ─────────────────────────────────
        with gr.Column(scale=2):
            gr.Markdown("### 💬 Chat")
            chatbot = gr.Chatbot(label="Conversation", height=420)
            sources_box = gr.Textbox(label="Sources utilisées", lines=4, interactive=False)

            with gr.Row():
                msg_input = gr.Textbox(
                    label="Votre question",
                    placeholder="Posez votre question ici…",
                    scale=4,
                    show_label=False,
                )
                btn_send = gr.Button("Envoyer ▶", variant="primary", scale=1)

            btn_clear = gr.Button("🗑️ Effacer la conversation")

    # ── Raccordement des boutons de questions suggérées (correction) ──
    # On relie chaque bouton directement au champ de saisie
    with gr.Row(visible=False):
        _dummy = gr.Textbox()

    # Recréation propre des boutons avec output correct
    # (Gradio ne permet pas de partager facilement l'output entre blocs,
    #  donc on les recrée dans une rangée dédiée sous le chat.)
    gr.Markdown("**Questions pré-remplies :**")
    with gr.Row():
        for q in QUESTIONS_EXEMPLES:
            gr.Button(q, size="sm").click(fn=lambda x=q: x, outputs=msg_input)

    # ── Événements ────────────────────────────────────────────────
    btn_init.click(fn=initialiser_rag, inputs=file_upload, outputs=status_box)

    btn_send.click(
        fn=chat,
        inputs=[msg_input, chatbot],
        outputs=[msg_input, chatbot, sources_box],
    )
    msg_input.submit(
        fn=chat,
        inputs=[msg_input, chatbot],
        outputs=[msg_input, chatbot, sources_box],
    )

    btn_clear.click(fn=effacer_conversation, outputs=[chatbot, sources_box])


if __name__ == "__main__":
    demo.launch(share=False, server_port=7860, theme=gr.themes.Soft())
