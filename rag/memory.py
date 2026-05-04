# Mémoire conversationnelle avec fenêtre glissante de 5 échanges
from collections import deque
from typing import List, Tuple


class ConversationMemory:
    """
    Stocke les N derniers échanges (question + réponse).
    Fenêtre glissante : quand la limite est atteinte, le plus ancien échange est supprimé.
    """

    def __init__(self, window_size: int = 5):
        # Chaque élément est un tuple (question, réponse)
        self._history: deque[Tuple[str, str]] = deque(maxlen=window_size)

    def add(self, question: str, answer: str) -> None:
        """Ajoute un échange à la mémoire."""
        self._history.append((question, answer))

    def get_history(self) -> List[Tuple[str, str]]:
        """Retourne l'historique sous forme de liste de tuples (question, réponse)."""
        return list(self._history)

    def format_for_prompt(self) -> str:
        """
        Formate l'historique en texte prêt à être injecté dans le prompt.
        Retourne une chaîne vide s'il n'y a pas encore d'historique.
        """
        if not self._history:
            return ""
        lines = []
        for q, a in self._history:
            lines.append(f"Utilisateur : {q}")
            lines.append(f"Assistant : {a}")
        return "\n".join(lines)

    def clear(self) -> None:
        """Efface tout l'historique de conversation."""
        self._history.clear()

    def __len__(self) -> int:
        return len(self._history)
