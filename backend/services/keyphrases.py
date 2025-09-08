# backend/services/keyphrases.py
import yake
from services.text_norm import normalize

def extract_keyphrases(text: str, max_phrases: int = 20, ngram_size: int = 3):
    """
    Extrae frases clave con YAKE (no supervisado).
    API correcta de YAKE:
      - n: tamaño del n-grama (1..3)
      - top: número de frases a devolver
    """
    try:
        extractor = yake.KeywordExtractor(lan="es", n=ngram_size, top=max_phrases)
        pairs = extractor.extract_keywords(text or "")
        seen, out = set(), []
        for phrase, _score in pairs:
            n = normalize(phrase)
            if n and n not in seen:
                seen.add(n)
                out.append(n)
        return out
    except Exception:
        # Fail-safe: ante cualquier problema con YAKE, no rompas la ingesta
        return []

