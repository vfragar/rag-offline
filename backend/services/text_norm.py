import unicodedata, regex as re
from typing import List, Set

PUNCT_RE = re.compile(r"\p{P}+")
SPACE_RE = re.compile(r"\s+")

# Stopwords mínimas del español (funcionales; NO dominio PRL, ni palabras de tus PDFs)
STOPWORDS_ES: Set[str] = {
    "a","al","algo","algunas","algunos","ante","antes","como","con","contra","cual","cuando","de","del","desde",
    "donde","dos","el","ella","ellas","ellos","en","entre","era","erais","eran","eras","eres","es","esa","esas",
    "ese","eso","esos","esta","estaba","estabais","estaban","estabas","estado","estados","estamos","estar","estas",
    "este","esto","estos","fue","fueron","fui","fuimos","ha","habéis","había","habíais","habían","habías","han",
    "has","hasta","hay","la","las","le","les","lo","los","mas","más","me","mi","mis","mucho","muy","nada","ni",
    "no","nos","nosotros","o","os","otra","otros","para","pero","poco","por","porque","que","se","sea","segun",
    "según","ser","si","sí","sin","so","sobre","su","sus","tambien","también","tan","tanto","te","tiene","tienen",
    "tu","tus","un","una","uno","unos","vosotros","y","ya"
}

def normalize(text: str) -> str:
    t = unicodedata.normalize("NFD", text or "").lower()
    t = "".join(ch for ch in t if unicodedata.category(ch) != "Mn")
    t = PUNCT_RE.sub(" ", t)
    return SPACE_RE.sub(" ", t).strip()

def tokens(text: str) -> List[str]:
    """Compat: tokeniza sin filtrar (como ya tenías)."""
    return normalize(text).split()

def tokens_info(text: str, min_len: int = 3) -> List[str]:
    """Tokens informativos (sin stopwords funcionales, ni tokens cortos)."""
    toks = normalize(text).split()
    return [t for t in toks if t not in STOPWORDS_ES and len(t) >= min_len]

def _ngrams(toks: List[str], n: int) -> List[str]:
    return [" ".join(toks[i:i+n]) for i in range(len(toks)-n+1)]

def query_phrases(text: str) -> List[str]:
    """Bi/tri-gramas informativos de la query (sin stopwords)."""
    ti = tokens_info(text)
    # orden estable y sin duplicados
    seen, out = set(), []
    for n in (3, 2):
        for p in _ngrams(ti, n):
            if p not in seen:
                seen.add(p); out.append(p)
    return out

