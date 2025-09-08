# backend/services/chunking.py

import regex as re
from typing import List, Dict, Any, Tuple
from services.text_norm import normalize

# Encabezados tipo "2.2.12. TALADRO PORTATIL" o similares en MAYÚSCULAS
HDR_NUM = re.compile(r"^\s*\d+(?:\.\d+)*\.\s+\p{Lu}[\p{Lu}\s\p{P}]*$")
# Encabezados alfabéticos (A) B) C) ...), por si aparecen
HDR_ALPHA = re.compile(r"^\s*[A-Z]\)\s+.+$")

def is_header(line: str) -> bool:
    l = (line or "").strip()
    if len(l) > 120:
        return False
    return bool(HDR_NUM.match(l)) or bool(HDR_ALPHA.match(l)) or (l.isupper() and len(l) > 3)

def split_pages_to_sections(pages: List[str]) -> List[Dict[str, Any]]:
    """
    Construye secciones detectando encabezados. Si no hay ninguno,
    crea 1 sección fallback que cubre todo el documento.
    """
    sections: List[Dict[str, Any]] = []
    cur: Dict[str, Any] = {"title": None, "lines": [], "page_start": 1}
    any_header = False

    for i, page in enumerate(pages, start=1):  # páginas 1..N
        # si la página es None, evita errores
        text = page or ""
        found_header_in_page = False
        for line in text.splitlines():
            if is_header(line):
                any_header = True
                found_header_in_page = True
                # cierra la sección previa si existía
                if cur["title"] or cur["lines"]:
                    # la sección anterior termina en la página actual (i) justo antes de este header
                    cur["page_end"] = i
                    sections.append(cur)
                # inicia nueva sección
                cur = {"title": line.strip(), "lines": [], "page_start": i}
            else:
                cur["lines"].append(line)

        # si no hubo encabezado nuevo en esta página, seguimos acumulando líneas

    # cierra la última sección si tiene contenido
    if cur["title"] or cur["lines"]:
        cur["page_end"] = len(pages)
        sections.append(cur)

    # Fallback: si NO se detectó ningún encabezado, crea una sección única
    if not any_header and not (len(sections) == 1 and sections[0].get("title")):
        whole_text = "\n".join((p or "") for p in pages)
        sections = [{
            "title": "DOCUMENTO",
            "lines": whole_text.splitlines(),
            "page_start": 1,
            "page_end": len(pages)
        }]

    return sections

def _headings_path(title: str) -> List[str]:
    norm = normalize(title or "")
    m = re.match(r"^(\d+(?:\.\d+)*)", norm)
    if m:
        nums = m.group(1).split(".")
        path = [".".join(nums[:i+1]) for i in range(len(nums))]
        rest = norm[m.end():].strip(". :")
        if rest:
            path.append(rest)
        return path
    return [norm] if norm else []

def paragraph_chunks(section: Dict[str, Any], max_tokens: int = 900, overlap: int = 80) -> List[Tuple[str, Dict[str, Any]]]:
    """
    Trocea por párrafos respetando límites de sección. Siempre devuelve meta con:
    - section_title, headings_path, page_start, page_end
    """
    text = "\n".join(section.get("lines", [])).strip()
    if not text:
        return []

    paras = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    chunks: List[str] = []
    buf: List[str] = []
    tcount = 0

    for p in paras:
        tok = max(1, len(p) // 4)  # estimación tokens ~ len/4
        if tcount + tok > max_tokens and buf:
            chunks.append("\n\n".join(buf))
            # overlap aproximado conservando los últimos 2 párrafos
            buf = buf[-2:]
            tcount = sum(max(1, len(x) // 4) for x in buf)
        buf.append(p)
        tcount += tok
    if buf:
        chunks.append("\n\n".join(buf))

    page_start = int(section.get("page_start", 1) or 1)
    page_end = int(section.get("page_end", page_start) or page_start)

    meta_base = {
        "section_title": section.get("title") or "SECCION",
        "headings_path": _headings_path(section.get("title") or "SECCION"),
        "page_start": page_start,
        "page_end": page_end,
    }

    return [(c, meta_base.copy()) for c in chunks]

