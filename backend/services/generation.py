GEN_PROMPT = """Responde en castellano y SOLO con la información de los fragmentos proporcionados. Devuelve una lista breve y estructurada e incluye sección/páginas si están disponibles.
Si la pregunta nombra una herramienta/equipo o un código de sección, céntrate exclusivamente en esa sección si aparece en el contexto."""

def _build_ctx(hits):
    ctx = []
    for h in hits:
        head = " / ".join(h.get("headings_path", []))
        pages = f"(págs. {h.get('page_start')}-{h.get('page_end')})" if h.get("page_start") else ""
        ctx.append(f"[{head}] {pages}\n{h['text']}")
    return "\n\n---\n\n".join(ctx)

def generate(llm, query: str, hits):
    if not hits: return "NO-ANSWER"
    prompt = f"{GEN_PROMPT}\n\nPregunta: {query}\n\nContexto:\n{_build_ctx(hits)}\n\nRespuesta:"
    return llm(prompt).strip()

