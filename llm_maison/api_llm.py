"""
LLM à clé API (Gemini / OpenAI), utilisé UNIQUEMENT pour la comparaison
côte à côte dans la nouvelle fenêtre. Il reçoit exactement les mêmes passages
que le LLM fait main. Réglages lus dans config.yaml (section llm) si elle existe.
"""
import os


def _read_config_llm():
    try:
        import yaml
        with open("config.yaml", encoding="utf-8") as f:
            return (yaml.safe_load(f) or {}).get("llm") or {}
    except Exception:
        return {}


def _llm_settings():
    s = {"provider": "gemini", "model": "gemini-2.5-flash", "api_key_env": "GOOGLE_API_KEY"}
    llm = _read_config_llm()
    for k in s:
        if llm.get(k):
            s[k] = llm[k]
    s["api_key"] = llm.get("api_key")
    return s


def _read_dotenv():
    """Lit un fichier .env (KEY=valeur) sans dépendance, comme python-dotenv."""
    vals = {}
    for path in (".env", os.path.join("src", ".env")):
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        vals[k.replace("export ", "").strip()] = v.strip().strip('"').strip("'")
    return vals


def _find_key(s):
    """Cherche la clé exactement là où l'application existante peut la mettre :
    variable d'environnement, fichier .env, secrets Streamlit, config.yaml."""
    names = [s["api_key_env"], "GOOGLE_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY"]
    if s["provider"] != "openai":
        names.remove("OPENAI_API_KEY")
    dotenv = _read_dotenv()
    secrets = {}
    try:
        import streamlit as st
        secrets = dict(st.secrets)
    except Exception:
        pass
    for n in names:
        for src in (os.environ, dotenv, secrets):
            if src.get(n):
                return str(src[n])
    if s.get("api_key"):
        return s["api_key"]
    try:  # clé saisie dans l'interface de l'application principale
        import streamlit as st
        for k, v in st.session_state.items():
            if "api_key" in str(k).lower() and isinstance(v, str) and len(v) > 20:
                return v
    except Exception:
        pass
    return None


def describe():
    s = _llm_settings()
    return f"{s['provider']} · {s['model']}"


def answer_with_api(query, passages):
    s = _llm_settings()
    context = "\n\n".join(f"[Source: {p['doc']}, page {p['page']}]\n{p['text']}" for p in passages)
    prompt = (
        "Tu es un assistant qui répond STRICTEMENT à partir du contexte fourni.\n"
        "Si l'information n'est pas dans le contexte, réponds \"Je ne sais pas\".\n\n"
        f"Contexte :\n{context}\n\nQuestion : {query}\n\n"
        "Réponds de façon claire et concise, en citant la page entre parenthèses."
    )
    key = _find_key(s)
    if not key:
        raise ValueError(f"clé API introuvable ({s['api_key_env']} absente de l'environnement, "
                         "du fichier .env, de .streamlit/secrets.toml et de config.yaml)")
    if s["provider"] == "openai":
        from openai import OpenAI
        r = OpenAI(api_key=key).chat.completions.create(
            model=s["model"], messages=[{"role": "user", "content": prompt}])
        return r.choices[0].message.content
    try:
        from google import genai            # nouveau SDK google-genai
    except ImportError:
        genai = None
    if genai is not None:
        # le client est gardé dans une variable : créé « en passant », il serait
        # fermé avant la requête (« the client has been closed »)
        client = genai.Client(api_key=key)
        try:
            return client.models.generate_content(model=s["model"], contents=prompt).text
        finally:
            try:
                client.close()
            except Exception:
                pass
    else:
        import google.generativeai as old   # ancien SDK google-generativeai
        old.configure(api_key=key)
        return old.GenerativeModel(s["model"]).generate_content(prompt).text
