"""Interface Streamlit du chatbot. Les actions passent par l'API REST locale."""
import os
from urllib.parse import urlsplit

import httpx
import streamlit as st

API = os.getenv("PULS_API_URL", "http://127.0.0.1:8000")


def appeler(route, corps=None):
    try:
        # Une reconstruction de tout le corpus peut prendre plusieurs minutes.
        with httpx.Client(trust_env=False, timeout=httpx.Timeout(None, connect=5)) as client:
            reponse = client.post(API + route, json=corps)
            reponse.raise_for_status()
            return reponse.json()
    except httpx.HTTPStatusError as erreur:
        detail = erreur.response.json().get("detail")
        st.error(detail if isinstance(detail, str) else "La requête a été refusée.")
    except httpx.RequestError:
        st.error("Connexion à l’API locale interrompue.")
    return None


st.set_page_config(page_title="Puls-Events")
st.title("Puls-Events")
with st.form("question"):
    question = st.text_area("Quelle sortie culturelle cherches-tu ?", max_chars=4000)
    envoyer = st.form_submit_button("Poser ma question")
if envoyer:
    if question.strip():
        with st.spinner("Recherche en cours…"):
            resultat = appeler("/ask", {"question": question})
        if resultat is not None:
            st.markdown(resultat["reponse"])
            temps = resultat["temps_ms"]
            if resultat["statut"] == "catalogue":
                lignes = [{"Événement": source["titre"], "Ville": source["ville"],
                           "Prochaine séance": source["seances"][0]["debut"], "Fiche": source["url_source"]}
                          for source in resultat["sources"]]
                st.dataframe(lignes, hide_index=True, column_config={"Fiche": st.column_config.LinkColumn("Fiche")})
                st.caption(f"Catalogue préparé localement en {temps['total_ms']:.0f} ms")
            else:
                for source in resultat["sources"]:
                    url = source.get("url_source") or ""
                    if urlsplit(url).scheme in {"http", "https"}:
                        st.link_button(source["titre"], url)
                    else:
                        st.text(source["titre"])
                st.caption(f"Total {temps['total_ms']:.0f} ms · Embedding {temps['embedding_ms']:.0f} ms · "
                           f"FAISS et filtre {temps['faiss_filtre_ms']:.0f} ms · Génération {temps['generation_ms']:.0f} ms")
    else:
        st.info("Écris une question sur un événement culturel.")

st.divider()
st.caption("L’actualisation télécharge OpenAgenda. Une nouvelle vectorisation peut consommer des crédits Mistral.")
if st.button("Actualiser depuis OpenAgenda"):
    with st.spinner("Reconstruction de la base en cours…"):
        bilan = appeler("/rebuild")
    if bilan is not None:
        st.success(f"{bilan['evenements']} événements et {bilan['chunks']} passages indexés.")
