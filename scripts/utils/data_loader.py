"""Collecte OpenAgenda et préparation commune au notebook et à l’indexeur."""
import gzip
import json
import re
import unicodedata
from html.parser import HTMLParser
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd

REGION = "Île-de-France"
FUSEAU = "Europe/Paris"
BASE_URL = (
    "https://public.opendatasoft.com/api/explore/v2.1/catalog/datasets/"
    "evenements-publics-openagenda/exports/json"
)
CHAMPS = [
    "uid", "title_fr", "description_fr", "longdescription_fr",
    "location_name", "location_address", "location_city", "location_region",
    "lastdate_end", "timings", "updatedat", "category", "keywords_fr",
    "canonicalurl", "conditions_fr", "status",
]


def debut_periode():
    jour = pd.Timestamp.now(tz=FUSEAU).normalize()
    return (jour - pd.DateOffset(years=1)).tz_convert("UTC")


def telecharger_export(date_debut):
    region_sql = REGION.replace("'", "''")
    parametres = {
        "where": (
            f"location_region = '{region_sql}' "
            f"AND lastdate_end >= date'{date_debut.isoformat()}'"
        ),
        "select": ",".join(CHAMPS),
    }
    url = BASE_URL + "?" + urlencode(parametres)
    with urlopen(url, timeout=180) as reponse:
        contenu = reponse.read()
        if reponse.headers.get("Content-Encoding", "").lower() == "gzip":
            contenu = gzip.decompress(contenu)
    return pd.DataFrame(json.loads(contenu)).reindex(columns=CHAMPS)


def filtrer_perimetre(df_brut, date_debut):
    dates_fin = pd.to_datetime(df_brut["lastdate_end"], utc=True, format="ISO8601", errors="raise")
    return df_brut.loc[
        df_brut["location_region"].eq(REGION) & dates_fin.ge(date_debut)
    ].reset_index(drop=True)


class TexteHTML(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.morceaux = []
        self.ignore = 0

    def handle_starttag(self, balise, attributs):
        if balise in {"script", "style"}:
            self.ignore += 1
        if balise in {"p", "br", "div", "li"}:
            self.morceaux.append(" ")

    def handle_endtag(self, balise):
        if balise in {"script", "style"}:
            self.ignore = max(0, self.ignore - 1)
        if balise in {"p", "div", "li"}:
            self.morceaux.append(" ")

    def handle_data(self, texte):
        if self.ignore == 0:
            self.morceaux.append(texte)

def nettoyer_texte(valeur):
    if valeur is None or (not isinstance(valeur, (str, list, dict)) and pd.isna(valeur)):
        return ""
    lecteur = TexteHTML()
    lecteur.feed(str(valeur))
    return " ".join("".join(lecteur.morceaux).split())

def lire_json(valeur):
    return json.loads(valeur) if isinstance(valeur, str) else valeur


def convertir_seances(valeur):
    seances = lire_json(valeur)
    if seances is None:
        return []
    if not isinstance(seances, list):
        raise ValueError("timings doit contenir une liste de séances.")
    return [dict(seance,
                 begin=pd.to_datetime(seance["begin"], utc=True, errors="raise"),
                 end=pd.to_datetime(seance["end"], utc=True, errors="raise"))
            for seance in seances]


def convertir_mots_cles(valeur):
    if valeur is None:
        return []
    if not isinstance(valeur, list):
        raise ValueError("keywords_fr doit contenir une liste de textes.")
    return [nettoyer_texte(mot) for mot in valeur]


def nettoyer_evenements(df_brut):
    df = df_brut.copy()
    for champ in ["uid", "title_fr", "location_name", "location_address",
                  "location_city", "location_region", "conditions_fr", "canonicalurl"]:
        df[champ] = df[champ].map(nettoyer_texte)

    description_longue = df["longdescription_fr"].map(nettoyer_texte)
    description_courte = df["description_fr"].map(nettoyer_texte)
    df["description"] = description_longue.where(description_longue.ne(""), description_courte)
    df["updatedat"] = pd.to_datetime(df["updatedat"], utc=True, format="ISO8601", errors="raise")
    df["lastdate_end"] = pd.to_datetime(df["lastdate_end"], utc=True, format="ISO8601", errors="raise")

    df["timings"] = df["timings"].map(convertir_seances)
    df["keywords_fr"] = df["keywords_fr"].map(convertir_mots_cles)
    df["category"] = df["category"].map(nettoyer_texte)
    df["status"] = pd.array(
        [statut["id"] if statut is not None else pd.NA
         for statut in df["status"].map(lire_json)],
        dtype="Int64",
    )
    return df


def dedoublonner(df):
    avec_id = df["uid"].ne("")
    return pd.concat([
        df.loc[avec_id]
          .sort_values("updatedat", ascending=False, na_position="last", kind="stable")
          .drop_duplicates("uid", keep="first"),
        df.loc[~avec_id],
    ], ignore_index=True)


TERMES_CULTURELS = (
    "concert", "concerts", "musique", "musical", "musicale", "jazz", "opera",
    "theatre", "danse", "spectacle", "spectacles", "cinema", "cine",
    "exposition", "expositions", "musee", "musees", "patrimoine",
    "litterature", "litteraire", "lecture", "lectures", "conte", "contes",
    "poesie", "chorale", "cirque", "photographie", "peinture", "sculpture",
    "arts plastiques", "arts visuels", "bande dessinee", "chanson",
    "orchestre", "ballet", "visite guidee",
)


def normaliser_pour_filtre(texte):
    sans_accents = "".join(
        lettre for lettre in unicodedata.normalize("NFD", texte.casefold())
        if unicodedata.category(lettre) != "Mn"
    )
    return " ".join(re.findall(r"\w+", sans_accents))


motif_culturel = re.compile(r"\b(?:" + "|".join(map(re.escape, TERMES_CULTURELS)) + r")\b")


def est_culturel(titre, mots_cles):
    # Les champs sont examinés séparément : une expression ne traverse pas deux champs.
    return any(motif_culturel.search(normaliser_pour_filtre(texte)) is not None
               for texte in [titre, *mots_cles])


def marquer_evenements_culturels(df):
    df = df.copy()
    df["est_culturel"] = [est_culturel(titre, mots)
                           for titre, mots in zip(df["title_fr"], df["keywords_fr"], strict=True)]
    return df


def structurer_evenements(df):
    lignes_completes = df["uid"].ne("") & df["title_fr"].ne("") & df["description"].ne("")
    return df.loc[lignes_completes & df["est_culturel"], [
        "uid", "title_fr", "description", "location_name", "location_address",
        "location_city", "location_region", "lastdate_end", "timings", "updatedat",
        "category", "keywords_fr", "canonicalurl", "conditions_fr", "status", "est_culturel",
    ]].rename(columns={
        "uid": "id", "title_fr": "titre", "location_name": "lieu",
        "location_address": "adresse", "location_city": "ville",
        "location_region": "region", "lastdate_end": "fin_derniere_seance",
        "timings": "seances", "updatedat": "date_mise_a_jour",
        "category": "categorie", "keywords_fr": "mots_cles",
        "canonicalurl": "url_source", "conditions_fr": "conditions", "status": "statut",
    }).reset_index(drop=True)


def preparer_evenements(df_brut):
    df = nettoyer_evenements(df_brut)
    df = dedoublonner(df)
    return structurer_evenements(marquer_evenements_culturels(df))


def telecharger_evenements():
    date_debut = debut_periode()
    df = filtrer_perimetre(telecharger_export(date_debut), date_debut)
    return preparer_evenements(df)
