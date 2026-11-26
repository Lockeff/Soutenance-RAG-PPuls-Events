"""Adaptateurs Mistral pour les métriques collections de Ragas 0.4.3."""
import math

from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings
from ragas.llms.base import InstructorBaseRagasLLM
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.metrics.collections import AnswerRelevancy, ContextRecall, FactualCorrectness, Faithfulness

from scripts.utils.config import MODELE_EMBEDDING, MODELE_GENERATION


class JugeMistral(InstructorBaseRagasLLM):
    def __init__(self):
        self.chat = ChatMistralAI(model=MODELE_GENERATION, temperature=0, timeout=120)

    def generate(self, prompt, response_model):
        return self.chat.with_structured_output(response_model, method='json_schema').invoke(prompt)

    async def agenerate(self, prompt, response_model):
        return await self.chat.with_structured_output(response_model, method='json_schema').ainvoke(prompt)


class VecteursMistral(BaseRagasEmbedding):
    def __init__(self):
        super().__init__()
        self.modele = MistralAIEmbeddings(model=MODELE_EMBEDDING)

    def embed_text(self, text, **kwargs):
        return self.modele.embed_query(text)

    async def aembed_text(self, text, **kwargs):
        return await self.modele.aembed_query(text)

    async def aembed_texts(self, texts, **kwargs):
        return await self.modele.aembed_documents(texts)


async def mesurer(lignes):
    juge = JugeMistral()
    metriques = [
        (Faithfulness(llm=juge), ('user_input', 'response', 'retrieved_contexts')),
        (AnswerRelevancy(llm=juge, embeddings=VecteursMistral()), ('user_input', 'response')),
        (ContextRecall(llm=juge), ('user_input', 'retrieved_contexts', 'reference')),
        (FactualCorrectness(llm=juge), ('response', 'reference')),
    ]
    resultats = []
    for ligne in lignes:
        scores, erreurs = {}, {}
        for metrique, champs in metriques:
            try:
                resultat = await metrique.ascore(**{c: ligne[c] for c in champs})
                valeur = float(resultat.value)
                if not math.isfinite(valeur):
                    raise ValueError('Score indéfini')
                scores[metrique.name] = valeur
            except Exception as exc:
                scores[metrique.name] = None
                erreurs[metrique.name] = type(exc).__name__
            print(f'{metrique.name} : {scores[metrique.name]}', flush=True)
        resultats.append(dict(**ligne, scores=scores, erreurs_metriques=erreurs))
    return resultats
