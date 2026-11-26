"""Construire ou actualiser le corpus depuis OpenAgenda."""
from scripts.service_rag import ServiceRAG

if __name__ == "__main__":
    print(ServiceRAG().reconstruire())
