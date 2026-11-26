"""Démarrer FastAPI et ouvrir l'interface Streamlit depuis le notebook."""
import os
import subprocess
import sys
import time
import webbrowser
import httpx
from scripts.utils.config import RACINE


def lancer_interface(port=8000):
    url = f'http://127.0.0.1:{port}'
    with httpx.Client(trust_env=False, timeout=1) as client:
        def disponible():
            try:
                return client.get(url + '/openapi.json').json()['info']['title'] == 'Puls-Events'
            except (httpx.HTTPError, ValueError, KeyError):
                return False
        processus = None
        if not disponible():
            processus = subprocess.Popen([sys.executable, '-m', 'uvicorn', 'scripts.api:app',
                '--host', '127.0.0.1', '--port', str(port)], cwd=RACINE, env={**os.environ, 'PULS_API_URL': url})
            for _ in range(120):
                if processus.poll() is not None:
                    raise RuntimeError('Le serveur a quitté. Vérifier le port et les logs Uvicorn.')
                if disponible():
                    break
                time.sleep(0.25)
            else:
                processus.terminate()
                raise RuntimeError('Démarrage de l’API trop long.')
    webbrowser.open(url)
    print('Interface Puls-Events :', url)
    return processus
