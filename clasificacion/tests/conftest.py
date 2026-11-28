"""Fixtures comunes de las pruebas."""

import os
import subprocess
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

DATASET_PATH = os.environ.get("POLEN_DATASET_PATH", "/data/data3/Polen-4i/guille/full_data")
DICTIONARY_CSV = os.path.join(REPO_ROOT, "clasificacion", "data", "muestras_diccionario.csv")


@pytest.fixture(scope="session")
def repo_root():
    return REPO_ROOT


@pytest.fixture(scope="session")
def dictionary_csv():
    if not os.path.isfile(DICTIONARY_CSV):
        pytest.skip(f"no está el diccionario: {DICTIONARY_CSV}")
    return DICTIONARY_CSV


@pytest.fixture(scope="session")
def dataset_path():
    if not os.path.isdir(DATASET_PATH):
        pytest.skip(f"no está el conjunto de imágenes: {DATASET_PATH}")
    return DATASET_PATH


@pytest.fixture(scope="session")
def conv_capable():
    """True si en esta máquina se puede correr una convolución.

    En algunas CPU, NNPACK termina el proceso con SIGFPE; por eso se prueba en
    un subproceso.
    """
    code = "import torch; torch.nn.Conv2d(3,2,3)(torch.randn(1,3,8,8)); print('ok')"
    try:
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=60)
    except Exception:
        return False
    return r.returncode == 0 and b"ok" in r.stdout
