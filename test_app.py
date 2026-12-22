"""Recorre el grafo sin claves ni red: `python test_app.py`."""
from unittest.mock import Mock, patch

import requests
from langchain_core.messages import AIMessage, HumanMessage

import app


def recorrido(respuesta_http, titular=""):
    """Nodos visitados usando la herramienta real de Tavily y un Gemini simulado."""
    llm = Mock()
    llm.bind_tools.return_value = llm
    llm.invoke.side_effect = [
        AIMessage("", tool_calls=[{
            "name": "tavily_search_results_json", "args": {"query": "tema"}, "id": "1",
        }]),
        AIMessage("información suficiente"),
        AIMessage("esquema"),
        AIMessage("artículo"),
    ]
    resultados = [{"title": titular, "url": "https://example.com", "content": titular, "score": 1.0}]
    respuesta = Mock(status_code=200)
    respuesta.json.return_value = {"query": "tema", "results": resultados if titular else []}
    if respuesta_http != 200:
        respuesta.raise_for_status.side_effect = requests.HTTPError(f"{respuesta_http} Unauthorized")

    with patch.object(app, "ChatGoogleGenerativeAI", return_value=llm), \
         patch("requests.post", return_value=respuesta):
        grafo = app.build_graph("clave", "clave", "modelo")
        entrada = {"messages": [HumanMessage("tema")], "error": ""}
        return [nodo for evento in grafo.stream(entrada) for nodo in evento]


COMPLETO = ["search", "tools", "search", "outliner", "writer"]


def test_noticia_normal():
    assert recorrido(200, "Nuevo ordenador cuántico") == COMPLETO


def test_noticia_que_menciona_un_error():
    assert recorrido(200, "Error 401 Unauthorized: el fallo que tumbó un banco") == COMPLETO


def test_busqueda_sin_resultados_no_es_un_fallo():
    assert recorrido(200) == COMPLETO


def test_clave_invalida_corta_el_flujo():
    assert recorrido(401) == ["search", "tools", "search", "end_error"]


if __name__ == "__main__":
    for nombre, prueba in list(globals().items()):
        if nombre.startswith("test_"):
            prueba()
            print("ok", nombre)
