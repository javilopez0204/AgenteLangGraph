# Agente redactor de noticias con LangGraph

Escribes un tema y el agente busca información en la web, prepara un esquema y redacta un artículo. Está hecho con **LangGraph**, **Gemini** y **Tavily**, con interfaz en **Streamlit**.

## Cómo funciona

```mermaid
flowchart TD
    A([Tema]) --> S[search<br/>Gemini decide si buscar]
    S -->|necesita datos| T[tools<br/>búsqueda en Tavily]
    T --> S
    S -->|información suficiente| O[outliner<br/>prepara el esquema]
    O --> W[writer<br/>redacta el artículo]
    W --> F([Artículo])
    S -->|la búsqueda falla| E[end_error<br/>muestra el error]
```

| Nodo | Qué hace |
|---|---|
| `search` | Decide si hace falta buscar y con qué consulta |
| `tools` | Ejecuta la búsqueda en Tavily (hasta 5 resultados) |
| `outliner` | Convierte los resultados en un esquema |
| `writer` | Redacta el artículo a partir del esquema |
| `end_error` | Termina el flujo si falla la búsqueda |

## Decisiones de diseño

- **Un nodo por tarea.** Buscar, planificar y redactar tienen cada uno su propio prompt.
- **Los errores cortan el flujo.** Si Tavily falla, por ejemplo por una clave no válida, el grafo termina y avisa al usuario en lugar de seguir llamando al modelo.
- **Reintentos.** Si Gemini devuelve una respuesta vacía, se repite la llamada hasta 3 veces.
- **Traza visible.** La interfaz muestra el progreso y permite ver lo que ha producido cada nodo.
- **Claves fuera del código.** Se introducen en la interfaz y no se guardan en el repositorio.

## Ponerlo en marcha

Necesitas Python 3.10 o superior, una clave de [Google AI Studio](https://aistudio.google.com/api-keys) y otra de [Tavily](https://tavily.com).

```bash
git clone https://github.com/javilopez0204/AgenteLangGraph.git
cd AgenteLangGraph
pip install -r requirements.txt
streamlit run app.py
```

Introduce las dos claves en la barra lateral, escribe un tema y pulsa **Generar Artículo**.

## Pruebas

`python test_app.py` recorre el grafo sin claves ni conexión: búsqueda correcta, sin resultados y con clave no válida.

## Limitaciones

- El artículo no enlaza las fuentes consultadas.
- No hay una comprobación automática de los datos: conviene revisar el texto antes de usarlo.
- El modelo está fijado en `gemini-2.5-flash-lite`.
