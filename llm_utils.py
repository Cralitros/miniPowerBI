"""
llm_utils.py
Funciones relacionadas con el modelo de lenguaje (LLM): envío de prompts,
construcción de contexto a partir del DataFrame, e interpretación de
instrucciones en lenguaje natural (filtro vs. gráfico).

NOTA METODOLÓGICA (para el Capítulo IV/VI de la tesis):
Esta implementación arma el contexto (esquema + estadísticas + muestra de filas)
directamente en el prompt enviado al LLM. Es una arquitectura de "generación
aumentada por contexto" simplificada. Si tu Marco Teórico describe una
arquitectura RAG completa (embeddings + base de datos vectorial), sé preciso
en el Cap. IV/VI sobre cuál de las dos implementaste, para que la descripción
coincida exactamente con el código y no genere preguntas del jurado.
"""
import json
import requests
import pandas as pd

OPERADORES_VALIDOS = {"=", "≠", ">", "<", ">=", "<=", "entre", "contiene",
                      "empieza con", "termina con", "en lista", "antes de", "después de"}


def consultar_llm(prompt: str, endpoint: str, modelo: str, formato_json: bool = False, timeout: int = 120) -> str:
    """Envía un prompt al servidor Ollama y devuelve la respuesta en texto plano."""
    payload = {"model": modelo, "prompt": prompt, "stream": False}
    if formato_json:
        payload["format"] = "json"
    try:
        resp = requests.post(endpoint, data=json.dumps(payload), timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        return data.get("response", "")
    except requests.exceptions.ReadTimeout:
        return (
            f"⚠️ El modelo tardó más de {timeout}s en responder (timeout). Esto es normal en CPU con "
            "preguntas que piden respuestas largas (ej. 'estadísticas descriptivas'). Prueba: (1) subir "
            "el 'Tiempo máximo de espera' en la barra lateral, (2) usar un modelo más liviano, o (3) hacer "
            "la pregunta más específica (ej. pedir solo la estadística de una columna a la vez)."
        )
    except requests.exceptions.ConnectionError:
        return (
            "⚠️ No se pudo conectar al servidor del modelo. Verifica que Ollama esté "
            "corriendo localmente (`ollama serve`) y que el modelo esté descargado "
            f"(`ollama pull {modelo}`)."
        )
    except Exception as e:
        return f"⚠️ Error al consultar el modelo: {e}"


def construir_contexto(df: pd.DataFrame, max_filas: int = 15) -> str:
    """Arma el bloque de contexto (esquema + estadísticas + muestra) para el prompt del chat."""
    esquema = "\n".join([f"- {c} ({df[c].dtype})" for c in df.columns])
    resumen = df.describe(include="all").to_string()
    muestra = df.head(max_filas).to_csv(index=False)
    return (
        f"Eres un asistente de analítica de datos para una MIPYME peruana.\n"
        f"Responde SOLO con base en los datos proporcionados. Si no puedes responder con estos datos, dilo explícitamente.\n\n"
        f"ESQUEMA DE COLUMNAS:\n{esquema}\n\n"
        f"ESTADÍSTICAS DESCRIPTIVAS:\n{resumen}\n\n"
        f"MUESTRA DE DATOS (primeras {max_filas} filas, formato CSV):\n{muestra}\n"
    )


def interpretar_instruccion(texto: str, df: pd.DataFrame, endpoint: str, modelo: str, timeout: int = 120):
    """Interpreta una instrucción en lenguaje natural y decide entre 4 posibles intenciones:
    FILTRO (reducir filas), GRÁFICO (visualizar), TABLA (mostrar datos agrupados en tabla),
    o PREGUNTA (requiere una respuesta en texto libre, no una vista de datos)."""
    esquema = "\n".join([f"- {c} ({df[c].dtype})" for c in df.columns])
    valores_categoricos = "\n".join(
        f"- {c}: {sorted(df[c].astype(str).unique().tolist())[:15]}"
        for c in df.columns if not pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() <= 20
    )
    numeric_cols = df.select_dtypes(include="number").columns.tolist()

    prompt = f"""Eres el intérprete de instrucciones de una plataforma de analítica de datos.

COLUMNAS DISPONIBLES:
{esquema}

VALORES REALES DE COLUMNAS CATEGÓRICAS (usa EXACTAMENTE estos valores, tal como están escritos):
{valores_categoricos}

Decide cuál de estas 5 intenciones pide la instrucción del usuario:
(A) "filtro": reducir/mostrar solo ciertas filas de la tabla (ej. "muéstrame las ventas de Cayma").
(B) "grafico": pide explícitamente ver un GRÁFICO, VISUALIZACIÓN o COMPARACIÓN VISUAL de UN aspecto puntual (ej. "grafica ventas por categoría").
(C) "tabla": pide ver los datos organizados/agrupados EN FORMATO TABLA de UN aspecto puntual (ej. "dame una TABLA con el total por distrito").
(D) "pregunta": una pregunta puntual sobre un dato o hecho específico (ej. "¿cuál fue el producto más vendido?", "¿cuántas ventas hubo en Cayma?").
(E) "resumen": pide una visión GENERAL o COMPLETA de todo el archivo/dataset, sin especificar un
único aspecto (ej. "dame un resumen del archivo", "analiza estos datos", "qué me puedes decir de
esto", "hazme un resumen", "describe los datos", "genera estadísticas descriptivas", "dame un
panorama general"). Esta intención SIEMPRE debe combinar texto + tabla + gráfico, así que
cualquier pedido de "resumen"/"análisis general"/"panorama" es "resumen", nunca "pregunta" ni "tabla".

Si es FILTRO, responde:
{{"tipo": "filtro", "filtros": [{{"col": "...", "op": "...", "val": "..."}}]}}
Operadores válidos: "=", "≠", ">", "<", ">=", "<=", "entre" (val: "min,max"), "contiene",
"empieza con", "termina con", "en lista" (val separado por coma), "antes de", "después de".
Usa EXACTAMENTE los valores reales listados arriba. Si el usuario menciona varias categorías de
la misma columna, usa un solo filtro "en lista" con todos los valores separados por coma.

Si es GRÁFICO, responde:
{{"tipo": "grafico", "grafico": {{"chart_type": "Barras|Líneas|Pastel (Pie)|Histograma",
"x": "columna_categoria_o_fecha", "y": "columna_numerica_o_(conteo)", "agg": "suma|promedio|conteo"}}}}

Si es TABLA, responde:
{{"tipo": "tabla", "tabla": {{"x": "columna_a_agrupar", "y": "columna_numerica_o_(conteo)", "agg": "suma|promedio|conteo"}}}}

Si es PREGUNTA, responde:
{{"tipo": "pregunta"}}

Si es RESUMEN, responde:
{{"tipo": "resumen"}}

Para "y" en grafico/tabla usa una de estas columnas numéricas si aplica: {numeric_cols}

Responde ÚNICAMENTE con el JSON, sin explicaciones ni texto adicional.

INSTRUCCIÓN DEL USUARIO: {texto}
"""
    respuesta = consultar_llm(prompt, endpoint, modelo, formato_json=True, timeout=timeout)
    try:
        data = json.loads(respuesta)
        tipo = data.get("tipo")

        if tipo == "filtro":
            filtros = data.get("filtros", [])
            filtros_validos = [
                f for f in filtros
                if f.get("col") in df.columns and f.get("op") in OPERADORES_VALIDOS and f.get("val")
            ]
            return "filtro", filtros_validos, None

        elif tipo in ("grafico", "tabla"):
            g = data.get(tipo, {})
            if g.get("x") in df.columns:
                y_val = g.get("y", "(conteo)")
                if y_val != "(conteo)" and y_val not in numeric_cols:
                    y_val = "(conteo)"
                cfg = {
                    "type": g.get("chart_type", "Barras"),  # solo se usa si tipo == "grafico"
                    "x": g.get("x"),
                    "y": y_val,
                    "agg": g.get("agg", "suma"),
                }
                return tipo, cfg, None
            return tipo, None, respuesta

        elif tipo == "pregunta":
            return "pregunta", None, None

        elif tipo == "resumen":
            return "resumen", None, None

        return None, None, respuesta
    except Exception:
        return None, None, respuesta  # respuesta cruda para depuración
