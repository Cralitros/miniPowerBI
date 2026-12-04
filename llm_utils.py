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
from data_utils import normalizar_texto, parece_columna_id

OPERADORES_VALIDOS = {"=", "≠", ">", "<", ">=", "<=", "entre", "contiene",
                      "empieza con", "termina con", "en lista", "antes de", "después de"}

# Verbos que, seguidos de un valor real de una columna, casi siempre indican "quiero VER las
# filas", no una pregunta agregada. El LLM ha demostrado fallar de forma recurrente en
# distinguir esto (clasifica "muéstrame las ventas de Cayma" como pregunta/resumen numérico
# en vez de filtro), así que se resuelve con una regla determinística ANTES de llamar al LLM.
VERBOS_FILTRO = ["muestrame", "muéstrame", "muestra", "dame", "lista", "listame", "filtra", "ensename", "enséñame"]


def _valor_coincide(valor_norm: str, texto_norm: str) -> bool:
    """Compara un valor real de columna contra el texto de la instrucción, tolerando
    la variación singular/plural más común en español (agregar/quitar una 's' final),
    ej. 'contratista' (valor real) vs 'contratistas' (como lo escribió el usuario)."""
    if f" {valor_norm} " in f" {texto_norm} ":
        return True
    for palabra in texto_norm.split():
        palabra_singular = palabra[:-1] if palabra.endswith("s") and len(palabra) > 1 else palabra
        if palabra_singular == valor_norm or palabra == valor_norm.rstrip("s"):
            return True
    return False


def _intentar_filtro_por_regla(texto: str, df: pd.DataFrame):
    """Detecta, sin usar el LLM, el patrón muy común 'muéstrame/dame/lista las X de <valor>'.
    Devuelve una lista de filtros si encuentra un verbo de mostrar + un valor real de una
    columna categórica de baja cardinalidad; si no, devuelve None (se recurre al LLM)."""
    texto_norm = normalizar_texto(texto)
    tiene_verbo = any(v in texto_norm.split() or texto_norm.startswith(v) for v in
                       [normalizar_texto(v) for v in VERBOS_FILTRO])
    if not tiene_verbo:
        return None

    candidatas = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() <= 20]
    for col in candidatas:
        for valor in df[col].astype(str).unique():
            valor_norm = normalizar_texto(valor)
            if valor_norm and _valor_coincide(valor_norm, texto_norm):
                return [{"col": col, "op": "=", "val": valor}]
    return None


def consultar_llm(prompt: str, endpoint: str, modelo: str, formato_json: bool = False, timeout: int = 120, num_ctx: int = 8192) -> str:
    """Envía un prompt al servidor Ollama y devuelve la respuesta en texto plano.

    num_ctx controla la ventana de contexto del modelo. Ollama usa por defecto solo
    2048 tokens si no se especifica — con contextos grandes (agregados precalculados
    de varias columnas) esto puede truncar silenciosamente el prompt y causar que el
    modelo 'alucine' datos que no vio, así que aquí se sube explícitamente."""
    payload = {"model": modelo, "prompt": prompt, "stream": False, "options": {"num_ctx": num_ctx}}
    if formato_json:
        payload["format"] = "json"
    try:
        resp = requests.post(endpoint, data=json.dumps(payload), timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        texto = data.get("response", "")

        # Diagnóstico automático de truncamiento: Ollama devuelve 'prompt_eval_count' con la
        # cantidad REAL de tokens del prompt que procesó. Si es notablemente menor a lo que
        # nosotros mismos estimamos haber enviado, es señal de que num_ctx se quedó corto y
        # el modelo no llegó a "ver" parte del contexto (a diferencia del timeout, esto NO
        # genera ningún error — el modelo simplemente responde con información incompleta).
        tokens_estimados = max(1, len(prompt) // 4)
        tokens_reales = data.get("prompt_eval_count")
        if tokens_reales is not None and tokens_reales < tokens_estimados * 0.85:
            texto += (
                f"\n\n⚠️ Posible truncamiento de contexto: el modelo solo procesó ~{tokens_reales} "
                f"tokens de un prompt estimado en ~{tokens_estimados}. Sube 'num_ctx' en la barra "
                f"lateral para que el modelo vea todo el contexto."
            )
        return texto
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
    """Arma el bloque de contexto (esquema + estadísticas + agregados precalculados + muestra)
    para el prompt del chat. Los agregados por categoría son clave: sin ellos, el LLM tiende a
    'adivinar' sumas usando estadísticas genéricas (ej. confunde el 'max' de una fila individual
    con el total de una categoría), generando respuestas incorrectas en preguntas de agregación."""
    esquema = "\n".join([f"- {c} ({df[c].dtype})" for c in df.columns])
    resumen = df.describe(include="all").to_string()
    muestra = df.head(max_filas).to_csv(index=False)

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    # Excluye columnas que parecen ser identificadores por su NOMBRE (ej. "id_venta", "id_cita").
    # OJO: no usar cardinalidad (nunique) para esto — una columna numérica legítima como
    # "total_soles" puede tener casi tantos valores únicos como filas (por ser un monto
    # calculado), y excluirla por cardinalidad la dejaría fuera de los agregados por error.
    numeric_cols_agregables = [c for c in numeric_cols if not parece_columna_id(c)]

    # Columnas tipo "precio unitario", "duración", "promedio", etc. deben PROMEDIARSE, no
    # sumarse — sumar 30 precios unitarios distintos no es una métrica de negocio válida
    # (y hace que el LLM confunda esa suma con un "precio promedio", como se observó en pruebas).
    def _es_columna_de_tasa(nombre_col: str) -> bool:
        n = nombre_col.strip().lower()
        palabras_clave = ["precio_unitario", "preciounitario", "duracion", "duración", "promedio", "tasa", "porcentaje"]
        return any(p in n for p in palabras_clave)

    categoricas = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() <= 20]
    categoricas_alta_cardinalidad = [
        c for c in df.columns
        if not pd.api.types.is_numeric_dtype(df[c]) and 20 < df[c].nunique() <= 200 and c.lower() != "fecha"
    ]

    def _linea_extremos(serie: pd.Series, etiqueta: str) -> str:
        if serie.empty:
            return ""
        val_max = serie.max()
        val_min = serie.min()
        empatados_max = serie[serie == val_max].index.tolist()
        empatados_min = serie[serie == val_min].index.tolist()

        if len(empatados_max) > 1:
            nombres = ", ".join(f"'{n}'" for n in empatados_max)
            linea_max = f"→ El valor MÁS ALTO de {etiqueta} es: EMPATE entre {nombres}, todos con ({val_max})"
        else:
            linea_max = f"→ El valor MÁS ALTO de {etiqueta} es: '{empatados_max[0]}' ({val_max})"

        if len(empatados_min) > 1:
            nombres = ", ".join(f"'{n}'" for n in empatados_min)
            linea_min = f"→ El valor MÁS BAJO de {etiqueta} es: EMPATE entre {nombres}, todos con ({val_min})"
        else:
            linea_min = f"→ El valor MÁS BAJO de {etiqueta} es: '{empatados_min[0]}' ({val_min})"

        return f"{linea_max}\n{linea_min}"

    def _linea_max_top(serie: pd.Series, etiqueta: str) -> str:
        if serie.empty:
            return ""
        val_max = serie.max()
        empatados = serie[serie == val_max].index.tolist()
        if len(empatados) > 1:
            nombres = ", ".join(f"'{n}'" for n in empatados)
            return f"→ El valor MÁS ALTO dentro de este Top 15 de {etiqueta} es: EMPATE entre {nombres}, todos con ({val_max})"
        return f"→ El valor MÁS ALTO dentro de este Top 15 de {etiqueta} es: '{empatados[0]}' ({val_max})"

    bloques_agregados = []
    for cat in categoricas:
        conteo = df.groupby(cat).size().sort_values(ascending=False)
        bloques_agregados.append(
            f"Conteo de filas (registros) agrupado por '{cat}':\n{conteo.to_string()}\n"
            f"{_linea_extremos(conteo, f'conteo por {cat}')}"
        )
        for num in numeric_cols_agregables:
            if _es_columna_de_tasa(num):
                tabla = df.groupby(cat)[num].mean().round(2).sort_values(ascending=False)
                etiqueta = f"promedio de {num} por {cat}"
                titulo = f"Promedio de '{num}' agrupado por '{cat}' (NO sumar, es un valor por unidad)"
            else:
                tabla = df.groupby(cat)[num].sum().sort_values(ascending=False)
                etiqueta = f"suma de {num} por {cat}"
                titulo = f"Suma total de '{num}' agrupado por '{cat}'"
            bloques_agregados.append(
                f"{titulo}:\n{tabla.to_string()}\n"
                f"{_linea_extremos(tabla, etiqueta)}"
            )

    # Para columnas con muchos valores únicos (ej. "producto", "servicio"), una tabla completa
    # sería enorme — se limita a un Top 15 por cada numérica, suficiente para responder
    # preguntas del tipo "¿cuál producto se vendió/generó más?".
    for cat in categoricas_alta_cardinalidad:
        conteo = df.groupby(cat).size().sort_values(ascending=False).head(15)
        bloques_agregados.append(
            f"Top 15 de conteo de filas agrupado por '{cat}':\n{conteo.to_string()}\n"
            f"{_linea_max_top(conteo, f'conteo por {cat}')}"
        )
        for num in numeric_cols_agregables:
            if _es_columna_de_tasa(num):
                tabla = df.groupby(cat)[num].mean().round(2).sort_values(ascending=False).head(15)
                bloques_agregados.append(
                    f"Top 15 de PROMEDIO de '{num}' agrupado por '{cat}' (NO sumar, es un valor por unidad):\n{tabla.to_string()}\n"
                    f"{_linea_max_top(tabla, f'promedio de {num} por {cat}')}"
                )
            else:
                tabla = df.groupby(cat)[num].sum().sort_values(ascending=False).head(15)
                bloques_agregados.append(
                    f"Top 15 de '{num}' agrupado por '{cat}' (solo los 15 más altos):\n{tabla.to_string()}\n"
                    f"{_linea_max_top(tabla, f'suma de {num} por {cat}')}"
                )
    agregados_texto = "\n\n".join(bloques_agregados) if bloques_agregados else "(sin columnas categóricas de baja cardinalidad para agregar)"

    return (
        f"Eres un asistente de analítica de datos para una MIPYME peruana.\n"
        f"Responde SOLO con base en los datos proporcionados. Si no puedes responder con estos datos, dilo explícitamente.\n"
        f"IMPORTANTE: para preguntas sobre totales, sumas, conteos ('cuántas', 'cuántos'), o "
        f"'la categoría/persona con más/menos X', usa EXCLUSIVAMENTE los valores exactos de la "
        f"sección AGREGADOS PRECALCULADOS de abajo — NO derives ni estimes sumas o conteos a "
        f"partir de ESTADÍSTICAS DESCRIPTIVAS ni de la MUESTRA DE DATOS, ya que esas dos secciones "
        f"no contienen agregados por categoría y llevan a respuestas incorrectas.\n"
        f"CUIDADO: no confundas columnas con nombres parecidos — cada bloque de AGREGADOS indica "
        f"el nombre EXACTO de la columna entre comillas simples (ej. 'cliente' y 'cliente_frecuente' "
        f"son columnas DISTINTAS; no le pongas a una el nombre de la otra en tu respuesta).\n\n"
        f"ESQUEMA DE COLUMNAS:\n{esquema}\n\n"
        f"AGREGADOS PRECALCULADOS (usa estos números exactos):\n{agregados_texto}\n\n"
        f"ESTADÍSTICAS DESCRIPTIVAS (solo para rangos/promedios generales, NO para sumas/conteos por categoría):\n{resumen}\n\n"
        f"MUESTRA DE DATOS (primeras {max_filas} filas, formato CSV):\n{muestra}\n"
    )


def interpretar_instruccion(texto: str, df: pd.DataFrame, endpoint: str, modelo: str, timeout: int = 120, num_ctx: int = 8192):
    """Interpreta una instrucción en lenguaje natural y decide entre 4 posibles intenciones:
    FILTRO (reducir filas), GRÁFICO (visualizar), TABLA (mostrar datos agrupados en tabla),
    o PREGUNTA (requiere una respuesta en texto libre, no una vista de datos).

    Antes de recurrir al LLM, se intenta una regla determinística para el patrón muy común
    'muéstrame/dame/lista las X de <valor>', que el LLM ha demostrado clasificar mal de forma
    recurrente. Esto además evita una llamada innecesaria al modelo (más rápido y sin costo
    de cómputo) cuando el patrón es inequívoco."""
    filtro_por_regla = _intentar_filtro_por_regla(texto, df)
    if filtro_por_regla:
        return "filtro", filtro_por_regla, None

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
(A) "filtro": pide VER/MOSTRAR/LISTAR las filas/registros/ventas de un valor específico, SIN pedir
un número o total (ej. "muéstrame las ventas de Cayma", "muestra los pedidos de Delivery",
"lista las citas de la estilista Fiorella"). La señal clave es un verbo de mostrar (muéstrame,
muestra, dame, lista, filtra) seguido de "las ventas/filas/citas/pedidos DE <valor>", SIN pedir
una cifra — en ese caso SIEMPRE es "filtro", incluso si menciona una categoría/distrito específico.
(B) "grafico": pide explícitamente ver un GRÁFICO, VISUALIZACIÓN o COMPARACIÓN VISUAL de UN aspecto puntual (ej. "grafica ventas por categoría").
(C) "tabla": pide ver los datos organizados/agrupados EN FORMATO TABLA de UN aspecto puntual (ej. "dame una TABLA con el total por distrito").
(D) "pregunta": pide una CIFRA, TOTAL, PROMEDIO o CONTEO puntual (ej. "¿cuál fue el producto más
vendido?", "¿cuántas ventas hubo en Cayma?", "¿cuánto se vendió en Cayma?"). Diferencia clave con
"filtro": aquí el usuario quiere UN NÚMERO como respuesta, no ver las filas.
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
    respuesta = consultar_llm(prompt, endpoint, modelo, formato_json=True, timeout=timeout, num_ctx=num_ctx)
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
