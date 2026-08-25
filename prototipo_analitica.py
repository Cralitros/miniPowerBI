import streamlit as st
import pandas as pd
import plotly.express as px
import requests
import json
import unicodedata

st.set_page_config(page_title="Plataforma de Analítica con IA Generativa", layout="wide")

# ============================================================
# ESTADO INICIAL
# ============================================================
if "filters" not in st.session_state:
    st.session_state.filters = []
if "charts" not in st.session_state:
    st.session_state.charts = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

st.title("📊 Plataforma de Analítica de Datos con IA Generativa")
st.caption("Prototipo de tesis — carga, edición, dashboard y consultas en lenguaje natural sobre tus datos")

uploaded_file = st.sidebar.file_uploader("📁 Sube tu archivo CSV", type=["csv"])

with st.sidebar:
    st.markdown("---")
    st.subheader("⚙️ Configuración del modelo (LLM)")
    st.caption("Apunta a un servidor Ollama local corriendo un modelo open source (Llama 3, Mistral).")
    llm_endpoint = st.text_input("Endpoint Ollama", value="http://localhost:11434/api/generate")
    llm_model = st.selectbox("Modelo", ["llama3", "mistral", "llama3.1", "otro"])
    if llm_model == "otro":
        llm_model = st.text_input("Nombre del modelo exacto", value="llama3")

if not uploaded_file:
    st.info("⬅️ Sube un archivo CSV desde la barra lateral para comenzar.")
    st.stop()

# ============================================================
# FUNCIONES GLOBALES DEL MODELO (LLM) — usadas por Filtros y por Consultas IA
# ============================================================
def normalizar_texto(texto: str) -> str:
    """Quita acentos y pasa a minúsculas, para que 'lacteos' matchee con 'Lácteos'."""
    if texto is None:
        return ""
    texto = str(texto).strip().lower()
    texto = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in texto if not unicodedata.combining(c))


def consultar_llm(prompt: str, endpoint: str, modelo: str, formato_json: bool = False) -> str:
    payload = {"model": modelo, "prompt": prompt, "stream": False}
    if formato_json:
        payload["format"] = "json"
    try:
        resp = requests.post(endpoint, data=json.dumps(payload), timeout=60)
        resp.raise_for_status()
        data = resp.json()
        return data.get("response", "")
    except requests.exceptions.ConnectionError:
        return (
            "⚠️ No se pudo conectar al servidor del modelo. Verifica que Ollama esté "
            "corriendo localmente (`ollama serve`) y que el modelo esté descargado "
            f"(`ollama pull {modelo}`)."
        )
    except Exception as e:
        return f"⚠️ Error al consultar el modelo: {e}"


def construir_contexto(df: pd.DataFrame, max_filas: int = 15) -> str:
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


OPERADORES_VALIDOS = {"=", "≠", ">", "<", ">=", "<=", "entre", "contiene",
                      "empieza con", "termina con", "en lista", "antes de", "después de"}


def interpretar_instruccion(texto: str, df: pd.DataFrame, endpoint: str, modelo: str):
    """Interpreta una instrucción en lenguaje natural y decide si es un FILTRO
    (reducir filas) o un GRÁFICO (agregar/agrupar/visualizar), devolviendo
    la estructura correspondiente ya lista para usar en el prototipo."""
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

Decide si la instrucción del usuario pide:
(A) "filtro": reducir/mostrar solo ciertas filas de la tabla (ej. "muéstrame las ventas de Cayma").
(B) "grafico": agrupar, agregar, sumar, comparar o visualizar datos (ej. "detalla ventas por categoría", "compara total por distrito").

Si es FILTRO, responde:
{{"tipo": "filtro", "filtros": [{{"col": "...", "op": "...", "val": "..."}}]}}
Operadores válidos: "=", "≠", ">", "<", ">=", "<=", "entre" (val: "min,max"), "contiene",
"empieza con", "termina con", "en lista" (val separado por coma), "antes de", "después de".
IMPORTANTE: para valores de columnas categóricas, usa EXACTAMENTE los valores reales listados arriba
(respetando tildes/mayúsculas tal cual aparecen ahí), aunque el usuario los haya escrito distinto.
Si el usuario menciona varias categorías de la misma columna, usa un solo filtro con "op": "en lista"
y "val" con todos los valores separados por coma — NO generes un filtro "=" por cada una.

Si es GRÁFICO, responde:
{{"tipo": "grafico", "grafico": {{"chart_type": "Barras|Líneas|Pastel (Pie)|Histograma",
"x": "columna_categoria_o_fecha", "y": "columna_numerica_o_(conteo)", "agg": "suma|promedio|conteo"}}}}
Usa como "y" una de estas columnas numéricas si aplica: {numeric_cols}

Responde ÚNICAMENTE con el JSON, sin explicaciones ni texto adicional.

INSTRUCCIÓN DEL USUARIO: {texto}
"""
    respuesta = consultar_llm(prompt, endpoint, modelo, formato_json=True)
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

        elif tipo == "grafico":
            g = data.get("grafico", {})
            if g.get("x") in df.columns:
                y_val = g.get("y", "(conteo)")
                if y_val != "(conteo)" and y_val not in numeric_cols:
                    y_val = "(conteo)"
                chart_cfg = {
                    "type": g.get("chart_type", "Barras"),
                    "x": g.get("x"),
                    "y": y_val,
                    "agg": g.get("agg", "suma"),
                }
                return "grafico", chart_cfg, None
            return "grafico", None, respuesta

        return None, None, respuesta
    except Exception:
        return None, None, respuesta  # respuesta cruda para depuración



if "file_name" not in st.session_state or st.session_state.file_name != uploaded_file.name:
    st.session_state.df = pd.read_csv(uploaded_file)
    st.session_state.file_name = uploaded_file.name
    st.session_state.filters = []
    st.session_state.charts = []
    st.session_state.chat_history = []

tab_datos, tab_dashboard, tab_ia = st.tabs(["🗂️ Datos", "📈 Dashboard", "💬 Consultas IA"])

# ============================================================
# PESTAÑA 1: DATOS (carga, edición, filtrado)
# ============================================================
with tab_datos:
    st.subheader("Paso 1: Editar columnas")
    col1, col2 = st.columns(2)

    with col1:
        st.write("**Renombrar columnas**")
        with st.form("rename_form"):
            new_names = {}
            for col in st.session_state.df.columns:
                new_names[col] = st.text_input(f"'{col}' →", value=col, key=f"rename_{col}")
            if st.form_submit_button("Aplicar renombrado"):
                st.session_state.df.rename(columns=new_names, inplace=True)
                st.rerun()

    with col2:
        st.write("**Eliminar columnas**")
        cols_to_drop = st.multiselect("Selecciona columnas a eliminar", st.session_state.df.columns)
        if st.button("Eliminar seleccionadas") and cols_to_drop:
            st.session_state.df.drop(columns=cols_to_drop, inplace=True)
            st.rerun()

    with st.expander("Cambiar tipo de dato por columna"):
        for col in st.session_state.df.columns:
            c1, c2 = st.columns([3, 1])
            current_type = str(st.session_state.df[col].dtype)
            new_type = c1.selectbox(
                f"{col} (actual: {current_type})", ["numérico", "texto", "fecha"], key=f"dtype_{col}"
            )
            if c2.button("Convertir", key=f"convert_{col}"):
                try:
                    if new_type == "numérico":
                        st.session_state.df[col] = pd.to_numeric(st.session_state.df[col], errors="coerce")
                    elif new_type == "texto":
                        st.session_state.df[col] = st.session_state.df[col].astype(str)
                    elif new_type == "fecha":
                        st.session_state.df[col] = pd.to_datetime(st.session_state.df[col], errors="coerce")
                    st.success(f"Columna '{col}' convertida a {new_type}")
                except Exception as e:
                    st.error(f"No se pudo convertir '{col}': {e}")

    st.markdown("---")
    st.write("**Vista previa (editable celda por celda)**")
    st.session_state.df = st.data_editor(st.session_state.df, num_rows="dynamic", use_container_width=True)

    st.markdown("---")
    st.subheader("Paso 2: Filtrar datos")

    st.write("**🗣️ Escribe en lenguaje natural (filtrar o graficar)**")
    nl_col1, nl_col2 = st.columns([5, 1])
    texto_filtro_nl = nl_col1.text_input(
        "Escribe qué quieres hacer",
        placeholder="Ej: 'ventas mayores a 50 soles en Cayma' (filtro) o 'detalla total_soles por categoría' (gráfico)",
        label_visibility="collapsed",
    )
    if nl_col2.button("✨ Aplicar") and texto_filtro_nl:
        with st.spinner("Interpretando tu instrucción..."):
            tipo, resultado, error_crudo = interpretar_instruccion(
                texto_filtro_nl, st.session_state.df, llm_endpoint, llm_model
            )
        if tipo == "filtro" and resultado:
            st.session_state.filters.extend(resultado)
            st.success(f"Se agregaron {len(resultado)} filtro(s) a partir de tu instrucción.")
            st.rerun()
        elif tipo == "grafico" and resultado:
            st.session_state.charts.append(resultado)
            st.success("Se agregó un gráfico al Dashboard a partir de tu instrucción — revisa la pestaña 📈 Dashboard.")
        else:
            st.warning(
                "No se pudo interpretar la instrucción. Respuesta del modelo (para depurar):"
            )
            st.code(error_crudo or "Sin respuesta")

    with st.expander("➕ Agregar filtro manual (formulario clásico)"):
        with st.form("add_filter_form"):
            fcol1, fcol2, fcol3 = st.columns(3)
            filter_col = fcol1.selectbox("Columna", st.session_state.df.columns)
            col_dtype = st.session_state.df[filter_col].dtype

            if pd.api.types.is_numeric_dtype(col_dtype):
                operator = fcol2.selectbox("Condición", ["=", "≠", ">", "<", ">=", "<=", "entre"])
            elif pd.api.types.is_datetime64_any_dtype(col_dtype):
                operator = fcol2.selectbox("Condición", ["=", "antes de", "después de", "entre"])
            else:
                operator = fcol2.selectbox("Condición", ["=", "contiene", "empieza con", "termina con", "en lista"])

            placeholder = "min,max" if operator == "entre" else ("valor1,valor2,..." if operator == "en lista" else "valor")
            val = fcol3.text_input("Valor(es)", placeholder=placeholder)

            if st.form_submit_button("➕ Agregar filtro") and val:
                st.session_state.filters.append({"col": filter_col, "op": operator, "val": val})

    if st.session_state.filters:
        st.write("Filtros activos:")
        for i, f in enumerate(list(st.session_state.filters)):
            fc1, fc2 = st.columns([6, 1])
            fc1.write(f"`{f['col']}` **{f['op']}** `{f['val']}`")
            if fc2.button("❌", key=f"remove_{i}"):
                st.session_state.filters.pop(i)
                st.rerun()
        if st.button("🗑️ Limpiar todos los filtros"):
            st.session_state.filters = []
            st.rerun()

    def aplicar_filtros(df, filtros):
        result_df = df.copy()
        for f in filtros:
            col, op, val = f["col"], f["op"], f["val"]
            try:
                series = result_df[col]
                if pd.api.types.is_numeric_dtype(series.dtype):
                    if op == "entre":
                        lo, hi = [float(x) for x in val.split(",")]
                        result_df = result_df[(series >= lo) & (series <= hi)]
                    else:
                        v = float(val)
                        ops = {"=": series == v, "≠": series != v, ">": series > v,
                               "<": series < v, ">=": series >= v, "<=": series <= v}
                        result_df = result_df[ops[op]]
                elif pd.api.types.is_datetime64_any_dtype(series.dtype):
                    if op == "entre":
                        lo, hi = [pd.to_datetime(x.strip()) for x in val.split(",")]
                        result_df = result_df[(series >= lo) & (series <= hi)]
                    else:
                        v = pd.to_datetime(val)
                        ops = {"=": series == v, "antes de": series < v, "después de": series > v}
                        result_df = result_df[ops[op]]
                else:
                    s_norm = series.astype(str).map(normalizar_texto)
                    if op == "=":
                        result_df = result_df[s_norm == normalizar_texto(val)]
                    elif op == "contiene":
                        result_df = result_df[s_norm.str.contains(normalizar_texto(val), na=False)]
                    elif op == "empieza con":
                        result_df = result_df[s_norm.str.startswith(normalizar_texto(val))]
                    elif op == "termina con":
                        result_df = result_df[s_norm.str.endswith(normalizar_texto(val))]
                    elif op == "en lista":
                        vals_norm = [normalizar_texto(x.strip()) for x in val.split(",")]
                        result_df = result_df[s_norm.isin(vals_norm)]
            except Exception as e:
                st.warning(f"No se pudo aplicar el filtro en '{col}': {e}")
        return result_df

    result_df = aplicar_filtros(st.session_state.df, st.session_state.filters)

    st.markdown("---")
    st.subheader(f"Resultado ({len(result_df)} de {len(st.session_state.df)} filas)")
    st.dataframe(result_df, use_container_width=True)

    csv_out = result_df.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Descargar resultado filtrado", csv_out, "datos_filtrados.csv", "text/csv")

    st.markdown("---")
    st.write("**⚡ Graficar rápido con estas columnas** (estilo Power BI: selecciona y listo)")
    qc1, qc2, qc3 = st.columns([2, 2, 1])
    numeric_cols_result = result_df.select_dtypes(include="number").columns.tolist()
    quick_x = qc1.selectbox("Categoría (eje X)", result_df.columns, key="quick_x")
    quick_y = qc2.selectbox("Valor (eje Y)", ["(conteo)"] + numeric_cols_result, key="quick_y")
    quick_type = qc3.selectbox("Tipo", ["Barras", "Líneas", "Pastel (Pie)"], key="quick_type")
    if st.button("📈 Agregar este gráfico al Dashboard"):
        agg_default = "conteo" if quick_y == "(conteo)" else "suma"
        st.session_state.charts.append(
            {"type": quick_type, "x": quick_x, "y": quick_y, "agg": agg_default}
        )
        st.success("Gráfico agregado — revisa la pestaña 📈 Dashboard.")

# datos que usan las otras pestañas: siempre el resultado YA filtrado
df_activo = result_df

# ============================================================
# PESTAÑA 2: DASHBOARD (estilo Power BI)
# ============================================================
with tab_dashboard:
    st.subheader("KPIs rápidos")
    numeric_cols = df_activo.select_dtypes(include="number").columns.tolist()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Filas", f"{len(df_activo):,}")
    k2.metric("Columnas", len(df_activo.columns))
    if numeric_cols:
        kpi_col = k3.selectbox("Columna numérica para KPI", numeric_cols, key="kpi_col")
        k3.metric(f"Suma de {kpi_col}", f"{df_activo[kpi_col].sum():,.2f}")
        k4.metric(f"Promedio de {kpi_col}", f"{df_activo[kpi_col].mean():,.2f}")
    else:
        k3.info("Sin columnas numéricas")

    st.markdown("---")
    st.subheader("Constructor de gráficos")

    sc1, sc2 = st.columns([1, 3])
    if sc1.button("🪄 Sugerir gráficos automáticamente"):
        categoricas = [c for c in df_activo.columns if not pd.api.types.is_numeric_dtype(df_activo[c])
                       and df_activo[c].nunique() <= 20]
        fechas = [c for c in df_activo.columns if pd.api.types.is_datetime64_any_dtype(df_activo[c])]
        sugerencias = []

        if categoricas and numeric_cols:
            sugerencias.append({"type": "Barras", "x": categoricas[0], "y": numeric_cols[0], "agg": "suma"})
        if fechas and numeric_cols:
            sugerencias.append({"type": "Líneas", "x": fechas[0], "y": numeric_cols[0], "agg": "suma"})
        if len(categoricas) > 1 and numeric_cols:
            sugerencias.append({"type": "Pastel (Pie)", "x": categoricas[1], "y": numeric_cols[0], "agg": "suma"})
        if categoricas:
            sugerencias.append({"type": "Barras", "x": categoricas[0], "y": "(conteo)", "agg": "conteo"})
        if numeric_cols:
            sugerencias.append({"type": "Histograma", "x": numeric_cols[0], "y": "(conteo)", "agg": "conteo"})

        if sugerencias:
            st.session_state.charts.extend(sugerencias)
            st.success(f"Se agregaron {len(sugerencias)} gráficos sugeridos según los tipos de tus columnas.")
            st.rerun()
        else:
            st.warning("No se encontraron suficientes columnas categóricas/numéricas para sugerir gráficos.")
    sc2.caption("Detecta columnas categóricas, numéricas y de fecha, y arma un primer panorama automático (como 'Quick Insights' de Power BI).")

    with st.form("chart_form"):
        cc1, cc2, cc3, cc4 = st.columns(4)
        chart_type = cc1.selectbox("Tipo de gráfico", ["Barras", "Líneas", "Pastel (Pie)", "Dispersión", "Histograma"])
        all_cols = df_activo.columns.tolist()
        x_col = cc2.selectbox("Eje X / Categoría", all_cols, key="x_col")
        y_col = cc3.selectbox("Eje Y / Valor", ["(conteo)"] + numeric_cols, key="y_col")
        agg = cc4.selectbox("Agregación", ["suma", "promedio", "conteo"])

        if st.form_submit_button("➕ Agregar al dashboard"):
            st.session_state.charts.append(
                {"type": chart_type, "x": x_col, "y": y_col, "agg": agg}
            )

    if st.session_state.charts:
        if st.button("🗑️ Limpiar dashboard"):
            st.session_state.charts = []
            st.rerun()

        cols_layout = st.columns(2)
        for idx, chart_cfg in enumerate(st.session_state.charts):
            target_col = cols_layout[idx % 2]
            with target_col:
                try:
                    x, y, agg, ctype = chart_cfg["x"], chart_cfg["y"], chart_cfg["agg"], chart_cfg["type"]

                    if y == "(conteo)" or agg == "conteo":
                        plot_df = df_activo.groupby(x).size().reset_index(name="conteo")
                        y_field = "conteo"
                    else:
                        func = "sum" if agg == "suma" else "mean"
                        plot_df = df_activo.groupby(x)[y].agg(func).reset_index()
                        y_field = y

                    if ctype == "Barras":
                        fig = px.bar(plot_df, x=x, y=y_field, title=f"{y_field} por {x}")
                    elif ctype == "Líneas":
                        fig = px.line(plot_df, x=x, y=y_field, title=f"{y_field} por {x}")
                    elif ctype == "Pastel (Pie)":
                        fig = px.pie(plot_df, names=x, values=y_field, title=f"{y_field} por {x}")
                    elif ctype == "Dispersión" and y != "(conteo)":
                        fig = px.scatter(df_activo, x=x, y=y, title=f"{y} vs {x}")
                    elif ctype == "Histograma":
                        fig = px.histogram(df_activo, x=x, title=f"Distribución de {x}")
                    else:
                        fig = px.bar(plot_df, x=x, y=y_field)

                    st.plotly_chart(fig, use_container_width=True, key=f"chart_{idx}")

                    # ---------- DRILL-DOWN MULTI-NIVEL: navegar en profundidad ----------
                    if ctype in ("Barras", "Líneas", "Pastel (Pie)") and x in plot_df.columns:
                        with st.expander(f"🔍 Explorar '{x}' en profundidad"):
                            drill_key = f"drill_path_{idx}"
                            if drill_key not in st.session_state:
                                st.session_state[drill_key] = []
                            path = st.session_state[drill_key]

                            # --- breadcrumbs (navegación hacia atrás) ---
                            bc = st.columns(len(path) + 1)
                            if bc[0].button("🏠 Inicio", key=f"bc_home_{idx}"):
                                st.session_state[drill_key] = []
                                st.rerun()
                            for lvl, paso in enumerate(path):
                                etiqueta = f"{paso['col']} = {paso['val']}"
                                if bc[lvl + 1].button(etiqueta, key=f"bc_{idx}_{lvl}"):
                                    st.session_state[drill_key] = path[: lvl + 1]
                                    st.rerun()

                            # --- dataframe acumulado según el camino elegido ---
                            df_nivel = df_activo.copy()
                            for paso in path:
                                df_nivel = df_nivel[df_nivel[paso["col"]].astype(str) == str(paso["val"])]

                            # columna que se está desglosando en el nivel actual
                            col_actual = path[-1]["next_col"] if path else x
                            y_detalle = y_field if y_field in numeric_cols else (numeric_cols[0] if numeric_cols else None)

                            if col_actual in df_nivel.columns and pd.api.types.is_numeric_dtype(df_nivel[col_actual]):
                                fig_nivel = px.histogram(df_nivel, x=col_actual, title=f"Distribución de {col_actual}")
                            elif y_detalle:
                                nivel_plot = df_nivel.groupby(col_actual)[y_detalle].sum().reset_index()
                                fig_nivel = px.bar(nivel_plot, x=col_actual, y=y_detalle, title=f"{y_detalle} por {col_actual}")
                            else:
                                nivel_plot = df_nivel.groupby(col_actual).size().reset_index(name="conteo")
                                fig_nivel = px.bar(nivel_plot, x=col_actual, y="conteo", title=f"Conteo por {col_actual}")

                            st.plotly_chart(fig_nivel, use_container_width=True, key=f"chart_nivel_{idx}_{len(path)}")
                            st.caption(f"{len(df_nivel)} filas en este nivel")

                            # --- controles para profundizar un nivel más ---
                            st.write("**Profundizar más:**")
                            columnas_usadas = {x} | {p["col"] for p in path} | {col_actual}
                            columnas_disponibles = [c for c in df_activo.columns if c not in columnas_usadas or c == col_actual]
                            valores_col_actual = df_nivel[col_actual].astype(str).unique().tolist()

                            pc1, pc2, pc3 = st.columns(3)
                            valor_drill = pc1.selectbox(
                                f"Valor de '{col_actual}'", valores_col_actual, key=f"drill_val_{idx}_{len(path)}"
                            )
                            siguientes_cols = [c for c in df_activo.columns if c != col_actual]
                            siguiente_col = pc2.selectbox(
                                "Desglosar siguiente nivel por", siguientes_cols, key=f"drill_next_{idx}_{len(path)}"
                            )
                            if pc3.button("Profundizar ▸", key=f"drill_go_{idx}_{len(path)}"):
                                st.session_state[drill_key].append(
                                    {"col": col_actual, "val": valor_drill, "next_col": siguiente_col}
                                )
                                st.rerun()

                    if st.button("Quitar", key=f"remove_chart_{idx}"):
                        st.session_state.charts.pop(idx)
                        st.rerun()
                except Exception as e:
                    st.error(f"No se pudo graficar: {e}")
    else:
        st.info("Agrega tu primer gráfico con el formulario de arriba.")

# ============================================================
# PESTAÑA 3: CONSULTAS EN LENGUAJE NATURAL (LLM)
# ============================================================
with tab_ia:
    st.subheader("Pregúntale a tus datos")
    st.caption(
        "El prototipo arma automáticamente el contexto (esquema + estadísticas + muestra de filas) "
        "y se lo envía al modelo de lenguaje junto a tu pregunta."
    )

    # construir_contexto() y consultar_llm() ahora son funciones globales
    # (definidas arriba, antes de las pestañas) para reutilizarlas también en Filtros.

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    pregunta = st.chat_input("Ej: ¿Cuál fue el producto con mayor cantidad vendida?")
    if pregunta:
        st.session_state.chat_history.append({"role": "user", "content": pregunta})
        with st.chat_message("user"):
            st.write(pregunta)

        with st.chat_message("assistant"):
            with st.spinner("Consultando al modelo..."):
                contexto = construir_contexto(df_activo)
                prompt_completo = f"{contexto}\n\nPREGUNTA DEL USUARIO: {pregunta}\n\nRESPUESTA:"
                inicio = pd.Timestamp.now()
                respuesta = consultar_llm(prompt_completo, llm_endpoint, llm_model)
                latencia = (pd.Timestamp.now() - inicio).total_seconds()
            st.write(respuesta)
            st.caption(f"⏱️ Tiempo de respuesta: {latencia:.2f} s")

        st.session_state.chat_history.append({"role": "assistant", "content": respuesta})

    if st.session_state.chat_history and st.button("🗑️ Limpiar conversación"):
        st.session_state.chat_history = []
        st.rerun()
