"""
app.py
Plataforma de Analítica de Datos con IA Generativa — Prototipo de tesis.

Arquitectura por capas (ver Capítulo IV):
- data_utils.py     -> validación y filtrado de datos
- llm_utils.py       -> comunicación con el modelo de lenguaje (Ollama)
- charts_utils.py    -> construcción de gráficos (Plotly) y auto-sugerencias
- logging_utils.py   -> registro persistente para las pruebas de H1/H2/H3
- app.py (este archivo) -> interfaz Streamlit y orquestación de las pestañas
"""
import streamlit as st
import pandas as pd

from data_utils import validar_csv, aplicar_filtros
from llm_utils import consultar_llm, construir_contexto, interpretar_instruccion
from charts_utils import construir_figura, sugerir_graficos, exportar_dashboard_html, limitar_categorias
from logging_utils import (
    registrar_consulta, cargar_log_consultas, guardar_log_consultas,
    calcular_metricas_precision, desagregar_metricas,
    SUS_PREGUNTAS, registrar_sus, cargar_log_sus, borrar_log_sus,
)
from demo_datasets import DATASETS_DEMO

st.set_page_config(page_title="Plataforma de Analítica con IA Generativa", layout="wide")

# ============================================================
# ESTADO INICIAL
# ============================================================
for clave, valor_defecto in [("filters", []), ("charts", []), ("chat_history", []), ("next_chart_id", 0)]:
    if clave not in st.session_state:
        st.session_state[clave] = valor_defecto


def agregar_grafico(cfg: dict):
    """Agrega un gráfico al dashboard con un ID propio y permanente (no depende
    de su posición en la lista), para que el drill-down y los breadcrumbs no se
    mezclen entre gráficos cuando se borra o reordena alguno."""
    cfg = dict(cfg)
    cfg["id"] = st.session_state.next_chart_id
    st.session_state.next_chart_id += 1
    st.session_state.charts.append(cfg)

st.title("📊 Plataforma de Analítica de Datos con IA Generativa")
st.caption("Prototipo de tesis — carga, edición, dashboard, consultas en lenguaje natural y evaluación")

with st.sidebar:
    st.subheader("🧑 Sesión de prueba")
    usuario_actual = st.text_input(
        "Usuario actual (ej. Usuario 1)", key="usuario_actual",
        help="Se guarda junto a cada consulta en el log, para poder comparar precisión y "
             "latencia entre distintos usuarios y datasets en el Capítulo V.",
    )

    st.subheader("📁 Fuente de datos")
    fuente = st.radio(
        "¿De dónde vienen los datos?",
        ["Elegir un dataset de prueba", "Subir mi propio CSV"],
        key="fuente_datos",
    )

    dataset_nombre = None
    uploaded_file = None
    if fuente == "Elegir un dataset de prueba":
        dataset_nombre = st.selectbox("Rubro / dataset", list(DATASETS_DEMO.keys()))
    else:
        uploaded_file = st.file_uploader("Sube tu archivo CSV", type=["csv"])

    st.markdown("---")
    st.subheader("⚙️ Configuración del modelo (LLM)")
    st.caption("Apunta a un servidor Ollama local corriendo un modelo open source (Llama 3, Mistral).")
    llm_endpoint = st.text_input("Endpoint Ollama", value="http://localhost:11434/api/generate")
    llm_model = st.selectbox("Modelo", ["llama3", "mistral", "llama3.1", "otro"])
    if llm_model == "otro":
        llm_model = st.text_input("Nombre del modelo exacto", value="llama3")
    llm_timeout = st.slider(
        "Tiempo máximo de espera (segundos)", min_value=30, max_value=300, value=120, step=10,
        help="Súbelo si usas CPU y el modelo tarda en responder preguntas largas (ej. estadísticas descriptivas).",
    )
    llm_num_ctx = st.select_slider(
        "Ventana de contexto del modelo (num_ctx)", options=[2048, 4096, 8192, 16384, 32768], value=8192,
        help="Ollama usa solo 2048 tokens por defecto. Si el contexto (agregados + esquema) supera "
             "ese límite, el modelo trunca información sin avisar y puede inventar datos. Súbelo si "
             "notas respuestas con números que no existen en tus datos.",
    )

# --------- Determinar qué archivo cargar y con qué nombre identificarlo ---------
archivo_actual_id = dataset_nombre if dataset_nombre else (uploaded_file.name if uploaded_file else None)

if not archivo_actual_id:
    st.info("⬅️ Elige un dataset de prueba o sube tu propio CSV desde la barra lateral para comenzar.")
    st.stop()

if "file_name" not in st.session_state or st.session_state.file_name != archivo_actual_id:
    try:
        if dataset_nombre:
            df_cargado = pd.read_csv(DATASETS_DEMO[dataset_nombre]["archivo"])
        else:
            df_cargado = pd.read_csv(uploaded_file)
    except FileNotFoundError:
        st.error(
            f"No se encontró el archivo del dataset '{dataset_nombre}'. Verifica que la carpeta "
            "'datasets/' esté junto a app.py con los 5 CSV de prueba."
        )
        st.stop()

    es_valido, mensaje = validar_csv(df_cargado)
    if not es_valido:
        st.error(f"❌ No se pudo cargar el archivo: {mensaje}")
        st.stop()
    if mensaje:  # aviso no bloqueante (ej. columnas vacías)
        st.warning(mensaje)

    st.session_state.df = df_cargado
    st.session_state.file_name = archivo_actual_id
    st.session_state.filters = []
    st.session_state.charts = []
    st.session_state.chat_history = []

if dataset_nombre:
    with st.expander(f"📋 Plantilla de preguntas sugeridas — {dataset_nombre}", expanded=True):
        for i, p in enumerate(DATASETS_DEMO[dataset_nombre]["preguntas"], start=1):
            st.write(f"{i}. {p}")
        st.caption("Pide al usuario que dicte estas preguntas en la pestaña 💬 Consultas IA, una por una.")

tab_datos, tab_dashboard, tab_ia, tab_eval = st.tabs(
    ["🗂️ Datos", "📈 Dashboard", "💬 Consultas IA", "📋 Evaluación"]
)


# ============================================================
# PESTAÑA 1: DATOS (carga, edición, filtrado)
# ============================================================
with tab_datos:
    st.subheader("Paso 1: Editar columnas")

    st.write(f"**Renombrar columnas** ({len(st.session_state.df.columns)} columnas en total)")
    tabla_nombres = pd.DataFrame({
        "columna_actual": st.session_state.df.columns.tolist(),
        "nuevo_nombre": st.session_state.df.columns.tolist(),
    })
    tabla_nombres_editada = st.data_editor(
        tabla_nombres,
        hide_index=True,
        use_container_width=True,
        disabled=["columna_actual"],
        column_config={
            "columna_actual": st.column_config.TextColumn("Columna actual"),
            "nuevo_nombre": st.column_config.TextColumn("Nuevo nombre"),
        },
        key="editor_nombres_columnas",
    )
    if st.button("Aplicar renombrado"):
        nuevos = tabla_nombres_editada["nuevo_nombre"].astype(str).str.strip()
        if nuevos.duplicated().any():
            st.error("Hay nombres nuevos repetidos — cada columna debe tener un nombre distinto.")
        elif (nuevos == "").any():
            st.error("Hay nombres vacíos — completa un nombre para cada columna.")
        else:
            mapa_nombres = dict(zip(tabla_nombres_editada["columna_actual"], nuevos))
            st.session_state.df.rename(columns=mapa_nombres, inplace=True)
            st.success(f"Se renombraron {len(mapa_nombres)} columnas.")
            st.rerun()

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
                texto_filtro_nl, st.session_state.df, llm_endpoint, llm_model, timeout=llm_timeout, num_ctx=llm_num_ctx
            )
        if tipo == "filtro" and resultado:
            st.session_state.filters.extend(resultado)
            st.success(f"Se agregaron {len(resultado)} filtro(s) a partir de tu instrucción.")
            st.rerun()
        elif tipo == "grafico" and resultado:
            agregar_grafico(resultado)
            st.success("Se agregó un gráfico al Dashboard a partir de tu instrucción — revisa la pestaña 📈 Dashboard.")
        else:
            st.warning("No se pudo interpretar la instrucción. Respuesta del modelo (para depurar):")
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
        agregar_grafico({"type": quick_type, "x": quick_x, "y": quick_y, "agg": agg_default})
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

    sc1, sc2, sc3 = st.columns([1, 1, 2])
    if sc1.button("🪄 Sugerir gráficos automáticamente"):
        sugerencias = sugerir_graficos(df_activo)
        if sugerencias:
            for s in sugerencias:
                agregar_grafico(s)
            st.success(f"Se agregaron {len(sugerencias)} gráficos sugeridos según los tipos de tus columnas.")
            st.rerun()
        else:
            st.warning("No se encontraron suficientes columnas categóricas/numéricas para sugerir gráficos.")

    if st.session_state.charts and sc2.button("⬇️ Exportar dashboard (HTML)"):
        html_reporte = exportar_dashboard_html(df_activo, st.session_state.charts)
        st.download_button(
            "Descargar reporte.html", html_reporte, "dashboard_reporte.html", "text/html",
            key="download_dashboard_html",
        )
    sc3.caption("Sugerencia automática ('Quick Insights') y exportación a HTML para anexar en la tesis.")

    with st.form("chart_form"):
        cc1, cc2, cc3, cc4 = st.columns(4)
        chart_type = cc1.selectbox("Tipo de gráfico", ["Barras", "Líneas", "Pastel (Pie)", "Dispersión", "Histograma"])
        all_cols = df_activo.columns.tolist()
        x_col = cc2.selectbox("Eje X / Categoría", all_cols, key="x_col")
        y_col = cc3.selectbox("Eje Y / Valor", ["(conteo)"] + numeric_cols, key="y_col")
        agg = cc4.selectbox("Agregación", ["suma", "promedio", "conteo"])

        if st.form_submit_button("➕ Agregar al dashboard"):
            agregar_grafico({"type": chart_type, "x": x_col, "y": y_col, "agg": agg})

    if st.session_state.charts:
        if st.button("🗑️ Limpiar dashboard"):
            st.session_state.charts = []
            st.rerun()

        cols_layout = st.columns(2)
        for idx, chart_cfg in enumerate(st.session_state.charts):
            cid = chart_cfg.get("id", f"legacy_{idx}")  # respaldo para gráficos creados antes de este fix
            target_col = cols_layout[idx % 2]
            with target_col:
                try:
                    x, y, agg, ctype = chart_cfg["x"], chart_cfg["y"], chart_cfg["agg"], chart_cfg["type"]
                    fig, plot_df, y_field = construir_figura(df_activo, x, y, agg, ctype)
                    st.plotly_chart(fig, use_container_width=True, key=f"chart_{cid}")

                    # ---------- DRILL-DOWN MULTI-NIVEL: navegar en profundidad ----------
                    if ctype in ("Barras", "Líneas", "Pastel (Pie)") and x in plot_df.columns:
                        with st.expander(f"🔍 Explorar '{x}' en profundidad"):
                            drill_key = f"drill_path_{cid}"
                            if drill_key not in st.session_state:
                                st.session_state[drill_key] = []
                            path = st.session_state[drill_key]

                            bc = st.columns(len(path) + 1)
                            if bc[0].button("🏠 Inicio", key=f"bc_home_{cid}"):
                                st.session_state[drill_key] = []
                                st.rerun()
                            for lvl, paso in enumerate(path):
                                etiqueta = f"{paso['col']} = {paso['val']}"
                                if bc[lvl + 1].button(etiqueta, key=f"bc_{cid}_{lvl}"):
                                    st.session_state[drill_key] = path[: lvl + 1]
                                    st.rerun()

                            df_nivel = df_activo.copy()
                            for paso in path:
                                df_nivel = df_nivel[df_nivel[paso["col"]].astype(str) == str(paso["val"])]

                            col_actual = path[-1]["next_col"] if path else x
                            y_detalle = y_field if y_field in numeric_cols else (numeric_cols[0] if numeric_cols else None)

                            if col_actual in df_nivel.columns and pd.api.types.is_numeric_dtype(df_nivel[col_actual]):
                                import plotly.express as px
                                fig_nivel = px.histogram(df_nivel, x=col_actual, title=f"Distribución de {col_actual}")
                            elif y_detalle:
                                import plotly.express as px
                                nivel_plot = df_nivel.groupby(col_actual)[y_detalle].sum().reset_index()
                                nivel_plot = limitar_categorias(nivel_plot, col_actual, y_detalle)
                                fig_nivel = px.bar(nivel_plot, x=col_actual, y=y_detalle, title=f"{y_detalle} por {col_actual}")
                            else:
                                import plotly.express as px
                                nivel_plot = df_nivel.groupby(col_actual).size().reset_index(name="conteo")
                                nivel_plot = limitar_categorias(nivel_plot, col_actual, "conteo")
                                fig_nivel = px.bar(nivel_plot, x=col_actual, y="conteo", title=f"Conteo por {col_actual}")

                            st.plotly_chart(fig_nivel, use_container_width=True, key=f"chart_nivel_{cid}_{len(path)}")
                            st.caption(f"{len(df_nivel)} filas en este nivel")

                            st.write("**Profundizar más:**")
                            # Columnas ya usadas en TODO el camino (col de cada paso + next_col de cada paso
                            # + la columna del gráfico principal + la columna actual) — no deben repetirse,
                            # o el gráfico del siguiente nivel queda degenerado (una sola barra).
                            columnas_usadas = (
                                {x, col_actual}
                                | {p["col"] for p in path}
                                | {p["next_col"] for p in path}
                            )
                            valores_col_actual = df_nivel[col_actual].astype(str).unique().tolist()

                            pc1, pc2, pc3 = st.columns(3)
                            valor_drill = pc1.selectbox(
                                f"Valor de '{col_actual}'", valores_col_actual, key=f"drill_val_{cid}_{len(path)}"
                            )
                            siguientes_cols = [c for c in df_activo.columns if c not in columnas_usadas]
                            if not siguientes_cols:
                                pc2.info("Ya no quedan columnas nuevas para seguir desglosando.")
                                siguiente_col = None
                            else:
                                siguiente_col = pc2.selectbox(
                                    "Desglosar siguiente nivel por", siguientes_cols, key=f"drill_next_{cid}_{len(path)}"
                                )
                            if siguiente_col and pc3.button("Profundizar ▸", key=f"drill_go_{cid}_{len(path)}"):
                                st.session_state[drill_key].append(
                                    {"col": col_actual, "val": valor_drill, "next_col": siguiente_col}
                                )
                                st.rerun()

                    if st.button("Quitar", key=f"remove_chart_{cid}"):
                        st.session_state.pop(f"drill_path_{cid}", None)  # limpia también su estado de navegación
                        st.session_state.charts.pop(idx)
                        st.rerun()
                except Exception as e:
                    st.error(f"No se pudo graficar: {e}")
    else:
        st.info("Agrega tu primer gráfico con el formulario de arriba, o usa '🪄 Sugerir gráficos automáticamente'.")

# ============================================================
# PESTAÑA 3: CONSULTAS EN LENGUAJE NATURAL (LLM)
# ============================================================
with tab_ia:
    st.subheader("Pregúntale a tus datos")
    st.caption(
        "Puedes pedir una respuesta en texto, un gráfico ('grafica ventas por categoría') o una "
        "tabla ('dame una tabla del total por distrito'). Cada consulta queda registrada para la "
        "evaluación de precisión y latencia (pestaña 📋 Evaluación)."
    )

    usar_filtrado = st.checkbox(
        "Usar solo los datos filtrados actualmente en la pestaña Datos (en vez del archivo completo)",
        value=False,
        help="Por defecto, la IA interactúa con TODO el archivo, sin importar los filtros que "
             "hayas aplicado en la pestaña 🗂️ Datos. Marca esta opción si quieres que la IA "
             "responda solo sobre el subconjunto ya filtrado.",
    )
    df_ia = result_df if usar_filtrado else st.session_state.df

    def _renderizar_mensaje(msg):
        """Vuelve a dibujar un mensaje del historial según su tipo (texto/gráfico/tabla)."""
        tipo_msg = msg.get("type", "text")
        if tipo_msg == "text":
            st.write(msg["content"])
        elif tipo_msg == "filtro":
            cfg = msg["content"]
            try:
                tabla_filtrada = aplicar_filtros(df_ia, cfg["filtros"])
                st.write(f"Encontré **{len(tabla_filtrada)}** fila(s) que cumplen la condición:")
                st.dataframe(tabla_filtrada, use_container_width=True, hide_index=True, key=f"chat_filtro_{msg['key']}")
            except Exception as e:
                st.warning(f"No se pudo volver a aplicar el filtro: {e}")
        elif tipo_msg == "grafico":
            cfg = msg["content"]
            try:
                fig, _, _ = construir_figura(df_ia, cfg["x"], cfg["y"], cfg["agg"], cfg["type"])
                st.plotly_chart(fig, use_container_width=True, key=f"chat_chart_{msg['key']}")
            except Exception as e:
                st.warning(f"No se pudo volver a dibujar el gráfico: {e}")
        elif tipo_msg == "tabla":
            cfg = msg["content"]
            try:
                if cfg["y"] == "(conteo)" or cfg["agg"] == "conteo":
                    tabla = df_ia.groupby(cfg["x"]).size().reset_index(name="conteo")
                else:
                    func = "sum" if cfg["agg"] == "suma" else "mean"
                    tabla = df_ia.groupby(cfg["x"])[cfg["y"]].agg(func).reset_index()
                st.dataframe(tabla, use_container_width=True, hide_index=True, key=f"chat_tabla_{msg['key']}")
            except Exception as e:
                st.warning(f"No se pudo volver a armar la tabla: {e}")
        elif tipo_msg == "resumen":
            contenido = msg["content"]
            st.write(contenido["texto"])
            if contenido.get("tabla_cfg"):
                tcfg = contenido["tabla_cfg"]
                try:
                    if tcfg["y"] == "(conteo)" or tcfg["agg"] == "conteo":
                        tabla = df_ia.groupby(tcfg["x"]).size().reset_index(name="conteo")
                    else:
                        func = "sum" if tcfg["agg"] == "suma" else "mean"
                        tabla = df_ia.groupby(tcfg["x"])[tcfg["y"]].agg(func).reset_index()
                    st.dataframe(tabla, use_container_width=True, hide_index=True, key=f"chat_resumen_tabla_{msg['key']}")
                except Exception:
                    pass
            for j, gcfg in enumerate(contenido.get("graficos", [])):
                try:
                    fig, _, _ = construir_figura(df_ia, gcfg["x"], gcfg["y"], gcfg["agg"], gcfg["type"])
                    st.plotly_chart(fig, use_container_width=True, key=f"chat_resumen_chart_{msg['key']}_{j}")
                except Exception:
                    pass

        if "latencia" in msg:
            st.caption(f"⏱️ Tiempo de respuesta: {msg['latencia']:.2f} s")

    for i, msg in enumerate(st.session_state.chat_history):
        msg.setdefault("key", i)
        with st.chat_message(msg["role"]):
            _renderizar_mensaje(msg)

    pregunta = st.chat_input("Ej: ¿Cuál fue el producto más vendido? / Grafica ventas por categoría")
    if pregunta:
        st.session_state.chat_history.append({"role": "user", "type": "text", "content": pregunta})
        with st.chat_message("user"):
            st.write(pregunta)

        with st.chat_message("assistant"):
            with st.spinner("Interpretando tu pregunta..."):
                inicio = pd.Timestamp.now()
                tipo, resultado, crudo = interpretar_instruccion(pregunta, df_ia, llm_endpoint, llm_model, timeout=llm_timeout, num_ctx=llm_num_ctx)

                if tipo == "filtro" and resultado:
                    tabla_filtrada = aplicar_filtros(df_ia, resultado)
                    latencia = (pd.Timestamp.now() - inicio).total_seconds()
                    st.write(f"Encontré **{len(tabla_filtrada)}** fila(s) que cumplen la condición:")
                    st.dataframe(tabla_filtrada, use_container_width=True, hide_index=True, key="chat_filtro_nuevo")
                    resumen_filtro = ", ".join(f"{f['col']} {f['op']} {f['val']}" for f in resultado)
                    respuesta_para_log = f"[Filtro: {resumen_filtro} — {len(tabla_filtrada)} filas]"
                    nuevo_msg = {
                        "role": "assistant", "type": "filtro",
                        "content": {"filtros": resultado, "n_filas": len(tabla_filtrada)},
                        "latencia": latencia,
                    }

                elif tipo == "grafico" and resultado:
                    fig, _, _ = construir_figura(df_ia, resultado["x"], resultado["y"], resultado["agg"], resultado["type"])
                    latencia = (pd.Timestamp.now() - inicio).total_seconds()
                    st.plotly_chart(fig, use_container_width=True, key="chat_chart_nuevo")
                    respuesta_para_log = f"[Gráfico: {resultado['type']} de {resultado['y']} por {resultado['x']}]"
                    nuevo_msg = {"role": "assistant", "type": "grafico", "content": resultado, "latencia": latencia}

                elif tipo == "tabla" and resultado:
                    if resultado["y"] == "(conteo)" or resultado["agg"] == "conteo":
                        tabla = df_ia.groupby(resultado["x"]).size().reset_index(name="conteo")
                    else:
                        func = "sum" if resultado["agg"] == "suma" else "mean"
                        tabla = df_ia.groupby(resultado["x"])[resultado["y"]].agg(func).reset_index()
                    latencia = (pd.Timestamp.now() - inicio).total_seconds()
                    st.dataframe(tabla, use_container_width=True, hide_index=True, key="chat_tabla_nueva")
                    respuesta_para_log = f"[Tabla: {resultado['y']} por {resultado['x']}]"
                    nuevo_msg = {"role": "assistant", "type": "tabla", "content": resultado, "latencia": latencia}

                elif tipo == "resumen":
                    contexto = construir_contexto(df_ia)
                    prompt_resumen = (
                        f"{contexto}\n\nPREGUNTA DEL USUARIO: {pregunta}\n\n"
                        f"Da un resumen breve en viñetas (máximo 6-8 puntos clave) de los datos anteriores:"
                    )
                    texto_resumen = consultar_llm(prompt_resumen, llm_endpoint, llm_model, timeout=llm_timeout, num_ctx=llm_num_ctx)
                    st.write(texto_resumen)

                    sugerencias = sugerir_graficos(df_ia)
                    tabla_cfg = sugerencias[0] if sugerencias else None
                    graficos_resumen = sugerencias[1:3] if len(sugerencias) > 1 else []

                    if tabla_cfg:
                        if tabla_cfg["y"] == "(conteo)" or tabla_cfg["agg"] == "conteo":
                            tabla = df_ia.groupby(tabla_cfg["x"]).size().reset_index(name="conteo")
                        else:
                            func = "sum" if tabla_cfg["agg"] == "suma" else "mean"
                            tabla = df_ia.groupby(tabla_cfg["x"])[tabla_cfg["y"]].agg(func).reset_index()
                        st.dataframe(tabla, use_container_width=True, hide_index=True, key="chat_resumen_tabla_nueva")

                    for j, gcfg in enumerate(graficos_resumen):
                        fig, _, _ = construir_figura(df_ia, gcfg["x"], gcfg["y"], gcfg["agg"], gcfg["type"])
                        st.plotly_chart(fig, use_container_width=True, key=f"chat_resumen_chart_nuevo_{j}")

                    latencia = (pd.Timestamp.now() - inicio).total_seconds()
                    respuesta_para_log = texto_resumen
                    nuevo_msg = {
                        "role": "assistant", "type": "resumen",
                        "content": {"texto": texto_resumen, "tabla_cfg": tabla_cfg, "graficos": graficos_resumen},
                        "latencia": latencia,
                    }

                else:
                    # "pregunta" o no se pudo clasificar -> respuesta normal en texto
                    contexto = construir_contexto(df_ia)
                    prompt_completo = f"{contexto}\n\nPREGUNTA DEL USUARIO: {pregunta}\n\nRESPUESTA:"
                    respuesta_para_log = consultar_llm(prompt_completo, llm_endpoint, llm_model, timeout=llm_timeout, num_ctx=llm_num_ctx)
                    latencia = (pd.Timestamp.now() - inicio).total_seconds()
                    st.write(respuesta_para_log)
                    nuevo_msg = {"role": "assistant", "type": "text", "content": respuesta_para_log, "latencia": latencia}

            st.caption(f"⏱️ Tiempo de respuesta: {latencia:.2f} s")

        nuevo_msg["key"] = len(st.session_state.chat_history)
        st.session_state.chat_history.append(nuevo_msg)
        registrar_consulta(
            pregunta, respuesta_para_log, latencia,
            usuario=usuario_actual, dataset=(dataset_nombre or archivo_actual_id or ""),
        )

    if st.session_state.chat_history and st.button("🗑️ Limpiar conversación"):
        st.session_state.chat_history = []
        st.rerun()


# ============================================================
# PESTAÑA 4: EVALUACIÓN (H1 precisión, H2 latencia, H3 usabilidad SUS)
# ============================================================
with tab_eval:
    st.subheader("📏 Precisión y latencia de las consultas IA (H1 / H2)")
    log_consultas = cargar_log_consultas()

    if log_consultas.empty:
        st.info("Todavía no hay consultas registradas. Ve a la pestaña 💬 Consultas IA y haz algunas preguntas.")
    else:
        excluir_calibracion = st.checkbox(
            "Excluir del cálculo las consultas de calibración (sin 'usuario' asignado)",
            value=True,
            help="Las consultas hechas antes de escribir un nombre en 'Usuario actual' (barra "
                 "lateral) quedan con usuario vacío. Se recomienda excluirlas de las métricas "
                 "finales del Capítulo V, dejando solo las de tus sesiones reales — sin necesidad "
                 "de borrar el log completo.",
        )

        st.write("Marca manualmente si cada respuesta fue **correcta**, comparándola con la respuesta real del dataset:")
        columnas_orden = ["usuario", "dataset", "pregunta", "respuesta", "correcto", "timestamp", "latencia_seg"]
        log_editado = st.data_editor(
            log_consultas[columnas_orden],
            column_config={
                "usuario": st.column_config.TextColumn("usuario", help="Editable: completa el usuario si quedó vacío."),
                "dataset": st.column_config.TextColumn("dataset", help="Editable: completa el rubro si quedó vacío."),
                "pregunta": st.column_config.TextColumn("pregunta", disabled=True),
                "respuesta": st.column_config.TextColumn("respuesta", disabled=True),
                "timestamp": st.column_config.TextColumn("timestamp", disabled=True),
                "latencia_seg": st.column_config.NumberColumn("latencia_seg", disabled=True),
                "correcto": st.column_config.SelectboxColumn("correcto", options=["", "Sí", "No"], required=False),
            },
            use_container_width=True,
            key="editor_log_consultas",
        )
        if st.button("💾 Guardar evaluación"):
            guardar_log_consultas(log_editado)
            st.success("Evaluación guardada.")
            st.rerun()

        log_para_metricas = log_editado
        if excluir_calibracion:
            log_para_metricas = log_editado[log_editado["usuario"].astype(str).str.strip() != ""]
            st.caption(
                f"Calculando con {len(log_para_metricas)} de {len(log_editado)} consultas totales "
                f"(se excluyeron {len(log_editado) - len(log_para_metricas)} de calibración)."
            )

        precision, latencia_prom = calcular_metricas_precision(log_para_metricas)
        m1, m2, m3 = st.columns(3)
        m1.metric("Consultas registradas", len(log_editado))
        m2.metric(
            "Precisión (H1: ≥65%)",
            f"{precision:.1f}%" if precision is not None else "Sin marcar aún",
            delta=(f"{precision - 65:.1f} pp" if precision is not None else None),
        )
        m3.metric(
            "Latencia promedio (H2: <10s)",
            f"{latencia_prom:.2f} s" if latencia_prom is not None else "—",
            delta=(f"{10 - latencia_prom:.2f} s de margen" if latencia_prom is not None else None),
        )

        col_desagg1, col_desagg2 = st.columns(2)
        with col_desagg1:
            st.write("**Por dataset / rubro:**")
            tabla_por_dataset = desagregar_metricas(log_para_metricas, "dataset")
            if not tabla_por_dataset.empty:
                st.dataframe(tabla_por_dataset, use_container_width=True, hide_index=True)
            else:
                st.caption("Sin datos de 'dataset' registrados todavía.")
        with col_desagg2:
            st.write("**Por usuario:**")
            tabla_por_usuario = desagregar_metricas(log_para_metricas, "usuario")
            if not tabla_por_usuario.empty:
                st.dataframe(tabla_por_usuario, use_container_width=True, hide_index=True)
            else:
                st.caption("Sin datos de 'usuario' registrados todavía.")

        if st.button("🗑️ Borrar todo el log de consultas"):
            guardar_log_consultas(pd.DataFrame(columns=log_consultas.columns))
            st.rerun()

    st.markdown("---")
    st.subheader("🙋 Cuestionario de Usabilidad SUS (H3: ≥68)")
    st.caption("Aplícalo a cada uno de tus 5 usuarios evaluadores, justo después de que prueben el prototipo.")

    with st.form("sus_form"):
        nombre_usuario = st.text_input("Nombre o código del usuario (ej. Usuario 1)", key="sus_nombre")
        respuestas_sus = []
        for i, pregunta_sus in enumerate(SUS_PREGUNTAS):
            r = st.radio(
                pregunta_sus, options=[1, 2, 3, 4, 5],
                horizontal=True, key=f"sus_q_{i}", index=None,
                captions=["Muy en desacuerdo", "", "", "", "Muy de acuerdo"],
            )
            respuestas_sus.append(r)

        if st.form_submit_button("Enviar cuestionario"):
            if not nombre_usuario:
                st.warning("Ingresa un nombre o código de usuario antes de enviar.")
            elif any(r is None for r in respuestas_sus):
                st.warning("Faltan preguntas por responder — revisa que las 10 tengan una opción marcada.")
            else:
                puntaje = registrar_sus(nombre_usuario, respuestas_sus)
                st.success(f"Cuestionario guardado. Puntaje SUS de {nombre_usuario}: **{puntaje}/100**")
                # Limpiar el formulario por completo, para que el siguiente usuario
                # no herede sin querer las respuestas del anterior.
                del st.session_state["sus_nombre"]
                for i in range(len(SUS_PREGUNTAS)):
                    del st.session_state[f"sus_q_{i}"]
                st.rerun()

    log_sus = cargar_log_sus()
    if not log_sus.empty:
        st.write("**Resultados registrados:**")
        st.dataframe(log_sus[["timestamp", "usuario", "puntaje_sus"]], use_container_width=True)
        promedio_sus = log_sus["puntaje_sus"].mean()
        st.metric(
            "Puntaje SUS promedio (H3: ≥68)",
            f"{promedio_sus:.1f}/100",
            delta=f"{promedio_sus - 68:.1f} pp",
        )
        if st.button("🗑️ Borrar todo el log de SUS"):
            borrar_log_sus()
            st.success("Log de SUS borrado.")
            st.rerun()
