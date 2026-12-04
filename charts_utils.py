"""
charts_utils.py
Construcción de figuras Plotly a partir de una configuración {type, x, y, agg}.
Centralizado en un solo lugar para reutilizarlo en el Dashboard, el drill-down
y la exportación del reporte, evitando duplicar la lógica de graficado.
"""
import pandas as pd
import plotly.express as px
from data_utils import parece_columna_id


def limitar_categorias(plot_df: pd.DataFrame, col: str, y_field: str, max_categorias: int = 15) -> pd.DataFrame:
    """Si una columna tiene demasiadas categorías, agrupa el resto en 'Otros'
    para que el gráfico no se vuelva ilegible (muchas barras finísimas)."""
    if len(plot_df) <= max_categorias:
        return plot_df.sort_values(y_field, ascending=False)

    ordenado = plot_df.sort_values(y_field, ascending=False)
    top = ordenado.iloc[:max_categorias].copy()
    resto = ordenado.iloc[max_categorias:]
    if len(resto) > 0:
        fila_otros = pd.DataFrame({col: ["Otros"], y_field: [resto[y_field].sum()]})
        top = pd.concat([top, fila_otros], ignore_index=True)
    return top


def construir_figura(df: pd.DataFrame, x: str, y: str, agg: str, ctype: str):
    """Devuelve (fig, plot_df, y_field) para una configuración de gráfico dada."""
    if y == "(conteo)" or agg == "conteo":
        plot_df = df.groupby(x).size().reset_index(name="conteo")
        y_field = "conteo"
    else:
        func = "sum" if agg == "suma" else "mean"
        plot_df = df.groupby(x)[y].agg(func).reset_index()
        y_field = y

    if ctype == "Barras":
        fig = px.bar(plot_df, x=x, y=y_field, title=f"{y_field} por {x}")
    elif ctype == "Líneas":
        fig = px.line(plot_df, x=x, y=y_field, title=f"{y_field} por {x}")
    elif ctype == "Pastel (Pie)":
        fig = px.pie(plot_df, names=x, values=y_field, title=f"{y_field} por {x}")
    elif ctype == "Dispersión" and y != "(conteo)":
        fig = px.scatter(df, x=x, y=y, title=f"{y} vs {x}")
        plot_df, y_field = df, y
    elif ctype == "Histograma":
        fig = px.histogram(df, x=x, title=f"Distribución de {x}")
        plot_df, y_field = df, x
    else:
        fig = px.bar(plot_df, x=x, y=y_field)

    return fig, plot_df, y_field


def sugerir_graficos(df: pd.DataFrame) -> list:
    """Analiza los tipos de columna del DataFrame y propone un primer panorama
    automático de gráficos, similar a 'Quick Insights' de Power BI."""
    numeric_cols = [c for c in df.select_dtypes(include="number").columns if not parece_columna_id(c)]
    categoricas = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() <= 20]
    fechas = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]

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
    return sugerencias


def exportar_dashboard_html(df: pd.DataFrame, charts: list) -> str:
    """Genera un único archivo HTML con todos los gráficos actuales del dashboard,
    para descargar y adjuntar como anexo en la tesis."""
    import plotly.io as pio

    partes = [
        "<html><head><meta charset='utf-8'><title>Dashboard - Reporte</title></head><body>",
        "<h1>Reporte del Dashboard</h1>",
    ]
    for i, cfg in enumerate(charts):
        try:
            fig, _, _ = construir_figura(df, cfg["x"], cfg["y"], cfg["agg"], cfg["type"])
            partes.append(f"<h3>Gráfico {i + 1}</h3>")
            partes.append(pio.to_html(fig, full_html=False, include_plotlyjs=(i == 0)))
        except Exception as e:
            partes.append(f"<p>No se pudo exportar el gráfico {i + 1}: {e}</p>")
    partes.append("</body></html>")
    return "\n".join(partes)
