"""
data_utils.py
Funciones puras relacionadas con la carga, validación y filtrado de datos.
Separado de la interfaz (Streamlit) para que sea testeable de forma independiente
y para reflejar una arquitectura por capas en el Capítulo IV de la tesis.
"""
import unicodedata
import pandas as pd


def normalizar_texto(texto: str) -> str:
    """Quita acentos y pasa a minúsculas, para que 'lacteos' matchee con 'Lácteos'."""
    if texto is None:
        return ""
    texto = str(texto).strip().lower()
    texto = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in texto if not unicodedata.combining(c))


def parece_columna_id(nombre_col: str) -> bool:
    """Detecta columnas que parecen ser identificadores por su NOMBRE (ej. 'id_venta',
    'id_cita'), para excluirlas de sumas/promedios y gráficos automáticos — sumar o
    promediar un ID no tiene ningún sentido analítico y solo genera resultados absurdos."""
    n = nombre_col.strip().lower()
    return n == "id" or n.startswith("id_") or n.endswith("_id")


def validar_csv(df: pd.DataFrame):
    """Valida que el CSV cargado sea utilizable. Devuelve (es_valido, mensaje_error)."""
    if df is None or df.empty:
        return False, "El archivo CSV está vacío o no se pudo leer ninguna fila."
    if len(df.columns) == 0:
        return False, "El archivo no tiene columnas reconocibles."
    if df.columns.duplicated().any():
        dup = df.columns[df.columns.duplicated()].unique().tolist()
        return False, f"El CSV tiene columnas duplicadas: {dup}. Renómbralas en el archivo original antes de subirlo."
    columnas_vacias = [c for c in df.columns if df[c].isna().all()]
    if columnas_vacias:
        return True, f"⚠️ Aviso (no bloqueante): las columnas {columnas_vacias} están completamente vacías."
    return True, None


OPERADORES_NUMERICOS = {"=", "≠", ">", "<", ">=", "<=", "entre"}
OPERADORES_FECHA = {"=", "antes de", "después de", "entre"}
OPERADORES_TEXTO = {"=", "contiene", "empieza con", "termina con", "en lista"}


def aplicar_filtros(df: pd.DataFrame, filtros: list) -> pd.DataFrame:
    """Aplica una lista de filtros {col, op, val} sobre el DataFrame,
    con comparación de texto sin distinción de acentos/mayúsculas."""
    result_df = df.copy()
    for f in filtros:
        col, op, val = f.get("col"), f.get("op"), f.get("val")
        if col not in result_df.columns:
            continue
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
        except Exception:
            # Un filtro mal formado no debe tumbar la app; simplemente se ignora.
            continue
    return result_df
