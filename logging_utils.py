"""
logging_utils.py
Registro persistente en CSV de:
  1) Consultas al LLM (pregunta, respuesta, latencia, marcado manual de acierto)
     -> insumo para contrastar H1 (precisión >= 65%) y H2 (latencia < 10s).
  2) Cuestionario System Usability Scale (SUS) por usuario evaluador
     -> insumo para contrastar H3 (SUS >= 68), según Brooke (1996).

Se guarda en archivos CSV locales (junto al script) para que los datos
sobrevivan entre sesiones y puedan analizarse después en el Capítulo V.
"""
import os
from datetime import datetime
import pandas as pd

LOG_CONSULTAS_PATH = "log_consultas_ia.csv"
LOG_SUS_PATH = "log_sus.csv"

COLUMNAS_LOG_CONSULTAS = ["timestamp", "usuario", "dataset", "pregunta", "respuesta", "latencia_seg", "correcto"]

SUS_PREGUNTAS = [
    "1. Creo que me gustaría usar este sistema con frecuencia.",
    "2. Encontré el sistema innecesariamente complejo. ¿Sentiste que el sistema tenía más pasos o cosas de las que realmente necesitabas para hacer algo simple?",
    "3. Pensé que el sistema era fácil de usar. ¿Te pareció sencillo usarlo, sin tener que pensar mucho?",
    "4. Creo que necesitaría el apoyo de una persona técnica para poder usar este sistema.",
    "5. Encontré que las diversas funciones de este sistema estaban bien integradas.",
    "6. Pensé que había demasiada inconsistencia en este sistema. ¿Sentiste que unas partes del sistema funcionaban distinto a otras, como si no combinaran bien entre sí?",
    "7. Imagino que la mayoría de las personas aprenderían a usar este sistema muy rápidamente.",
    "8. Encontré el sistema muy incómodo de usar. ¿Te resultó molesto o poco práctico usarlo?",
    "9. Me sentí muy confiado usando el sistema.",
    "10. Necesité aprender muchas cosas antes de poder empezar a usar este sistema.",
]


# ---------------- LOG DE CONSULTAS (H1 precisión / H2 latencia) ----------------

def registrar_consulta(pregunta: str, respuesta: str, latencia_seg: float, usuario: str = "", dataset: str = ""):
    nueva_fila = pd.DataFrame([{
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "usuario": usuario,
        "dataset": dataset,
        "pregunta": pregunta,
        "respuesta": respuesta,
        "latencia_seg": round(latencia_seg, 3),
        "correcto": "",  # se marca después manualmente en la pestaña de Evaluación
    }])
    # Se lee el log completo (ya migrado/reparado si hiciera falta) y se reescribe entero,
    # en vez de usar 'append' — esto evita que un archivo viejo con menos columnas (de una
    # versión anterior del prototipo) quede con un encabezado desalineado y rompa el CSV.
    log_actual = cargar_log_consultas()
    log_actualizado = pd.concat([log_actual, nueva_fila], ignore_index=True)
    log_actualizado.to_csv(LOG_CONSULTAS_PATH, index=False)


def cargar_log_consultas() -> pd.DataFrame:
    if not os.path.exists(LOG_CONSULTAS_PATH):
        return pd.DataFrame(columns=COLUMNAS_LOG_CONSULTAS)
    try:
        df = pd.read_csv(LOG_CONSULTAS_PATH, dtype={"correcto": "string"})
        df = df.fillna({"correcto": "", "usuario": "", "dataset": ""})
    except pd.errors.ParserError:
        # El archivo quedó con un formato mixto (ej. filas de una versión anterior con menos
        # columnas que las actuales). Se respalda el archivo dañado, en vez de perder el error
        # silenciosamente, y se empieza uno limpio con el esquema vigente.
        respaldo = LOG_CONSULTAS_PATH.replace(".csv", "_respaldo_corrupto.csv")
        os.replace(LOG_CONSULTAS_PATH, respaldo)
        return pd.DataFrame(columns=COLUMNAS_LOG_CONSULTAS)
    # Compatibilidad: si el log fue creado con una versión anterior sin usuario/dataset,
    # se agregan las columnas vacías en vez de fallar.
    for col in COLUMNAS_LOG_CONSULTAS:
        if col not in df.columns:
            df[col] = ""
    return df[COLUMNAS_LOG_CONSULTAS]


def guardar_log_consultas(df: pd.DataFrame):
    df.to_csv(LOG_CONSULTAS_PATH, index=False)


def calcular_metricas_precision(df_log: pd.DataFrame):
    """Devuelve (precision_pct, latencia_promedio) según lo marcado manualmente."""
    if df_log.empty:
        return None, None
    marcadas = df_log[df_log["correcto"].isin(["Sí", "No"])]
    precision = (marcadas["correcto"] == "Sí").mean() * 100 if len(marcadas) > 0 else None
    latencia_prom = df_log["latencia_seg"].mean() if "latencia_seg" in df_log.columns else None
    return precision, latencia_prom


def desagregar_metricas(df_log: pd.DataFrame, columna: str) -> pd.DataFrame:
    """Calcula precisión (%) y latencia promedio agrupadas por 'usuario' o 'dataset',
    para comparar resultados entre rubros o entre personas (H1/H2 desagregado)."""
    if df_log.empty or columna not in df_log.columns:
        return pd.DataFrame(columns=[columna, "n_consultas", "precision_pct", "latencia_prom_seg"])

    filas = []
    for valor, grupo in df_log.groupby(columna):
        if valor == "" or pd.isna(valor):
            continue
        marcadas = grupo[grupo["correcto"].isin(["Sí", "No"])]
        precision = round((marcadas["correcto"] == "Sí").mean() * 100, 1) if len(marcadas) > 0 else None
        latencia_prom = round(grupo["latencia_seg"].mean(), 2) if "latencia_seg" in grupo.columns else None
        filas.append({
            columna: valor,
            "n_consultas": len(grupo),
            "precision_pct": precision,
            "latencia_prom_seg": latencia_prom,
        })
    return pd.DataFrame(filas)


# ---------------- CUESTIONARIO SUS (H3 usabilidad) ----------------

def calcular_puntaje_sus(respuestas: list) -> float:
    """Fórmula estándar de Brooke (1996): ítems impares (1,3,5,7,9) -> valor - 1;
    ítems pares (2,4,6,8,10) -> 5 - valor. Suma total x 2.5 -> escala 0-100."""
    total = 0
    for i, r in enumerate(respuestas):
        if i % 2 == 0:  # posiciones 0,2,4,6,8 -> preguntas 1,3,5,7,9 (impares)
            total += (r - 1)
        else:  # posiciones 1,3,5,7,9 -> preguntas 2,4,6,8,10 (pares)
            total += (5 - r)
    return round(total * 2.5, 2)


def registrar_sus(usuario: str, respuestas: list) -> float:
    puntaje = calcular_puntaje_sus(respuestas)
    fila = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "usuario": usuario,
        "puntaje_sus": puntaje,
    }
    for i, r in enumerate(respuestas):
        fila[f"q{i + 1}"] = r
    nuevo = pd.DataFrame([fila])
    escribir_encabezado = not os.path.exists(LOG_SUS_PATH)
    nuevo.to_csv(LOG_SUS_PATH, mode="a", header=escribir_encabezado, index=False)
    return puntaje


def cargar_log_sus() -> pd.DataFrame:
    if os.path.exists(LOG_SUS_PATH):
        return pd.read_csv(LOG_SUS_PATH)
    return pd.DataFrame(columns=["timestamp", "usuario"] + [f"q{i+1}" for i in range(10)] + ["puntaje_sus"])


def borrar_log_sus():
    """Elimina por completo el archivo de log SUS (para reiniciar antes de una prueba real)."""
    if os.path.exists(LOG_SUS_PATH):
        os.remove(LOG_SUS_PATH)
