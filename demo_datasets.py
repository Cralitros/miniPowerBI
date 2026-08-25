"""
demo_datasets.py
Catálogo de datasets sintéticos precargados (uno por rubro de MIPYME) junto con
su plantilla de preguntas de evaluación, para las sesiones de prueba con los
5 usuarios (H1: precisión, H2: latencia). Cada dataset vive en datasets/<archivo>.csv,
junto a app.py.
"""

DATASETS_DEMO = {
    "🛒 Bodega / Minimarket": {
        "archivo": "datasets/ventas_bodega_sintetico.csv",
        "preguntas": [
            "¿Cuál fue la categoría con más ventas en soles?",
            "Grafica el total de ventas por categoría",
            "Muéstrame las ventas del distrito de Cayma",
            "Dame un resumen general del archivo",
        ],
    },
    "🍽️ Restaurante": {
        "archivo": "datasets/restaurante_sintetico.csv",
        "preguntas": [
            "¿Cuál es el plato más pedido?",
            "Dame una tabla del total vendido por tipo de servicio",
            "Muéstrame los pedidos por Delivery",
            "Grafica el total por categoría de plato",
        ],
    },
    "💇 Peluquería / Salón de belleza": {
        "archivo": "datasets/peluqueria_sintetico.csv",
        "preguntas": [
            "¿Qué estilista atendió más citas?",
            "Grafica el precio promedio por categoría de servicio",
            "Muéstrame las citas de clientes frecuentes",
            "Dame un resumen del archivo",
        ],
    },
    "🔧 Ferretería": {
        "archivo": "datasets/ferreteria_sintetico.csv",
        "preguntas": [
            "¿Qué categoría genera más ingresos?",
            "Dame una tabla del total por tipo de cliente",
            "Muéstrame las ventas a contratistas",
            "Grafica el total de ventas por categoría",
        ],
    },
    "💊 Farmacia": {
        "archivo": "datasets/farmacia_sintetico.csv",
        "preguntas": [
            "¿Cuántas ventas requirieron receta médica?",
            "Grafica el total de ventas por categoría",
            "Muéstrame las ventas de la categoría Medicamentos",
            "Dame un resumen del archivo",
        ],
    },
}
