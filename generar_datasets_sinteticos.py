import os
import random
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

# Fijar semilla global para reproducibilidad exacta (seed = 42)
SEED = 42
np.random.seed(SEED)
random.seed(SEED)

# Crear la carpeta de destino si no existe
os.makedirs("datasets", exist_ok=True)

distritos_arequipa = [
    "Cercado",
    "Yanahuara",
    "Cayma",
    "Bustamante y Rivero",
    "Cerro Colorado",
    "Paucarpata",
    "Sachaca",
]
medios_pago = ["Efectivo", "Yape", "Plin", "Tarjeta de Crédito", "Tarjeta de Débito"]

# =========================================================
# 1. BODEGA (350 registros)
# =========================================================
productos_bodega = [
    ("Arroz Superior 1kg", "Abarrotes", 4.50),
    ("Aceite Vegetal 1L", "Abarrotes", 9.80),
    ("Azúcar Rubia 1kg", "Abarrotes", 4.20),
    ("Leche Evaporada 400g", "Lácteos", 4.00),
    ("Yogurt Fresa 1L", "Lácteos", 6.50),
    ("Queso Paria 500g", "Lácteos", 14.50),
    ("Gaseosa 1.5L", "Bebidas", 5.50),
    ("Agua Mineral 600ml", "Bebidas", 2.00),
    ("Galletas Rellenas", "Golosinas", 1.50),
    ("Chocolate 50g", "Golosinas", 3.00),
    ("Detergente 800g", "Limpieza", 7.50),
    ("Jabón de Tocador", "Limpieza", 3.50),
]

data_bodega = []
start_date = datetime(2025, 10, 1)
for i in range(350):
    prod, cat, precio = random.choice(productos_bodega)
    cant = random.randint(1, 6)
    total = round(precio * cant, 2)
    fecha = start_date + timedelta(days=random.randint(0, 180), hours=random.randint(8, 20))
    dist = random.choice(distritos_arequipa)
    pago = random.choice(medios_pago)
    data_bodega.append({
        "id_venta": f"V-BOD-{1001+i}",
        "fecha": fecha.strftime("%Y-%m-%d %H:%M"),
        "producto": prod,
        "categoria": cat,
        "precio_unitario": precio,
        "cantidad": cant,
        "total": total,
        "distrito": dist,
        "medio_pago": pago
    })
df_bodega = pd.DataFrame(data_bodega)
df_bodega.to_csv("datasets/ventas_bodega_sintetico.csv", index=False, encoding="utf-8-sig")

# =========================================================
# 2. RESTAURANTE (300 registros)
# =========================================================
platos_restaurante = [
    ("Rocoto Relleno", "Platos de Fondo", 28.00),
    ("Pastel de Papa", "Entradas", 15.00),
    ("Chupe de Camarones", "Platos de Fondo", 45.00),
    ("Chicharrón de Chancho", "Platos de Fondo", 35.00),
    ("Solterito de Queso", "Entradas", 18.00),
    ("Chicha Morada 1L", "Bebidas", 12.00),
    ("Cerveza Arequipeña 620ml", "Bebidas", 9.00),
    ("Queso Helado", "Postres", 8.00),
]
mozos = ["Carlos M.", "Ana R.", "Luis G.", "Sofía T."]

data_restaurante = []
for i in range(300):
    plato, cat, precio = random.choice(platos_restaurante)
    cant = random.randint(1, 4)
    total = round(precio * cant, 2)
    fecha = start_date + timedelta(days=random.randint(0, 180), hours=random.randint(12, 22))
    mesa = f"Mesa {random.randint(1, 15)}"
    mozo = random.choice(mozos)
    pago = random.choice(medios_pago)
    data_restaurante.append({
        "id_pedido": f"PED-{2001+i}",
        "fecha": fecha.strftime("%Y-%m-%d %H:%M"),
        "plato": plato,
        "categoria": cat,
        "precio_unitario": precio,
        "cantidad": cant,
        "total_venta": total,
        "mesa": mesa,
        "mozo": mozo,
        "metodo_pago": pago
    })
df_restaurante = pd.DataFrame(data_restaurante)
df_restaurante.to_csv("datasets/restaurante_sintetico.csv", index=False, encoding="utf-8-sig")

# =========================================================
# 3. PELUQUERÍA (240 registros)
# =========================================================
servicios_peluqueria = [
    ("Corte de Cabello Caballero", 25.00, 30),
    ("Corte de Cabello Dama", 40.00, 45),
    ("Tinte Completo", 120.00, 90),
    ("Mechas Balayage", 180.00, 120),
    ("Manicure Rusa", 35.00, 40),
    ("Pedicure Completo", 45.00, 50),
    ("Tratamiento Capilar Keratina", 150.00, 90),
]
estilistas = ["Valeria N.", "Jorge C.", "Lucía V.", "Mariana P."]

data_peluqueria = []
for i in range(240):
    serv, precio, duracion = random.choice(servicios_peluqueria)
    fecha = start_date + timedelta(days=random.randint(0, 180), hours=random.randint(9, 19))
    estilista = random.choice(estilistas)
    pago = random.choice(medios_pago)
    data_peluqueria.append({
        "id_cita": f"CIT-{3001+i}",
        "fecha": fecha.strftime("%Y-%m-%d %H:%M"),
        "servicio": serv,
        "estilista": estilista,
        "precio": precio,
        "tiempo_minutos": duracion,
        "cliente": f"Cliente_{random.randint(100, 999)}",
        "medio_pago": pago
    })
df_peluqueria = pd.DataFrame(data_peluqueria)
df_peluqueria.to_csv("datasets/peluqueria_sintetico.csv", index=False, encoding="utf-8-sig")

# =========================================================
# 4. FERRETERÍA (250 registros)
# =========================================================
productos_ferreteria = [
    ("Cemento Yura 42.5kg", "Materiales", 29.50),
    ("Fierro Corrugado 1/2", "Construcción", 42.00),
    ("Pintura Látex 1 Galón", "Acabados", 48.00),
    ("Lija de Agua 100", "Herramientas", 2.50),
    ("Martillo de Uña 16oz", "Herramientas", 25.00),
    ("Cinta Aislante", "Electricidad", 4.50),
    ("Cable Eléctrico 14AWG 100m", "Electricidad", 135.00),
    ("Tubo PVC 1/2 pulg 3m", "Gasitería", 12.00),
]
tipos_cliente = ["Particular", "Maestro de Obra", "Contratista"]

data_ferreteria = []
for i in range(250):
    prod, cat, precio = random.choice(productos_ferreteria)
    cant = random.randint(1, 10)
    total = round(precio * cant, 2)
    fecha = start_date + timedelta(days=random.randint(0, 180), hours=random.randint(7, 18))
    dist = random.choice(distritos_arequipa)
    cliente_t = random.choice(tipos_cliente)
    data_ferreteria.append({
        "id_venta": f"V-FER-{4001+i}",
        "fecha": fecha.strftime("%Y-%m-%d %H:%M"),
        "producto": prod,
        "categoria": cat,
        "precio_unitario": precio,
        "cantidad": cant,
        "total": total,
        "cliente_tipo": cliente_t,
        "distrito": dist
    })
df_ferreteria = pd.DataFrame(data_ferreteria)
df_ferreteria.to_csv("datasets/ferreteria_sintetico.csv", index=False, encoding="utf-8-sig")

# =========================================================
# 5. FARMACIA (250 registros)
# =========================================================
meds_farmacia = [
    ("Paracetamol 500mg (Caja x20)", "Portugal", 4.50, "No"),
    ("Ibuprofeno 400mg (Caja x10)", "Bayer", 6.80, "No"),
    ("Amoxicilina 500mg (Caja x12)", "Medifarma", 15.20, "Sí"),
    ("Azitromicina 500mg (Caja x3)", "Genfar", 18.50, "Sí"),
    ("Alcohol 70° 500ml", "Alkofarma", 7.00, "No"),
    ("Mascarillas KN95 (Caja x10)", "Importado", 12.00, "No"),
    ("Vitamina C 1g Efervescente", "Redoxon", 22.00, "No"),
    ("Omeprazol 20mg (Caja x14)", "Farmindustria", 9.50, "No"),
]

data_farmacia = []
for i in range(250):
    med, lab, precio, receta = random.choice(meds_farmacia)
    cant = random.randint(1, 5)
    total = round(precio * cant, 2)
    fecha = start_date + timedelta(days=random.randint(0, 180), hours=random.randint(8, 22))
    pago = random.choice(medios_pago)
    data_farmacia.append({
        "id_ticket": f"FAR-{5001+i}",
        "fecha": fecha.strftime("%Y-%m-%d %H:%M"),
        "medicamento": med,
        "laboratorio": lab,
        "precio_unitario": precio,
        "cantidad": cant,
        "total_venta": total,
        "receta_requerida": receta,
        "medio_pago": pago
    })
df_farmacia = pd.DataFrame(data_farmacia)
df_farmacia.to_csv("datasets/farmacia_sintetico.csv", index=False, encoding="utf-8-sig")

print("¡Éxito! Se han generado los 5 datasets sintéticos en la carpeta 'datasets/' (Total: 1,390 transacciones).")