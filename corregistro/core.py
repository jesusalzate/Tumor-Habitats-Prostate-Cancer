#!/usr/bin/env python3
"""Logica compartida del registro de revision visual (corregistro).

Contiene la misma logica de datos que la aplicacion original: carga del CSV
del proyecto, registro existente, estado de navegacion, base de datos SQLite
y guardado de CSV + leyenda. La usa el servidor FastAPI (server.py). La
informacion se conserva en este directorio (el cluster): DB, CSV de salida,
leyenda y archivo de estado.
"""

import csv
import os
import sqlite3
import threading
from datetime import datetime, timezone

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_ORIGINAL = os.path.join(BASE_DIR, "postregistration_visual_review_queue.csv")
CSV_SALIDA = os.path.join(BASE_DIR, "registro_revision.csv")
TXT_LEYENDA = os.path.join(BASE_DIR, "registro_revision_leyenda.txt")
ARCHIVO_ESTADO = os.path.join(BASE_DIR, "registro_revision_estado.txt")
DB_SALIDA = os.path.join(BASE_DIR, "registro_revision.db")
_LOCK_ESCRITURA = threading.Lock()

OPCIONES_GRUPO = [
    ("ninguna", 0),
    ("identidad", 1),
    ("registro", 2),
    ("todo", 3),
]

COLUMNAS_MOSTRAR = [
    ("case_id", "case_id"),
    ("protocol_role", "protocol_role"),
    ("split_role", "split_role"),
    ("annotation_variant", "annotation_variant"),
    ("slices_z", "slices_z"),
    ("render_ok", "render_ok"),
]


def cargar_datos(ruta=CSV_ORIGINAL):
    with open(ruta, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def cargar_registro_existente(ruta):
    registro = {}
    if not os.path.exists(ruta):
        return registro
    with open(ruta, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                adc = int(row["adc"])
                hbv = int(row["hbv"])
            except (KeyError, ValueError):
                continue
            registro[row["case_id"]] = [adc, hbv]
    return registro


def cargar_estado(ruta):
    if not os.path.exists(ruta):
        return None
    with open(ruta, "r", encoding="utf-8") as f:
        return f.read().strip() or None


def guardar_estado(ruta, case_id):
    with _LOCK_ESCRITURA:
        with open(ruta, "w", encoding="utf-8") as f:
            f.write(case_id + "\n")


def guardar_salida(ruta_csv, ruta_txt, registro, case_ids, solo_revisados):
    def normalizar(v):
        return 0 if v is None else v

    if solo_revisados:
        filas = [(cid, normalizar(v[0]), normalizar(v[1]))
                 for cid, v in registro.items()
                 if v[0] is not None and v[1] is not None]
    else:
        filas = [(cid, normalizar(registro.get(cid, [None, None])[0]),
                  normalizar(registro.get(cid, [None, None])[1])) for cid in case_ids]
    filas.sort(key=lambda f: f[0])

    with open(ruta_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["case_id", "adc", "hbv"])
        writer.writerows(filas)

    lineas = [
        "Leyenda de las columnas 'adc' y 'hbv'",
        "======================================",
        "",
        "Cada case_id fue revisado visualmente y se le asigno, de forma",
        "independiente, un valor para ADC y otro para HBV.",
        "",
        "Cada valor es un mapa de bits (bits sumados):",
        "",
        "  bit 1 (valor 1)  = identidad",
        "  bit 2 (valor 2)  = registro",
        "",
        "Valor  |  Significado",
        "-------|-------------",
    ]
    for texto, valor in OPCIONES_GRUPO:
        lineas.append(f"{valor:<6} |  {texto}")
    lineas.append("")
    lineas.append("Ejemplo de combinacion:")
    lineas.append("  todo = identidad + registro = 1 + 2 = 3")
    lineas.append("")
    lineas.append("La columna 'adc' indica el registro elegido para ADC.")
    lineas.append("La columna 'hbv' indica el registro elegido para HBV.")

    with open(ruta_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lineas) + "\n")


def opcion_por_valor(valor):
    if valor is None:
        return None
    for texto, v in OPCIONES_GRUPO:
        if v == valor:
            return (texto, v)
    return None


def _ahora():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _conectar():
    conn = sqlite3.connect(DB_SALIDA, timeout=10)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


def init_db():
    with _LOCK_ESCRITURA:
        conn = _conectar()
        try:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS revisiones (
                       case_id TEXT PRIMARY KEY,
                       adc INTEGER,
                       hbv INTEGER,
                       actualizado_en TEXT
                   )"""
            )
            vacio = conn.execute("SELECT COUNT(*) FROM revisiones").fetchone()[0] == 0
            if vacio and os.path.exists(CSV_SALIDA):
                for cid, vals in cargar_registro_existente(CSV_SALIDA).items():
                    conn.execute(
                        "INSERT INTO revisiones (case_id, adc, hbv, actualizado_en) "
                        "VALUES (?,?,?,?)",
                        (cid, vals[0], vals[1], _ahora()),
                    )
                conn.commit()
        finally:
            conn.close()
    if not (os.path.exists(CSV_SALIDA) and os.path.exists(TXT_LEYENDA)):
        exportar_csv(True)


def cargar_registro_db():
    init_db()
    conn = _conectar()
    try:
        rows = conn.execute("SELECT case_id, adc, hbv FROM revisiones").fetchall()
    finally:
        conn.close()
    return {cid: [adc, hbv] for cid, adc, hbv in rows}


def leer_caso_db(cid):
    conn = _conectar()
    try:
        fila = conn.execute(
            "SELECT adc, hbv FROM revisiones WHERE case_id = ?", (cid,)
        ).fetchone()
    finally:
        conn.close()
    if fila is None:
        return [None, None]
    return list(fila)


def guardar_casos_db(tocados, registro, guardado):
    """Guarda solo los casos tocados (UPSERT por fila) para no pisar el trabajo
    de otras sesiones. Devuelve (conflictos, nuevo_guardado), donde conflictos son
    los case_id que otra sesion modifico en la BD desde el snapshot de la sesion.
    Ultimo en escribir gana."""
    conflictos = []
    conn = _conectar()
    try:
        for cid in tocados:
            actual = list(registro.get(cid, [None, None]))
            base = list(guardado.get(cid, [None, None]))
            fila = conn.execute(
                "SELECT adc, hbv FROM revisiones WHERE case_id = ?", (cid,)
            ).fetchone()
            if fila is not None and list(fila) != base:
                conflictos.append(cid)
            conn.execute(
                """INSERT INTO revisiones (case_id, adc, hbv, actualizado_en)
                   VALUES (?,?,?,?)
                   ON CONFLICT(case_id) DO UPDATE SET
                       adc=excluded.adc,
                       hbv=excluded.hbv,
                       actualizado_en=excluded.actualizado_en""",
                (cid, actual[0], actual[1], _ahora()),
            )
        conn.commit()
    finally:
        conn.close()
    nuevo_guardado = dict(guardado)
    for cid in tocados:
        nuevo_guardado[cid] = list(registro.get(cid, [None, None]))
    return conflictos, nuevo_guardado


def exportar_csv(solo_revisados):
    """Regenera el registro_revision.csv + leyenda desde la BD, con escritura
    atomica. El CSV del servidor siempre se genera solo con casos completos."""
    with _LOCK_ESCRITURA:
        conn = _conectar()
        try:
            rows = conn.execute("SELECT case_id, adc, hbv FROM revisiones").fetchall()
        finally:
            conn.close()
        registro = {cid: [adc, hbv] for cid, adc, hbv in rows}
        tmp_csv = CSV_SALIDA + ".tmp"
        tmp_txt = TXT_LEYENDA + ".tmp"
        guardar_salida(tmp_csv, tmp_txt, registro, [f["case_id"] for f in cargar_datos()], solo_revisados)
        os.replace(tmp_csv, CSV_SALIDA)
        os.replace(tmp_txt, TXT_LEYENDA)
