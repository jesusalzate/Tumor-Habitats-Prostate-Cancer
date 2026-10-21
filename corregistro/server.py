#!/usr/bin/env python3
"""Servidor web (FastAPI) del registro de revision visual (corregistro).

Expone la misma logica del proyecto (core.py) a traves de una API REST y
sirve la pagina web construida con React (frontend/dist). La informacion se
conserva en el cluster: la base de datos SQLite, las exportaciones CSV +
leyenda y el estado se guardan en este mismo directorio.

Ejecutar con:
    .venv/bin/python -m uvicorn server:app --host 0.0.0.0 --port 8080
"""

import os
import tempfile
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from core import (
    BASE_DIR, CSV_SALIDA, TXT_LEYENDA, ARCHIVO_ESTADO, DB_SALIDA,
    OPCIONES_GRUPO, COLUMNAS_MOSTRAR, cargar_datos, cargar_estado,
    guardar_estado, guardar_salida, cargar_registro_db, leer_caso_db, init_db,
    exportar_csv, guardar_casos_db, _conectar,
)

FRONTEND_DIST = os.path.join(BASE_DIR, "frontend", "dist")

app = FastAPI(title="Registro de revision - corregistro")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _arranque():
    init_db()


class RevisionIn(BaseModel):
    adc: Optional[int] = None
    hbv: Optional[int] = None
    base_adc: Optional[int] = None
    base_hbv: Optional[int] = None


def _existe_caso(cid):
    return any(f["case_id"] == cid for f in cargar_datos())


def _indice_de(cid):
    for i, f in enumerate(cargar_datos()):
        if f["case_id"] == cid:
            return i
    return None


def _fila_con_revision(fila):
    cid = fila["case_id"]
    adc, hbv = leer_caso_db(cid)
    salida = dict(fila)
    salida["adc"] = adc
    salida["hbv"] = hbv
    return salida


@app.get("/api/config")
def api_config():
    """Opciones de grupo, columnas a mostrar y rutas de persistencia."""
    return {
        "opciones_grupo": [{"texto": t, "valor": v} for t, v in OPCIONES_GRUPO],
        "columnas_mostrar": [c for _, c in COLUMNAS_MOSTRAR],
        "archivos": {
            "db": os.path.basename(DB_SALIDA),
            "csv": os.path.basename(CSV_SALIDA),
            "leyenda": os.path.basename(TXT_LEYENDA),
            "estado": os.path.basename(ARCHIVO_ESTADO),
        },
    }


@app.get("/api/casos")
def api_casos():
    """Todos los casos del CSV del proyecto con su revision actual (adc/hbv)."""
    return {"total": len(case_ids := [f["case_id"] for f in cargar_datos()]),
            "casos": [_fila_con_revision(f) for f in cargar_datos()]}


@app.get("/api/casos/pos/{pos}")
def api_caso_pos(pos: int):
    """Solo el caso en la posicion `pos` (0-indexado). Evita enviar la lista
    completa de casos al navegar."""
    filas = cargar_datos()
    total = len(filas)
    if pos < 0 or pos >= total:
        raise HTTPException(status_code=404, detail=f"No existe la posicion '{pos}'")
    return _fila_con_revision(filas[pos])


@app.get("/api/casos/cursor")
def api_cursor():
    """Posicion del ultimo caso visitado (estado) y total de casos, sin
    enviar la lista completa."""
    ultimo = cargar_estado(ARCHIVO_ESTADO)
    pos = _indice_de(ultimo) if ultimo else 0
    if pos is None:
        pos = 0
    return {"pos": pos, "total": len(cargar_datos())}


@app.get("/api/casos/buscar/{case_id}")
def api_caso_buscar(case_id: str):
    """Resuelve un case_id a su posicion en el CSV, sin enviar la lista completa."""
    pos = _indice_de(case_id)
    if pos is None:
        raise HTTPException(status_code=404, detail=f"No existe el case_id '{case_id}'")
    return {"pos": pos, "total": len(cargar_datos())}


@app.get("/api/casos/resumen")
def api_resumen():
    """Conteos sin enviar la lista de casos."""
    registro = cargar_registro_db()
    total = len(cargar_datos())
    revisados = sum(
        1 for v in registro.values() if v[0] is not None and v[1] is not None
    )
    return {"total": total, "revisados": revisados}


@app.get("/api/casos/{case_id}")
def api_caso(case_id: str):
    if not _existe_caso(case_id):
        raise HTTPException(status_code=404, detail=f"No existe el case_id '{case_id}'")
    return _fila_con_revision(next(f for f in cargar_datos() if f["case_id"] == case_id))


@app.get("/api/revision")
def api_revision():
    """Registro completo de revisiones (igual que cargar_registro_db)."""
    registro = cargar_registro_db()
    total = len(cargar_datos())
    revisados = sum(
        1 for v in registro.values() if v[0] is not None and v[1] is not None
    )
    return {
        "registro": registro,
        "total": total,
        "revisados": revisados,
    }


@app.put("/api/revision/{case_id}")
def api_guardar_revision(case_id: str, revision: RevisionIn):
    """Guarda (UPSERT) adc/hbv de un caso. Si se envian base_adc/base_hbv
    (snapshot de la sesion), detecta conflictos: devuelve en 'conflictos' los
    case_id que otra sesion modifico en la BD desde ese snapshot. El ultimo en
    escribir gana."""
    if not _existe_caso(case_id):
        raise HTTPException(status_code=404, detail=f"No existe el case_id '{case_id}'")
    registro = {case_id: [revision.adc, revision.hbv]}
    base = {case_id: [revision.base_adc, revision.base_hbv]}
    conflictos, _ = guardar_casos_db([case_id], registro, base)
    caso = _fila_con_revision(next(f for f in cargar_datos() if f["case_id"] == case_id))
    return {"caso": caso, "conflictos": conflictos}


@app.get("/api/estado")
def api_estado():
    """Ultimo case_id visitado (para reanudar donde se dejo)."""
    return {"ultimo": cargar_estado(ARCHIVO_ESTADO)}


@app.post("/api/estado/{case_id}")
def api_guardar_estado(case_id: str):
    if not _existe_caso(case_id):
        raise HTTPException(status_code=404, detail=f"No existe el case_id '{case_id}'")
    guardar_estado(ARCHIVO_ESTADO, case_id)
    return {"ok": True, "ultimo": case_id}


@app.post("/api/exportar")
def api_exportar():
    """Regenera el CSV + leyenda desde la BD (solo casos completos)."""
    exportar_csv(True)
    return {
        "ok": True,
        "csv": os.path.basename(CSV_SALIDA),
        "leyenda": os.path.basename(TXT_LEYENDA),
    }


@app.delete("/api/revision")
def api_borrar_progreso():
    """Elimina TODO el progreso de revision (base de datos y exportacion)."""
    conn = _conectar()
    try:
        conn.execute("DELETE FROM revisiones")
        conn.commit()
    finally:
        conn.close()
    exportar_csv(True)
    return {"ok": True}


@app.get("/api/exportar/csv")
def api_descargar_csv(solo_revisados: bool = True):
    """Descarga el CSV. Con solo_revisados=false genera la lista completa de
    casos (los no revisados salen como 0), igual que la app original."""
    if solo_revisados:
        if not os.path.exists(CSV_SALIDA):
            exportar_csv(True)
        return FileResponse(CSV_SALIDA, filename="registro_revision.csv",
                            media_type="text/csv")
    registro = cargar_registro_db()
    case_ids = [f["case_id"] for f in cargar_datos()]
    fd, ruta = tempfile.mkstemp(suffix=".csv", prefix="registro_revision_")
    os.close(fd)
    guardar_salida(ruta, ruta + "_leyenda.txt", registro, case_ids, False)
    return FileResponse(ruta, filename="registro_revision.csv",
                        media_type="text/csv")


@app.get("/api/exportar/leyenda")
def api_descargar_leyenda():
    if not os.path.exists(TXT_LEYENDA):
        exportar_csv(True)
    return FileResponse(TXT_LEYENDA, filename="registro_revision_leyenda.txt",
                        media_type="text/plain")


_PLACEHOLDER_HTML = """<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <title>Registro de revision - corregistro</title>
  <style>
    body { font-family: system-ui, sans-serif; margin: 0; padding: 48px;
           background: #111827; color: #e5e7eb; }
    main { max-width: 640px; margin: 0 auto; }
    code { background: #1f2937; padding: 2px 6px; border-radius: 4px; }
    a { color: #60a5fa; }
    ul li { margin: 6px 0; }
  </style>
</head>
<body>
  <main>
    <h1>Registro de revision - corregistro</h1>
    <p>El servidor FastAPI esta funcionando. La interfaz React aun no ha sido
       compilada. Para generar la pagina web:</p>
    <pre>cd frontend &amp;&amp; npm run build</pre>
    <p>y reinicia el servidor, o desarrolla en vivo con</p>
    <pre>cd frontend &amp;&amp; npm run dev</pre>
    <p>La API REST esta disponible en <code>/api</code>; documentacion
       interactiva en <a href="/docs">/docs</a>.</p>
    <h2>Persistencia en el cluster</h2>
    <ul>
      <li>Base de datos: <code>registro_revision.db</code></li>
      <li>Exportacion: <code>registro_revision.csv</code> +
          <code>registro_revision_leyenda.txt</code></li>
      <li>Estado: <code>registro_revision_estado.txt</code></li>
    </ul>
  </main>
</body>
</html>
"""

if os.path.isdir(FRONTEND_DIST):
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
else:
    @app.get("/", response_class=HTMLResponse)
    def index():
        return _PLACEHOLDER_HTML
