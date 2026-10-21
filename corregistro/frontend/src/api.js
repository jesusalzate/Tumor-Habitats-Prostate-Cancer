const BASE = '/api'

async function json(res) {
  if (!res.ok) {
    let detail = `Error ${res.status}`
    try {
      detail = (await res.json()).detail || detail
    } catch {
      /* cuerpo no JSON */
    }
    throw new Error(detail)
  }
  return res.json()
}

export const api = {
  config: () => fetch(`${BASE}/config`).then(json),
  cursor: () => fetch(`${BASE}/casos/cursor`).then(json),
  casoPos: (pos) => fetch(`${BASE}/casos/pos/${encodeURIComponent(pos)}`).then(json),
  buscar: (cid) => fetch(`${BASE}/casos/buscar/${encodeURIComponent(cid)}`).then(json),
  resumen: () => fetch(`${BASE}/casos/resumen`).then(json),
  revision: () => fetch(`${BASE}/revision`).then(json),
  guardarRevision: (cid, body) =>
    fetch(`${BASE}/revision/${encodeURIComponent(cid)}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }).then(json),
  estado: () => fetch(`${BASE}/estado`).then(json),
  guardarEstado: (cid) =>
    fetch(`${BASE}/estado/${encodeURIComponent(cid)}`, { method: 'POST' }).then(json),
  exportar: () => fetch(`${BASE}/exportar`, { method: 'POST' }).then(json),
  borrarProgreso: () => fetch(`${BASE}/revision`, { method: 'DELETE' }).then(json),
}
