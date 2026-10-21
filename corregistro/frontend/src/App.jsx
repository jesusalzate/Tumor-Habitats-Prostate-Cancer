import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from './api.js'
import './App.css'

const OPCIONES = [
  { texto: 'ninguna', valor: 0 },
  { texto: 'identidad', valor: 1 },
  { texto: 'registro', valor: 2 },
  { texto: 'todo', valor: 3 },
]

const COLUMNAS_MOSTRAR = [
  'case_id',
  'protocol_role',
  'split_role',
  'annotation_variant',
  'slices_z',
  'render_ok',
]

function nuevaSesion() {
  return 'ses-' + Math.random().toString(16).slice(2, 8)
}

function App() {
  const [caso, setCaso] = useState(null)
  const [total, setTotal] = useState(0)
  const [registro, setRegistro] = useState({})
  const [guardado, setGuardado] = useState({})
  const [tocados, setTocados] = useState(new Set())
  const [idx, setIdx] = useState(0)
  const [soloRevisados, setSoloRevisados] = useState(true)
  const [mensajes, setMensajes] = useState([])
  const [cargando, setCargando] = useState(true)
  const [errorCarga, setErrorCarga] = useState(null)
  const [revisados, setRevisados] = useState(0)
  const [guardando, setGuardando] = useState(false)
  const [copiado, setCopiado] = useState(false)
  const [jumpInput, setJumpInput] = useState('')
  const [borrando, setBorrando] = useState(false)
  const [modalBorrado, setModalBorrado] = useState(false)
  const [confirmarBorrado, setConfirmarBorrado] = useState(false)
  const [sesion] = useState(nuevaSesion)

  const registroRef = useRef(registro)
  const tocadosRef = useRef(tocados)
  const guardadoRef = useRef(guardado)

  useEffect(() => { registroRef.current = registro }, [registro])
  useEffect(() => { tocadosRef.current = tocados }, [tocados])
  useEffect(() => { guardadoRef.current = guardado }, [guardado])

  const addMensaje = useCallback(({ tipo, texto }) => {
    const id = crypto.randomUUID()
    setMensajes((prev) => [...prev, { id, tipo, texto }])
    setTimeout(() => setMensajes((prev) => prev.filter((m) => m.id !== id)), 10000)
  }, [])

  const quitarMensaje = useCallback((id) => {
    setMensajes((prev) => prev.filter((m) => m.id !== id))
  }, [])

  useEffect(() => {
    let activo = true
    Promise.all([api.cursor(), api.resumen()])
      .then(async ([cur, res]) => {
        if (!activo) return null
        setTotal(cur.total)
        setRevisados(res.revisados)
        const pos = Math.min(cur.pos, cur.total - 1)
        setIdx(pos)
        return api.casoPos(pos)
      })
      .then((casoPos) => {
        if (!activo || !casoPos) return
        setCaso(casoPos)
        const reg = { [casoPos.case_id]: [casoPos.adc, casoPos.hbv] }
        setRegistro(reg)
        setGuardado(JSON.parse(JSON.stringify(reg)))
        setCargando(false)
      })
      .catch((e) => {
        if (activo) {
          setErrorCarga(String(e.message || e))
          setCargando(false)
        }
      })
    return () => { activo = false }
  }, [])

  const guardarTocados = useCallback(async () => {
    const toc = Array.from(tocadosRef.current)
    if (toc.length === 0) return
    const conflictos = []
    for (const cid of toc) {
      const [adc, hbv] = registroRef.current[cid] || [null, null]
      const [bAdc, bHbv] = guardadoRef.current[cid] || [null, null]
      try {
        const res = await api.guardarRevision(cid, { adc, hbv, base_adc: bAdc, base_hbv: bHbv })
        conflictos.push(...res.conflictos)
      } catch (e) {
        addMensaje({ tipo: 'error', texto: `${cid}: ${e.message}` })
      }
    }
    const nuevoGuardado = { ...guardadoRef.current }
    for (const cid of toc) {
      const [adc, hbv] = registroRef.current[cid] || [null, null]
      nuevoGuardado[cid] = [adc, hbv]
    }
    setGuardado(nuevoGuardado)
    setTocados((prev) => new Set([...prev].filter((c) => !toc.includes(c))))
    try {
      const res = await api.resumen()
      setRevisados(res.revisados)
    } catch { /* no crítica */ }
    conflictos.forEach((cid) =>
      addMensaje({
        tipo: 'warning',
        texto: `Otra sesion modifico '${cid}' mientras lo editabas; se guardo tu valor (el ultimo en escribir gana).`,
      }),
    )
  }, [addMensaje])

  useEffect(() => {
    if (tocados.size === 0) return
    const t = setTimeout(() => { guardarTocados() }, 700)
    return () => clearTimeout(t)
  }, [tocados, guardarTocados])

  useEffect(() => {
    if (!caso) return
    api.guardarEstado(caso.case_id).catch(() => {})
  }, [idx, caso])

  const irA = useCallback(async (nuevoIdx) => {
    if (nuevoIdx < 0 || nuevoIdx >= total) return
    await guardarTocados()
    setIdx(nuevoIdx)
    try {
      const nuevoCaso = await api.casoPos(nuevoIdx)
      setCaso(nuevoCaso)
      setRegistro((prev) => ({
        ...prev,
        [nuevoCaso.case_id]: [nuevoCaso.adc, nuevoCaso.hbv],
      }))
    } catch (e) {
      addMensaje({ tipo: 'error', texto: String(e.message || e) })
    }
  }, [total, guardarTocados, addMensaje])

  const saltarACaso = useCallback(async () => {
    const objetivo = jumpInput.trim()
    try {
      const res = await api.buscar(objetivo)
      await irA(res.pos)
    } catch {
      addMensaje({ tipo: 'warning', texto: `No existe el case_id '${objetivo}' en el proyecto.` })
    }
  }, [jumpInput, irA, addMensaje])

  const elegir = useCallback((grupo, valor) => {
    if (!caso) return
    const cid = caso.case_id
    setRegistro((prev) => {
      const actual = prev[cid] ? [...prev[cid]] : [null, null]
      if (grupo === 'adc') actual[0] = valor
      else actual[1] = valor
      const nuevo = { ...prev, [cid]: actual }
      return nuevo
    })
    setTocados((prev) => new Set(prev).add(cid))
  }, [caso])

  const copiarCid = useCallback(async () => {
    if (!caso) return
    try {
      await navigator.clipboard.writeText(caso.case_id)
      setCopiado(true)
      setTimeout(() => setCopiado(false), 1500)
    } catch {
      addMensaje({ tipo: 'error', texto: 'No se pudo copiar' })
    }
  }, [caso, addMensaje])

  const guardarEnServidor = useCallback(async () => {
    setGuardando(true)
    await guardarTocados()
    try {
      const res = await api.exportar()
      addMensaje({ tipo: 'success', texto: `Guardado en el servidor:\n${res.csv}\n${res.leyenda}` })
    } catch (e) {
      addMensaje({ tipo: 'error', texto: String(e.message || e) })
    }
    setGuardando(false)
  }, [guardarTocados, addMensaje])

  const borrarProgreso = useCallback(async () => {
    setBorrando(true)
    try {
      await api.borrarProgreso()
      setRegistro({})
      setGuardado({})
      setTocados(new Set())
      setRevisados(0)
      setModalBorrado(false)
      setConfirmarBorrado(false)
      const casoPos = await api.casoPos(0)
      setCaso(casoPos)
      setIdx(0)
      const reg = { [casoPos.case_id]: [casoPos.adc, casoPos.hbv] }
      setRegistro(reg)
      setGuardado(JSON.parse(JSON.stringify(reg)))
      addMensaje({ tipo: 'success', texto: 'Progreso borrado.' })
    } catch (e) {
      addMensaje({ tipo: 'error', texto: String(e.message || e) })
    }
    setBorrando(false)
  }, [addMensaje])

  if (cargando) {
    return <div className="centro">Cargando casos...</div>
  }

  if (errorCarga) {
    return (
      <div className="centro">
        <h1>No se pudo conectar con el servidor</h1>
        <p className="error">{errorCarga}</p>
        <p>Verifica que el backend FastAPI este corriendo en el puerto 8080.</p>
      </div>
    )
  }

  const cid = caso?.case_id
  const valores = registro[cid] || [null, null]
  const adcActual = valores[0]
  const hbvActual = valores[1]

  return (
    <div className="layout">
      <aside className="sidebar">
        <div className="tarjeta">
          <p className="mono">Sesion: {sesion}</p>
          <p className="nota">
            Varias sesiones pueden editar en paralelo; el ultimo que escribe un caso gana.
          </p>
        </div>

        <div className="tarjeta">
          <label className="toggle">
            <input
              type="checkbox"
              checked={soloRevisados}
              onChange={(e) => setSoloRevisados(e.target.checked)}
            />
            Guardar solo casos revisados
          </label>
        </div>

        <div className="tarjeta">
          <button
            className="btn principal ancho"
            onClick={guardarEnServidor}
            disabled={guardando}
          >
            {guardando ? 'Guardando...' : 'Guardar en el servidor (CSV + leyenda)'}
          </button>
          <div className="fila">
          <a
            className="btn ancho"
            href={`/api/exportar/csv?solo_revisados=${soloRevisados}`}
            download="registro_revision.csv"
          >
            Descargar CSV (copia local)
          </a>
          </div>
          <div className="fila">
            <a
              className="btn ancho"
              href="/api/exportar/leyenda"
              download="registro_revision_leyenda.txt"
            >
              Descargar leyenda (copia local)
            </a>
          </div>
          <button className="btn peligro ancho" onClick={() => setModalBorrado(true)}>
            Borrar progreso
          </button>
        </div>

        <p className="nota">
          Los cambios se guardan por defecto en el servidor: base de datos{' '}
          <code>registro_revision.db</code> y exportacion <code>registro_revision.csv</code> +{' '}
          <code>registro_revision_leyenda.txt</code> (casos completos).
        </p>
      </aside>

      <main className="contenido">
        {mensajes.length > 0 && (
          <div className="mensajes">
            {mensajes.map((m) => (
              <div
                key={m.id}
                className={`mensaje ${m.tipo}`}
                onClick={() => quitarMensaje(m.id)}
              >
                {m.texto.split('\n').map((l, i) => <div key={i}>{l}</div>)}
              </div>
            ))}
          </div>
        )}

        <header>
          <h1>Registro de revision - corregistro</h1>
          <p className="subtitulo">
            Recorre cada case_id y asigna, de forma independiente, una opcion para ADC y otra para
            HBV (ninguna / identidad / registro / todo).
          </p>
        </header>

        <div className="progreso">
          <span className="mono">
            Caso {idx + 1} de {total}
          </span>
          <div className="barra">
            <div className="relleno" style={{ width: `${((idx + 1) / total) * 100}%` }} />
          </div>
          <span className="revisados">Revisados: {revisados}/{total}</span>
        </div>

        <section className="tarjeta caso">
          <div className="campos">
            {COLUMNAS_MOSTRAR.map((campo) => (
              <div className="campo" key={campo}>
                <span className="etiqueta">{campo}:</span>
                <code>{caso?.[campo] ?? ''}</code>
              </div>
            ))}
          </div>
          <div className="fila">
            <span className="mono">case_id actual: {cid}</span>
            <button className="btn" onClick={copiarCid}>
              {copiado ? 'Copiado' : 'Copiar case_id'}
            </button>
          </div>
        </section>

        <div className="grupos">
          <ControlGrupo
            titulo="ADC"
            grupo="adc"
            actual={adcActual}
            onElegir={elegir}
          />
          <ControlGrupo
            titulo="HBV"
            grupo="hbv"
            actual={hbvActual}
            onElegir={elegir}
          />
        </div>

        <section className="tarjeta navegacion">
          <div className="fila">
            <button className="btn" onClick={() => irA(idx - 1)} disabled={idx === 0}>
              &laquo; Anterior
            </button>
            <button
              className="btn"
              onClick={() => irA(idx + 1)}
              disabled={idx === total - 1}
            >
              Siguiente &raquo;
            </button>
            <input
              className="salto"
              placeholder="case_id"
              value={jumpInput}
              onChange={(e) => setJumpInput(e.target.value)}
              onKeyDown={(e) => { if (e.key === 'Enter') saltarACaso() }}
            />
            <button className="btn" onClick={saltarACaso}>Ir</button>
          </div>
        </section>
      </main>

      {modalBorrado && (
        <div className="modal-fondo" onClick={() => setModalBorrado(false)}>
          <div className="modal" onClick={(e) => e.stopPropagation()}>
            <h2>Borrar progreso</h2>
            <p className="advertencia">
              Se eliminara TODO el progreso de revision (base de datos y CSV). Esta accion no se
              puede deshacer.
            </p>
            <label className="toggle">
              <input
                type="checkbox"
                checked={confirmarBorrado}
                onChange={(e) => setConfirmarBorrado(e.target.checked)}
              />
              Entiendo que se borrara todo el progreso.
            </label>
            <div className="fila derecha">
              <button className="btn" onClick={() => setModalBorrado(false)}>
                Cancelar
              </button>
              <button
                className="btn peligro"
                onClick={borrarProgreso}
                disabled={!confirmarBorrado || borrando}
              >
                {borrando ? 'Borrando...' : 'Borrar todo'}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

function ControlGrupo({ titulo, grupo, actual, onElegir }) {
  return (
    <div className="tarjeta grupo">
      <h2>{titulo}</h2>
      <div className="segmentado">
        {OPCIONES.map((op) => {
          const activo = actual === op.valor
          return (
            <button
              key={op.valor}
              className={`segmento ${activo ? 'activo' : ''}`}
              onClick={() => onElegir(grupo, activo ? null : op.valor)}
            >
              {op.texto} ({op.valor})
            </button>
          )
        })}
      </div>
    </div>
  )
}

export default App