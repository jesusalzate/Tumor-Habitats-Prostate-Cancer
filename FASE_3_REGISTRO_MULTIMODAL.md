# Fase 3 — Rejilla común y correspondencia multimodal

**Estado automatizado:** `PASS`  
**Estado global:** `PASS`; revisión técnica ciega completada  
**Fecha:** 23 de julio de 2026  
**Protocolo activo:** `prostate_mri_habitats_phase3_registration_v1_2`

## Alcance

La fase 3 llevó T2W, ADC, HBV y las máscaras a una rejilla común de
`1 × 1 × 3 mm`, usando T2W axial como referencia. Se procesaron únicamente los
casos elegibles de desarrollo y la cohorte técnica externa:

| Cohorte | Casos |
|---|---:|
| PI-CAI desarrollo | 339 |
| Prostate158 externo | 101 |
| PI-CAI test bloqueado | 0 |
| **Total** | **440** |

En PI-CAI se incluyeron 176 delineaciones `legacy_resampled` y 163
delineaciones `pooch25`. No se consultaron ISUP, agresividad, desenlaces ni
resultados de modelos.

En Prostate158 se usó `adc_tumor_reader1` para la lesión y `t2_anatomy_reader1` para la glándula completa. Ambas se remuestrearon físicamente a la rejilla T2W sin optimizar una transformación.

## Estrategia final

La salida de producción usa transformación física identidad y
`resample-to-match` hacia la geometría T2W. Esto conserva las coordenadas físicas
nativas y evita introducir desplazamientos artificiales.

El registro rígido optimizado por información mutua queda desactivado. Aunque
PI-CAI no garantiza que todas las secuencias estén corregistradas, el experimento
v1.1 demostró que una mejora de Mattes MI no garantiza una mejora anatómica. La
igualdad de cabeceras y la cobertura completa tampoco demuestran alineación
anatómica; por eso se mantuvo un QC visual específico.

El registro optimizado solo debería reconsiderarse con una referencia
independiente validada, como landmarks, segmentaciones móviles fiables o una
métrica multimodal con rendimiento anatómico demostrado.

## Resultados técnicos

- 440/440 casos procesados correctamente.
- 440/440 salidas con `size`, `spacing`, `origin` y `direction` idénticos.
- Espaciado común en todos los casos: `1 × 1 × 3 mm`.
- Cobertura multimodal de la lesión: 1,0 en todos los casos.
- Transformación aplicada: identidad en 440/440 casos.
- Movimiento máximo aplicado: `0 mm` y `0 grados`.
- Lesión no vacía en todos los casos; mediana de 449,5 vóxeles en la rejilla
  común, rango 22–23.647.
- 440/440 overlays post-remuestreo generados sin error.
- Cero fallos duros y cero revisiones automáticas pendientes.

El caso `picai__10012__1000012`, que permitió detectar el problema inicial,
queda con identidad en ADC/HBV, geometría común exacta y cobertura 1,0.

## Revisión visual ciega

Se revisaron 50 casos sin desenlaces:

- 35 casos de riesgo identificados durante el experimento rígido v1.1;
- 15 controles deterministas: cinco por cada estrato
  PI-CAI `legacy_resampled`, PI-CAI `pooch25` y Prostate158.

Los 35 casos recuperaron una correspondencia física plausible con identidad y
los 15 controles no mostraron desplazamientos evidentes, pérdida de cobertura ni
discordancia grosera de contornos. Resultado: 50/50 revisiones completadas, sin
pendientes ni segunda lectura técnica.

Esta revisión es un QC técnico, no sustituye una lectura radiológica si se desea
certificar alineación anatómica clínica.

## Correcciones realizadas

La primera implementación inicializaba el registro por centros geométricos y
desplazó ADC/HBV aproximadamente 30,8 mm en el caso 10012. La v1.1 corrigió la
inicialización y añadió comparación contra identidad, pero la ejecución completa
todavía mostró transformaciones anatómicamente incorrectas pese a mejorar MI.

La versión de producción desactiva por ello la optimización rígida. Las
correcciones se realizaron antes de consultar desenlaces o modelos y están
documentadas en
[`REGISTRO_DESVIACIONES_PROTOCOLO.md`](REGISTRO_DESVIACIONES_PROTOCOLO.md).

## Validación y reproducibilidad

- Última ejecución canónica de fases 1–4: Slurm `2495874`, `COMPLETED`.
- Checksum de configuración:
  `0418e1d5637a683b2f6e69d8cae3cb3f5b2313d52b69048b56d379535013b3fd`.
- Hash de métricas:
  `da6d3828be415adf8784c6c9d2baa466492e94c705c6c799f87a0a5cb6d09f77`.
- Hash de flags:
  `24951946cf967c53c6ab18f92b0076141e50f18c6caeca6ddf6f0d7151944db8`.
- Suite completa de fases 1–4: 26/26 pruebas superadas.
- `phase3_validation.json`: `PASS`.

## Artefactos activos

- `phase3_registration/registration_metrics.csv`: métricas agregadas.
- `phase3_registration/registration_qc_flags.csv`: QC automatizado.
- `phase3_registration/phase3_validation.json`: validación final.
- `phase3_registration/blinded_postregistration_review_queue.csv`: decisiones
  visuales.
- `phase3_registration/overlays_post_registration/`: overlays post-remuestreo.
- `phase3_registration/cases/`: imágenes y máscaras en la rejilla común.

La fase 4 consumió estas salidas y terminó con `PASS`. El test PI-CAI continúa bloqueado.
