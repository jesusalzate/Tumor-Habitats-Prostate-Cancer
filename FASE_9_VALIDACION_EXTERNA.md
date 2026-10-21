# Fase 9 — Validación externa en TCIA/NCI IDC (test-retest e histología)

**Fecha:** 2026-10-21 · **Modelo:** Panel A congelado, variante v1_3 (`artifacts/habitats/prostate_mri_habitats_v1_3/phase6_habitat_discovery/habitat_models.h5`), sin reajuste · **Datos de resultado clínico usados:** ninguno · **Test reservado de PI-CAI:** no se ha abierto.

**Script:** `scripts/habitats/external_validation_habitats.py`, con los subcomandos `inventory`, `fetch` y `repeatability`.
**Salidas:** `artifacts/habitats/external_validation/`:
- `inventory/`: inventario IDC y viabilidad histológica;
- `qin_repeatability/`: resultados y QC;
- `raw/`: DICOM descargados, 0,86 GB en total.

## Resumen

1. **Repetibilidad (QIN-PROSTATE-Repeatability): ejecutada, pero poco informativa para el núcleo H1.**
   - Muestra: 11 de 15 pacientes tienen lesión contorneada en las dos visitas; 10 pasan el control de calidad de la DWI.
   - El problema: las lesiones de QIN son pequeñas y casi no tienen núcleo H1. La mediana del volumen H1 es de 0,009 mL (≈3 vóxeles) con contorno ADC, y de 0 mL con contorno T2W. En PI-CAI es de 0,35 mL.
   - Lo que sí muestra: el modelo transfiere sin fallar a otro escáner (GE con bobina endorrectal), b=1400. No hace aparecer ni desaparecer H1 de forma espuria entre visitas: los "ceros" son estables.
   - Lo que no puede mostrar: la repetibilidad de un núcleo medible. Los ICC de H1 son 0,59–0,96 según el contorno, con IC95% muy anchos (n=9).
2. **Histología: no es viable con las anotaciones públicas actuales.**
   - Prostate Fused-MRI-Pathology tiene un mapa de cáncer histológico sobre la T2W en 15 pacientes. Solo 1 de esos 15 tiene difusión, así que el Panel A (T2W+ADC+HBV) no se puede aplicar.
   - Ninguna de las dos colecciones da Gleason por región.
   - Prostate-MRI no tiene anotación tumoral documentada y su b máximo es 750.
3. **Próximo paso con más valor:**
   - Pedir a los autores, o reconstruir, los mapas histológicos de los pacientes `aab*` de Fused-MRI-Pathology que sí tienen DWI. Esto requiere el paquete de patología de 76,8 GB, que **no se ha descargado** y necesita tu confirmación.
   - Alternativa: buscar una cohorte test-retest con lesiones mayores o con PI-RADS ≥4.

## 1. Cohortes (IDC v25, consulta REST del 2026-10-21)

| | QIN-PROSTATE-Repeatability | Prostate Fused-MRI-Pathology | PROSTATE-MRI (NCI) |
|---|---|---|---|
| Pacientes | 15 (30 estudios, 2 visitas en < 2 semanas, mismo escáner) | 28 | 26 |
| Escáner | GE Signa HDxt / Discovery MR750w, 3 T, bobina endorrectal | Siemens 3 T | Philips Achieva 3 T, bobina endorrectal |
| T2W axial | 30/30 series (0,27–0,39 mm, 3 mm) | `T2 AXIAL SM FOV` en 23 pacientes; `t2_tse_ax` en 4 | `T2 TSE ax hi` en 26 (0,27 mm, 3 mm) |
| ADC | 30/30 (generado en el escáner, ×10⁻⁶ mm²/s) | 11 pacientes (`ep2d_diff…_ADC`) + 1 DTI | No hay serie ADC; habría que calcularla |
| DWI de b alto | b = 0 y 1400 (cabecera GE 0043,1039; verificado en DICOM) | b = 0 y 1000 (según el nombre de la serie), o DTI de 12 direcciones | b = 0, 188, 375, 563 y 750 (página TCIA) |
| Anotaciones tumorales | DICOM SEG manual: próstata, ZP, "lesión" (sospecha radiológica, sin confirmación histológica) y tejido normal, en T2W y ADC, en ambas visitas. 11 pacientes tienen lesión en las dos visitas. | (a) Contornos de cáncer de un patólogo sobre H&E pseudo-whole-mount (XML+TIFF, 16 pacientes, **76,8 GB**, Aspera). (b) Mapa de cáncer registrado sobre la T2W en `*_HECaP.mha` (15 pacientes, 64 KB). (c) Tabla de correspondencia de cortes RM↔H&E (XLSX). Sin Gleason por región. | 26 imágenes whole-mount JPG (206 MB, Aspera; corte con molde en el plano de la RM). La página TCIA no menciona contornos ni Gleason. No se han descargado ni inspeccionado. |
| Licencia | CC BY 4.0 | CC BY 3.0 | CC BY 3.0 |
| Tamaño | 14,5 GB en total; **0,83 GB sin DCE** (descargado) | 4,6 GB de RM (1,1 GB sin DCE) + 76,8 GB de patología | 3,3 GB de RM (1,1 GB sin DCE) + 0,2 GB de histología |
| Acceso | Público, sin DUA (embargo levantado) | Público; patología vía Aspera | Público (embargo levantado en 2018) |

Citas:
- QIN: Fedorov et al., *Invest Radiol* 2017 y *Sci Data* 2018 (doi:10.7937/K9/TCIA.2018.MR1CKGND).
- Fused-MRI-Pathology: Madabhushi & Feldman 2016 (doi:10.7937/K9/TCIA.2016.TLPMR1AM).
- PROSTATE-MRI: Choyke et al. 2016 (doi:10.7937/K9/TCIA.2016.6046GUDv).

## 2. Repetibilidad test-retest (QIN)

### Método

Cada visita se procesa de forma independiente con la misma réplica de las fases 3 y 4, importando las funciones originales:
- `make_common_reference`, `resample_image`, `resample_label` y `availability_on_common` de la fase 3;
- `n4_correct_t2w` y `robust_clip_and_normalize` de la fase 4.

Pasos:
1. Rejilla común T2W de 1×1×3 mm con transformación de identidad física (ADC y b=1400 → T2W).
2. N4 en T2W con máscara glandular.
3. Recorte a los percentiles 0,5–99,5 y z-score robusto (mediana, 1,4826·MAD) dentro de próstata ∩ máscara multimodal válida.
4. Asignación de todos los vóxeles válidos con `load_models`/`assign_habitats`.
5. Fenotipo de lesión con la misma función `phenotype` de `analyze_contour_robustness.py`.

Otros detalles:
- **Máscara glandular:** segmento "Prostate" del SEG de T2W.
- **Contornos de lesión:** dos fuentes, el SEG de ADC y el SEG de T2W.

Se analizan dos diseños:
- **Contornos independientes:** cada visita con su propio contorno. Mide la variación total: imagen + contorno + reposicionamiento.
- **Contorno fijo:** el contorno del test se aplica en ambas visitas. El retest se lleva a la rejilla del test con registro rígido. Aísla la variación de la imagen y de la asignación.

El registro retest→test es rígido (Euler 3D, información mutua con máscara glandular dilatada), inicializado en los centroides glandulares. Se conserva la transformación optimizada solo si mejora el Dice glandular; si no, se usa la de centroides. Se eligió la de centroides en 10 de 11 pacientes. Dice glandular mediano: 0,89 (rango 0,82–0,92).

**Control de calidad de la DWI.** Es una desviación añadida tras la inspección visual y se aplica antes de mirar la concordancia. En PCAMPMRI-00001 (test), la b=1400 está limitada por el ruido: no se ve anatomía y el ADC glandular mediano es 232 frente a ~1000–1450 en el resto (ver `qin_repeatability/qc/`).
- **Criterio:** ADC glandular mediano ≥ 600 ×10⁻⁶ mm²/s en ambas visitas.
- **Análisis principal:** 10 pacientes con lesión. El análisis con los 11 se da como sensibilidad.

### Características de la cohorte frente a PI-CAI

| | QIN (contorno ADC) | QIN (contorno T2W) | PI-CAI desarrollo | Prostate158 |
|---|---|---|---|---|
| Volumen de lesión, mediana (mL) | 0,37 | 0,37 | 1,09 | 1,13 |
| Volumen H1, mediana (mL) | 0,009 | 0,000 | 0,351 | 0,094 |
| Fracción H1, mediana | 0,05 | 0,00 | 0,38 | 0,06 |
| Lesiones con H1 > 0,05 mL | 36% | 23% | 80% | 56% |
| Fracción en zona periférica (mediana) | 0,51–0,63 | 0,94 | — | — |

Las lesiones de QIN son "sospecha" radiológica, sin histología, y son un tercio del tamaño de las de PI-CAI. La mayoría de sus vóxeles caen en H3 (75–95%). A nivel glandular, las fracciones H1/H2/H3 son casi constantes (0,00–0,02 / 0,44 / 0,55) porque la normalización se hace dentro de la glándula. Por eso no se usan como medida de repetibilidad.

### Resultados principales (n = 9–10 pacientes; ICC(A,1) con IC95% bootstrap por paciente)

ICC log calculado sobre log(volumen + 0,01 mL).

| Contorno · diseño | Volumen H1: ICC | ICC log | wCV | Fracción H1: ICC | Volumen de lesión: ICC log | Fracción H3: ICC |
|---|---|---|---|---|---|---|
| ADC · independiente | 0,59 (−0,37 a 0,91) | 0,40 | 123% | 0,59 (−0,61 a 0,95) | 0,87 (wCV 34%) | 0,10 |
| ADC · contorno fijo | 0,78 (0,24 a 0,96) | 0,78 | 59% | 0,48 (−0,08 a 0,75) | — | 0,80 |
| T2W · independiente | 0,96 (0,57 a 1,00) | 0,96 | 22% | 0,90 (0,57 a 0,96) | 0,97 (wCV 20%) | 0,93 |
| T2W · contorno fijo | 0,87 (0,26 a 0,95) | 0,88 | 38% | 0,72 (0,27 a 0,95) | — | 0,95 |

- Referencia, ADC crudo mediano de la lesión: ICC 0,27–0,56 con desviación estándar intrasujeto de 120–146 ×10⁻⁶ mm²/s. La propia señal de la que depende H1 ya es poco repetible en estas lesiones.
- Los ICC altos con contorno T2W se apoyan en lesiones con H1 = 0 en ambas visitas. Muestran estabilidad del "no núcleo", no precisión de un volumen de núcleo.
- **Concordancia espacial**, mediana, en contorno fijo:
  - acuerdo de vóxeles 0,75 con contorno ADC y 0,87 con T2W;
  - κ 0,23 y 0,18;
  - Dice por hábitat (ADC): H1 0,10, H2 0,24, H3 0,85.
- **Dice de lesión entre visitas** tras el registro: mediana 0,08 con contorno ADC y 0,37 con T2W. Varias lesiones de ~0,2 mL no se solapan. Esto combina el reposicionamiento del balón endorrectal (deformación no rígida), la variación del contorno y el tamaño de la lesión. Por eso el Dice por hábitat con contornos independientes (mediana de H1: 0 con contorno ADC, 0,21 con T2W) no es interpretable.

Comparación con el estudio entre lectores de Prostate158, con el mismo modelo y lesiones mayores: ICC del volumen H1 0,998 (0,98 en log), fracción H1 0,91. Esos valores **no** se reproducen en QIN, pero tampoco se contradicen: la cohorte casi no tiene núcleo que medir.

Tablas completas en `qin_repeatability/`:
- `repeatability_agreement.csv`: todos los descriptores, ambos diseños, conjuntos principal y de sensibilidad;
- `spatial_agreement.csv`: Dice, κ y registro por paciente;
- `visit_phenotypes.csv` y `visit_metadata.csv`: b, ADC glandular, QC y fracciones glandulares;
- `qc/*.png`: superposiciones por paciente.

### Interpretación

- El pipeline congelado se puede aplicar a otro fabricante y protocolo (GE, bobina endorrectal, b=1400 adquirido) sin reajuste, y da mapas coherentes (ver `qc/`).
- Con lesiones de sospecha pequeñas, H1 es casi siempre de 0–3 vóxeles. Su volumen tiene una repetibilidad absoluta de unos ±0,05 mL (coeficiente de repetibilidad 0,03–0,14 mL según el diseño), pero relativa muy pobre (wCV 22–123%).
- **No se puede afirmar** que la reproducibilidad del núcleo vista entre lectores (ICC log 0,98) se sostenga entre adquisiciones. Esa pregunta sigue abierta.
- Que H3 sea más repetible que H1 con contorno fijo concuerda con que H1 está definido por la cola extrema de ADC bajo y HBV alto, la parte más sensible al ruido de la b=1400.

## 3. Histología

Viabilidad comprobada en `inventory/histology_feasibility.json`.

**Prostate Fused-MRI-Pathology**
- Lo que hay: las máscaras `*_HECaP.mha` (cáncer de H&E registrado de forma deformable sobre la `T2 AXIAL SM FOV`; 15 pacientes `aaa*`, 2–6 cortes de 4 mm con cáncer) son justo lo necesario para la pregunta "¿cae H1 dentro del tumor más que H2/H3?".
- El problema: de esos 15 pacientes, **solo aaa0066 tiene difusión**, y es DTI de 12 direcciones sin b=1400. Los 11 pacientes con DWI b0/b1000 son de la serie `aab*`, cuyo cáncer solo está anotado sobre la histología (XML, paquete de 76,8 GB) y no sobre la RM.
- Faltan además una máscara glandular, necesaria para la normalización de la fase 4, y el Gleason por región.
- **Conclusión: no es viable sin un trabajo nuevo de registro RM–histología.**

**PROSTATE-MRI**
- No hay contornos tumorales documentados ni serie ADC, y el b máximo es 750 (lejos del b≥1400 de PI-CAI).
- La histología usa corte con molde, alineada por plano pero no registrada.
- **No es viable** para esta pregunta sin anotar manualmente los 26 casos.

**Gleason por región:** ninguna colección lo publica. La comparación del patrón de Gleason entre H1 y H2/H3 no es posible con estos datos.

## 4. Desviaciones y limitaciones

- **Control de calidad de la DWI** (ADC glandular ≥ 600), añadido tras la inspección visual: excluye 1 paciente (PCAMPMRI-00001) del análisis principal.
- **HBV:** se usa la b=1400 adquirida, no una calculada; en QIN el b alto es el adquirido.
- **Registro rígido entre visitas:** la deformación del balón endorrectal no se modela. Afecta al diseño de contorno fijo y a todos los Dice.
- **Tamaño muestral:** n = 9–10; los IC95% bootstrap son muy anchos.
- **Lesiones sin confirmación histológica:** probablemente incluye lesiones no clínicamente significativas.
- **Fuera del alcance:** no se han tocado scripts, configuraciones ni artefactos existentes. La ejecución fue en el nodo de login (unos 2 minutos, 2 procesos), porque la cuota de CPU de gpuceib estaba ocupada por otros trabajos del usuario.

## 5. Próximos pasos

1. **Histología, la opción con más valor:**
   - Descargar el paquete de patología de Fused-MRI-Pathology (76,8 GB, Aspera; 230 archivos). Confirmado por el usuario el 2026-10-21. Queda preparado `scripts/habitats/external_validation_fetch_faspex.py`, que obtiene el token del enlace público y comprueba la cuota del grupo (≥120 GB libres; corta a 90 GB). Necesita el `ascp` de IBM Aspera Connect, que tiene que lanzar el usuario: no hay pasarela HTTP.
   - Con la tabla de correspondencia y los XML de cáncer, construir mapas de cáncer sobre la T2W de los 11 pacientes `aab*` que tienen DWI b1000.
   - Alternativa: escribir a los autores (Madabhushi/Feldman) pidiendo las máscaras HECaP de los `aab*`.
   - Se necesitaría además una máscara glandular (manual o nnU-Net) y aceptar b=1000 como desviación documentada.
2. **Repetibilidad con núcleo medible:** buscar datos test-retest con lesiones PI-RADS ≥4 o mayores. Opciones: los datos completos del grupo QIN (Fennessy/Fedorov), con PI-RADS y Gleason de biopsia anunciados en TCIA como "pendientes de IRB", o cohortes multiparamétricas de doble adquisición. Mientras tanto, se puede usar QIN como prueba de ruido de la asignación vóxel a vóxel en tejido normal de la ZP: el segmento "Normal" está en ambas visitas.
3. **Mejoras técnicas:** registro deformable de las máscaras glandulares entre visitas para el diseño de contorno fijo, y repetir con un umbral mínimo de vóxeles H1 en el test.
4. **PROSTATE-MRI:** solo merece la pena si se dispone de anotación manual de los whole-mount. El b máximo de 750 exige recalcular el HBV y documentarlo como desviación.

## Reproducción

```bash
module load Python/3.11.5-GCCcore-11.2.0
source /projects/ceib/python_enviroments/radiomics_venv/bin/activate
python scripts/habitats/external_validation_habitats.py inventory
python scripts/habitats/external_validation_habitats.py fetch --collection qin_prostate_repeatability --exclude-regex DCE
python scripts/habitats/external_validation_habitats.py repeatability --workers 2
```
