# Fase 8b — Modelos focalizados con corregistro limpio

**Protocolo:** `prostate_mri_habitats_phase8b_focused_models_v1` (exploratorio)  
**Fecha:** 20 de octubre de 2026  
**Hábitats:** variante `prostate_mri_habitats_v1_3` (fase 6 sin los casos con corregistro rechazado)  
**Casos:** 287 PI-CAI de desarrollo (339 − 52 rechazados), 131 ISUP ≥3  
**Test bloqueado:** no procesado

## 1. Pregunta

Con el corregistro limpio y pocas variables preespecificadas, ¿la composición
de hábitats o el ADC relativo añaden discriminación de ISUP ≥3 sobre
clínica + PI-RADS?

## 2. Cambios respecto a la fase 8 v1

| Aspecto | Fase 8 v1 | Fase 8b |
|---|---|---|
| Casos | 339 | 287, sin los 52 con identidad rechazada |
| Hábitats | ajustados con todos | reajustados sin los casos rechazados |
| Variables de hábitat | 57–72 | 3: fracción H1, fracción H3 y entropía |
| ADC | z-score intraprostático | **ADC relativo** sobre ADC sin normalizar: lesión/glándula restante (mediana y p10) |
| Modelo | elastic net con búsqueda anidada | logística L2, C = 1, sin ajuste |
| Robustez | 5 folds del protocolo | además, 20 repeticiones de CV agrupada |

## 3. Hábitats v1_3

- Panel A: k = 3, prevalencias 40/38/22%, ARI bootstrap 0,922. Los centroides
  son prácticamente iguales a los de v1, así que los hábitats de intensidad
  son robustos a los casos mal corregistrados.
- Panel B: k pasa de 3 a 2 (87/13%). El Panel B es sensible a la cohorte de
  ajuste, lo que confirma su menor estabilidad.

## 4. Resultados (ISUP ≥3, 5 folds del protocolo)

| Modelo | AUC | IC95% |
|---|---:|---|
| M0 clínica | 0,584 | 0,519–0,648 |
| M1 clínica + PI-RADS | **0,605** | 0,538–0,669 |
| M2 M1 + ADC relativo | 0,600 | 0,534–0,666 |
| M3 M1 + hábitats | 0,580 | 0,512–0,645 |
| M4 M2 + hábitats | 0,583 | 0,516–0,648 |
| M5 solo hábitats | 0,532 | 0,463–0,597 |
| M6 solo ADC relativo | 0,526 | 0,456–0,595 |

Diferencias en CV repetida (media de ΔAUC; fracción de repeticiones con ΔAUC > 0):

| Contraste | ISUP ≥3 | ISUP ≥4 |
|---|---|---|
| M1 − M0 (PI-RADS) | +0,029 (100%) | +0,023 (95%) |
| M2 − M1 (ADC relativo) | −0,006 (10%) | −0,029 (0%) |
| M3 − M1 (hábitats) | −0,006 (20%) | −0,011 (20%) |
| M4 − M2 (hábitats sobre ADC) | −0,008 (30%) | −0,003 (45%) |

**Decisión preespecificada: `no_incremental_value`.** Ni los hábitats ni el
ADC relativo añaden información a clínica + PI-RADS en esta tarea.

## 5. Lectura

1. **El techo es la tarea, no el método.** Ni siquiera el ADC relativo, el
   biomarcador de grado mejor validado, discrimina ISUP 2 de ≥3 en estas
   lesiones (AUC univariante 0,56). Las variables más útiles son PSAD (0,62),
   PI-RADS (0,61) y el volumen de la lesión (0,58).
2. **La heterogeneidad de hábitats rinde como el ADC.** Incertidumbre media
   (AUC univariante invertida 0,58), entropía (0,56) y ADC relativo (0,56) son
   comparables, pero ninguna añade información a clínica + PI-RADS.
3. Las pendientes de calibración (0,35–0,50) indican señal débil y
   sobreajuste incluso con 6–10 predictores.
4. Explicaciones plausibles: ISUP de biopsia (infragradación), ISUP por caso en
   Pooch25, una sola lesión índice, y una pregunta (2 frente a ≥3 dentro de
   csPCa) más difícil que la detección de csPCa.

## 6. Mapas visuales

Directorio `artifacts/habitats/prostate_mri_habitats_v1_3/habitat_overlays/`:

- `habitat_overlays_representative.png`: 3 lesiones por grupo ISUP (2, 3,
  4–5). Son las más próximas a la mediana de fracción H1 de su grupo, con
  volumen ≥ 0,5 ml, así que muestran casos típicos, no extremos.
- `habitat_overlays_gallery.pdf`: los 287 casos limpios ordenados por ISUP.

Cada fila muestra T2W, ADC y HBV con el contorno de la lesión, los hábitats
de los Paneles A y B sobre T2W, y la incertidumbre de asignación del Panel A.
Las imágenes son las de la rejilla común de la fase 3, sin z-score.

## 7. Artefactos

`artifacts/habitats/prostate_mri_habitats_v1_3/phase8b_focused_models/`:
`case_table.csv`, `model_metrics.csv`, `paired_comparisons.csv`,
`repeated_cv_deltas.csv`, `repeated_cv_summary.csv`, `strata_metrics.csv`,
`standardized_coefficients.csv`, `focused_models.png`,
`descriptors_by_isup.png`, `validation_summary.json`.

## 8. Reproducción

```bash
python scripts/habitats/evaluate_phase8b_focused_models.py --overwrite
python scripts/habitats/render_habitat_overlays.py \
  --case-table artifacts/habitats/prostate_mri_habitats_v1_3/phase8b_focused_models/case_table.csv \
  --output-dir artifacts/habitats/prostate_mri_habitats_v1_3/habitat_overlays --gallery
```

## 9. Correspondencia máscara–DWI (QC sin desenlaces)

`scripts/habitats/measure_lesion_dwi_offset.py` desplaza rígidamente la
máscara (±10 mm en el plano, ±1 corte) y busca el desplazamiento que maximiza
el contraste lesión–anillo en ADC (más bajo dentro) y HBV (más alto dentro),
en unidades de dispersión robusta de la glándula. No usa ISUP. Salidas en
`artifacts/habitats/prostate_mri_habitats_v1/lesion_dwi_offset/`.

Validación frente a la revisión visual (404 casos revisados, 68 rechazados):

- El desplazamiento óptimo predice mal el rechazo visual (AUC 0,60) y ADC y
  HBV discrepan a menudo (mediana 9 mm entre los marcados). El máximo tiende a
  perseguir la subzona más oscura de la lesión, así que **no es una medida
  fiable de desalineamiento**.
- El **contraste sin desplazar** sí se asocia con el rechazo visual (AUC 0,73).
  Con un contraste conjunto < 1,5 se marcan 84/440 casos (precisión 0,44 y
  sensibilidad 0,49 frente a la revisión visual).

| Anotación | Desplazamiento consistente ADC=HBV ≥3 mm | Baja correspondencia (contraste < 1,5) | Rechazo visual |
|---|---:|---:|---:|
| PI-CAI legacy (176) | 5 | 16 | 21 |
| PI-CAI Pooch25 (163) | 16 | 41 | 31 |
| Prostate158 (101) | 0 | 27 | 21 |

Entre los 287 casos de desarrollo que pasaron la revisión visual, 32 tienen
baja correspondencia y 13 un desplazamiento consistente.

## 10. Análisis de sensibilidad por calidad de máscara

Configuraciones congeladas antes de ejecutar:
`phase8b_sensitivity_high_quality_v1.yaml` y `phase8b_sensitivity_legacy_v1.yaml`.
Los filtros solo usan imagen: contraste DWI de la máscara ≥ 1,5, sin
desplazamiento consistente ADC=HBV y lesión ≥ 64 vóxeles.

| ISUP ≥3, AUC (IC95%) | Principal (287) | Alta calidad (226), ajustado por anotación | Solo legacy (134) |
|---|---|---|---|
| M0 clínica | 0,58 (0,52–0,65) | 0,59 (0,51–0,66) | 0,45 (0,35–0,56) |
| M1 + PI-RADS | 0,61 (0,54–0,67) | 0,61 (0,53–0,68) | 0,56 (0,46–0,66) |
| M2 + ADC relativo | 0,60 | 0,61 | 0,58 |
| M3 + hábitats | 0,58 | 0,59 | 0,58 |
| M5 solo hábitats | 0,53 | 0,55 | 0,56 |
| M6 solo ADC relativo | 0,53 | 0,59 | 0,58 |

ΔAUC media en CV repetida [porcentaje de repeticiones > 0]:

| Contraste | Principal | Alta calidad | Legacy |
|---|---|---|---|
| M2 − M1 (ADC relativo) | −0,006 [10%] | −0,004 [40%] | +0,015 [90%] |
| M3 − M1 (hábitats) | −0,006 [20%] | −0,023 [0%] | +0,001 [60%] |
| M4 − M2 (hábitats sobre ADC) | −0,008 [30%] | −0,023 [0%] | −0,015 [15%] |

**Decisión en los tres análisis: `no_incremental_value`.**

AUC univariante (ISUP ≥3; < 0,5 indica valores más bajos en ISUP ≥3):

| Variable | Principal | Alta calidad | Legacy |
|---|---:|---:|---:|
| Fracción H1 | 0,53 | 0,52 | **0,62** |
| Entropía | 0,44 | 0,41 | 0,41 |
| Incertidumbre | 0,42 | 0,42 | 0,41 |
| ADC relativo (mediana) | 0,44 | 0,43 | **0,39** |
| PI-RADS | 0,61 | 0,59 | 0,62 |
| PSAD | 0,62 | 0,61 | 0,57 |

Lectura: con anotaciones legacy (ISUP por lesión), las señales de imagen se
refuerzan. Fracción H1, ADC relativo y PI-RADS alcanzan ~0,62, lo que sugiere
que el ruido de máscara y etiqueta de Pooch25 diluye la señal. Aun así, los
hábitats no añaden información a PI-RADS ni al ADC relativo: son variables
correlacionadas que reflejan la misma restricción de la difusión. En legacy,
ISUP ≥4 tiene solo 21 eventos y no es interpretable.
