# Fase 8 — Validación clínica en desarrollo

**Protocolo:** `prostate_mri_habitats_phase8_clinical_validation_v1`  
**Fecha:** 19 de octubre de 2026  
**Ejecución canónica:** Slurm `2539176`, `COMPLETED` en 34 min 38 s  
**Alcance:** 339 casos PI-CAI de desarrollo, validación cruzada con los 5 folds congelados  
**Test bloqueado:** no procesado (`locked_test_processed: false`)

## 1. Verificación previa de etiquetas

La copia local de `picai_labels` (`/projects/ceib/data_picai/data/labels`) apunta a
un fork con HEAD `c410c75` (2024-09-19), pero su contenido ya incorpora las
actualizaciones del repositorio oficial `DIAGNijmegen/picai_labels` hasta
`ce4a472` (2026-07-13): 10.307 archivos comparados por hash, idénticos salvo
`README.md`. Eso incluye las 205 máscaras Pooch25, las 31 patologías negativas
añadidas y la columna `lesion_PIRADS`. `case_ISUP`, PSA, PSAD, volumen y edad del
manifiesto coinciden exactamente con el marksheet actual en los 425 casos
primarios.

## 2. Diseño

- **Lesión índice:** la de mayor volumen en la rejilla común, regla ciega al desenlace.
- **Conjunto primario (`panel_b_set`):** 235 casos con lesión índice elegible
  para Panel B (118 ISUP 2, 117 ISUP ≥3).
- **Conjunto secundario (`panel_a_set`):** 339 casos (186 ISUP 2, 153 ISUP ≥3).
- **Endpoint primario:** ISUP ≥3 frente a ISUP 2; secundario ISUP ≥4.
- **Modelos:** elastic net (primario) y random forest (secundario), con
  imputación, escalado e hiperparámetros ajustados dentro del fold mediante CV
  interna de 5 folds.
- **Métricas:** AUC agrupada fuera de fold, IC95% por bootstrap de pacientes
  (2.000 réplicas) y diferencias pareadas.

Las decisiones no fijadas por el protocolo v1, la radiómica de lesión completa y
los comparadores exploratorios con PI-RADS están en DEV-2026-10-19-05.

## 3. Resultado primario

| Conjunto primario, ISUP ≥3, elastic net | AUC | IC95% |
|---|---:|---|
| Clínica (edad, PSA, PSAD, volumen) | 0,542 | 0,470–0,615 |
| Radiómica de lesión completa | 0,530 | 0,458–0,605 |
| Hábitats Panel A | 0,499 | 0,425–0,576 |
| Hábitats Panel B | 0,492 | 0,416–0,563 |
| Clínica + hábitats Panel B | 0,520 | 0,447–0,595 |
| Clínica + PI-RADS (exploratorio) | 0,560 | 0,488–0,634 |

**Comparación primaria, Panel B frente a lesión completa:** ΔAUC −0,038
(IC95% −0,126 a 0,045); Δ media por fold −0,057. **No supera la puerta de
desarrollo (+0,03).** Según el protocolo, no está justificado abrir el test con
esta comparación como hipótesis confirmatoria.

Random forest no cambia la conclusión: Panel B 0,531, lesión completa 0,544 y
clínica 0,577.

## 4. Resultados secundarios y exploratorios

Conjunto completo, 339 casos:

| Modelo | ISUP ≥3 | ISUP ≥4 |
|---|---:|---:|
| Clínica | 0,605 (0,545–0,666) | 0,607 (0,528–0,683) |
| Radiómica de lesión completa | 0,564 (0,503–0,628) | 0,589 (0,514–0,668) |
| Hábitats Panel A | 0,576 (0,517–0,636) | 0,612 (0,538–0,686) |
| Clínica + hábitats Panel A | 0,581 (0,521–0,642) | 0,630 (0,550–0,710) |
| Clínica + PI-RADS | 0,613 (0,555–0,674) | 0,643 (0,567–0,720) |

Ninguna diferencia pareada frente a la clínica o a la lesión completa excluye el
cero. Para ISUP ≥4, clínica + Panel A frente a lesión completa da ΔAUC +0,040
(−0,034 a 0,116) con elastic net y +0,042 (−0,017 a 0,097) con random forest.

Asociaciones univariantes de la lesión índice (Mann–Whitney, FDR BH):

- La **incertidumbre media de asignación del Panel A** es menor en ISUP ≥3
  (0,676 frente a 0,698; AUC 0,407; q = 0,040). Es la única asociación que
  sobrevive a FDR: las lesiones agresivas son más homogéneas en el espacio de
  intensidades.
- La entropía de Shannon del Panel A también es menor en ISUP ≥3 (p = 0,028;
  q = 0,17).
- La fracción H1 del Panel A (ADC bajo/HBV alto) es mayor en ISUP ≥3 (0,459
  frente a 0,377; p = 0,14). Con máscaras legacy, que tienen ISUP por lesión,
  su AUC univariante es 0,60; con Pooch25 es 0,51.
- Los descriptores del Panel B no muestran asociación: H2 domina el ~90% de la
  lesión en ambos grupos.

## 5. Interpretación

1. Discriminar ISUP 2 de ISUP ≥3 **dentro de lesiones csPCa ya delineadas** es
   difícil: las mejores AUC están en torno a 0,60–0,64 y las variables más
   informativas son PSA, PI-RADS y proxies de volumen.
2. Los hábitats Panel B no aportan sobre la radiómica de lesión completa. El
   Panel A rinde igual o algo mejor que la lesión completa, sin significación.
3. La señal más interpretable es la menor heterogeneidad (entropía e
   incertidumbre) en las lesiones agresivas. Es exploratoria y debe confirmarse.
4. Hay heterogeneidad por anotación: la prevalencia de ISUP ≥3 es 39% en legacy
   y 52% en Pooch25, y Pooch25 solo tiene ISUP por caso.
5. `lesion_intensity_median` colapsa a un modelo con solo intercepto en varios
   folds (sensibilidad 0, especificidad 1). Su AUC < 0,5 es un artefacto de
   regularización, no una señal inversa.

## 6. Limitaciones

- La rejilla con identidad de la fase 3 v1.2 todavía no incorpora la revisión
  visual de agosto, que rechazó la identidad en ADC o HBV en 73/419 casos. Una
  correspondencia multimodal deficiente reduce precisamente la señal vóxel a
  vóxel de los hábitats. **Hay que repetir las fases 5–8 tras integrarla.**
- PI-RADS y centro se añadieron tras congelar el protocolo; son exploratorios.
- El umbral de Youden se calcula sobre las predicciones agrupadas fuera de fold,
  así que sensibilidad y especificidad son optimistas.

## 7. Artefactos

Directorio `artifacts/habitats/prostate_mri_habitats_v1/phase8_clinical_validation/`:

- `whole_lesion_radiomics.csv`: 339 lesiones × 293 variables;
- `case_feature_table.csv`: tabla de modelado por caso;
- `out_of_fold_predictions.csv`, `model_metrics.csv`, `fold_metrics.csv`;
- `paired_comparisons.csv`, `strata_metrics.csv`, `univariate_associations.csv`;
- `clinical_validation_report.pdf` y `roc_primary.png`;
- `validation_summary.json`.

```text
config SHA256       83ffa02098d2aafd2fc96e65b1c20f3ecaf62b2ee4eb658ba69ead53dc6623b7
phase7 descriptors  778067b6e1ad62f50c626ade49578f401c4c9e081c3af63ce531794ab76e0bdc
marksheet           23eab23790886258440b4af2842733332003f2c59f0a007b1e7b6b44572cf0ae
```

## 8. Reproducción

```bash
sbatch scripts/slurm/11_evaluate_phase8_clinical_models.sh
```

El límite de QOS de la partición `gpuceib` admite como máximo 8 CPUs por job.
