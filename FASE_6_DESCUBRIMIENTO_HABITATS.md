# Fase 6 — Selección de variables y descubrimiento de hábitats

**Protocolo:** `prostate_mri_habitats_phase6_habitat_discovery_v1`  
**Entrada autoritativa:** paneles voxel-wise validados de fase 5  
**Ajuste:** exclusivamente casos de desarrollo  
**Transferencia:** Prostate158 sin reajustar scaler, PCA ni centroides  
**Uso de desenlaces:** ninguno

## Objetivo

Seleccionar las variables radiómicas locales suficientemente estables, comparar
el Panel A de intensidades con el Panel B radiomic y congelar un modelo global
de hábitats comparable entre pacientes.

Esta fase no genera todavía un mapa por lesión. Conserva los modelos,
transformaciones y centroides necesarios para reconstruir esos mapas en la
fase 7 sin volver a ajustar el clustering.

## Estabilidad de la radiómica

Las 24 variables radiómicas se evaluaron en las 244 lesiones de desarrollo
elegibles para Panel B. Para cada lesión se utilizaron tres máscaras:

1. máscara basal;
2. erosión axial de un vóxel;
3. dilatación axial de un vóxel, limitada al FOV multimodal válido.

Los mapas PyRadiomics se recalcularon para las máscaras perturbadas. La
comparación utilizó los vóxeles del núcleo erosionado, comunes a las tres
condiciones. Para cada característica y condición se calculó la mediana dentro
de la lesión y después el ICC(A,1), de acuerdo absoluto y medida única.

Resultados:

- 24 características evaluadas;
- 11 con `ICC ≥ 0,75`;
- ICC mediano: 0,7218;
- no se filtraron T2W, ADC ni HBV por ICC, porque constituyen el Panel A.

## Selección del Panel B

Después del ICC se aplicaron:

- máximo 1 % de valores inválidos;
- eliminación de variables con IQR ponderado prácticamente nulo;
- correlación de Spearman ponderada con umbral `|rho| > 0,90`;
- conservación obligatoria de las tres intensidades;
- prioridad entre variables radiómicas por mayor ICC.

Las ocho variables retenidas antes de PCA fueron:

1. `t2w_intensity`;
2. `adc_intensity`;
3. `hbv_intensity`;
4. `t2w_original_firstorder_Mean`;
5. `t2w_original_glcm_Contrast`;
6. `hbv_original_glcm_Contrast`;
7. `adc_original_glcm_Contrast`;
8. `t2w_original_firstorder_Entropy`.

Se descartaron por redundancia, pese a superar ICC:

- medias locales ADC y HBV, correlacionadas con sus intensidades;
- complejidad NGTDM T2W, ADC y HBV, correlacionada con contraste;
- GLRLM GrayLevelNonUniformityNormalized T2W, correlacionada con entropía.

La PCA ponderada del Panel B retuvo cinco componentes y el 93,91 % de la
varianza. El Panel A no utilizó PCA.

## Muestreo y ponderación

- máximo 2.000 vóxeles únicos por lesión;
- muestreo sin reemplazo y semilla fija;
- mismo peso total para cada paciente;
- mismo peso para cada lesión dentro del paciente;
- ajuste de imputación, escalado robusto, redundancia y PCA solo en desarrollo.

Los valores no finitos se imputaron mediante la mediana ponderada calculada
únicamente en desarrollo. Prostate158 solo se transformó con esos parámetros
congelados.

## Selección de k

Se ajustó MiniBatch K-means global para `k=2…6`, cinco semillas y 50
inicializaciones. La regla preespecificada utilizó el ranking medio de:

- silhouette;
- Calinski–Harabasz;
- Davies–Bouldin;
- ARI mediano en 200 bootstraps por paciente.

Puertas de aceptación:

- ARI bootstrap mediano ≥ 0,80;
- prevalencia mínima de cada hábitat ≥ 2 % en desarrollo;
- presencia de cada hábitat en al menos 20 % de las lesiones.

### Resultado

| Panel | k seleccionado | ARI bootstrap | Prevalencia mínima | Presencia mínima por lesión | Gates |
|---|---:|---:|---:|---:|---|
| A | 3 | 0,9374 | 0,2028 | 0,9425 | PASS |
| B | 3 | 0,8866 | 0,0495 | 0,6598 | PASS |

Los centroides se ordenaron de manera determinista por ADC ascendente, HBV
descendente y T2W ascendente. `Hábitat 1`, `2` y `3` significan así lo mismo
entre pacientes y cohortes. Todavía no se les atribuye significado biológico.

## Transferencia técnica a Prostate158

Los modelos congelados se aplicaron a Prostate158 sin reajuste:

| Panel | Desarrollo H1/H2/H3 | Prostate158 H1/H2/H3 |
|---|---|---|
| A | 41,34 % / 38,38 % / 20,28 % | 17,64 % / 51,15 % / 31,21 % |
| B | 4,95 % / 85,52 % / 9,54 % | 1,30 % / 80,51 % / 18,19 % |

La baja prevalencia externa de H1 en Panel B, 1,30 %, no invalida la selección:
el gate de 2 % estaba preespecificado para desarrollo. Sí constituye una señal
de desplazamiento técnico que deberá analizarse en fase 7 al reconstruir mapas
y estratificar por cohorte.

## Interpretación prudente

Aunque Panel B pasó las puertas preespecificadas, su ARI mediano entre las cinco
semillas fue 0,635, inferior al 0,864 de Panel A para `k=3`. El criterio
congelado utiliza el bootstrap, no un gate adicional por semillas, por lo que
no se cambió `k` después de observar el resultado. Esta menor concordancia debe
reportarse y estudiarse en los mapas espaciales.

El ICC de esta fase mide la estabilidad de la mediana de cada mapa local por
lesión ante perturbaciones de máscara. No equivale a ICC voxel a voxel.

## Salidas compactas

Directorio:

`artifacts/habitats/prostate_mri_habitats_v1/phase6_habitat_discovery/`

Productos científicos:

- `habitat_models.h5`;
- `feature_selection.csv`;
- `k_selection_metrics.csv`;
- `validation_summary.json`;
- `habitat_discovery_qc.pdf`.

El directorio contiene además `slurm.out` y `slurm.err`, ambos sobrescritos en
cada ejecución. En total son siete archivos y aproximadamente 192 KB.

Job Slurm `2496094`, completado en 7 minutos y 24 segundos, con estado final
`PASS` y validación autoritativa independiente.

Checksum SHA-256 de la configuración:

`4854c08609988de446c19d95958f62d811716aec0f0468d373c39cf775cf6f5c`
