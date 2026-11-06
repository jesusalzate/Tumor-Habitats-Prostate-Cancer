# Plan: hábitats con radiómica más allá de las intensidades

**Fecha:** 21 de octubre de 2026  
**Referencia:** hábitats de intensidad del Panel A, variante `prostate_mri_habitats_v1_3`  
**Regla principal:** la variante ganadora se elige solo con criterios técnicos. La
evaluación clínica se hace una sola vez al final, con un protocolo congelado. El
test reservado de PI-CAI no se abre.

## Por qué falló el Panel B

- Ventana de 5×5 vóxeles (25 vóxeles): texturas ruidosas; solo 11 de 24 mapas
  pasaron ICC ≥ 0,75.
- Tras la selección quedaron sobre todo intensidad media y contraste local, muy
  correlacionados con las intensidades del Panel A.
- Un hábitat dominante (87% de los vóxeles) y un número de hábitats inestable
  (k pasó de 3 a 2 al excluir los casos mal registrados).
- La estabilidad se midió con la mediana por lesión, no vóxel a vóxel.

## Fase 1 — Representaciones candidatas

| Variante | Contenido | Estado |
|---|---|---|
| **R1 Multiescala** | Intensidad de T2W, ADC y HBV tras filtros LoG (σ = 1, 2 y 3 mm en el plano) y magnitud del gradiente a σ = 1 y 2 mm | En curso |
| **R2 Estadísticos locales** | Percentiles 10 y 90, rango intercuartílico y desviación estándar robusta de ADC y HBV (y T2W como control), en ventanas 2D de 7×7 y 9×9 | En curso |
| R3 Textura con ventana mayor | GLCM, GLSZM y GLDM en 7×7 y 9×9 o 2,5D | Pendiente |
| R4 Supervóxeles | SLIC en la lesión (20–50 vóxeles por supervóxel) y radiómica por supervóxel | Pendiente |
| R5 Aprendida | Autoencoder sobre parches (exploratorio) | Solo si R1–R4 no aportan |

R1 y R2 se calculan sobre la imagen completa y normalizada (fase 4), no dentro de la
máscara. Por eso un vóxel tiene el mismo valor sea cual sea el contorno, y su
estabilidad frente al contorno es trivial. Lo que importa es la estabilidad
test-retest y la redundancia con las intensidades.

## Fase 2 — Filtros de estabilidad e información nueva (vóxel a vóxel)

Para cada variable, antes de cualquier clustering:

1. **Test-retest (QIN-PROSTATE-Repeatability).** ICC(A,1) vóxel a vóxel entre visitas,
   dentro de la glándula y de la zona periférica, tras el registro rígido de la
   visita 2 a la 1 (reutilizando `process_visit` y `register_retest` de
   `external_validation_habitats.py`). Umbral: ICC ≥ 0,75.
2. **Redundancia con las intensidades.** |ρ de Spearman| máxima frente a T2W, ADC y
   HBV en los vóxeles de las lesiones de desarrollo. Se descarta la variable si
   supera 0,8.
3. **Transferencia de escáner.** Diferencia de distribución entre PI-CAI y
   Prostate158 en vóxeles de lesión (diferencia de medianas en unidades de
   IQR), solo informativa.
4. **Completitud.** ≥ 99% de valores finitos en vóxeles de lesión.

Puerta: una variante pasa a la fase 3 si al menos 3 variables superan los filtros 1, 2 y 4.

## Fase 3 — Clustering que respete las intensidades

- **Pesos por bloque:** intensidades y radiómica con el mismo peso total (PCA por
  bloque, componentes escalados para que cada bloque aporte la misma varianza).
- **Arquitecturas:**
  - plana: k-means o GMM sobre ambos bloques, k = 2–6;
  - jerárquica: los tres hábitats del Panel A subdivididos con la radiómica (por
    ejemplo, núcleo H1 homogéneo o heterogéneo).
- Ajuste solo con casos de desarrollo con registro limpio; aplicación sin reajuste
  a Prostate158.

## Fase 4 — Comparación técnica frente al Panel A (criterios fijados de antemano)

| Criterio | Umbral |
|---|---|
| ARI bootstrap mediano | ≥ 0,80 |
| ARI entre semillas | ≥ 0,80 |
| Hábitat dominante | ≤ 70% de los vóxeles |
| Reproducibilidad del descriptor principal entre lectores (Prostate158) | ICC ≥ 0,80 |
| Transferencia a Prostate158 | todos los hábitats presentes |
| Información nueva frente al Panel A | información mutua normalizada < 0,7 para al menos un hábitat |

Se eligen como máximo dos variantes ganadoras.

## Fase 5 — Evaluación clínica única

Cohortes con grado por lesión y alta calidad (134) y principal (287), estratificadas
por zona. Endpoints ISUP ≥3 e ISUP ≥4. Contrastes: ganadora frente al Panel A, y
ganadora sobre clínica + PI-RADS. Modelos pequeños preespecificados y CV repetida.

## Interfaz común de salida (R1, R2 y siguientes)

Cada variante escribe en `artifacts/habitats/radiomics_v2/<variante>/`:

- `features.h5`
  - atributos raíz: `variant`, `feature_names_json`, `source_phase4`, `complete=True`;
  - `cases/<case_id>/lesions/<lesion_id>/features`: matriz float32 (N × F), con las
    filas en el mismo orden que `index_zyx` del contenedor de la fase 5
    (`artifacts/habitats/prostate_mri_habitats_v1/phase5_feature_panels/feature_panels.h5`);
  - cohortes: desarrollo y Prostate158, nunca el test reservado.
- `feature_stability.csv`: una fila por variable, con `feature`, `finite_fraction`,
  `icc_test_retest_gland`, `icc_test_retest_pz`, `max_abs_spearman_vs_intensity`,
  `prostate158_shift_iqr`, `passes_filters`.
- `REPORT.md`: método, tiempos de cálculo, tabla de estabilidad y conclusión
  (¿pasa la puerta de la fase 2?).

Scripts: `scripts/habitats/radiomics_v2_<variante>.py`, con parámetros en
`configs/habitats/radiomics_v2_<variante>.yaml`.

## Calendario

| Semana | Trabajo |
|---|---|
| 1 | R1 y R2: extracción y filtros de estabilidad; marco de clustering por bloques |
| 2 | R3 y R4 |
| 3 | Clustering plano, jerárquico y GMM sobre las variantes que pasen la puerta |
| 4 | Comparación técnica y elección de ganadoras |
| 5 | Evaluación clínica única y documentación |

## Resultados (21 de octubre de 2026)

### Fase 2 — Filtros de estabilidad

| Variante | Variables | Pasan los filtros | Motivo principal de fallo |
|---|---:|---:|---|
| R1 Multiescala (LoG, gradiente) | 15 | **0** | ICC test-retest bajo: 0,18–0,72; crece con σ (σ = 1 mm es casi ruido) |
| R2 Estadísticos locales | 24 | **9** | Pasan solo los percentiles 10 y 90 (intensidad regional). Rango intercuartílico y desviación robusta fallan (ICC 0,43–0,74) |

Referencia: las propias intensidades del Panel A tienen un ICC vóxel a vóxel de
0,71–0,72 en QIN, por debajo de 0,75. El límite lo pone el registro entre visitas,
que en la mayoría de pacientes es solo una traslación. Los percentiles de R2 (ICC
0,78–0,82) superan a la intensidad del vóxel porque promedian la vecindad. La puerta
preespecificada no se ha cambiado.

**Lectura:** con bpMRI rutinaria y este nivel de alineación entre visitas, la
heterogeneidad vóxel a vóxel (bordes, dispersión local) no es repetible. Lo
repetible es la **intensidad regional** (percentiles en ventanas de 7–9 mm).

### Fase 3 — Clustering por bloques (desarrollo con registro limpio)

Para que la radiómica no forme hábitats artefactuales, cada variable se winsoriza
entre los percentiles 1 y 99 de desarrollo antes de la PCA por bloque. Sin este
paso, los valores extremos producían "hábitats" del 0,3% de los vóxeles.

| Variante | Mejor solución | ARI bootstrap | ARI semillas | Hábitat mayor | NMI frente al Panel A |
|---|---|---:|---:|---:|---:|
| Panel A (referencia) | k-means, k = 3 | 0,92 | 0,80 | 40% | 1 |
| Panel B original, winsorizado (línea base) | k-means, k = 3 | 0,87 | 0,98 | 46% | 0,59 |
| **R2 (9 percentiles)** | **k-means, k = 3** | **0,92** | **0,99** | **37%** | **0,46** |
| R2 jerárquico (Panel A × 2) | 6 subhábitats | — | 0,995 | 25% | 0,76 (por diseño) |

R2 iguala al Panel A en estabilidad bootstrap, mejora la estabilidad entre semillas,
reparte mejor los vóxeles y produce una partición solo en parte coincidente con el
Panel A. Por eso pasa a la fase 4. R1 queda descartada.

Salidas: `artifacts/habitats/radiomics_v2/{r1_multiscale,r2_local_stats,panel_b_baseline}/`.

### Próximos pasos

1. **Fase 4 para R2:** reproducibilidad entre lectores del descriptor principal en
   Prostate158, transferencia, perfil de imagen de cada hábitat y relación con la
   arquitectura núcleo–borde del Panel A.
2. **R4 Supervóxeles** pasa a ser la prioridad para la heterogeneidad: la dispersión
   vóxel a vóxel no es repetible, pero agregada por supervóxel podría serlo.
3. **R3 (textura en ventanas mayores)** baja de prioridad: R2 muestra que incluso la
   dispersión local simple falla el test-retest.
4. La evaluación clínica (fase 5) sigue reservada para las ganadoras de la fase 4.
