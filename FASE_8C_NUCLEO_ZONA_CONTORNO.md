# Fase 8c — Robustez del contorno, zona y núcleo H1

**Fecha:** 21 de octubre de 2026  
**Hábitats:** variante `prostate_mri_habitats_v1_3` (modelo del Panel A congelado)  
**Estado:** exploratorio; el test reservado sigue sin abrir

Esta fase ejecuta los tres primeros pasos del plan surgido de la revisión
bibliográfica: robustez frente al lector y a la secuencia del contorno, papel de
la zona prostática, y un descriptor simple del núcleo H1 con ISUP ≥4 como
endpoint primario.

## 1. Robustez frente al contorno (Prostate158, sin desenlaces)

El hábitat de cada vóxel depende solo de su señal, así que el contorno solo
decide qué vóxeles forman la lesión. Comparamos el fenotipo de la lesión entre
contornos de dos lectores sobre ADC (86 casos) y entre contornos del lector 1
sobre ADC y sobre T2W (101 casos).

| Descriptor | ICC entre lectores (ADC) | ICC ADC frente a T2W |
|---|---:|---:|
| Volumen de la lesión (log) | 0,89 | 0,92 |
| **Volumen del núcleo H1 (log)** | **0,98** | 0,92 |
| Fracción H1 | 0,91 | 0,79 |
| Fracción H2 | 0,71 | 0,53 |
| Fracción H3 | 0,61 | 0,49 |
| Entropía | 0,81 | 0,64 |
| Incertidumbre media | 0,83 | 0,56 |
| Contraste de difusión dentro del contorno | 0,84 | 0,47 |

Dice mediano de los contornos: 0,64 entre lectores y 0,40 entre secuencias.

- **El núcleo H1 es lo más reproducible**, más incluso que el volumen de la
  lesión. Los lectores discrepan sobre todo en la periferia (H2 y H3).
- **Los contornos dibujados sobre T2W diluyen la señal de difusión.** Su
  contraste mediano baja de 2,2 a 1,4, la fracción de H2 sube 10 puntos y la
  entropía y la incertidumbre se vuelven poco reproducibles. Esto confirma la
  hipótesis de que parte del borde de hábitats viene del contorno.

Salidas: `artifacts/habitats/prostate_mri_habitats_v1_3/contour_robustness/`.

## 2. Zona de la lesión

La zona de la lesión índice se asignó por mayoría de vóxeles con la máscara
zonal automática de PI-CAI (1 = periférica, 2 = transicional): 154 lesiones
periféricas y 133 transicionales en la cohorte principal.

| Zona | Cohorte | n | ρ fracción H1–ISUP (IC95%) | AUC fracción H1, ISUP ≥3 | AUC ADC relativo (invertido), ISUP ≥3 |
|---|---|---:|---|---:|---:|
| Periférica | Principal | 154 | 0,14 (−0,02 a 0,31) | 0,60 | 0,62 |
| Transicional | Principal | 133 | −0,09 (−0,27 a 0,08) | 0,47 | 0,50 |
| Periférica | Legacy | 57 | 0,28 (0,00 a 0,52) | 0,70 | 0,67 |
| Transicional | Legacy | 77 | 0,15 (−0,06 a 0,37) | 0,56 | 0,58 |

Un modelo de hábitats propio para cada zona dio centroides prácticamente
iguales a los del modelo compartido y no mejoró la asociación. La normalización
respecto a la glándula ya absorbe la diferencia de señal entre zonas.

**Lectura:** la información de grado del núcleo H1 y del ADC está en la zona
periférica, en línea con la literatura de ADC y Gleason. Mezclar zonas la
diluye.

Salidas: `artifacts/habitats/prostate_mri_habitats_v1_3/zone_specific_habitats/`.

## 3. Núcleo H1 e ISUP ≥4 (preespecificado)

Configuraciones congeladas antes de ejecutar: `phase8c_core_zone_v1.yaml` y
`phase8c_core_zone_legacy_v1.yaml`. Endpoint primario ISUP ≥4. Modelos de
referencia (clínica + PI-RADS), referencia + zona, + volumen del núcleo H1,
+ fracción H1, + ADC relativo, + tamaño de la lesión, y + tamaño + fracción H1
(núcleo más allá del tamaño).

| ΔAUC media en CV repetida [% repeticiones > 0] | ISUP ≥4 principal (65 eventos) | ISUP ≥3 principal | ISUP ≥3 legacy |
|---|---|---|---|
| + volumen del núcleo H1 | −0,010 [0%] | −0,001 [55%] | −0,008 [15%] |
| + fracción H1 | −0,010 [5%] | 0,000 [60%] | +0,004 [65%] |
| Fracción H1 más allá del tamaño | −0,010 [0%] | +0,006 [85%] | +0,018 [95%] |
| + ADC relativo | −0,027 [0%] | −0,002 [35%] | +0,025 [100%] |

**Decisión preespecificada: `no_incremental_value`** en ambas cohortes. El
endpoint ISUP ≥4 no mejora la situación en PI-CAI: la referencia llega a una AUC
de 0,65 y el núcleo no añade nada. En legacy, ISUP ≥4 tiene solo 21 eventos y no
es interpretable. La señal más consistente sigue siendo la del subgrupo con grado
por lesión: fracción H1 más allá del tamaño (+0,018) y ADC relativo (+0,025),
ambas por debajo del umbral de +0,03.

## Conclusiones para el proyecto

1. El volumen del núcleo H1 es el descriptor de hábitat más robusto frente a
   lector y secuencia, y es candidato principal para cualquier estudio futuro.
2. La relación entre núcleo y grado aparece en la zona periférica y con grado
   por lesión. Un estudio confirmatorio debería centrarse en lesiones
   periféricas con referencia histológica por lesión.
3. Los contornos deben dibujarse sobre ADC o difusión.
4. Con las etiquetas de PI-CAI (98% grado de biopsia, la mitad por caso) no hay
   valor incremental demostrable. El siguiente salto requiere datos con
   prostatectomía: los pasos 5–6 del plan.
