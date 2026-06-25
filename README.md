# Simulación DES: Infraestructura de una API de Machine Learning en Producción

Adaptación de un modelo base de **Simulación de Eventos Discretos (DES)** para evaluar la latencia y gestión de recursos de una API de ML, utilizando Teoría de Colas y políticas de inventario de créditos de nube.

> **Curso:** Ciencia de Datos e Inteligencia Artificial — Universidad de Guayaquil                
> **Materia:** Modelamiento y Simulación                                                                
> **Herramienta:** Python + SimPy

---

## Descripción del Escenario

Se simula una API en producción que recibe peticiones de usuarios para clasificar imágenes con un modelo de Deep Learning:

- Los usuarios envían peticiones de predicción siguiendo un **proceso de Poisson**.
- Cada petición es procesada por uno de los **4 Nodos GPU** disponibles (servidores M/M/c).
- Cada predicción exitosa consume **1 crédito de nube** (token).
- Cuando los créditos caen al **Punto de Reorden (s)**, se activa una recarga automática de **Q créditos**, sujeta a un **Lead Time** estocástico.
- Si no hay créditos al finalizar el procesamiento, la predicción **falla**.

---

## Parámetros Operativos

| Parámetro | Símbolo | Valor | Descripción |
|-----------|---------|-------|-------------|
| Tasa de llegadas | λ | 30 req/min | Peticiones de usuarios por minuto |
| Tasa de servicio | μ | 10 img/min | Imágenes procesadas por nodo GPU |
| Nodos GPU | c | 4 | Servidores paralelos |
| Créditos iniciales | — | 500 | Tokens disponibles al inicio |
| Punto de reorden | s | 50 → **100** | Umbral para activar recarga |
| Cantidad de recarga | Q | 400 | Créditos añadidos por recarga |
| Lead Time | LT | ~2 min | Demora del proveedor de nube |
| Tiempo de simulación | T | 60 min | Duración del escenario |

---

## Estructura del Proyecto

```
.
├── Simulacion_API_ML_Produccion.ipynb   # Notebook principal (Google Colab)
└── README.md                            # Este archivo
```

---

## Arquitectura del Modelo DES

Las entidades del modelo original (distribuidora de repuestos) se redefinen para el dominio de la API:

| Modelo Original | Modelo Adaptado (API de ML) |
|----------------|-----------------------------|
| `Distribuidora` | `SistemaAPI` |
| Vendedores (`Resource`) | Nodos GPU (`Resource`) |
| Inventario (`Container`) | Créditos de nube (`Container`) |
| Cliente | Petición de predicción |
| Solicitar proveedor | Recargar créditos al proveedor cloud |
| Ventas perdidas | Predicciones fallidas por falta de créditos |

---

## Resultados Operacionales (30 Réplicas)

### Con s = 50 (parámetro original)

| Métrica | Valor |
|---------|-------|
| Wq promedio | ~3.10 segundos |
| IC 95% de Wq | [2.81 , 3.39] segundos |
| Predicciones fallidas | **~46 por sesión de 60 min** |
| Utilización GPU (ρ) | 75% |

### Con s = 100 (optimizado)

| Métrica | Valor |
|---------|-------|
| Wq promedio | ~3.08 segundos |
| IC 95% de Wq | [2.77 , 3.40] segundos |
| Predicciones fallidas | **0 absoluto** |
| Utilización GPU (ρ) | 75% |

---

## Análisis: ¿Por qué ocurren predicciones fallidas con ρ = 75%?

La utilización teórica de los nodos GPU es:

```
ρ = λ / (c × μ) = 30 / (4 × 10) = 0.75 = 75%
```

Un ρ = 75% indica que los nodos GPU **no están saturados**. Sin embargo, el sistema genera predicciones fallidas porque el cuello de botella **no está en el hardware**, sino en los **créditos de nube**.

### Causa 1 — Déficit estructural durante el Lead Time

Al activarse la recarga con `s = 50` créditos disponibles, el sistema debe esperar ~2 minutos para recibir los créditos. Durante ese tiempo se consumen:

```
Créditos consumidos durante LT = λ × LT = 30 × 2 = 60 créditos
```

Con solo 50 créditos en el momento de la orden, el sistema tiene un **déficit esperado de 10 créditos** antes de que llegue la recarga.

### Causa 2 — Variabilidad estocástica doble

El sistema tiene aleatoriedad en dos fuentes simultáneas:

1. **Llegadas de Poisson**: ráfagas de tráfico pueden consumir créditos más rápido que el promedio (varianza = λ × LT = 60).
2. **Lead Time variable**: el tiempo de recarga sigue una distribución Normal(2, 0.2²), introduciendo incertidumbre adicional en el momento exacto de reposición.

### Conclusión

El sistema tiene dos "inventarios" independientes:

- **Capacidad de cómputo** (nodos GPU) → gestionada por teoría de colas → **sin problemas** (ρ = 75%).
- **Créditos de nube** (tokens) → gestionada por política (s, Q) → **punto de reorden insuficiente**.

> La estabilidad del hardware **no garantiza** la disponibilidad de créditos. Un sistema puede tener nodos GPU con capacidad sobrante pero quedarse sin tokens para facturar las predicciones — análogo a un almacén con empleados disponibles pero sin mercancía en las estanterías.

---

## Optimización del Punto de Reorden: s = 100

### Derivación teórica

Para garantizar cero predicciones fallidas, el punto de reorden debe cubrir la demanda esperada durante el Lead Time **más** un stock de seguridad estadístico:

```
s_óptimo >= (demanda esperada durante LT) + (stock de seguridad)

s_óptimo >= λ × LT  +  z × sqrt(LT × σ²_λ  +  λ² × σ²_LT)
```

Sustituyendo con z = 3.09 (nivel de servicio 99.9%):

```
Stock de seguridad = 3.09 × sqrt(2 × 30 + 900 × 0.04)
                   = 3.09 × sqrt(60 + 36)
                   = 3.09 × sqrt(96)
                   ≈ 3.09 × 9.8
                   ≈ 30.3 créditos

s_óptimo = 60 + 30.3 = 90.3  →  s = 100 (redondeando con margen de seguridad)
```

### ¿Por qué s = 100 y no otro valor?

| Valor de s | Resultado |
|-----------|-----------|
| s = 50 | ~46 predicciones fallidas/sesión |
| s = 60 | Déficit cero en media, pero ráfagas Poisson producen fallos (~10%) |
| s = 80 | Fallos residuales ocasionales (~0.4/sesión) |
| **s = 100** | **0 predicciones fallidas en 100% de las réplicas** |

El buffer de 40 créditos sobre la demanda esperada absorbe las fluctuaciones del tráfico Poisson hasta el **percentil 99.9%** de la distribución de demanda durante el período de reabastecimiento.

> **Importante:** Incrementar s de 50 a 100 **no afecta** el tiempo de espera en cola (Wq) ni la utilización de los nodos GPU (ρ), ya que estos parámetros dependen únicamente de la relación λ/(c·μ). El único costo es mantener un inventario mínimo de 100 créditos activos de forma permanente.

---

## Cómo ejecutar

1. Abrir el notebook en [Google Colab](https://colab.research.google.com/)
2. Ejecutar la primera celda para instalar `simpy`
3. Ejecutar las celdas en orden secuencial

```bash
pip install simpy numpy pandas matplotlib scipy
```

---

## Conceptos Clave

- **DES (Discrete Event Simulation):** El tiempo avanza de evento en evento (llegada → procesamiento → consumo de crédito → recarga).
- **M/M/c:** Modelo de colas con llegadas Poisson, servicio exponencial y c servidores paralelos.
- **Política (s, Q):** Revisar continuamente el inventario; cuando cae a s, ordenar Q unidades.
- **Lead Time:** Demora entre la orden de recarga y la acreditación efectiva de los créditos.
- **Stock de seguridad:** Inventario extra para absorber variabilidad estocástica durante el reabastecimiento.
- **Réplicas independientes:** Múltiples corridas con semillas distintas para inferencia estadística válida.
