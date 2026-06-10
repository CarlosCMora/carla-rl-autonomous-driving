# Conducción Autónoma con Aprendizaje por Refuerzo en CARLA

Agente de conducción autónoma entrenado con **PPO (Proximal Policy Optimization)** dentro del simulador [CARLA 0.9.15](https://carla.org/). El agente aprende a navegar de un punto A a un punto B manteniéndose en carril, respetando límites de velocidad y evitando colisiones, usando como observación imágenes de una cámara de segmentación semántica procesadas por un Autoencoder Variacional (VAE).

---

## Arquitectura del sistema

```
Cámara semántica (80×160 px)
        ↓
   Encoder VAE  →  vector latente (95-D)
        ↓
  Política PPO  →  [throttle, steering]
        ↓
   Simulador CARLA
```

### Componentes principales

| Archivo | Descripción |
|---|---|
| `RL/RL/CarEnv.py` | Entorno Gym personalizado que conecta con CARLA |
| `RL/RL/Encoder.py` | Variational Autoencoder (PyTorch) para extracción de características |
| `RL/RL/Train.ipynb` | Pipeline de entrenamiento con Stable-Baselines3 |
| `RL/RL/Tests.ipynb` | Evaluación del agente entrenado |

---

## Entorno de conducción (`CarEnv.py`)

- **Vehículo:** Tesla Model 3
- **Mapa:** Town02 de CARLA
- **Ruta:** `(-103.6, 46.4)` → `(99.6, -6.4)`
- **Observación:** imagen semántica 80×160 RGB
- **Acciones:** continuas — `throttle ∈ [0, 1]` y `steering ∈ [-1, 1]`

### Función de recompensa

| Evento | Recompensa |
|---|---|
| Seguir la ruta con buena alineación | +proporcional al coseno del ángulo |
| Velocidad óptima (~30 km/h) | positiva |
| Velocidad > 30 km/h | penalización proporcional |
| Desviación lateral de la ruta | penalización proporcional |
| Colisión | -100 (fin de episodio) |
| Llegar al destino | recompensa final |

---

## VAE — Encoder (`Encoder.py`)

Red convolucional de 4 capas que comprime imágenes de `80×160×3` a un vector latente de **95 dimensiones**. Entrenado por separado como paso previo al entrenamiento RL.

---

## Entrenamiento

### Hiperparámetros PPO

| Parámetro | Valor |
|---|---|
| Learning rate | 5e-5 |
| n_steps | 10,000 |
| Batch size | 32 |
| Gamma | 0.99 |
| Política | MlpPolicy con VAEFeaturesExtractor |

El entrenamiento se registra con **TensorBoard** (66 runs guardados en `RL/RL/logs_ppo_carla/`).

---

## Requisitos

### Software

- CARLA Simulator **0.9.15** — [descargar aquí](https://github.com/carla-simulator/carla/releases/tag/0.9.15)
- Python 3.7 o 3.8 (recomendado para compatibilidad con CARLA API)
- CUDA (opcional, para entrenamiento en GPU)

### Dependencias Python

```bash
pip install stable-baselines3 torch torchvision tensorboard gym numpy opencv-python
```

El cliente Python de CARLA se instala desde el paquete incluido en el simulador:

```bash
pip install carla==0.9.15
# o desde el .egg incluido en CARLA/PythonAPI/carla/dist/
```

---

## Uso

### 1. Iniciar el simulador CARLA

```bash
./CarlaUE4.exe -windowed -ResX=400 -ResY=300
```

### 2. Entrenar el agente

Abrir y ejecutar `RL/RL/Train.ipynb`. Asegurarse de que CARLA esté corriendo en `localhost:2000`.

### 3. Evaluar el agente

Abrir y ejecutar `RL/RL/Tests.ipynb`. Carga el modelo entrenado y corre 5 episodios de prueba con política determinista.

### 4. Ver métricas de entrenamiento

```bash
tensorboard --logdir RL/RL/logs_ppo_carla/
```

---

## Resultados

Los logs de entrenamiento (66 runs) están disponibles en `RL/RL/logs_ppo_carla/`. Resultados representativos en evaluación:

| Episodio | Pasos | Recompensa total |
|---|---|---|
| 1 | 418 | 1271 |
| 2 | 340 | 1054 |
| 3 | 390 | 1180 |

> Los modelos entrenados (`var_encoder_model.pth` y `ppo_carla_vae.zip`) no están incluidos en el repo por su tamaño. Para obtenerlos, entrenar desde cero siguiendo los pasos anteriores.

---

## Estructura del repositorio

```
.
├── RL/
│   └── RL/
│       ├── CarEnv.py              # Entorno CARLA-Gym
│       ├── Encoder.py             # Variational Autoencoder
│       ├── Train.ipynb            # Entrenamiento PPO
│       ├── Tests.ipynb            # Evaluación
│       └── logs_ppo_carla/        # Logs de TensorBoard (66 runs)
├── .gitignore
└── README.md
```
