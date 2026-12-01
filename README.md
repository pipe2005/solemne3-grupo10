# Solemne III - Dashboard Interactivo de Intención de Compra (Grupo 10)

Aplicación web interactiva desarrollada en **Streamlit** y **Plotly** para comunicar y explorar los resultados del modelo de clasificación (*Random Forest*) entrenado sobre el conjunto de datos **Online Shoppers Purchasing Intention** (UCI Repository, muestra estratificada del 80%, semilla `10`).

## Estructura del repositorio
- `app.py`: Código principal de la aplicación web en Streamlit con filtros interactivos, métricas, gráficos en Plotly, formulario de predicción, carga de archivos CSV y validación de errores.
- `modelo_grupo10.joblib`: Pipeline entrenado en scikit-learn (escalado, codificación One-Hot, variables derivadas y Random Forest ajustado).
- `test_resultados_grupo10.csv`: Conjunto de prueba reservado (30% de la muestra limpia) con predicciones y probabilidades estimadas.
- `requirements.txt`: Dependencias de Python necesarias para ejecutar la aplicación.
- `README.md`: Instrucciones de instalación y ejecución local.

## Requisitos previos
- Python 3.9 o superior.
- Todos los archivos del repositorio descargados en una misma carpeta.

## Instrucciones de ejecución local
1. Abre una terminal y ubícate en la carpeta del proyecto:
   ```bash
   cd ruta/a/solemne3-grupo10
