import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

st.set_page_config(
    page_title="Grupo 10 - Intención de Compra E-Commerce",
    page_icon="🛒",
    layout="wide"
)

CAT_COLS = ["Month", "OperatingSystems", "Browser", "Region", "TrafficType", "VisitorType", "Weekend"]


def agregar_variables_ia(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["Total_Duration"] = (
        d["Administrative_Duration"]
        + d["Informational_Duration"]
        + d["ProductRelated_Duration"]
    )
    total_pages = d["Administrative"] + d["Informational"] + d["ProductRelated"]
    d["Product_Page_Ratio"] = np.where(total_pages > 0, d["ProductRelated"] / total_pages, 0.0)
    d["Value_Per_ProductPage"] = np.where(
        d["ProductRelated"] > 0, d["PageValues"] / d["ProductRelated"], 0.0
    )
    for c in CAT_COLS:
        if c in d.columns:
            d[c] = d[c].astype(str)
    return d


@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_grupo10.joblib")


@st.cache_data
def cargar_datos_test():
    return pd.read_csv("test_resultados_grupo10.csv")


st.title("🛒 Dashboard de Predicción de Intención de Compra (Grupo 10)")
st.markdown(
    """
    **Contexto y utilidad:** Apoya al **Jefe de Growth / E-Commerce** para priorizar sesiones web con alta
    probabilidad de compra (`Revenue = True`) mediante acciones focalizadas (promociones o asistencia).
    **Fuente de datos:** *Online Shoppers Purchasing Intention Dataset* (UCI Repository, muestra estratificada 80%, semilla `10`, evaluación en conjunto de prueba reservado).
    """
)

try:
    modelo = cargar_modelo()
    df_test = cargar_datos_test()
except Exception as e:
    st.error(f"No se pudieron cargar los artefactos del modelo o datos de prueba: {e}")
    st.stop()

st.sidebar.header("🎛️ Controles de Exploración")

visitantes_disp = sorted(df_test["VisitorType"].astype(str).unique().tolist())
visitantes_sel = st.sidebar.multiselect(
    "Tipo de visitante (VisitorType)",
    options=visitantes_disp,
    default=visitantes_disp
)

umbral_prob = st.sidebar.slider(
    "Umbral de probabilidad de compra",
    min_value=0.10,
    max_value=0.90,
    value=0.50,
    step=0.05
)

df_filtrado = df_test[df_test["VisitorType"].astype(str).isin(visitantes_sel)].copy()

if df_filtrado.empty:
    st.warning("⚠️ El filtro seleccionado no contiene registros. Selecciona al menos un tipo de visitante.")
    st.stop()

y_true_f = df_filtrado["Revenue_Real"].astype(int)
y_pred_f = (df_filtrado["Probabilidad_Compra"] >= umbral_prob).astype(int)

st.subheader("📊 1. Desempeño del Modelo Elegido (Random Forest Tuned - Conjunto de Prueba)")

c1, c2, c3, c4 = st.columns(4)
prec_val = precision_score(y_true_f, y_pred_f, zero_division=0)
rec_val = recall_score(y_true_f, y_pred_f, zero_division=0)
f1_val = f1_score(y_true_f, y_pred_f, zero_division=0)
auc_val = roc_auc_score(y_true_f, df_filtrado["Probabilidad_Compra"]) if y_true_f.nunique() > 1 else np.nan

c1.metric("Precisión (Clase Compra)", f"{prec_val:.4f}")
c2.metric("Recall (Clase Compra)", f"{rec_val:.4f}")
c3.metric("F1-Score (Clase Compra)", f"{f1_val:.4f}")
c4.metric("ROC-AUC", f"{auc_val:.4f}" if not np.isnan(auc_val) else "N/A")

col_g1, col_g2 = st.columns(2)

with col_g1:
    cm = confusion_matrix(y_true_f, y_pred_f, labels=[0, 1])
    fig_cm = px.imshow(
        cm,
        text_auto=True,
        x=["Predicho: No Compra (0)", "Predicho: Compra (1)"],
        y=["Real: No Compra (0)", "Real: Compra (1)"],
        color_continuous_scale="Blues",
        title=f"Matriz de Confusión (umbral = {umbral_prob:.2f})"
    )
    fig_cm.update_layout(xaxis_title="Clase predicha", yaxis_title="Clase real")
    st.plotly_chart(fig_cm, use_container_width=True)

with col_g2:
    fig_box = px.box(
        df_filtrado,
        x="Revenue_Real",
        y="PageValues",
        color="Revenue_Real",
        labels={"Revenue_Real": "¿Completó compra?", "PageValues": "PageValues (unidades de índice UCI)"},
        title="Distribución de PageValues según compra real"
    )
    st.plotly_chart(fig_box, use_container_width=True)

st.info(
    "**Hallazgo principal y límites:** Sesiones con mayor `PageValues` y mayor proporción/valor de páginas de producto "
    "concentran la intención de compra. Sin embargo, el dataset proviene de una tienda online específica de un periodo "
    "histórico y presenta desbalance de clases (~15,5% compras), por lo que requiere validación operativa antes de automatizar incentivos."
)

st.subheader("🔮 2. Evaluar un Nuevo Registro (Formulario o CSV)")

tab_form, tab_csv = st.tabs(["Formulario manual", "Carga de archivo CSV"])

with tab_form:
    with st.form("form_nuevo_registro"):
        f1, f2, f3 = st.columns(3)
        with f1:
            admin = st.number_input("Administrative (páginas)", min_value=0, value=2, step=1)
            admin_dur = st.number_input("Administrative_Duration (seg)", min_value=0.0, value=45.0, step=5.0)
            info = st.number_input("Informational (páginas)", min_value=0, value=1, step=1)
            info_dur = st.number_input("Informational_Duration (seg)", min_value=0.0, value=15.0, step=5.0)
            prod = st.number_input("ProductRelated (páginas)", min_value=0, value=25, step=1)
            prod_dur = st.number_input("ProductRelated_Duration (seg)", min_value=0.0, value=950.0, step=10.0)
        with f2:
            bounce = st.number_input("BounceRates (0 a 1)", min_value=0.0, max_value=1.0, value=0.01, step=0.01)
            exit_r = st.number_input("ExitRates (0 a 1)", min_value=0.0, max_value=1.0, value=0.02, step=0.01)
            page_val = st.number_input("PageValues (>= 0)", min_value=0.0, value=18.5, step=1.0)
            special = st.number_input("SpecialDay (0 a 1)", min_value=0.0, max_value=1.0, value=0.0, step=0.2)
            month = st.selectbox("Month", ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], index=8)
            visitor = st.selectbox("VisitorType", ["Returning_Visitor", "New_Visitor", "Other"], index=0)
        with f3:
            os_val = st.selectbox("OperatingSystems", [1, 2, 3, 4, 5, 6, 7, 8], index=1)
            browser_val = st.selectbox("Browser", [1, 2, 3, 4, 5, 6, 7, 8, 10, 13], index=1)
            region_val = st.selectbox("Region", [1, 2, 3, 4, 5, 6, 7, 8, 9], index=0)
            traffic_val = st.selectbox("TrafficType", [1, 2, 3, 4, 5, 6, 8, 10, 11, 13, 20], index=1)
            weekend = st.selectbox("Weekend", [False, True], index=0)

        submitted = st.form_submit_button("Predecir intención de compra")

    if submitted:
        try:
            nuevo_df = pd.DataFrame([{
                "Administrative": admin,
                "Administrative_Duration": admin_dur,
                "Informational": info,
                "Informational_Duration": info_dur,
                "ProductRelated": prod,
                "ProductRelated_Duration": prod_dur,
                "BounceRates": bounce,
                "ExitRates": exit_r,
                "PageValues": page_val,
                "SpecialDay": special,
                "Month": month,
                "OperatingSystems": os_val,
                "Browser": browser_val,
                "Region": region_val,
                "TrafficType": traffic_val,
                "VisitorType": visitor,
                "Weekend": weekend
            }])
            nuevo_prep = agregar_variables_ia(nuevo_df)
            prob = float(modelo.predict_proba(nuevo_prep)[:, 1][0])
            pred = int(prob >= umbral_prob)

            etiqueta = "COMPRA (Revenue = True)" if pred == 1 else "NO COMPRA (Revenue = False)"
            st.success(f"Resultado: **{etiqueta}** | Probabilidad estimada: **{prob:.2%}** (umbral actual: {umbral_prob:.2%})")
        except Exception as err:
            st.error(f"No se pudo evaluar el registro. Verifica los valores ingresados: {err}")

with tab_csv:
    archivo_csv = st.file_uploader("Sube un archivo CSV con las 17 variables predictoras", type=["csv"])
    cols_requeridas = [
        "Administrative", "Administrative_Duration", "Informational", "Informational_Duration",
        "ProductRelated", "ProductRelated_Duration", "BounceRates", "ExitRates", "PageValues",
        "SpecialDay", "Month", "OperatingSystems", "Browser", "Region", "TrafficType",
        "VisitorType", "Weekend"
    ]
    if archivo_csv is not None:
        try:
            df_subido = pd.read_csv(archivo_csv)
            faltantes = [c for c in cols_requeridas if c not in df_subido.columns]
            if faltantes:
                st.error(f"⚠️ Faltan columnas obligatorias en el CSV: {faltantes}. Agrega esas columnas e intenta nuevamente.")
            elif df_subido.empty:
                st.error("⚠️ El archivo CSV está vacío. Sube un archivo con al menos una fila.")
            else:
                df_subido_limpio = df_subido[cols_requeridas].dropna()
                if len(df_subido_limpio) < len(df_subido):
                    st.warning(
                        f"⚠️ Se omitieron {len(df_subido) - len(df_subido_limpio)} filas con valores nulos/incompletos para mantener la ejecución estable."
                    )
                if df_subido_limpio.empty:
                    st.error("⚠️ Todas las filas contenían valores nulos; no hay registros válidos para predecir.")
                else:
                    X_sub = agregar_variables_ia(df_subido_limpio)
                    probs = modelo.predict_proba(X_sub)[:, 1]
                    preds = (probs >= umbral_prob).astype(int)
                    res_df = df_subido_limpio.copy()
                    res_df["Probabilidad_Compra"] = np.round(probs, 4)
                    res_df["Prediccion_Compra"] = preds
                    st.dataframe(res_df.head(20), use_container_width=True)
        except Exception as e:
            st.error(f"⚠️ Error al leer o procesar el CSV: {e}. Asegúrate de subir un archivo CSV válido.")
