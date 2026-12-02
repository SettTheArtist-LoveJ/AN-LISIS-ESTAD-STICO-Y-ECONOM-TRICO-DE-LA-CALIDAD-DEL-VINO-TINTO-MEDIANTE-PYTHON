import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from io import BytesIO

st.set_page_config(page_title="Análisis econométrico del vino tinto", page_icon="🍷", layout="wide")

st.title("🍷 Análisis estadístico y econométrico de la calidad del vino tinto")
st.caption("Modelo 2 · Mínimos Cuadrados Ordinarios · Resolución matricial · ANOVA · Visualización con Plotly")

EXPECTED = [
    "acidez_fija", "acidez_volatil", "acido_citrico", "azucar_residual",
    "cloruros", "dioxido_azufre_libre", "dioxido_azufre_total",
    "densidad", "pH", "sulfatos", "alcohol", "calidad"
]
XCOLS = ["alcohol", "acidez_volatil", "sulfatos", "acido_citrico", "dioxido_azufre_total"]
YCOL = "calidad"

@st.cache_data
def load_data(file_bytes, filename):
    bio = BytesIO(file_bytes)
    if filename.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(bio)
    else:
        # El CSV original de UCI suele usar punto y coma como separador.
        df = pd.read_csv(bio, sep=None, engine="python")
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    aliases = {
        "fixed_acidity":"acidez_fija", "volatile_acidity":"acidez_volatil",
        "citric_acid":"acido_citrico", "residual_sugar":"azucar_residual",
        "chlorides":"cloruros", "free_sulfur_dioxide":"dioxido_azufre_libre",
        "total_sulfur_dioxide":"dioxido_azufre_total", "density":"densidad",
        "sulphates":"sulfatos", "sulfate":"sulfatos", "quality":"calidad"
    }
    df = df.rename(columns=aliases)
    return df

uploaded = st.file_uploader("Carga el archivo winequality-red.csv o un Excel con las 12 variables", type=["csv","xlsx","xls"])

if uploaded is None:
    st.info("Carga el dataset completo (1599 filas × 12 columnas) para calcular los resultados reales. El programa no inventa observaciones.")
    st.code("Columnas requeridas: " + ", ".join(EXPECTED), language="text")
    st.stop()

try:
    df = load_data(uploaded.getvalue(), uploaded.name)
except Exception as e:
    st.error(f"No se pudo leer el archivo: {e}")
    st.stop()

missing = [c for c in EXPECTED if c not in df.columns]
if missing:
    st.error("Faltan columnas requeridas: " + ", ".join(missing))
    st.write("Columnas detectadas:", list(df.columns))
    st.stop()

df = df[EXPECTED].apply(pd.to_numeric, errors="coerce").dropna().reset_index(drop=True)
if len(df) <= len(XCOLS)+1:
    st.error("Se necesitan más observaciones válidas para estimar el modelo.")
    st.stop()

st.sidebar.header("Configuración")
st.sidebar.write("Modelo 2 del informe")
st.sidebar.code("calidad ~ alcohol + acidez_volatil + sulfatos + acido_citrico + dioxido_azufre_total")
st.sidebar.metric("Observaciones válidas", f"{len(df):,}")

# Construcción matricial MCO
y = df[YCOL].to_numpy(dtype=float).reshape(-1,1)
Xreg = df[XCOLS].to_numpy(dtype=float)
X = np.column_stack([np.ones(len(df)), Xreg])
XtX = X.T @ X
det = np.linalg.det(XtX)
rank = np.linalg.matrix_rank(XtX)
if rank < XtX.shape[0]:
    st.error("La matriz X'X no tiene rango completo; no se puede calcular su inversa.")
    st.stop()
XtX_inv = np.linalg.inv(XtX)
XtY = X.T @ y
beta = XtX_inv @ XtY
yhat = X @ beta
resid = y - yhat
n, k = X.shape
sct = float(np.sum((y-y.mean())**2))
scr = float(np.sum(resid**2))
sce = sct - scr
gl_reg = k-1
gl_res = n-k
gl_tot = n-1
cm_reg = sce/gl_reg
cm_res = scr/gl_res
f_stat = cm_reg/cm_res
r2 = sce/sct
r2_adj = 1 - (1-r2)*(n-1)/(n-k)
sigma2 = scr/gl_res
se = np.sqrt(np.diag(sigma2*XtX_inv))

tabs = st.tabs(["Resumen", "Resolución matricial", "ANOVA", "Gráficos Plotly", "Datos"])
with tabs[0]:
    st.subheader("Resumen del modelo")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Observaciones", f"{n:,}")
    c2.metric("R²", f"{r2:.4f}")
    c3.metric("R² ajustado", f"{r2_adj:.4f}")
    c4.metric("Estadístico F", f"{f_stat:.4f}")
    st.write("**Ecuación estimada**")
    equation = f"calidad = {beta[0,0]:.4f}" + "".join([f" {'+' if b>=0 else '−'} {abs(b):.4f}·{name}" for b,name in zip(beta[1:,0], XCOLS)])
    st.code(equation)
    coef = pd.DataFrame({"Parámetro":["Intercepto"]+XCOLS,"Coeficiente":beta.flatten(),"Error estándar":se})
    st.dataframe(coef, use_container_width=True, hide_index=True)
    st.caption("Los resultados se calculan con todas las observaciones válidas del archivo cargado.")

with tabs[1]:
    st.subheader("Evidencia de resolución matricial")
    st.markdown("Estimación por Mínimos Cuadrados Ordinarios: **β̂ = (X'X)⁻¹X'Y**")
    labels=["Constante"]+XCOLS
    st.markdown("**Matriz X'X (6 × 6)**")
    st.dataframe(pd.DataFrame(XtX,index=labels,columns=labels).round(6),use_container_width=True)
    st.markdown("**Matriz inversa (X'X)⁻¹ (6 × 6)**")
    st.dataframe(pd.DataFrame(XtX_inv,index=labels,columns=labels).round(8),use_container_width=True)
    st.markdown("**Vector X'Y (6 × 1)**")
    st.dataframe(pd.DataFrame(XtY,index=labels,columns=["X'Y"]).round(6),use_container_width=True)
    st.markdown("**Coeficientes β̂**")
    st.dataframe(pd.DataFrame(beta,index=labels,columns=["β estimado"]).round(6),use_container_width=True)
    st.write(f"Determinante de X'X: **{det:.6e}** · Rango: **{rank}**")
    identity_error=np.max(np.abs(XtX @ XtX_inv - np.eye(k)))
    st.write(f"Comprobación X'X · (X'X)⁻¹ ≈ I: error máximo = **{identity_error:.3e}**")

with tabs[2]:
    st.subheader("Tabla ANOVA")
    anova = pd.DataFrame({
        "Fuente":["Regresión","Residual","Total"],
        "Suma de cuadrados":[sce,scr,sct],
        "Grados de libertad":[gl_reg,gl_res,gl_tot],
        "Cuadrado medio":[cm_reg,cm_res,np.nan],
        "Estadístico F":[f_stat,np.nan,np.nan]
    })
    st.dataframe(anova.round(6),use_container_width=True,hide_index=True)
    st.write(f"Varianza residual (σ²): **{sigma2:.6f}**")
    st.write(f"Error estándar del modelo: **{np.sqrt(sigma2):.6f}**")

with tabs[3]:
    st.subheader("Visualizaciones interactivas con Plotly")
    c1,c2=st.columns(2)
    with c1:
        fig=px.histogram(df,x="calidad",nbins=max(5,int(df.calidad.nunique())),title="Distribución de la calidad",labels={"calidad":"Calidad","count":"Frecuencia"})
        st.plotly_chart(fig,use_container_width=True)
    with c2:
        fig=px.scatter(df,x="alcohol",y="calidad",opacity=.55,title="Alcohol y calidad",labels={"alcohol":"Alcohol","calidad":"Calidad"},trendline="ols")
        st.plotly_chart(fig,use_container_width=True)
    c3,c4=st.columns(2)
    with c3:
        fig=px.scatter(x=yhat.flatten(),y=resid.flatten(),opacity=.55,title="Residuos frente a valores ajustados",labels={"x":"Valores ajustados","y":"Residuos"})
        fig.add_hline(y=0,line_dash="dash")
        st.plotly_chart(fig,use_container_width=True)
    with c4:
        corr=df[EXPECTED].corr(numeric_only=True)
        fig=px.imshow(corr,text_auto=".2f",color_continuous_scale="RdBu_r",zmin=-1,zmax=1,title="Matriz de correlación")
        st.plotly_chart(fig,use_container_width=True)
    fig=px.bar(anova.iloc[:2],x="Fuente",y="Suma de cuadrados",title="Descomposición de sumas de cuadrados")
    st.plotly_chart(fig,use_container_width=True)

with tabs[4]:
    st.subheader("Vista de los datos utilizados")
    st.write(f"Dimensiones después de limpiar valores faltantes: **{df.shape[0]} filas × {df.shape[1]} columnas**")
    st.dataframe(df.head(20),use_container_width=True)
    st.download_button("Descargar datos procesados (CSV)",df.to_csv(index=False).encode("utf-8"),"vino_tinto_datos_procesados.csv","text/csv")

st.divider()
st.caption("Trabajo académico · Modelo 2 · Datos Red Wine Quality. La estimación muestra asociaciones estadísticas y no demuestra causalidad por sí sola.")
