# Dashboard econométrico del vino tinto

## Ejecutar
1. Instala Python 3.10 o superior.
2. Abre una terminal dentro de esta carpeta.
3. Ejecuta: `pip install -r requirements.txt`
4. Ejecuta: `streamlit run app.py`
5. En el navegador, carga `winequality-red.csv` o un Excel con las 12 variables.

## Modelo
Variable dependiente: `calidad`.
Regresores: `alcohol`, `acidez_volatil`, `sulfatos`, `acido_citrico`, `dioxido_azufre_total`.
Incluye X'X, (X'X)^-1, X'Y, coeficientes MCO, ANOVA y gráficos interactivos Plotly.

El programa requiere el dataset completo para producir resultados definitivos. No rellena ni inventa las observaciones faltantes.
