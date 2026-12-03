# Un banco decide: ¿a quién le presta y a quién llama?

Proyecto de finanzas y marketing con estadística, machine learning y un tablero interactivo. Responde dos decisiones de un banco:

1. **Riesgo de crédito:** ¿a qué clientes aprobarles un crédito? (German Credit, 1.000 clientes)
2. **Campaña:** ¿a cuántos clientes conviene llamar para ofrecerles un depósito a plazo? (Bank Marketing, 41.188 llamadas)

> **Tablero en vivo:** [Abrir el tablero interactivo](https://proyecto-finanzas-riesgo-credito-nerabj2mswb3skkfbh6ubq.streamlit.app/)

![Resumen](docs/img/tablero_resumen.png)

## Resultados principales

| | Resultado |
|---|---|
| Mora general (crédito) | 30 % (300 de 1.000 clientes) |
| Variable más fuerte | Cuenta corriente: sin cuenta, 49 % de mora; saldo de 200 DM o más, 12 % (V de Cramér 0,35) |
| Modelo de crédito (validación cruzada) | AUC 0,77 · Gini 0,55 · KS 0,42 |
| Puntaje por bandas | Mora de 64 % (banda E) a 9 % (banda A) |
| Decisión con el modelo | Aprobando a todos: −800 unidades; con el punto de corte 0,19 (44 % aprobados): +135 |
| Modelo de campaña (evaluado en el futuro) | AUC 0,65 |
| Valor del modelo de campaña | Depende del costo por llamada: con costo 1 casi no aporta; con costo 3, llamar a todos pierde 6.731 y el modelo gana 2.437 |

## Cómo se hizo

**Parte 1: riesgo de crédito**
- Limpieza y traducción de las columnas del alemán, con verificación contra la documentación.
- Pruebas chi-cuadrado con V de Cramér y corrección de Holm; valor de información (IV).
- Regresión logística con validación cruzada de 5 grupos (sin `tipo_trabajo` y **sin sexo**: no se usa para decidir créditos).
- Puntaje tipo score de crédito en 5 bandas y punto de corte según ganancia y pérdida.

**Parte 2: campaña**
- Se excluye `duration` (solo se conoce después de llamar: fuga de información).
- Separación **por fecha** (70 % para entrenar, 30 % más reciente para evaluar). Las variables macroeconómicas se descartaron porque actúan como un reloj y empeoraban la predicción futura (AUC 0,61 frente a 0,65).
- Gradient boosting y curva de ganancia con análisis de sensibilidad al costo por llamada.

![Riesgo de crédito](docs/img/tablero_credito.png)
![Campaña](docs/img/tablero_campana.png)

## Limitaciones

- **Los supuestos económicos son del proyecto** (ganancia 1 y pérdida 5 por crédito; ingreso 10 y costo variable por llamada), no de un banco real.
- Solo 1.000 clientes de crédito: el AUC tiene un margen de error de varios puntos y el mejor punto de corte es una zona, no un valor exacto.
- Las variables se eligieron mirando los mismos datos con los que se validó, y el mejor punto de la campaña se calculó sobre el mismo periodo de prueba: ambos pueden ser algo optimistas.
- Las etiquetas de German Credit siguen la documentación de Kaggle.
- Todo son **asociaciones, no causas**; una decisión real debería probarse con un experimento A/B.
- Los dos conjuntos de datos son de bancos y épocas distintas; son dos decisiones del mismo tipo de banco, no los mismos clientes.

## Cómo ejecutarlo

```bash
pip install -r requirements.txt
streamlit run app.py
```

Los resultados exportados del cuaderno de Colab están en `datos/`.

## Estructura

```
├── app.py                         # tablero en Streamlit + Plotly
├── requirements.txt
├── .streamlit/config.toml         # tema oscuro verde
├── datos/                         # resultados exportados del cuaderno
├── docs/img/                      # capturas del tablero
└── notebooks/01_riesgo_credito_y_campana.ipynb
```

Herramientas: Python (pandas, NumPy, scikit-learn, SciPy, statsmodels) · Plotly · Streamlit · Google Colab
