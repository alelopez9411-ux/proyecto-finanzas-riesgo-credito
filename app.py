"""Tablero: riesgo de crédito y rentabilidad de campañas de un banco.

Los datos son resultados exportados del cuaderno de Colab (carpeta datos/).
Los supuestos económicos (ganancia, pérdida, costo por llamada) son
supuestos del proyecto, no datos de un banco real.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Banco: riesgo y campañas", page_icon="📊", layout="wide")

VERDE, CIAN, AMARILLO, TEAL = "#34D399", "#22D3EE", "#FFC928", "#1E4D45"
TEXTO, GRIS, GRILLA = "#EAF7F2", "#7FA39A", "#17323A"
AUC_CRED, GINI_CRED, KS_CRED, AUC_CAMP = 0.772, 0.545, 0.421, 0.648

st.markdown(
    f"""
<style>
.block-container {{ padding-top: 2rem; max-width: 1300px; }}
.hero {{ border:1px solid {GRILLA}; border-radius:18px; padding:26px 30px; margin-bottom:18px;
  background: linear-gradient(135deg,#050A0F 0%,#08151B 60%,#0B2A29 100%); }}
.hero .tag {{ color:{VERDE}; font:12px Consolas,monospace; letter-spacing:4px; }}
.hero h1 {{ margin:6px 0 4px 0; font-size:2.1rem; font-weight:800; color:{TEXTO}; }}
.hero p {{ margin:0; color:{GRIS}; }}
.kpi {{ background:#0B141C; border:1px solid {GRILLA}; border-radius:14px; padding:16px 18px; height:100%; }}
.kl {{ color:{GRIS}; font:12px Consolas,monospace; letter-spacing:2px; text-transform:uppercase; }}
.kv {{ color:{VERDE}; font-size:2.1rem; font-weight:800; line-height:1.2; }}
.kv.am {{ color:{AMARILLO}; }}
.kv.ci {{ color:{CIAN}; }}
.kn {{ color:#8FB3AA; font-size:0.85rem; }}
.nota {{ border-left:3px solid {VERDE}; padding:4px 14px; color:#CFE6DF; margin:8px 0 16px 0; }}
</style>
""",
    unsafe_allow_html=True,
)


def miles(x):
    return f"{x:,.0f}".replace(",", ".")


def kpi(label, valor, nota="", clase=""):
    return (f'<div class="kpi"><div class="kl">{label}</div>'
            f'<div class="kv {clase}">{valor}</div><div class="kn">{nota}</div></div>')


def estilo(fig, alto=380, titulo=None):
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#CFE6DF", family="Segoe UI, Inter, sans-serif"),
        margin=dict(l=10, r=10, t=55 if titulo else 20, b=10), height=alto,
        title=dict(text=titulo, font=dict(size=16, color=TEXTO)) if titulo else None,
        legend=dict(orientation="h", y=-0.2),
    )
    fig.update_xaxes(gridcolor=GRILLA, zeroline=False)
    fig.update_yaxes(gridcolor=GRILLA, zeroline=False)
    return fig


@st.cache_data
def cargar():
    d = Path(__file__).parent / "datos"
    return (pd.read_csv(d / "credito_resultados.csv"), pd.read_csv(d / "campana_prueba.csv"),
            pd.read_csv(d / "credito_iv.csv"), pd.read_csv(d / "credito_chi2.csv"))


cred, camp, iv, chi2 = cargar()
prob_c, mora_c = cred["prob_mora"].to_numpy(), cred["mora"].to_numpy()
orden_c = np.argsort(-camp["prob_aceptar"].to_numpy())
y_ord = camp["acepto"].to_numpy()[orden_c]
n_camp = len(y_ord)
llamadas = np.arange(1, n_camp + 1)

st.markdown(
    """<div class="hero"><div class="tag">PROYECTO · FINANZAS + MARKETING</div>
<h1>Un banco decide: ¿a quién le presta y a quién llama?</h1>
<p>Riesgo de crédito (German Credit, 1.000 clientes) y rentabilidad de una campaña telefónica
(Bank Marketing, 41.188 llamadas). Mueve los deslizadores: cada decisión cambia la plata.</p></div>""",
    unsafe_allow_html=True,
)

t1, t2, t3, t4 = st.tabs(["Resumen", "Riesgo de crédito", "Campaña", "Notas y límites"])

# ---------------------------------------------------------------- RESUMEN
with t1:
    c = st.columns(4)
    c[0].markdown(kpi("Mora general", f"{mora_c.mean()*100:.0f} %", "300 de 1.000 clientes"), unsafe_allow_html=True)
    c[1].markdown(kpi("Banda más riesgosa", "63 %", "mora de la banda E (200 clientes)", "am"), unsafe_allow_html=True)
    c[2].markdown(kpi("Banda más segura", "9 %", "mora de la banda A (200 clientes)", "ci"), unsafe_allow_html=True)
    c[3].markdown(kpi("Aceptación en el 10 % top", "44 %", "frente a 24,6 % del promedio"), unsafe_allow_html=True)
    st.write("")
    g1, g2 = st.columns(2)

    def gauge(valor, titulo, nota):
        f = go.Figure(go.Indicator(
            mode="gauge+number", value=valor, number=dict(font=dict(color=TEXTO), valueformat=".3f"),
            title=dict(text=titulo, font=dict(size=15, color=TEXTO)),
            gauge=dict(axis=dict(range=[0.5, 1], tickcolor=GRIS), bar=dict(color=VERDE),
                       bgcolor="#0B141C", bordercolor=GRILLA,
                       steps=[dict(range=[0.5, 0.7], color="#10222A"), dict(range=[0.7, 0.8], color="#143238"),
                              dict(range=[0.8, 1], color=TEAL)])))
        estilo(f, 330)
        f.update_layout(margin=dict(l=30, r=30, t=90, b=10))
        f.add_annotation(text=nota, x=0.5, y=-0.05, showarrow=False, font=dict(size=12, color=GRIS))
        return f

    g1.plotly_chart(gauge(AUC_CRED, "Modelo de crédito (AUC)", f"Gini {GINI_CRED} · KS {KS_CRED} · validación cruzada"),
                    use_container_width=True)
    g2.plotly_chart(gauge(AUC_CAMP, "Modelo de campaña (AUC)", "Evaluado en el futuro (últimos 30 % por fecha)"),
                    use_container_width=True)
    st.markdown(
        '<div class="nota"><b>Lectura rápida:</b> predecir quién no paga es más fácil (AUC 0,77) que predecir quién '
        'aceptará una campaña futura (0,65). El valor del modelo de campaña depende de cuánto cuesta cada llamada: '
        'míralo en la pestaña <i>Campaña</i>.</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- CRÉDITO
with t2:
    st.markdown("##### Supuestos del banco (puedes cambiarlos)")
    s1, s2, s3 = st.columns(3)
    gana = s1.slider("Ganancia por cliente que paga", 1, 10, 1)
    pierde = s2.slider("Pérdida por cliente en mora", 1, 20, 5)
    cortes = np.round(np.arange(0.05, 0.951, 0.01), 2)
    gan = np.array([gana * ((prob_c < t) & (mora_c == 0)).sum() - pierde * ((prob_c < t) & (mora_c == 1)).sum()
                    for t in cortes])
    mejor = float(cortes[gan.argmax()])
    corte = s3.slider("Aprobar si el riesgo es menor a…", 0.05, 0.95, mejor, 0.01,
                      help=f"Con estos supuestos, el mejor corte es {mejor:.2f}")
    apr = prob_c < corte
    g_sel = gana * (apr & (mora_c == 0)).sum() - pierde * (apr & (mora_c == 1)).sum()
    g_todos = gana * (mora_c == 0).sum() - pierde * (mora_c == 1).sum()

    k = st.columns(4)
    k[0].markdown(kpi("Ganancia con este corte", miles(g_sel), "unidades", "" if g_sel >= 0 else "am"), unsafe_allow_html=True)
    k[1].markdown(kpi("Aprobando a todos", miles(g_todos), "unidades", "am" if g_todos < 0 else ""), unsafe_allow_html=True)
    k[2].markdown(kpi("Clientes aprobados", f"{apr.mean()*100:.0f} %", f"{miles(apr.sum())} de 1.000", "ci"), unsafe_allow_html=True)
    k[3].markdown(kpi("Mora entre aprobados", f"{(mora_c[apr].mean()*100 if apr.any() else 0):.0f} %", "frente a 30 % general"), unsafe_allow_html=True)
    st.write("")

    a, b = st.columns([3, 2])
    f = go.Figure(go.Scatter(x=cortes, y=gan, mode="lines", line=dict(color=VERDE, width=3), name="Ganancia"))
    f.add_hline(y=0, line_color=GRIS, line_width=1)
    f.add_vline(x=corte, line_dash="dot", line_color=AMARILLO)
    estilo(f, 360, "Ganancia del banco según el punto de corte")
    f.update_xaxes(title="Aprobar si el riesgo es menor a…")
    f.update_yaxes(title="Ganancia (unidades)")
    a.plotly_chart(f, use_container_width=True)

    nb_ap = int((apr & (mora_c == 0)).sum()); nm_ap = int((apr & (mora_c == 1)).sum())
    nb_re = int((~apr & (mora_c == 0)).sum()); nm_re = int((~apr & (mora_c == 1)).sum())
    d = go.Figure(go.Pie(
        labels=["Aprobados que pagan", "Aprobados en mora", "Rechazados que pagaban", "Rechazados en mora (evitados)"],
        values=[nb_ap, nm_ap, nb_re, nm_re], hole=0.62, sort=False, textinfo="percent",
        marker=dict(colors=[VERDE, AMARILLO, "#3B6F7A", TEAL], line=dict(color="#050A0F", width=3))))
    estilo(d, 360, "¿Qué pasa con este corte?")
    d.update_layout(legend=dict(orientation="v", x=1.0, y=0.5))
    b.plotly_chart(d, use_container_width=True)

    c1, c2 = st.columns(2)
    banda = (cred.groupby("banda").agg(clientes=("mora", "size"), mora=("mora", "mean")).reset_index())
    orden_b = ["A (menos riesgo)", "B", "C", "D", "E (más riesgo)"]
    banda["banda"] = pd.Categorical(banda["banda"], orden_b, ordered=True)
    banda = banda.sort_values("banda")
    colores = [VERDE, "#5ED3A6", "#B6D96A", "#FFC928", "#FF9F43"]
    fb = go.Figure(go.Bar(x=banda["banda"].astype(str), y=banda["mora"] * 100, marker_color=colores,
                          text=[f"{v*100:.0f} %" for v in banda["mora"]], textposition="outside",
                          customdata=banda["clientes"],
                          hovertemplate="%{x}<br>Mora: %{y:.1f} %<br>Clientes: %{customdata}<extra></extra>"))
    estilo(fb, 360, "El puntaje ordena el riesgo: mora por banda")
    fb.update_yaxes(title="% en mora", range=[0, 75])
    c1.plotly_chart(fb, use_container_width=True)

    variables = ["cuenta_corriente", "historial_credito", "ahorros", "proposito", "antiguedad_empleo",
                 "vivienda", "propiedad", "otros_planes_cuotas"]
    var = c2.selectbox("Mora según…", variables, format_func=lambda s: s.replace("_", " "))
    tv = cred.groupby(var).agg(clientes=("mora", "size"), mora=("mora", "mean")).reset_index()
    tv = tv.sort_values("mora")
    fv = go.Figure(go.Bar(y=tv[var], x=tv["mora"] * 100, orientation="h",
                          marker=dict(color=tv["mora"] * 100, colorscale=[[0, VERDE], [1, AMARILLO]]),
                          text=[f"{v*100:.0f} % · n={n}" for v, n in zip(tv["mora"], tv["clientes"])],
                          textposition="outside", cliponaxis=False,
                          customdata=tv["clientes"],
                          hovertemplate="%{y}<br>Mora: %{x:.1f} %<br>Clientes: %{customdata}<extra></extra>"))
    estilo(fv, 360, f"Mora según {var.replace('_', ' ')}")
    fv.add_vline(x=mora_c.mean() * 100, line_dash="dot", line_color=GRIS)
    fv.update_xaxes(title="% en mora", range=[0, 85])
    c2.plotly_chart(fv, use_container_width=True)
    st.caption("Los grupos con pocos clientes (n pequeño) tienen mucho margen de error: no los leas como regla.")

    with st.expander("¿Qué variables importan? (chi-cuadrado, V de Cramér e IV)"):
        tabla = chi2[["variable", "chi2", "gl", "V_Cramer", "p_holm"]].merge(
            iv[["variable", "IV", "poder"]], on="variable")
        tabla["p_holm"] = tabla["p_holm"].map(lambda x: "<0,0001" if x < 0.0001 else f"{x:.4f}".replace(".", ","))
        st.dataframe(tabla, hide_index=True, use_container_width=True)
        st.caption("p de Holm: corrección por probar muchas variables a la vez. "
                   "IV alto en cuenta corriente: se conoce antes de dar el crédito, no es fuga de información.")

# ---------------------------------------------------------------- CAMPAÑA
with t3:
    st.markdown("##### Supuestos de la campaña (puedes cambiarlos)")
    s1, s2 = st.columns(2)
    ingreso = s1.slider("Ingreso por cliente que acepta", 5, 30, 10)
    costo = s2.slider("Costo por llamada", 1.0, 10.0, 3.0, 0.5,
                      help="A partir de ~20 % del ingreso, llamar a todos empieza a perder dinero")
    ganancia = ingreso * np.cumsum(y_ord) - costo * llamadas
    azar = (ingreso * y_ord.mean() - costo) * llamadas
    kk = int(ganancia.argmax())
    base = y_ord.mean()

    k = st.columns(4)
    k[0].markdown(kpi("Llamar a todos", miles(ganancia[-1]), "unidades", "am" if ganancia[-1] < 0 else ""), unsafe_allow_html=True)
    k[1].markdown(kpi("Con el modelo (mejor punto)", miles(ganancia[kk]), f"llamando al {(kk+1)/n_camp*100:.0f} % con más probabilidad"), unsafe_allow_html=True)
    k[2].markdown(kpi("Diferencia", miles(ganancia[kk] - ganancia[-1]), "unidades que aporta el modelo", "ci"), unsafe_allow_html=True)
    k[3].markdown(kpi("Probabilidad mínima", f"{costo/ingreso*100:.0f} %", "para que una llamada valga la pena"), unsafe_allow_html=True)
    st.write("")

    paso = max(1, n_camp // 300)
    x = (llamadas / n_camp * 100)[::paso]
    f = go.Figure()
    f.add_trace(go.Scatter(x=x, y=ganancia[::paso], name="Con el modelo", line=dict(color=VERDE, width=3)))
    f.add_trace(go.Scatter(x=x, y=azar[::paso], name="Al azar", line=dict(color=AMARILLO, dash="dot")))
    f.add_hline(y=0, line_color=GRIS, line_width=1)
    f.add_trace(go.Scatter(x=[(kk + 1) / n_camp * 100], y=[ganancia[kk]], mode="markers", name="Mejor punto",
                           marker=dict(size=12, color="#E8FFF6", line=dict(color=VERDE, width=3))))
    estilo(f, 380, "Ganancia según a cuántos clientes llamamos")
    f.update_xaxes(title="% de clientes llamados (de mayor a menor probabilidad)")
    f.update_yaxes(title="Ganancia (unidades)")

    costos = np.arange(1, 8.1, 1.0)
    todos, mejor_m = [], []
    for cst in costos:
        g = ingreso * np.cumsum(y_ord) - cst * llamadas
        todos.append(g[-1]); mejor_m.append(g.max())
    fs = go.Figure()
    fs.add_trace(go.Bar(x=costos, y=todos, name="Llamar a todos", marker_color=AMARILLO))
    fs.add_trace(go.Bar(x=costos, y=mejor_m, name="Con el modelo", marker_color=VERDE))
    fs.update_layout(barmode="group")
    estilo(fs, 380, "¿Cuándo vale la pena el modelo? Según el costo por llamada")
    fs.update_xaxes(title="Costo por llamada", dtick=1)
    fs.update_yaxes(title="Ganancia (unidades)")

    a, b = st.columns(2)
    a.plotly_chart(f, use_container_width=True)
    b.plotly_chart(fs, use_container_width=True)

    dec = pd.qcut(np.arange(n_camp), 10, labels=[f"{i}" for i in range(1, 11)])
    tasa = pd.Series(y_ord).groupby(dec, observed=True).mean() * 100
    fd = go.Figure(go.Bar(x=tasa.index, y=tasa.values, marker=dict(color=tasa.values, colorscale=[[0, TEAL], [1, VERDE]]),
                          text=[f"{v:.0f} %" for v in tasa.values], textposition="outside"))
    fd.add_hline(y=base * 100, line_dash="dot", line_color=AMARILLO,
                 annotation_text=f"Promedio {base*100:.1f} %", annotation_font_color=AMARILLO)
    estilo(fd, 340, "Aceptación por décil de probabilidad (1 = más probable)")
    fd.update_xaxes(title="Décil de clientes según el modelo")
    fd.update_yaxes(title="% que acepta", range=[0, 60])
    st.plotly_chart(fd, use_container_width=True)
    st.markdown('<div class="nota">El modelo ordena razonablemente (el décil 1 acepta ~44 %, frente al ~25 % promedio y '
                'los últimos deciles bajan a 11-15 %), aunque no es perfecto: el décil 2 cae a 23 %. '
                'Su valor en dinero depende de que llamar cueste lo suficiente.</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- NOTAS
with t4:
    st.markdown(
        """
### Datos
- **Crédito:** German Credit Data (Kaggle/UCI), 1.000 clientes, 30 % en mora. Las etiquetas de los códigos siguen la
  documentación de Kaggle; se verificó que los patrones fueran coherentes.
- **Campaña:** Bank Marketing (banco portugués, 2008-2010), 41.188 llamadas. Se separó **por fecha**: las primeras 70 %
  para entrenar y las últimas 30 % (12.357 llamadas) para evaluar.

### Decisiones de método
- No se usa **sexo** para decidir créditos (la columna se excluyó del modelo).
- Se excluye `duration` de la campaña: solo se conoce después de llamar (fuga de información).
- Se excluyeron las variables macroeconómicas: funcionan como "reloj" y empeoraban la predicción en el futuro (AUC 0,61 vs 0,65).

### Límites
- **Los supuestos económicos son del proyecto**, no de un banco real (ganancia 1, pérdida 5; ingreso 10 y costo por llamada ajustable).
- Solo 1.000 clientes de crédito: el AUC (0,77) tiene un margen de error de varios puntos y el mejor corte es una zona, no un valor exacto.
- Se eligieron variables mirando los mismos datos con los que se validó, lo que puede inflar un poco el resultado.
- El mejor punto de la campaña se calculó viendo el mismo periodo de prueba: es algo optimista.
- Las probabilidades del modelo de campaña **no están calibradas** para el periodo de prueba (la aceptación pasó de 5,6 % a 24,6 %): solo se usa el **orden** de los clientes, no la probabilidad como cifra.
- Todo son **asociaciones**, no causas. Cualquier decisión real debería probarse con un experimento A/B.
- Los dos conjuntos de datos son de bancos y épocas distintas: se presentan como dos decisiones del mismo tipo de banco, no como los mismos clientes.
"""
    )
