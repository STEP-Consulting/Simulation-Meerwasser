"""Streamlit-Prototyp für den Meerwassercase von AIX-DEZI."""
import hmac
import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from simulation import GRENZEN, STOFFE, ZULAUF, simuliere

st.set_page_config(page_title="AIX-DEZI · Meerwasser", page_icon="🌊", layout="wide",
                   initial_sidebar_state="expanded")

# Optionaler Zugriffsschutz für Testinstanzen. Keine Zugangsdaten im Repository.
password = os.getenv("APP_PASSWORD")
if not password:
    try:
        password = st.secrets.get("APP_PASSWORD")
    except FileNotFoundError:
        password = None
if password and not st.session_state.get("angemeldet"):
    st.title("AIX-DEZI · Meerwasserentsalzung")
    with st.form("login"):
        eingabe = st.text_input("Passwort", type="password")
        if st.form_submit_button("Anmelden"):
            if hmac.compare_digest(eingabe.encode(), str(password).encode()):
                st.session_state.angemeldet = True
                st.rerun()
            st.error("Bitte prüfe das Passwort.")
    st.stop()

BLAU = "#176B87"
GRUEN = "#07867E"
OCKER = "#AD5C21"
st.markdown("""
<style>
.block-container {max-width:1480px;padding-top:3rem;padding-bottom:3rem}
[data-testid="stMetric"] {border:1px solid #7595a54d;border-radius:12px;padding:12px 16px}
[data-testid="stMetricValue"] {font-size:clamp(1.2rem,2vw,1.85rem)}
.mw-header {border-left:5px solid #13847e;padding:12px 20px;background:#65b5c014;
            border-radius:0 12px 12px 0;margin-bottom:6px}
.mw-header h1 {font-size:1.9rem;letter-spacing:-.04em;padding:3px 0}
.mw-header small {color:#168b87;letter-spacing:.13em;font-weight:700}
.mw-flow {overflow-x:auto;background:#f4f9fb;border:1px solid #d5e5ea;
          border-radius:14px;padding:8px 12px}
.mw-flow svg {display:block;width:100%;min-width:675px}
</style>
""", unsafe_allow_html=True)


def de(wert, stellen=2):
    return f"{wert:,.{stellen}f}".translate(str.maketrans(",.", ".,"))


def reset():
    for key in list(st.session_state):
        if key.startswith("mw_"):
            del st.session_state[key]


def flussbild(konzept, modul):
    """Echte Volumenströme und Stufendrücke der gewählten Variante."""
    hybrid = len(konzept.stufen) == 2
    uo = konzept.stufen[-1]
    teile = []

    def box(x, y, titel, wert, farbe):
        teile.append(f"""<rect x="{x}" y="{y}" width="174" height="62" rx="10"
            fill="white" stroke="{farbe}" stroke-width="1.5"/>
            <text x="{x+87}" y="{y+24}" fill="{farbe}" font-weight="bold">{titel}</text>
            <text x="{x+87}" y="{y+46}" fill="#18384b">{wert}</text>""")

    def pfeil(pfad, farbe=BLAU):
        teile.append(f'<path d="{pfad}" fill="none" stroke="{farbe}" stroke-width="2" marker-end="url(#tip)"/>')

    def menge(q):
        return de(q, 0) + " m³/h"

    box(12, 16, "Meerwasser", menge(ZULAUF), BLAU)
    if hybrid:
        nf = konzept.stufen[0]
        pfeil("M186 47 H293")
        box(298, 16, f"NF · Modul {modul}", de(nf.druck, 1) + " bar", BLAU)
        pfeil("M472 47 H589")
        teile.append(f'<text x="531" y="34" fill="{BLAU}">{menge(uo.menge)}</text>')
        pfeil("M385 78 V159 H678", OCKER)
        teile.append(f'<text x="527" y="146" fill="{OCKER}">NF-Konzentrat · {menge(nf.menge-nf.produktmenge)}</text>')
    else:
        pfeil("M186 47 H589")
    box(594, 16, "Umkehrosmose", de(uo.druck, 1) + " bar", BLAU)
    pfeil("M768 47 H884", GRUEN)
    box(889, 16, "Produktwasser", menge(konzept.menge), GRUEN)
    pfeil("M681 78 V159 H884", OCKER)
    teile.append(f'<text x="785" y="115" fill="{OCKER}">UO · {menge(uo.menge-uo.produktmenge)}</text>')
    box(889, 128, "Gesamtkonzentrat" if hybrid else "UO-Konzentrat",
        menge(ZULAUF-konzept.menge), OCKER)
    svg = f"""<svg viewBox="0 0 1076 204" xmlns="http://www.w3.org/2000/svg" role="img"
    aria-label="Prozessfließbild mit Mengenströmen" font-family="Arial,sans-serif"
    font-size="15" text-anchor="middle">
    <defs><marker id="tip" markerWidth="7" markerHeight="7" refX="5" refY="3" orient="auto">
    <path d="M0 0 L6 3 L0 6Z" fill="#466879"/></marker></defs>{''.join(teile)}</svg>"""
    st.html('<div class="mw-flow">' + svg + '</div>')


def tabelle(df, datei):
    ansicht = df.copy()
    for spalte in df.select_dtypes("number"):
        ansicht[spalte] = df[spalte].map(lambda v: de(v, 3))
    st.dataframe(ansicht, hide_index=True, width="stretch")
    st.download_button("CSV herunterladen", df.to_csv(index=False, sep=";", decimal=",",
                       float_format="%.8f").encode("utf-8-sig"), datei, "text/csv", key=datei)


def diagramm(fig, einheit, key, modus="group"):
    fig.update_layout(height=350, margin=dict(t=40, b=15, l=12, r=12),
                      barmode=modus, yaxis_title=einheit, separators=",.",
                      legend=dict(orientation="h", y=1.02, yanchor="bottom"),
                      hovermode="x unified")
    fig.update_yaxes(rangemode="tozero")
    st.plotly_chart(fig, width="stretch", key=key, config={"displaylogo": False})


with st.sidebar:
    st.header("Simulationseingaben")
    variante = st.radio("Anlagenkonzept", ["UO allein", "NF + UO"], index=1,
                        horizontal=True, key="mw_konzept")
    with st.expander("NF – Nanofiltration", expanded=True):
        modul = st.radio("Membranmodul", ["A", "B"], index=1, key="mw_modul",
                         horizontal=True, format_func=lambda m: "Modul " + m)
        druck = st.slider("NF-Druck [bar]", 4.0, 14.0, 5.0, 0.1, key="mw_druck")
    st.subheader("Rohwasser")
    roh = []
    for stoff, (lo, hi), start, schritt in zip(STOFFE, GRENZEN[modul],
            (35000, 3.40, 764, 306), (100, 0.01, 1, 1)):
        key = "mw_" + stoff
        # Bei einem Modulwechsel nur Werte außerhalb der neuen Grenzen anpassen.
        aktuell = min(hi, max(lo, st.session_state.get(key, start)))
        if key in st.session_state:
            st.session_state[key] = aktuell
        roh.append(st.slider(f"{stoff} [mg/L]", lo, hi, start if key not in st.session_state else None,
                             schritt, key=key))
    st.caption("100 m³/h Zulauf · 50 % Ausbeute je Stufe")
    st.button("Standardwerte wiederherstellen", on_click=reset, width="stretch")

konzepte = {name: simuliere(modul, roh, druck, name == "NF + UO")
            for name in ("UO allein", "NF + UO")}
aktiv = konzepte[variante]
st.markdown(f"""<div class="mw-header"><small>AIX-DEZI &nbsp; / &nbsp; STEP CONSULTING</small>
<h1>Meerwasserentsalzung</h1>{variante} · Modul {modul} · {de(roh[0],0)} mg/L TDS im Zulauf</div>""",
            unsafe_allow_html=True)
einzel, vergleich = st.tabs(["Bilanz & Stoffströme", "Konzeptvergleich"])

with einzel:
    flussbild(aktiv, modul)
    kennzahlen = [
        ("Wasserausbeute", de(100 * aktiv.menge / ZULAUF, 0) + " %"),
        ("TDS im Produkt", de(aktiv.produkt[0], 1) + " mg/L"),
        ("Bor im Produkt", de(aktiv.produkt[1], 3) + " mg/L"),
        ("Gesamt-SEC", de(aktiv.sec, 3) + " kWh/m³"),
    ]
    for spalte, (titel, wert) in zip(st.columns(4), kennzahlen):
        spalte.metric(titel, wert)
    st.subheader("Wasser- und Stoffbilanz")
    daten = [{"Prozessstrom": name, "Q [m³/h]": q,
              **{f"{stoff} [mg/L]": v for stoff, v in zip(STOFFE, c)}}
             for name, q, c in aktiv.stroeme()]
    tabelle(pd.DataFrame(daten), f"Meerwasser_{modul}_{'NF_UO' if len(aktiv.stufen)==2 else 'UO'}.csv")
    st.subheader("Konzentration nach Prozessstrom")
    stoff = st.radio("Stoff", STOFFE, horizontal=True, label_visibility="collapsed")
    konz = go.Figure(go.Bar(x=[d["Prozessstrom"] for d in daten],
                           y=[d[f"{stoff} [mg/L]"] for d in daten],
                           marker_color=[OCKER if "Konzentrat" in d["Prozessstrom"] else
                                         GRUEN if "Produkt" in d["Prozessstrom"] else BLAU for d in daten],
                           text=[de(d[f"{stoff} [mg/L]"], 3) for d in daten], textposition="outside", cliponaxis=False))
    diagramm(konz, f"{stoff} [mg/L]", "stroeme")

with vergleich:
    uo, kombi = konzepte.values()
    st.subheader(f"UO allein und NF + UO mit Modul {modul}")
    st.caption(f"Identisches Rohwasser für beide Konzepte · NF-Druck {de(druck,1)} bar")
    ausgabe = []
    for name, konzept in konzepte.items():
        for stufe in konzept.stufen:
            ausgabe.append([name, stufe.name, stufe.sec, *stufe.rueckhalt * 100])
        ausgabe.append([name, "Gesamt", konzept.sec, *konzept.rueckhalt * 100])
    tabelle(pd.DataFrame(ausgabe, columns=["Konzept", "Stufe", "SEC [kWh/m³]",
             *[s + " [%]" for s in STOFFE]]), f"Vergleich_Modul_{modul}.csv")
    st.caption("SEC je m³ Stufenpermeat bzw. Endprodukt. Rückhalt bezogen auf den jeweiligen Stufenzulauf bzw. das Rohwasser.")
    l, r = st.columns(2)
    with l:
        st.subheader("Energie je m³ Endprodukt")
        fig = go.Figure()
        for name, farbe in [("UO", BLAU), ("NF", GRUEN)]:
            werte = [k.beitraege.get(name, 0) for k in konzepte.values()]
            fig.add_bar(name=name, x=list(konzepte), y=werte, marker_color=farbe,
                        text=[de(v, 3) if v else "" for v in werte], textposition="inside")
        diagramm(fig, "kWh/m³ Produktwasser", "energie", "stack")
    with r:
        st.subheader("Wasserausbeute")
        fig = go.Figure()
        for name, farbe, werte in [("Produkt", GRUEN, [uo.menge, kombi.menge]),
                                    ("Konzentrat", OCKER, [ZULAUF-uo.menge, ZULAUF-kombi.menge])]:
            fig.add_bar(name=name, x=list(konzepte), y=werte, marker_color=farbe,
                        text=[de(v, 0) + " m³/h" for v in werte], textposition="inside")
        diagramm(fig, "Volumenstrom [m³/h]", "wasser", "stack")
    st.subheader("Gesamtrückhalt")
    fig = go.Figure()
    for (name, konzept), farbe in zip(konzepte.items(), (BLAU, GRUEN)):
        werte = 100 * konzept.rueckhalt
        fig.add_bar(name=name, x=list(STOFFE), y=werte, marker_color=farbe,
                    text=[de(v, 3) for v in werte], textposition="outside", cliponaxis=False)
    fig.update_yaxes(range=[0, 112])
    diagramm(fig, "Rückhalt [%]", "rueckhalt")
    st.subheader("Qualität des Produktwassers")
    tabelle(pd.DataFrame([[name, *k.produkt] for name, k in konzepte.items()],
            columns=["Konzept", *[s+" [mg/L]" for s in STOFFE]]), f"Produktwasser_{modul}.csv")

st.info(" ".join(kombi.hinweise), icon="ℹ️")
with st.expander("Modellannahmen und Gültigkeitsbereich"):
    st.write("Grundlage ist die Meerwassersimulation 15-1. Je nach Modul verwendet die Arbeitsmappe "
             "eine eigene UO-Regression. Deshalb kann sich auch die UO-Referenz beim Modulwechsel ändern.")
    st.write("Die NF arbeitet mit 70 % Pumpenwirkungsgrad. Die UO-Rückhalte für Magnesium und Calcium "
             "sind mit je 99,5 % angesetzt. Der UO-Druck folgt dem jeweiligen Feed-TDS.")
    st.write("Bei 50 % Ausbeute je Stufe benötigt die Kombination 2 m³ NF-Permeat je m³ Endprodukt. "
             "Die Energieangaben enthalten keine zusätzliche Energierückgewinnung oder Nebenaggregate.")
    st.write("Das Modell beruht auf zwei NF-Feedmatrizen pro Modul. Frei kombinierte Eingaben können "
             "davon abweichen. Die Borprognose der UO ist vorläufig.")
