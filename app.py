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
.mw-header {padding:16px 22px;background:linear-gradient(110deg,#eaf6f6,#f3f8fc);
            color:#345365;border-radius:12px;margin-bottom:6px}
.mw-header h1 {color:#153b50;font-size:1.9rem;letter-spacing:-.03em;padding:4px 0}
.mw-header small {color:#146e71;letter-spacing:.11em;font-weight:700}
</style>
""", unsafe_allow_html=True)


def de(wert, stellen=2):
    return f"{wert:,.{stellen}f}".translate(str.maketrans(",.", ".,"))


def volumen(q):
    if 0 < q < 0.005:
        return "&lt; 0,01 m³/h"
    return de(q, 2).rstrip("0").rstrip(",") + " m³/h"


def reset():
    for key in list(st.session_state):
        if key.startswith("mw_"):
            del st.session_state[key]


def flussbild(konzept, modul):
    """Zeichnet die Ströme aus derselben Bilanz wie die Ergebnistabelle."""
    hybrid = len(konzept.stufen) == 2
    daten = {name: (q, c) for name, q, c in konzept.stroeme()}
    teile = []

    def text(x, y, inhalt, farbe="#18384b", fett=False, anker="middle"):
        teile.append(f'<text x="{x}" y="{y}" text-anchor="{anker}" fill="{farbe}" '
                     f'font-weight="{700 if fett else 400}">{inhalt}</text>')

    def strom(x, y, name, farbe):
        q, c = daten[name]
        teile.append(f'<rect x="{x}" y="{y}" width="216" height="108" rx="10" '
                     f'fill="white" stroke="{farbe}" stroke-width="1.6"/>')
        text(x+108, y+23, name, farbe, True)
        text(x+108, y+45, volumen(q), farbe)
        for i, (stoff, stellen) in enumerate([("TDS", 1), ("Bor", 2)]):
            zeile = y + 71 + i*22
            text(x+15, zeile, stoff, anker="start")
            text(x+201, zeile, de(c[i], stellen) + " mg/L", fett=True, anker="end")

    def stufe(x, s):
        teile.append(f'<rect x="{x-70}" y="22" width="140" height="84" rx="10" fill="{BLAU}"/>')
        text(x, 47, s.name, "white", True)
        text(x, 69, f"Modul {modul}" if s.name == "NF" else "Umkehrosmose", "white")
        text(x, 91, de(s.druck, 1) + " bar", "white", True)

    def pfeil(pfad, x, y, farbe, unten=False):
        spitze = "l-5 -9 h10 Z" if unten else "l-9 -5 v10 Z"
        teile.append(f'<path d="{pfad}" fill="none" stroke="{farbe}" stroke-width="2.4"/>'
                     f'<path d="M{x} {y} {spitze}" fill="{farbe}"/>')

    uo = konzept.stufen[-1]
    strom(10, 10, "Rohwasser", BLAU)
    if hybrid:
        pfeil("M226 64 H267", 267, 64, BLAU)
        stufe(337, konzept.stufen[0])
        pfeil("M407 64 H448", 448, 64, BLAU)
        strom(448, 10, "NF-Permeat / UO-Feed", BLAU)
        pfeil("M664 64 H705", 705, 64, BLAU)
        stufe(775, uo)
        pfeil("M845 64 H884", 884, 64, GRUEN)
        strom(884, 10, "UO-Permeat / Produkt", GRUEN)
        for x, name in [(337, "NF-Konzentrat"), (775, "UO-Konzentrat")]:
            pfeil(f"M{x} 106 V150", x, 150, OCKER, True)
            strom(x-108, 150, name, OCKER)
        pfeil("M337 258 V298 H768", 768, 298, OCKER)
        pfeil("M775 258 V291", 775, 291, OCKER, True)
        teile.append(f'<circle cx="775" cy="298" r="5" fill="{OCKER}"/>')
        pfeil("M780 298 H884", 884, 298, OCKER)
        strom(884, 244, "Gesamtkonzentrat", OCKER)
    else:
        pfeil("M226 64 H340", 340, 64, BLAU)
        stufe(410, uo)
        pfeil("M480 64 H594", 594, 64, GRUEN)
        strom(594, 10, "UO-Permeat / Produkt", GRUEN)
        pfeil("M410 106 V202 H594", 594, 202, OCKER)
        strom(594, 148, "UO-Konzentrat", OCKER)

    # Gleicher Maßstab für beide Konzepte, die kürzere UO-Kette mittig ausrichten.
    links, hoehe = (0, 362) if hybrid else (-145, 266)
    titel = f"NF (Modul {modul}) + UO" if hybrid else "UO"
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{links} 0 1110 {hoehe}" '
           f'role="img" aria-label="Prozessfließbild {titel}" font-family="Arial, sans-serif" '
           f'font-size="16">'
           + "".join(teile) + "</svg>")
    st.subheader("Prozessfließbild · " + titel)
    st.image(svg, width="stretch")


def tabelle(df, datei):
    ansicht = df.copy()
    for spalte in df.select_dtypes("number"):
        ansicht[spalte] = df[spalte].map(lambda v: de(v, 2))
    st.dataframe(ansicht, hide_index=True, width="stretch")
    st.download_button("CSV herunterladen", df.to_csv(index=False, sep=";", decimal=",",
                       float_format="%.2f").encode("utf-8-sig"), datei, "text/csv", key=datei)


def diagramm(fig, einheit, key, modus="group"):
    fig.update_layout(height=350, margin=dict(t=40, b=15, l=12, r=12),
                      barmode=modus, yaxis_title=einheit, separators=",.",
                      legend=dict(orientation="h", y=1.02, yanchor="bottom"),
                      hovermode="x unified")
    fig.update_yaxes(rangemode="tozero", tickformat=",.2~f", hoverformat=",.2f")
    fig.update_traces(hovertemplate="%{y:,.2f}<extra>%{fullData.name}</extra>")
    st.plotly_chart(fig, width="stretch", key=key, config={"displaylogo": False})


with st.sidebar:
    st.header("Simulationseingaben")
    variante = st.radio("Anlagenkonzept", ["UO", "NF + UO"], index=1,
                        horizontal=True, key="mw_konzept")
    with st.expander("NF – Nanofiltration", expanded=True):
        modul = st.radio("Membranmodul", ["A", "B"], index=1, key="mw_modul",
                         horizontal=True, format_func=lambda m: "Modul " + m)
        druck = st.slider("NF-Druck [bar]", 4.0, 14.0, 5.0, 0.1, key="mw_druck")
    st.subheader("Rohwasser")
    zulauf = st.number_input("Zulaufvolumenstrom [m³/h]", min_value=0.01,
                             value=ZULAUF, step=10.0, format="%.2f", key="mw_zulauf")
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
    st.caption(f"{volumen(zulauf)} Zulauf · 50 % Ausbeute je Stufe")
    st.button("Standardwerte wiederherstellen", on_click=reset, width="stretch")

konzepte = {name: simuliere(modul, roh, druck, name == "NF + UO", zulauf)
            for name in ("UO", "NF + UO")}
aktiv = konzepte[variante]
st.markdown("""<div class="mw-header"><small>AIX-DEZI &nbsp; / &nbsp; STEP CONSULTING</small>
<h1>Meerwasserentsalzung</h1>Vergleich der Umkehrosmose mit und ohne vorgeschaltete Nanofiltration</div>""",
            unsafe_allow_html=True)
einzel, vergleich = st.tabs(["Bilanz & Stoffströme", "Konzeptvergleich"])

with einzel:
    flussbild(aktiv, modul)
    kennzahlen = [
        ("Wasserausbeute", de(100 * aktiv.menge / zulauf, 0) + " %"),
        ("TDS im Produkt", de(aktiv.produkt[0], 1) + " mg/L"),
        ("Bor im Produkt", de(aktiv.produkt[1], 2) + " mg/L"),
        ("Gesamt-SEC", de(aktiv.sec, 2) + " kWh/m³"),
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
                           text=[de(d[f"{stoff} [mg/L]"], 2) for d in daten], textposition="outside", cliponaxis=False))
    diagramm(konz, f"{stoff} [mg/L]", "stroeme")

with vergleich:
    uo, kombi = konzepte.values()
    st.subheader(f"UO und NF + UO mit Modul {modul}")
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
                        text=[de(v, 2) if v else "" for v in werte], textposition="inside")
        diagramm(fig, "kWh/m³ Produktwasser", "energie", "stack")
    with r:
        st.subheader("Wasserausbeute")
        fig = go.Figure()
        for name, farbe, werte in [("Produkt", GRUEN, [uo.menge, kombi.menge]),
                                    ("Konzentrat", OCKER, [zulauf-uo.menge, zulauf-kombi.menge])]:
            fig.add_bar(name=name, x=list(konzepte), y=werte, marker_color=farbe,
                        text=[volumen(v) for v in werte], textposition="inside")
        diagramm(fig, "Volumenstrom [m³/h]", "wasser", "stack")
    st.subheader("Gesamtrückhalt")
    fig = go.Figure()
    for (name, konzept), farbe in zip(konzepte.items(), (BLAU, GRUEN)):
        werte = 100 * konzept.rueckhalt
        fig.add_bar(name=name, x=list(STOFFE), y=werte, marker_color=farbe,
                    text=[de(v, 2) for v in werte], textposition="outside", cliponaxis=False)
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
