"""Streamlit-Prototyp für den Meerwassercase von AIX-DEZI."""
import hmac
import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Rechenmodell mit gemeinsamer UO-Referenz
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

STOFFE = ("TDS", "Bor", "Mg²⁺", "Ca²⁺")
GRENZEN = ((35000, 42000), (3.06, 3.78), (764, 1290), (306, 453))
NF_MESSBEREICHE = {
    "A": ((35000, 42000), (3.06, 3.40), (764, 1290), (306, 401)),
    "B": ((35000, 42000), (3.40, 3.78), (764, 1220), (306, 453)),
}
ZULAUF = 1000.0  # Standardwert in m³/h
AUSBEUTE = 0.50  # je Stufe
WIRKUNGSGRAD = 0.70
UO_IONEN = 0.995  # Modellannahme für Mg und Ca

# Druck [bar], dann je Stoff Feed und Permeat [mg/L] in der Reihenfolge STOFFE.
NF_DATEN = {
    "A": [
        (5, 34800, 30400, 3.06, 3, 1290, 741, 401, 287),
        (12, 34800, 27800, 3.06, 2.89, 1290, 542, 401, 239),
        (5, 34700, 29700, 3.4, 3.01, 764, 557, 306, 251),
        (12, 34700, 29700, 3.4, 3.08, 764, 462, 306, 234),
    ],
    "B": [
        (5, 34700, 27200, 3.4, 2.92, 764, 202, 306, 144),
        (12, 34700, 24900, 3.4, 3.08, 764, 123, 306, 107),
        (12, 27800, 20500, 3.78, 3.54, 1220, 10.9, 453, 17.4),
    ],
}
# UO: Druck, TDS-Paar, Bor-Paar und SEC [kWh/m³ Stufenpermeat].
REFERENZ = [
    (57.2, 35000, 166.9659894488673, 4.5, 0.71, 3.98),
    (66.7, 42000, 170.09593119417897, 4.5, 0.95, 4.64),
]
NACH_NF = {
    "A": [
        (61.9, 38333.3333333333, 188.87878787879, 3.93103448275862, 0.620689655172414, 4.31),
        (57.2, 35500, 169.351217869565, 3.5948275862069, 0.567183908045978, 3.98),
    ],
    "B": [
        (47.2, 30291.164658634538, 196.9734578384769, 3.527377521613832, 0.5569543455179736, 3.28),
        (46.2, 28393.574297188756, 129.3980599442219, 3.2291066282420746, 0.5098589413013803, 3.21),
    ],
}


def regression(daten, anzahl):
    """Je Stoff R = a + b * Feedkonzentration + d * Druck."""
    koeffizienten = []
    for i in range(anzahl):
        feed, permeat = daten[:, 1 + 2*i:3 + 2*i].T
        matrix = np.column_stack((np.ones(len(feed)), feed, daten[:, 0]))
        koeffizienten.append(np.linalg.lstsq(matrix, 1 - permeat / feed, rcond=None)[0])
    return np.array(koeffizienten).T


@lru_cache(maxsize=1)
def uo_modell():
    """MWUO1 bis MWUO6 jeweils einmal, analog zu Modell B, Zeilen 36–41."""
    uo = np.array(REFERENZ + NACH_NF["B"] + NACH_NF["A"])
    energie = np.polyfit(uo[:, 0], uo[:, -1], 1)
    return regression(uo, 2), energie


@lru_cache(maxsize=2)
def nf_modell(modul):
    return regression(np.array(NF_DATEN[modul]), 4)


@dataclass
class Stufe:
    name: str
    menge: float
    feed: np.ndarray
    druck: float
    sec: float
    rueckhalt: np.ndarray

    @property
    def permeat(self):
        return self.feed * (1 - self.rueckhalt)

    @property
    def produktmenge(self):
        return self.menge * AUSBEUTE

    @property
    def konzentrat(self):
        return (self.feed - AUSBEUTE * self.permeat) / (1 - AUSBEUTE)


@dataclass
class Konzept:
    stufen: list[Stufe]
    hinweise: list[str]

    @property
    def produkt(self):
        return self.stufen[-1].permeat

    @property
    def menge(self):
        return self.stufen[-1].produktmenge

    @property
    def rueckhalt(self):
        return 1 - self.produkt / self.stufen[0].feed

    @property
    def beitraege(self):
        return {s.name: s.sec * s.produktmenge / self.menge for s in self.stufen}

    @property
    def sec(self):
        return sum(self.beitraege.values())

    def stroeme(self):
        zulauf = self.stufen[0].menge
        yield "Rohwasser", zulauf, self.stufen[0].feed
        for stufe in self.stufen:
            name = "NF-Permeat / UO-Feed" if stufe.name == "NF" else "UO-Permeat / Produkt"
            yield name, stufe.produktmenge, stufe.permeat
            yield stufe.name + "-Konzentrat", stufe.menge - stufe.produktmenge, stufe.konzentrat
        if len(self.stufen) == 2:
            fracht = sum((s.menge - s.produktmenge) * s.konzentrat for s in self.stufen)
            yield "Gesamtkonzentrat", zulauf - self.menge, fracht / (zulauf - self.menge)


def simuliere(modul, roh, druck, mit_nf, zulauf=ZULAUF):
    if not np.isfinite(zulauf) or zulauf <= 0:
        raise ValueError("Der Zulaufvolumenstrom muss positiv und endlich sein.")
    if len(roh) != 4 or (mit_nf and (modul not in NF_DATEN or not 4 <= druck <= 14)):
        raise ValueError("Modul, Feed oder NF-Druck ungültig.")
    if any(not low <= wert <= high for wert, (low, high) in zip(roh, GRENZEN)):
        raise ValueError("Rohwasser außerhalb des Eingabebereichs.")
    uo, energie = uo_modell()
    feed = np.asarray(roh, dtype=float)
    menge = zulauf
    stufen = []
    hinweise = []
    if mit_nf:
        nf = nf_modell(modul)
        for stoff, wert, (lo, hi) in zip(STOFFE[1:], feed[1:], NF_MESSBEREICHE[modul][1:]):
            if not lo <= wert <= hi:
                bereich = f"{lo}–{hi}".replace(".", ",")
                hinweise.append(f"NF-Modul {modul} extrapoliert für {stoff} außerhalb von {bereich} mg/L.")
        werte = feed.copy()
        if modul == "A":
            werte[0] = np.clip(feed[0], 34700, 34800)
            hinweise.append("Modul A berechnet den TDS-Rückhalt am oberen Messwert von 34.800 mg/L. Für die Bilanz gilt der eingegebene TDS.")
        else:
            hinweise.append("Der TDS-Rückhalt für Modul B ist über die gemessenen 27.800–34.700 mg/L hinaus extrapoliert.")
        if not 5 <= druck <= 12:
            hinweise.append("Der NF-Druck liegt außerhalb der Messspanne von 5 bis 12 bar.")
        a, b, d = nf
        r = a + b * werte + d * druck
        if np.any((r < 0) | (r > 1)):
            hinweise.append("Das Modell begrenzt den NF-Rückhalt auf 0 bis 100 %.")
        sec = druck / (36 * WIRKUNGSGRAD * AUSBEUTE)
        stufe = Stufe("NF", menge, feed, druck, sec, np.clip(r, 0, 1))
        stufen.append(stufe)
        feed, menge = stufe.permeat, stufe.produktmenge

    punkt1, punkt2 = NACH_NF[modul] if mit_nf else REFERENZ
    faktor = (feed[0] - punkt1[1]) / (punkt2[1] - punkt1[1])
    if not 0 <= faktor <= 1:
        hinweise.append("Der UO-Druck ist aus dem TDS außerhalb der beiden UO-Stützpunkte extrapoliert.")
    p_uo = punkt1[0] + faktor * (punkt2[0] - punkt1[0])
    a, b, d = uo
    r = np.r_[a + b * feed[:2] + d * p_uo, UO_IONEN, UO_IONEN]
    if np.any((r < 0) | (r > 1)):
        hinweise.append("Das Modell begrenzt den UO-Rückhalt auf 0 bis 100 %.")
    stufen.append(Stufe("UO", menge, feed, p_uo, np.polyval(energie, p_uo), np.clip(r, 0, 1)))
    return Konzept(stufen, hinweise)

# Streamlit-Oberfläche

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
    for stoff, (lo, hi), start, schritt in zip(STOFFE, GRENZEN,
            (35000, 3.40, 764, 306), (100, 0.01, 1, 1)):
        key = "mw_" + stoff
        roh.append(st.slider(f"{stoff} [mg/L]", lo, hi, start,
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
             *[f"Rückhalt {s} [%]" for s in STOFFE]]), f"Vergleich_Modul_{modul}.csv")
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

if kombi.hinweise:
    st.info("NF + UO · " + " ".join(kombi.hinweise), icon="ℹ️")
with st.expander("Modellannahmen und Gültigkeitsbereich"):
    st.write("Die UO-Referenz bleibt bei gleichem Rohwasser für beide Module gleich. "
             "Die Regressionen für Rückhalt und Energie nutzen alle sechs UO-Simulationspunkte "
             "aus 15-1 und setzen vergleichbare UO-Bedingungen voraus. Nach NF wird der UO-Druck "
             "aus dem Permeat-TDS und den beiden Druckstützpunkten des jeweiligen Moduls berechnet.")
    st.write("Die NF arbeitet mit 70 % Pumpenwirkungsgrad. Die UO-Rückhalte für Magnesium und Calcium "
             "sind mit je 99,5 % angesetzt. Der UO-Druck folgt dem jeweiligen Feed-TDS.")
    st.write("Bei 50 % Ausbeute je Stufe benötigt die Kombination 2 m³ NF-Permeat je m³ Endprodukt. "
             "Die Energieangaben enthalten keine zusätzliche Energierückgewinnung oder Nebenaggregate.")
    st.write("Das Modell beruht auf zwei NF-Feedmatrizen pro Modul. Frei kombinierte Eingaben können "
             "davon abweichen. Die Borprognose der UO ist vorläufig.")

