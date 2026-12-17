
Gemini
Neuer Chat
Mediathek
Bilder
Geplant
Anpassen

Mehr
Neues Notebook
Meerwasserentsalzung App Optimierung
GitHub-Bereitung der App
Warnungen nutzerfreundlicher gestalten
Streamlit-Code-Analyse
Streamlit-Code Optimierung & Visualisierung
Parameteranpassung Streamlit App
BAföG und Geschwistereinkommen
Brackwasser-Simulationskern Logik
Sicherheit in Valparaíso
Fehler bei spezifischen Kosten
Wann beginnt Ergrauen?
Streamlit-Code-Fehlerbehebung
FCDI: Dilutat oder Konzentrat
Die drei Prinzen
Berufsbild des Wirtschaftsingenieurs
Deponiesickerwasser-Simulation Code-Optimierung
Migration der Streamlit-Abwassersimulation
HP OfficeJet Pro 9730e Internetproblem
Python Code Korrektur Streamlit App
Tombola-Lose: Kaufen vs. Selbstmachen
Spanisch-Zoom-Meeting-Vorbereitung für Projekt in Bolivien
Quellen auf wissenschaftlichen Postern zitieren
Reisedauer für Patagonien planen
BAföG-Verlängerung bei Masterarbeit im Sommersemester
Excel-Daten für Diagramm aufbereiten
Outfit-Ideen für Motto-Party
Flug nach Vietnam über Doha
PDF-Analyse und Kennzahlen-Übersicht
SVG-Fließbild Code-Optimierung
Rechteckige Grafik auf Posterformat
Optimierung einer Streamlit-Wasseraufbereitungs-App
Streamlit Ressourcen-Limits und Speicheroptimierung
E-Methanol-Produktion in Port Said

Aktivitäten
Nürnberg, Deutschland
Anhand deiner IP-Adresse
Unterhaltung mit Gemini
ok ich hab hier ein programm simuliert, das ich in einigen aspekten noch verbessern will, aber hier ist vorerst mal der code: """Streamlit-Prototyp für den Meerwassercase von AIX-DEZI."""

import hmac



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

ZULAUF = 1000.0 # Standardwert in m³/h

AUSBEUTE = 0.50 # je Stufe

WIRKUNGSGRAD = 0.70

UO_IONEN = 0.995 # Modellannahme für Mg und Ca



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



# Zugang ausschliesslich ueber Streamlit Secrets wie im Brackwasser-Case.

try:

password = st.secrets.get("password", st.secrets.get("APP_PASSWORD"))

except FileNotFoundError:

password = None



if not isinstance(password, str) or not password.strip():

st.error("Zugang gesperrt. Bitte in Streamlit Secrets ein Passwort hinterlegen.")

st.stop()



if not st.session_state.get("meerwasser_angemeldet"):

st.title("AIX-DEZI · Meerwasserentsalzung")

with st.form("login"):

eingabe = st.text_input("Passwort", type="password")

if st.form_submit_button("Anmelden"):

if hmac.compare_digest(eingabe.encode(), password.encode()):

st.session_state.meerwasser_angemeldet = True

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





MODULE = ("A", "B")

STANDARD_MODUL = "B"

STANDARD_DRUCK = 5.0

STANDARD_ROHWASSER = (35000, 3.40, 764, 306)





def reset():

# Nur Eingaben zuruecksetzen, das Anlagenkonzept bleibt ausgewaehlt.

st.session_state["mw_modul"] = STANDARD_MODUL

st.session_state["mw_druck"] = STANDARD_DRUCK

st.session_state["mw_zulauf"] = ZULAUF

for stoff, wert in zip(STOFFE, STANDARD_ROHWASSER):

st.session_state["mw_" + stoff] = wert





def klassisches_svg(konzept, modul):

"""Gemeinsamer Maßstab und Stromdaten aus der Wasser- und Stoffbilanz."""

hybrid = len(konzept.stufen) == 2

daten = {name: (q, c) for name, q, c in konzept.stroeme()}

hoehe = 355 if hybrid else 250

teile = [

f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1320 {hoehe}" '

'font-family="Segoe UI, Arial, sans-serif" fill="#142939">',

'<rect width="100%" height="100%" fill="white"/>',

]



def text(x, y, wert, groesse=16, gewicht=400, anker="start", farbe="#142939"):

teile.append(f'<text x="{x}" y="{y + groesse * 0.34}" font-size="{groesse}" '

f'font-weight="{gewicht}" text-anchor="{anker}" fill="{farbe}">{wert}</text>')



def strom(x, y, name, titel=None):

q, c = daten[name]

text(x, y, titel or name, 18, 700)

menge = volumen(q).removesuffix(" m³/h")

zeilen = [("Volumenstrom", menge, "m³/h"),

("TDS", de(c[0], 1), "mg/L"), ("Bor", de(c[1], 2), "mg/L")]

for i, (label, wert, einheit) in enumerate(zeilen):

pos = y + 28 + 23*i

text(x, pos, label, 15, farbe="#536877")

text(x+170, pos, wert, 16 if len(wert) <= 8 else 13, 600, "end")

text(x+178, pos, einheit, 15, farbe="#536877")



def stufe(x, s):

teile.append(f'<rect x="{x-74}" y="81" width="148" height="88" rx="8" '

'fill="white" stroke="#151d22" stroke-width="1.8"/>')

text(x, 105, s.name, 21, 700, "middle")

text(x, 129, "Nanofiltration" if s.name == "NF" else "Umkehrosmose", 15, 400, "middle")

zusatz = f"Modul {modul} · " if s.name == "NF" else ""

text(x, 151, zusatz + de(s.druck, 1) + " bar", 14, 400, "middle")



def leitung(pfad, x=None, y=None):

teile.append(f'<path d="{pfad}" fill="none" stroke="#142939" stroke-width="2"/>')

if x is not None:

teile.append(f'<path d="M{x} {y} l-10 -4 v8 Z"/>')



uo = 792 if hybrid else 605

strom(32, 87, "Rohwasser")

ziel = 301 if hybrid else uo-74

leitung(f"M260 125 H{ziel}", ziel, 125)

if hybrid:

stufe(375, konzept.stufen[0])

leitung("M449 125 H718", 718, 125)

strom(475, 20, "NF-Permeat / UO-Feed", "NF-Permeat")

stufe(uo, konzept.stufen[-1])

leitung(f"M{uo+74} 106 h25 q12 0 12 -12 V75 q0 -12 12 -12 H1040", 1040, 63)

strom(1068, 25, "UO-Permeat / Produkt", "Produkt")

if hybrid:

leitung("M375 169 V279 q0 12 12 12 H1040", 1040, 291)

leitung("M792 169 V291")

teile.append('<circle cx="792" cy="291" r="5"/>')

strom(475, 185, "NF-Konzentrat")

strom(818, 185, "UO-Konzentrat")

strom(1068, 253, "Gesamtkonzentrat")

else:

leitung(f"M{uo+74} 144 h25 q12 0 12 12 V175 q0 12 12 12 H1040", 1040, 187)

strom(1068, 149, "UO-Konzentrat")

return "".join(teile) + "</svg>"





def flussbild(konzept, modul):

titel = f"NF (Modul {modul}) + UO" if len(konzept.stufen) == 2 else "UO"

st.subheader("Prozessfließbild · " + titel)

st.image(klassisches_svg(konzept, modul), width="stretch")





def tabelle(df, datei):

ansicht = df.copy()

for spalte in df.select_dtypes("number"):

ansicht[spalte] = df[spalte].map(lambda v: de(v, 2))

if "Stufe" in ansicht.columns:

gesamtzeilen = ansicht.index[ansicht["Stufe"] == "Gesamt"]

ansicht = ansicht.style.set_properties(

subset=pd.IndexSlice[gesamtzeilen, :],

**{"background-color": "#E4F4F2", "color": "#124E52", "font-weight": "bold"})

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





def vergleich_diagramm(uo, kombi):

"""Je Konzept vier Stoffbalken (links) und ein SEC-Balken (rechts)."""

fig = go.Figure()

farben = {"NF": "#058379", "UO": "#174F78"}

namen = {"NF": "Nanofiltration (NF)", "UO": "Umkehrosmose (UO)"}

x_stoff = []

x_sec = []

daten = {"y": [], "y2": []}

for start, titel, k in [(0, "UO", uo), (6, "NF + UO", kombi)]:

nf_pp = 100 * k.stufen[0].rueckhalt if len(k.stufen) == 2 else np.zeros(len(STOFFE))

for i, stoff in enumerate(STOFFE):

x_stoff.append(start + i)

daten["y"].append((titel, stoff, 100 * k.rueckhalt[i], nf_pp[i]))

x_sec.append(start + len(STOFFE))

daten["y2"].append((titel, "SEC", k.sec, k.beitraege.get("NF", 0)))

fig.add_annotation(x=start + 2, y=0, yref="paper", yshift=-51,

text=f"<b>{titel}</b>", showarrow=False, font_size=16)

fig.add_vline(x=5, line_width=1, line_color="#97ABB5", line_dash="dot")



for achse, xs in [("y", x_stoff), ("y2", x_sec)]:

energie = achse == "y2"

einheit = "kWh/m³" if energie else "PP"

suffix = "" if energie else " %"

for x, (_, _, gesamt, _) in zip(xs, daten[achse]):

fig.add_annotation(x=x, y=gesamt, yref=achse, showarrow=False,

text=f"<b>{de(gesamt)}{suffix}</b>", yshift=14,

font=dict(size=13, color="#B5570D") if energie else dict(size=13))

for stufe in ("NF", "UO"):

werte, texte, details = [], [], []

for titel, parameter, gesamt, nf in daten[achse]:

# Nur die Beschriftung ausgleichen. Balkenhöhen bleiben ungerundet.

wert = nf if stufe == "NF" else gesamt - nf

anzeige = round(nf, 2) if stufe == "NF" else round(gesamt, 2) - round(nf, 2)

werte.append(wert)

texte.append(de(anzeige) if wert >= (0.4 if energie else 7) else "")

details.append([titel, parameter, de(wert, 4), de(gesamt, 4)])

fig.add_bar(x=xs, y=werte, yaxis=achse, width=0.76,

name=namen[stufe], legendgroup=stufe, showlegend=not energie,

marker_color=farben[stufe], text=texte, textangle=0,

textposition="inside", insidetextanchor="middle",

textfont=dict(size=14, color="white"), customdata=details,

hovertemplate=("<b>%{customdata[0]} · %{customdata[1]}</b><br>" +

stufe + ": %{customdata[2]} " + einheit +

"<br>Gesamt: %{customdata[3]}" +

(" kWh/m³" if energie else " %") + "<extra></extra>"))



maximum = max(6, int(np.ceil(max(uo.sec, kombi.sec) * 1.12)))

fig.update_layout(

barmode="stack", height=510, separators=",.", hovermode="closest",

margin=dict(t=65, b=80, l=12, r=12),

legend=dict(orientation="h", x=0.5, xanchor="center", y=1.03,

yanchor="bottom", traceorder="normal", itemclick=False, itemdoubleclick=False),

uniformtext=dict(minsize=10, mode="hide"),

xaxis=dict(tickmode="array", tickvals=list(range(5)) + list(range(6, 11)),

ticktext=[*STOFFE, "<b>SEC</b>"] * 2, range=[-0.65, 10.65],

showgrid=False, zeroline=False, fixedrange=True),

yaxis=dict(title="Gesamtrückhalt [%]", range=[0, 115], dtick=20, fixedrange=True),

yaxis2=dict(title="SEC [kWh/m³ Endprodukt]", overlaying="y", side="right",

range=[0, maximum], dtick=1, showgrid=False, zeroline=False,

color="#B5570D", fixedrange=True))

return fig





with st.sidebar:

st.header("Simulationseingaben")

variante = st.radio("Anlagenkonzept", ["UO", "NF + UO"], index=1,

horizontal=True, key="mw_konzept")

with st.expander("NF – Nanofiltration", expanded=True):

modul = st.radio("Membranmodul", MODULE, index=MODULE.index(STANDARD_MODUL), key="mw_modul",

horizontal=True, format_func=lambda m: "Modul " + m)

druck = st.slider("NF-Druck [bar]", 4.0, 14.0, STANDARD_DRUCK, 0.1, key="mw_druck")

st.subheader("Rohwasser")

zulauf = st.number_input("Zulaufvolumenstrom [m³/h]", min_value=0.01,

value=ZULAUF, step=10.0, format="%.2f", key="mw_zulauf")

roh = []

for stoff, (lo, hi), start, schritt in zip(STOFFE, GRENZEN,

STANDARD_ROHWASSER, (100, 0.01, 1, 1)):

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

flussbild(aktiv, modul)



einzel, vergleich = st.tabs(["Bilanz & Stoffströme", "Konzeptvergleich"])



with einzel:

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

st.subheader("Gesamtrückhalt und Energieverbrauch")

st.caption(f"Modul {modul} · NF-Druck {de(druck, 1)} bar · Rohwasser in mg/L · " +

" / ".join(f"{s} {de(v, 2 if s == 'Bor' else 0)}" for s, v in zip(STOFFE, roh)))

st.plotly_chart(vergleich_diagramm(uo, kombi), width="stretch", key="mw_gesamtvergleich",

config={"displaylogo": False, "toImageButtonOptions": {

"filename": f"Meerwasser_Modul_{modul}_Vergleich", "width": 1300,

"height": 550, "scale": 2}})

st.caption("Über den Säulen steht der Gesamtwert. Links gilt der Rückhalt in %, "

"mit Stufenbeiträgen in Prozentpunkten (PP) bezogen auf das Rohwasser. "

"Rechts gilt die SEC je m³ Endprodukt. Rundungsdifferenzen sind im angezeigten "

"UO-Anteil ausgeglichen. Die Detailwerte erscheinen beim Überfahren der Säulen.")

l, r = st.columns(2)

with l:

st.subheader("Energie je m³ Endprodukt")

fig = go.Figure()

for name, farbe in [("UO", BLAU), ("NF", GRUEN)]:

werte = [k.beitraege.get(name, 0) for k in konzepte.values()]

anzeige = [round(k.sec, 2) - round(k.beitraege.get("NF", 0), 2)

if name == "UO" else v for k, v in zip(konzepte.values(), werte)]

fig.add_bar(name=name, x=list(konzepte), y=werte, marker_color=farbe,

text=[de(v, 2) if v else "" for v in anzeige], textposition="inside")

diagramm(fig, "kWh/m³ Produktwasser", "energie", "stack")

with r:

st.subheader("Wasserausbeute")

fig = go.Figure()

for name, farbe, werte in [("Produkt", GRUEN, [uo.menge, kombi.menge]),

("Konzentrat", OCKER, [zulauf-uo.menge, zulauf-kombi.menge])]:

fig.add_bar(name=name, x=list(konzepte), y=werte, marker_color=farbe,

text=[volumen(v) for v in werte], textposition="inside")

diagramm(fig, "Volumenstrom [m³/h]", "wasser", "stack")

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

Der Prototyp hat bereits eine sehr saubere Struktur: Die Trennung zwischen physikalischem Rechenmodell (Stufe, Konzept, simuliere) und der Streamlit-UI ist klar umgesetzt, die Datenhaltung über Dataclasses funktioniert gut und die Visualisierungen (insbesondere das dynamisch generierte SVG-Fließbild und die gestapelten Vergleichsdiagramme) sind durchdacht.

Bevor wir tiefer einsteigen, fallen beim ersten Durchsehen bereits ein paar konkrete Stellen im Code auf, die wir gezielt verbessern könnten:

UI/UX im Vergleichs-Tab: Das große vergleich_diagramm zeigt bereits die SEC (Energie) sowie die Ausbeute indirekt über die Bilanz, direkt darunter folgen aber noch einmal zwei

Du hast diese Antwort angehalten
"""AIX-DEZI, Fall 3. Stützpunkte und Gleichungen aus E190(TP05)15-1, Daten A/B und Modell A/B."""

from dataclasses import dataclass

from functools import lru_cache



import numpy as np



STOFFE = ("TDS", "Bor", "Mg²⁺", "Ca²⁺")

GRENZEN = ((35000, 42000), (3.06, 3.78), (764, 1290), (306, 453))

NF_MESSBEREICHE = {

"A": ((35000, 42000), (3.06, 3.40), (764, 1290), (306, 401)),

"B": ((35000, 42000), (3.40, 3.78), (764, 1220), (306, 453)),

}

ZULAUF = 1000.0 # Standardwert in m³/h

AUSBEUTE = 0.50 # je Stufe

WIRKUNGSGRAD = 0.70

UO_IONEN = 0.995 # Modellannahme für Mg und Ca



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

Dein Rechenmodell ist bereits sauber in Datenstrukturen (Stufe, Konzept), Regressionsfunktionen und die eigentliche Bilanzlogik (simuliere) aufgeteilt. Da du keinen konkreten Wunsch genannt hast, sind hier die wichtigsten Verbesserungshebel für Stabilität, Physik/Modellierung und Wartbarkeit:

1. Kritische Stellen & Modell-Fallstricke
Lineare Interpolation des UO-Drucks (p_uo):
Aktuell berechnest du faktor = (feed[0] - punkt1[1]) / (punkt2[1] - punkt1[1]) und interpolierst p_uo linear zwischen zwei Stützpunkten. Wenn punkt2[1] == punkt1[1] wäre, gäbe es eine Division durch Null. Außerdem sollte klar sein, ob der osmotische Druck / Feed-TDS linear oder über eine eigene Regression aus den Stützpunkten abgeleitet werden soll.

Eingabevalidierung vs. Stützpunkt-Grenzen (GRENZEN vs. NF_MESSBEREICHE):
In simuliere prüfst du roh gegen GRENZEN (z. B. TDS bis 42000), während in NF_DATEN für Modul A TDS nur bis 34800 und für Modul B bis 34700 vorkommt. Das fängst du zwar über hinweise ab – bei Modul A wird werte[0] aber immer geclippt (np.clip(feed[0], 34700, 34800)) und fügt jedes Mal denselben Hinweis hinzu, selbst wenn feed[0] im Bereich 34700–34800 liegt.

Rückhalt-Begrenzung (np.clip(r, 0, 1)) und Massenbilanz:
Wenn r geclippt wird, bleibt die Massenbilanz (permeat und konzentrat aus feed und rueckhalt) zwar konsistent, aber lineare Regressionen R = a + b*c + d*p können bei Extrapolation unphysikalische Verläufe zeigen (z. B. negativer Rückhalt bei hohem Feed). Es lohnt sich, bei np.any((r < 0) | (r > 1)) den betroffenen Stoff konkret im Hinweis zu nennen.

SEC-Berechnung der NF (druck / (36 * WIRKUNGSGRAD * AUSBEUTE)):
Prüfe, ob die Einheit (bar zu kWh/m³: 1 bar = 100 kPa = 100 kJ/m³, geteilt durch 3600 s/h ergibt 1/36 kWh/m³ – das passt!) für eure Bilanzierung immer auf den Stufenzulauf oder das Stufenpermeat bezogen ist. In Konzept.beitraege gewichtest du s.sec * s.produktmenge / self.menge. Falls s.sec bereits als spezifischer Energiebedarf je m³ Stufenpermeat definiert ist, stimmt die Gewichtung mit produktmenge / self.menge (bzw. 2 m³ NF-Permeat / m³ Endprodukt bei 50 % Ausbeute).

2. Code-Qualität & Struktur
Konstanten statt „Magic Numbers“: Werte wie 34700, 34800, 27800, 34700 sowie Druckgrenzen (4, 14, 5, 12) stehen direkt in simuliere. Ausgelagert in Konfigurations-Dictionaries lassen sich Messbereiche und Modellgrenzen leichter pflegen.

Typisierung & Rückgabewerte: regression gibt ein Array der Form (3, anzahl) zurück, das du als a, b, d = nf entpackst. Ein kleines Dataclass- oder NamedTuple-Ergebnis (a, b, d) macht den Zugriff weniger fehleranfällig als Index-Arithmetik (1 + 2*i:3 + 2*i).

Warnungen deduplizieren / strukturieren: hinweise: list[str] funktioniert gut, aber strukturierte Warnungen (z. B. Typ, Stoff, Wert, Bereich) erleichtern Tests und spätere UI-Darstellungen.

3. Konkreter Refaktor-Vorschlag (Kernlogik)
Hier eine kompakte Bereinigung für regression, die Clipping-Hinweise und die np.clip-Bedingung bei Modul A:

Python
def regression(daten: np.ndarray, anzahl: int) -> np.ndarray:
    """Je Stoff R = a + b * Feedkonzentration + d * Druck."""
    druck = daten[:, 0]
    koeffizienten = []
    for i in range(anzahl):
        feed, permeat = daten[:, 1 + 2 * i : 3 + 2 * i].T
        # Schutz vor Division durch Null bei Feed == 0
        ziel = np.where(feed != 0, 1.0 - permeat / feed, 0.0)
        matrix = np.column_stack((np.ones_like(feed), feed, druck))
        koeff, _, _, _ = np.linalg.lstsq(matrix, ziel, rcond=None)
        koeffizienten.append(koeff)
    return np.column_stack(koeffizienten)
Und beim TDS-Hinweis für Modul A:

Python
if modul == "A":
    if not 34700 <= feed[0] <= 34800:
        hinweise.append(
            "Modul A begrenzt den TDS-Rückhalt auf den Messbereich 34.700–34.800 mg/L; "
            "für die Stoffbilanz gilt der eingegebene TDS."
        )
    werte[0] = np.clip(feed[0], 34700, 34800)
ok diese punkte lassen wir zunächst einmal außenvor. ich habe in wave von dupont einige simulationen erstellt um die asubeute der RO zu maximieren. ich habe mich gefragt, ob wir da auch nochmal einen schieberegeler einstellen von 50-59%. ich schicke dir die konstelattionen und wir überlegen wie wir das in die sim integrieren:

Die drei WAVE-Auswertungen zeigen gut, wie sich Druck, Konzentrat-TDS und spezifischer Energiebedarf (SEC) verschieben, wenn die RO-Ausbeute von 55 % auf 57 % und 59 % steigt – allerdings gibt es bei den Randbedingungen zwei wichtige Besonderheiten, die wir bei der Integration berücksichtigen müssen.   
55_Ausbeute_2.pdf
+ 2

1. Vergleich der WAVE-Stützpunkte (Konstantes Produkt ca. 1.000 m³/h)
Kennzahl	
55 % Ausbeute 
55_Ausbeute_2.pdf

57 % Ausbeute 
57_Ausbeute.pdf

59 % Ausbeute 
59 Ausbeute.pdf

Raw Feed / Net Feed Pass 1	
1.818 / 1.813 m³/h 
55_Ausbeute_2.pdf

1.754 / 1.748 m³/h 
57_Ausbeute.pdf

1.695 / 1.689 m³/h 
59 Ausbeute.pdf

Konzentratstrom	
815,9 m³/h 
55_Ausbeute_2.pdf

751,8 m³/h 
57_Ausbeute.pdf

692,6 m³/h 
59 Ausbeute.pdf

Feed-Druck Pass 1	
71,5 bar 
55_Ausbeute_2.pdf

74,8 bar 
57_Ausbeute.pdf

79,7 bar 
59 Ausbeute.pdf

Konzentrat-TDS	
93.951 mg/L 
55_Ausbeute_2.pdf

98.170 mg/L 
57_Ausbeute.pdf

103.125 mg/L 
59 Ausbeute.pdf

Permeat-TDS / Bor	
276,4 / 0,92 mg/L 
55_Ausbeute_2.pdf

417,0 / 1,22 mg/L 
57_Ausbeute.pdf

266,7 / 0,89 mg/L 
59 Ausbeute.pdf

SEC (Pass 1)	
4,53 kWh/m³ 
55_Ausbeute_2.pdf

4,56 kWh/m³ 
57_Ausbeute.pdf

4,70 kWh/m³ 
59 Ausbeute.pdf

Temperatur / pH (nach Dosierung)	
18,0 °C / pH 5,8 
55_Ausbeute_2.pdf

25,0 °C / pH 5,6 
57_Ausbeute.pdf

18,0 °C / pH 5,6 
59 Ausbeute.pdf

Elemente (SW30XHR-440)	
3.780 (200-190-150 × 7) 
55_Ausbeute_2.pdf

3.710 (200-180-150 × 7) 
57_Ausbeute.pdf

3.360 (180-160-140 × 7) 
59 Ausbeute.pdf

Wichtige Modell-Hinweise aus den Reports:

Temperatur-Sprung bei 57 %: In 57_Ausbeute.pdf liegt die Temperatur bei 25,0 °C (statt 18,0 °C bei 55 % und 59 %) und der pH bei 5,6. Das erklärt, warum Permeat-TDS (417 mg/L) und Bor (1,22 mg/L) bei 57 % höher liegen als bei 59 % (266,7 mg/L bzw. 0,89 mg/L), obwohl der Druck bei 59 % höher ist.   
55_Ausbeute_2.pdf
+ 2

Keine reine Parametervariation, sondern Re-Design: In WAVE wurde zwischen 55 %, 57 % und 59 % jeweils auch die Elementanzahl (3.780 → 3.710 → 3.360) und teilweise die pH-Dosierung angepasst, um im Auslegungsfenster zu bleiben.   
55_Ausbeute_2.pdf
+ 2

Aktuelle Code-Kopplung: In deinem Modell steckt AUSBEUTE = 0.50 derzeit in Stufe.produktmenge, Stufe.konzentrat und der NF-SEC-Formel (druck / (36 * WIRKUNGSGRAD * AUSBEUTE)). Wenn du die UO-Ausbeute über einen Schieberegler (0.50 bis 0.59) steuerst, muss ausbeute pro Stufe (oder für die UO-Stufe) übergeben werden – und für 50–55 % fehlt aktuell noch ein WAVE-Stützpunkt bei 18 °C, falls du zwischen 50 % und 59 % interpolieren willst.

2. Wie wir den Schieberegler (50–59 %) sinnvoll integrieren können
Je nachdem, wie eng das Modell an den WAVE-Daten hängen soll, gibt es zwei saubere Wege:

Ausbeute als Stufen-Parameter + Druck/SEC-Kopplung an die Ausbeute:

ausbeute (z. B. 0.50 bis 0.59, Standard 0.50 bzw. 0.55) in Stufe und simuliere() aufnehmen, statt global AUSBEUTE festzunageln.

Massenbilanz bleibt exakt:

produktmenge = menge * ausbeute

konzentrat = (feed - ausbeute * permeat) / (1 - ausbeute)

Für den UO-Druck bzw. die UO-SEC im Bereich 55–59 % lässt sich aus deinen drei WAVE-Punkten (bzw. primär den beiden 18-°C-Punkten 55 % und 59 % plus dem 25-°C-Punkt als Hinweis/Sensitivität) ein Zusammenhang p_uo(ausbeute, feed_tds) oder sec_uo(ausbeute, ...) ableiten.

Schieberegler in der Sidebar (50.0 bis 59.0 %):

Im UI einen st.slider("RO-Ausbeute [%]", 50.0, 59.0, 55.0, 0.5, key="mw_ro_ausbeute") ergänzen und mit einem Hinweistext versehen, sobald Werte außerhalb der 18-°C-WAVE-Stützpunkte (55 % und 59 %) oder mit dem 25-°C-Datensatz (57 %) gewählt werden.   
55_Ausbeute_2.pdf
+ 2

ich kan nochmal gerne in wave gehen und die sim anpassen, welche daten bräuchten wir noch? bei 52 oder 54%? bei 18°C?

Ja, 52 % oder 54 % bei 18 °C wäre ideal – genau dort liegt die Lücke zwischen deinem bestehenden 50-%-Modell und dem 55-%-WAVE-Lauf (18 °C). Noch besser: Wenn du zwei zusätzliche Läufe bei 18 °C machst – z. B. 52 % und 54 % (oder 50 % und 53 %) –, hast du einen sauberen, temperaturkonsistenten Stützpunktbereich von 50 % bis 59 %, ohne den 25-°C-Ausreißer bei 57 % mitschleppen zu müssen.   
55_Ausbeute_2.pdf
+ 3

1. Konkrete WAVE-Läufe, die am meisten bringen
52 % bei 18 °C und 54 % bei 18 °C (gleiches Rohwasser / gleiche pH-Einstellung wie bei 55 % und 59 %, um den Temperatur- und pH-Effekt sauber zu trennen).   
55_Ausbeute_2.pdf
+ 1

Optional ein 50 %-Lauf bei 18 °C (falls du das bisherige AUSBEUTE = 0.50-Niveau direkt gegen WAVE spiegeln willst).

Hinweis zu 57 %: Den 57-%-Lauf kannst du bei 18 °C wiederholen, falls du ihn vollwertig in die Kurve aufnehmen willst – sonst taugt er gut als separater Hinweis („bei 25 °C simuliert“).   
57_Ausbeute.pdf

2. Welche Werte wir aus jedem WAVE-Report brauchen
Damit wir Druck, Energie (SEC) und Rückhalt/Permeatqualität konsistent in dein Modell einbauen können, reichen pro Ausbeutestufe diese Kennzahlen aus Seite 1 und Seite 2:

Bereich	Konkrete Werte aus WAVE	Wofür wir sie nutzen
Ausbeute & Ströme	
RO Recovery [%], Net Feed & Net Product [m³/h], Concentrate Flow [m³/h] 
55_Ausbeute_2.pdf

Plausibilität der Bilanz & Abgleich mit produktmenge / konzentrat
Druck & Energie	
Feed Pressure [bar], Specific Energy / SEC [kWh/m³] 
55_Ausbeute_2.pdf

Kurve bzw. Interpolation für p_uo und sec_uo über der Ausbeute
Randbedingungen	
Temperature [°C], pH (After Adjustment) 
55_Ausbeute_2.pdf

Saubere Trennung von Ausbeute-Effekt vs. Temperatur/pH-Sprung
Wasserqualität	
Raw Feed TDS, Permeate TDS, Concentrate TDS [mg/L] sowie Bor (Feed & Total Permeate) [mg/L] 
55_Ausbeute_2.pdf

Abgleich bzw. Kalibrierung des Salz- und Borrückhalts bei höherer Ausbeute
3. Wie das dann in deinem Modell landet
Wenn wir 52 % und 54 % bei 18 °C haben, können wir:

Den Schieberegler auf 50–59 % (z. B. in 0.5 %- oder 1.0 %-Schritten) setzen.

Für die RO-Stufe ausbeute als Parameter nutzen (statt fixer 0.50) und p_uo sowie sec_uo zwischen den 18-°C-Stützpunkten interpolieren (und bei Extrapolation bzw. 57 % / 25 °C gezielt einen hinweis ausgeben).   
55_Ausbeute_2.pdf
+ 2

Magst du die Werte aus 52 % und 54 % (18 °C) einfach hier reinwerfen, sobald du sie hast – dann passe ich simuliere und den Schieberegler direkt darauf an?

Perfekt – damit haben wir jetzt eine geschlossene, temperaturkonsistente Reihe bei 18,0 °C über den gesamten Bereich von 50 % bis 59 % (50 %, 52 %, 54 %, 55 %, 56 %, 58 %, 59 %).   
55_Ausbeute_2.pdf
+ 4

1. Übersicht der WAVE-Stützpunkte bei 18,0 °C (Produkt ca. 1.000 m³/h)
Ausbeute	Raw Feed [m³/h]	Net Feed [m³/h]	Konzentrat [m³/h]	Feed-Druck [bar]	Konzentrat-TDS [mg/L]	Permeat-TDS [mg/L]	Bor Permeat [mg/L]	SEC [kWh/m³]	pH (nach Dosierung)
50,0 %	2.000	1.995	997,5	65,5	84.654	251,5	0,89	4,56	5,9 (H₂SO₄)
52,0 %	1,923	1,918	920,7	67,6	88.165	260,7	0,90	4,53	5,8 (H₂SO₄)
54,0 %	1.852	1.847	849,5	70,1	91.979	270,8	0,91	4,52	5,7 (H₂SO₄)
55,0 %	1.818	1.813	815,9	71,5	93.951	276,4	0,92	4,53	5,8 (HCl)
56,0 %	1.786	1.780	783,5	73,0	96.133	282,0	0,93	4,53	5,6 (H₂SO₄)
58,0 %	1.724	1.719	722,1	76,2	100.684	294,2	0,94	4,57	5,6 (H₂SO₄)
59,0 %	1.695	1.689	692,6	79,7	103.125	266,7	0,89	4,70	
5,6 (HCl) 
55_Ausbeute_2.pdf
+ 4

Zwei spannende Beobachtungen aus der Reihe:

Druck & SEC verlaufen sehr glatt: Der Feed-Druck steigt stetig von 65,5 bar (50 %) auf 79,7 bar (59 %), während die SEC zwischen 4,52 und 4,70 kWh/m³ liegt (mit einem leichten Minimum um 54 % und einem Anstieg ab 58–59 %).   
55_Ausbeute_2.pdf
+ 4

59 % hat ein Re-Design: Bei 50–58 % sind 3.780 Elemente (200-180-160 × 7) verbaut, bei 59 % sind es 3.360 Elemente (180-160-140 × 7) mit höherem Flux (7,3 vs. 6,5 LMH) und niedrigerem Permeat-TDS (266,7 mg/L).   
50_Ausbeute.pdf
+ 4

2. Wie wir den 50–59-%-Regler ins Rechenmodell integrieren
Damit dein bestehendes Modell (Stufe, Konzept, simuliere) nicht zerrissen wird, sondern die variable UO-Ausbeute (0.50 bis 0.59) sauber unterstützt:

Ausbeute pro Stufe statt globaler Konstante:

Stufe erhält ein Feld ausbeute: float = AUSBEUTE, sodass produktmenge und konzentrat mit der jeweiligen Stufenausbeute rechnen (NF bleibt bei 0.50, UO nutzt den Wert aus dem Regler, z. B. 0.50–0.59).

Konzept.beitraege und Konzept.sec rechnen weiterhin exakt über s.sec * s.produktmenge / self.menge.

Kopplung an die WAVE-Stützpunkte (50–59 % bei 18 °C):

Aus den 18-°C-WAVE-Läufen (50, 52, 54, 55, 56, 58, 59 %) können wir sec_uo (und optional einen ausbeuteabhängigen Druck-/Korrekturterm für die UO) per np.interp über der gewählten UO-Ausbeute interpolieren.   
55_Ausbeute_2.pdf
+ 4

Falls die UO-Ausbeute von 0.50 abweicht, lässt sich in hinweise transparent vermerken, dass die UO-Ausbeute auf Basis der WAVE-Simulationen (18 °C, ca. 42,3 g/L Rohwasser-TDS) hinterlegt ist.

3. Code-Baustein für das Rechenmodell
Python
# WAVE-Stützpunkte bei 18,0 °C: (Ausbeute [0..1], Feed-Druck [bar], SEC [kWh/m³])
WAVE_UO_18C = (
    (0.50, 65.5, 4.56),
    (0.52, 67.6, 4.53),
    (0.54, 70.1, 4.52),
    (0.55, 71.5, 4.53),
    (0.56, 73.0, 4.53),
    (0.58, 76.2, 4.57),
    (0.59, 79.7, 4.70),
)
Damit lässt sich im UO-Zweig von simuliere(..., uo_ausbeute=0.50) die spezifische Energie sec_uo direkt über np.interp(uo_ausbeute, ausbeuten, secs_wave) bestimmen und der Stufe("UO", ...) mit ausbeute=uo_ausbeute übergeben.

Soll ich dir diese Erweiterung direkt in dein Rechenmodell (simuliere, Stufe) und in die Streamlit-Sidebar (Schieberegler 50,0 % bis 59,0 % in 1,0 %- oder 0,5 %-Schritten) einbauen?

wo pack ich das hin?

Das kommt direkt in dein Rechenmodell (also in das Modul mit STOFFE, GRENZEN, Stufe, Konzept und simuliere) – und zwar an genau diese Stellen:

1. Konstantenblock (ganz oben bei AUSBEUTE, WIRKUNGSGRAD, UO_IONEN)
Dort legst du die 18-°C-WAVE-Stützpunkte ab (mit ausbeute als Anteil 0.50–0.59, druck_bar und sec_kwh_m3):

Python
WAVE_UO_18C = (
    (0.50, 65.5, 4.56),
    (0.52, 67.6, 4.53),
    (0.54, 70.1, 4.52),
    (0.55, 71.5, 4.53),
    (0.56, 73.0, 4.53),
    (0.58, 76.2, 4.57),
    (0.59, 79.7, 4.70),
)
   
55_Ausbeute_2.pdf
+ 4

2. Dataclass Stufe
Damit jede Stufe ihre eigene Ausbeute kennen kann (NF bleibt bei AUSBEUTE = 0.50, UO bekommt die gewählte Ausbeute):

Python
@dataclass
class Stufe:
    name: str
    menge: float
    feed: np.ndarray
    druck: float
    sec: float
    rueckhalt: np.ndarray
    ausbeute: float = AUSBEUTE

    @property
    def permeat(self):
        return self.feed * (1 - self.rueckhalt)

    @property
    def produktmenge(self):
        return self.menge * self.ausbeute

    @property
    def konzentrat(self):
        return (self.feed - self.ausbeute * self.permeat) / (1 - self.ausbeute)
(Hinweis: In Konzept.stroeme() und Konzept.beitraege greifst du bereits über stufe.produktmenge und stufe.konzentrat zu – das passt also direkt zusammen.)

3. In simuliere(...)
Du nimmst uo_ausbeute=AUSBEUTE als Parameter auf und nutzt im UO-Teil np.interp über WAVE_UO_18C:

Python
def simuliere(modul, roh, druck, mit_nf, zulauf=ZULAUF, uo_ausbeute=AUSBEUTE):
    if not 0.50 <= uo_ausbeute <= 0.59:
        raise ValueError("Die UO-Ausbeute muss zwischen 0,50 und 0,59 liegen.")
    ...
    ausbeuten = [w[0] for w in WAVE_UO_18C]
    secs_wave = [w[2] for w in WAVE_UO_18C]
    sec_uo = float(np.interp(uo_ausbeute, ausbeuten, secs_wave))
    if not np.isclose(uo_ausbeute, AUSBEUTE):
        hinweise.append(
            f"UO-Ausbeute auf {uo_ausbeute * 100:.1f} % gesetzt; SEC aus WAVE-Stützpunkten "
            "(18,0 °C, 50–59 %) interpoliert."
        )
    stufen.append(
        Stufe("UO", menge, feed, p_uo, sec_uo, np.clip(r, 0, 1), ausbeute=uo_ausbeute)
    )
   
55_Ausbeute_2.pdf
+ 4

4. In der Streamlit-App (Sidebar)
Unterhalb des st.number_input für den Zulauf (oder im Anlagenkonzept-Bereich) ergänzt du den Schieberegler und reichst uo_ausbeute an simuliere weiter:

Python
uo_ausbeute_pct = st.slider(
    "UO-Ausbeute [%]", min_value=50.0, max_value=59.0, value=50.0, step=0.5, key="mw_uo_ausbeute"
)
uo_ausbeute = uo_ausbeute_pct / 100.0
Und in reset() setzt du st.session_state["mw_uo_ausbeute"] = 50.0 (bzw. deinen gewünschten Standardwert) ebenfalls zurück.

Möchtest du, dass ich dir den kompletten angepassten Code (Rechenmodell + Streamlit-App) am Stück ausspiele?

kannst du mir entsprechend die simulation.py erstellen?

Deine Python-Datei (simulation.py) ist bereit:

PY-Symbol
simulation
 PY 
Enthaltene Änderungen in simulation.py
WAVE_UO_18C hinterlegt: Die temperaturkonsistenten 18-°C-Stützpunkte (50 %, 52 %, 54 %, 55 %, 56 %, 58 %, 59 %) mit Feed-Druck und SEC sind als Referenzreihe integriert.   
55_Ausbeute_2.pdf
+ 4

Stufenbezogene Ausbeute (Stufe.ausbeute): Die NF-Stufe rechnet weiterhin mit AUSBEUTE = 0.50, während die UO-Stufe den übergebenen Wert uo_ausbeute (zwischen 0.50 und 0.59) für Produktvolumenstrom, Konzentratkonzentration und anteiligen Energiebeitrag (Konzept.beitraege) verwendet.

Rückwärtskompatibilität: Bei uo_ausbeute=0.50 (Standardwert) liefert simuliere(...) exakt die bisherigen Ergebnisse; bei Werten > 0.50 werden Druckverschiebung (
Δ
p
Δp gegenüber dem 50-%-WAVE-Basispunkt) und SEC aus den 18-°C-WAVE-Daten interpoliert und als Hinweis ausgegeben.   
55_Ausbeute_2.pdf
+ 4

In deiner Streamlit-App kannst du jetzt den Regler ergänzen und uo_ausbeute an simuliere übergeben:

Python
uo_ausbeute = st.slider("UO-Ausbeute [%]", 50.0, 59.0, 50.0, 0.5, key="mw_uo_ausbeute") / 100.0
konzepte = {
    name: simuliere(modul, roh, druck, name == "NF + UO", zulauf, uo_ausbeute=uo_ausbeute)
    for name in ("UO", "NF + UO")
}






Gemini ist eine KI und kann Fehler machen, auch bei Informationen über Personen. Datenschutz und GeminiWird in einem neuen Fenster geöffnet

Wird analysiert
"""AIX-DEZI, Fall 3. Stützpunkte und Gleichungen aus E190(TP05)15-1, Daten A/B und Modell A/B."""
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
AUSBEUTE = 0.50  # Standardausbeute je Stufe
UO_AUSBEUTE_GRENZEN = (0.50, 0.59)
WIRKUNGSGRAD = 0.70
UO_IONEN = 0.995  # Modellannahme für Mg und Ca

# WAVE-Stützpunkte bei 18,0 °C (Rotes Meer): (Ausbeute [0..1], Feed-Druck [bar], SEC [kWh/m³])
WAVE_UO_18C = (
    (0.50, 65.5, 4.56),
    (0.52, 67.6, 4.53),
    (0.54, 70.1, 4.52),
    (0.55, 71.5, 4.53),
    (0.56, 73.0, 4.53),
    (0.58, 76.2, 4.57),
    (0.59, 79.7, 4.70),
)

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
        feed, permeat = daten[:, 1 + 2 * i : 3 + 2 * i].T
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
    ausbeute: float = AUSBEUTE

    @property
    def permeat(self):
        return self.feed * (1 - self.rueckhalt)

    @property
    def produktmenge(self):
        return self.menge * self.ausbeute

    @property
    def konzentrat(self):
        return (self.feed - self.ausbeute * self.permeat) / (1 - self.ausbeute)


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


def simuliere(modul, roh, druck, mit_nf, zulauf=ZULAUF, uo_ausbeute=AUSBEUTE):
    if not np.isfinite(zulauf) or zulauf <= 0:
        raise ValueError("Der Zulaufvolumenstrom muss positiv und endlich sein.")
    if len(roh) != 4 or (mit_nf and (modul not in NF_DATEN or not 4 <= druck <= 14)):
        raise ValueError("Modul, Feed oder NF-Druck ungültig.")
    if any(not low <= wert <= high for wert, (low, high) in zip(roh, GRENZEN)):
        raise ValueError("Rohwasser außerhalb des Eingabebereichs.")
    lo_ausb, hi_ausb = UO_AUSBEUTE_GRENZEN
    if not np.isfinite(uo_ausbeute) or not lo_ausb <= uo_ausbeute <= hi_ausb:
        raise ValueError(f"Die UO-Ausbeute muss zwischen {lo_ausb:.2f} und {hi_ausb:.2f} liegen.")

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
        stufe = Stufe("NF", menge, feed, druck, sec, np.clip(r, 0, 1), ausbeute=AUSBEUTE)
        stufen.append(stufe)
        feed, menge = stufe.permeat, stufe.produktmenge

    punkt1, punkt2 = NACH_NF[modul] if mit_nf else REFERENZ
    faktor = (feed[0] - punkt1[1]) / (punkt2[1] - punkt1[1])
    if not 0 <= faktor <= 1:
        hinweise.append("Der UO-Druck ist aus dem TDS außerhalb der beiden UO-Stützpunkte extrapoliert.")
    p_uo_basis = punkt1[0] + faktor * (punkt2[0] - punkt1[0])

    ausbeuten_wave = [w[0] for w in WAVE_UO_18C]
    druecke_wave = [w[1] for w in WAVE_UO_18C]
    secs_wave = [w[2] for w in WAVE_UO_18C]

    if np.isclose(uo_ausbeute, AUSBEUTE):
        p_uo = p_uo_basis
        sec_uo = float(np.polyval(energie, p_uo))
    else:
        # Druckverschiebung gegenüber dem 50-%-WAVE-Basispunkt (65,5 bar) auf den jeweiligen UO-Feed übertragen
        delta_p = float(np.interp(uo_ausbeute, ausbeuten_wave, druecke_wave)) - druecke_wave[0]
        p_uo = p_uo_basis + delta_p
        sec_uo = float(np.interp(uo_ausbeute, ausbeuten_wave, secs_wave))
        hinweise.append(
            f"UO-Ausbeute auf {uo_ausbeute * 100:.1f} % gesetzt (Druck- und SEC-Anpassung aus 18-°C-WAVE-Stützpunkten)."
        )

    a, b, d = uo
    r = np.r_[a + b * feed[:2] + d * p_uo, UO_IONEN, UO_IONEN]
    if np.any((r < 0) | (r > 1)):
        hinweise.append("Das Modell begrenzt den UO-Rückhalt auf 0 bis 100 %.")
    stufen.append(Stufe("UO", menge, feed, p_uo, sec_uo, np.clip(r, 0, 1), ausbeute=uo_ausbeute))
    return Konzept(stufen, hinweise)
simulation.py
simulation.py wird angezeigt.
