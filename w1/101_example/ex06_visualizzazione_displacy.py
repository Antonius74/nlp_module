#!/usr/bin/env python3
"""
Esempio 06: Visualizzazione con displaCy
=========================================
Dalla sezione: Annotazioni Linguistiche → Visualizzazione

Genera file HTML con la visualizzazione delle dipendenze sintattiche
(displaCy dep) e delle entità (displaCy ent).

Per eseguire:
    python 101_example/ex06_visualizzazione_displacy.py

Poi apri i file HTML generati nel browser.
"""

import spacy
from spacy import displacy

print("=" * 60)
print("ESEMPIO 06: Visualizzazione con displaCy")
print("=" * 60)

nlp = spacy.load("en_core_web_sm")
testo = "Apple is looking at buying U.K. startup for $1 billion"
doc = nlp(testo)

# 1. Visualizzazione dipendenze
print("\n[1] Generazione dipendenze (style='dep')...")
html_dep = displacy.render(doc, style="dep", options={"compact": True, "distance": 110}, page=True)
with open("101_example/displacy_dep.html", "w", encoding="utf-8") as f:
    f.write(html_dep)
print("    Salvato: 101_example/displacy_dep.html")

# 2. Visualizzazione entità
print("\n[2] Generazione entità (style='ent')...")
html_ent = displacy.render(doc, style="ent", page=True)
with open("101_example/displacy_ent.html", "w", encoding="utf-8") as f:
    f.write(html_ent)
print("    Salvato: 101_example/displacy_ent.html")

print("\n" + "=" * 60)
print("ISTRUZIONI:")
print("  Apri i file HTML nel browser per vedere:")
print("    • displacy_dep.html = albero delle dipendenze")
print("    • displacy_ent.html = entità nominate evidenziate")
print("=" * 60)
