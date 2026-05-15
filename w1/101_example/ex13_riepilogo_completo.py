#!/usr/bin/env python3
"""
Esempio 13: Riepilogo Completo
=============================
Dalla sezione: Riepilogo: Esempio Completo

Esegue TUTTE le operazioni spaCy su una stessa frase:
tokenizzazione, POS, dipendenze, entità, visualizzazione.

Per eseguire:
    python 101_example/ex13_riepilogo_completo.py

Genera un file HTML displacy_output.html nella cartella 101_example/.
"""

import spacy
from spacy import displacy

print("=" * 70)
print("ESEMPIO 13: Riepilogo Completo")
print("=" * 70)

# Carica il modello
nlp = spacy.load("en_core_web_sm")

# Processa un testo
doc = nlp("Apple is looking at buying U.K. startup for $1 billion")

# 1. Tokenizzazione
print("\n[1] TOKENIZZAZIONE:")
for token in doc:
    print(f"    {token.text}")

# 2. Annotazioni linguistiche
print("\n[2] POS E DIPENDENZE:")
for token in doc:
    print(f"    {token.text:12} | {token.pos_:6} | {token.dep_:10} | {token.head.text}")

# 3. Entità
print("\n[3] ENTITÀ NOMINATE:")
for ent in doc.ents:
    print(f"    {ent.text:15} | {ent.label_:8} | {spacy.explain(ent.label_)}")

# 4. Salva visualizzazione HTML
print("\n[4] GENERAZIONE HTML displaCy:")
html = displacy.render(doc, style="dep", page=True)
with open("101_example/displacy_output.html", "w", encoding="utf-8") as f:
    f.write(html)
print("    Salvato: 101_example/displacy_output.html")

# 5. Bonus: lemma
print("\n[5] LEMMI DEI VERBI:")
for token in doc:
    if token.pos_ == "VERB":
        print(f"    '{token.text}' → lemma '{token.lemma_}'")

print("\n" + "=" * 70)
print("ESERCIZI DA PROVARE:")
print("  1. Cambia la frase e osserva come cambiano le entità")
print("  2. Prova doc.sents per vedere le frasi")
print("  3. Prova doc.noun_chunks per i sintagmi nominali")
print("=" * 70)
