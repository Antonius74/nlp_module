#!/usr/bin/env python3
"""
Esempio 01: Caricamento pipeline e processamento base
====================================================
Dalla sezione: Annotazioni Linguistiche → Caricamento delle Pipeline

Mostra come caricare un modello spaCy, processare un testo e accedere
alle annotazioni base di ogni token (text, pos, dep).

Per eseguire:
    python 101_example/ex01_caricamento_pipeline.py
"""

import spacy

print("=" * 60)
print("ESEMPIO 01: Caricamento pipeline e processamento base")
print("=" * 60)

# Carica il modello inglese
print("\n[1] Caricamento modello 'en_core_web_sm'...")
nlp = spacy.load("en_core_web_sm")
print("    OK")

# Processa un testo
print("\n[2] Processamento testo...")
testo = "Apple is looking at buying U.K. startup for $1 billion"
doc = nlp(testo)
print(f"    Testo: '{testo}'")

# Estrai token con attributi base
print("\n[3] Attributi base di ogni token:")
print(f"    {'TOKEN':12} | {'POS':6} | {'DEP':10}")
print("    " + "-" * 35)
for token in doc:
    print(f"    {token.text:12} | {token.pos_:6} | {token.dep_:10}")

print("\n" + "=" * 60)
print("CONCLUSIONE: nlp(text) restituisce un Doc con tutti i token")
print("già annotati. Il Doc conserva il testo originale e gli spazi.")
print("=" * 60)
