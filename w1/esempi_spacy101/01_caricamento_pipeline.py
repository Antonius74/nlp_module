#!/usr/bin/env python3
"""
Esempio 01: Caricamento pipeline e processamento base
=====================================================
Questo script mostra come caricare un modello spaCy e processare
un testo per ottenere un oggetto Doc.

Per eseguire:
    python esempi_spacy101/01_caricamento_pipeline.py
"""

import spacy

print("=" * 60)
print("ESEMPIO 01: Caricamento pipeline e processamento base")
print("=" * 60)

# Carica il modello inglese
print("\n[1] Caricamento del modello 'en_core_web_sm'...")
nlp = spacy.load("en_core_web_sm")
print("    Modello caricato con successo!")

# Processa un testo
print("\n[2] Processamento del testo...")
testo = "Apple is looking at buying U.K. startup for $1 billion"
doc = nlp(testo)
print(f"    Testo: '{testo}'")
print(f"    Doc creato con {len(doc)} token.")

# Stampa ogni token
print("\n[3] Estrazione token dal Doc:")
for token in doc:
    print(f"    - '{token.text}'")

print("\n" + "=" * 60)
print("CONCLUSIONE: Il Doc conserva tutte le informazioni del testo")
print("originale, inclusi gli spazi bianchi.")
print("=" * 60)
