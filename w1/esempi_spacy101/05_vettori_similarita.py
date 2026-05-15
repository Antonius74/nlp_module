#!/usr/bin/env python3
"""
Esempio 05: Vettori di Parola e Similarità
===========================================
Confronta vettori di parole (word embeddings) e calcola similarità.

NOTA: richiede un modello con vettori (en_core_web_md o en_core_web_lg).

Per eseguire:
    python esempi_spacy101/05_vettori_similarita.py
"""

import spacy

print("=" * 60)
print("ESEMPIO 05: Vettori di Parola e Similarità")
print("=" * 60)

# Prova a caricare md (con vettori), altrimenti sm (senza vettori reali)
try:
    nlp = spacy.load("en_core_web_md")
    print("Modello caricato: en_core_web_md (CON vettori)")
except OSError:
    print("⚠️  en_core_web_md non trovato. Installa con:")
    print("   python -m spacy download en_core_web_md")
    print("Uso en_core_web_sm (senza vettori reali)...")
    nlp = spacy.load("en_core_web_sm")

# Analisi dei token
tokens = nlp("dog cat banana afskfsd")

print(f"\n{'TOKEN':12} | {'has_vector':10} | {'vector_norm':12} | {'OOV':5}")
print("-" * 55)

for token in tokens:
    print(f"{token.text:12} | {str(token.has_vector):10} | {token.vector_norm:12.4f} | {str(token.is_oov):5}")

# Similarità tra parole
print("\n" + "=" * 60)
print("SIMILARITÀ TRA PAROLE:")
print("=" * 60)

king = nlp("king")[0]
queen = nlp("queen")[0]
table = nlp("table")[0]

print(f"\nsimilarity('king', 'queen')  = {king.similarity(queen):.4f}")
print(f"similarity('king', 'table')  = {king.similarity(table):.4f}")

# Similarità tra frasi
print("\n" + "=" * 60)
print("SIMILARITÀ TRA FRASI:")
print("=" * 60)

doc1 = nlp("I like fast food")
doc2 = nlp("I like pasta")
doc3 = nlp("The economy is growing")

print(f"\n'{doc1.text}'")
print(f"'{doc2.text}'")
print(f"  → similarità = {doc1.similarity(doc2):.4f}")

print(f"\n'{doc1.text}'")
print(f"'{doc3.text}'")
print(f"  → similarità = {doc1.similarity(doc3):.4f}")

print("\n" + "=" * 60)
print("NOTA: la similarità è basata sui contesti di training.")
print("'king' e 'queen' sono vicini perché appaiono in contesti simili.")
print("=" * 60)
