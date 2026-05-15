#!/usr/bin/env python3
"""
Esempio 08: Similarità tra Parole e Frasi
===========================================
Dalla sezione: Annotazioni Linguistiche → Confronto di similarità

Confronta vettori di parole (king vs queen vs table) e frasi
intere per calcolare la similarità coseno.

Per eseguire:
    python 101_example/ex08_similarita.py
"""

import spacy

print("=" * 60)
print("ESEMPIO 08: Similarità tra Parole e Frasi")
print("=" * 60)

nlp = spacy.load("en_core_web_sm")

print("\n[1] Similarità tra PAROLE:")
king = nlp("king")[0]
queen = nlp("queen")[0]
table = nlp("table")[0]

print(f"    similarity('king', 'queen') = {king.similarity(queen):.4f}")
print(f"    similarity('king', 'table') = {king.similarity(table):.4f}")

print("\n[2] Similarità tra FRASI:")
doc1 = nlp("I like fast food")
doc2 = nlp("I like pasta")
doc3 = nlp("The economy is growing")

print(f"\n    '{doc1.text}'")
print(f"    '{doc2.text}'")
print(f"    → similarità = {doc1.similarity(doc2):.4f}")

print(f"\n    '{doc1.text}'")
print(f"    '{doc3.text}'")
print(f"    → similarità = {doc1.similarity(doc3):.4f}")

print("\n" + "=" * 60)
print("ATTENZIONE: la similarità con modello 'sm' usa tensori")
print("contestuali, non vettori word2vec reali. I risultati possono")
print("essere diversi rispetto a en_core_web_md.")
print("\nInoltre, la similarità di frasi è la MEDIA dei vettori dei")
print("token, quindi è INSENSIBILE all'ordine delle parole.")
print("=" * 60)
