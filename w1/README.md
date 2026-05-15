# nlp_w1 — Laboratorio di Elaborazione del Linguaggio Naturale

Benvenuto in **nlp_w1**, un laboratorio didattico che esplora le fondamenta del **Natural Language Processing (NLP)** con due librerie fondamentali del panorama Python: **NLTK** e **spaCy**.

Questo repository è pensato come **materiale didattico universitario** per chi si avvicina al NLP e vuole toccare con mano, tramite codice eseguibile, le tecniche fondamentali dell'analisi linguistica computazionale.

---

## Cos'è contenuto nel repository

### 1. `nlp_didattico.py` — Il laboratorio interattivo completo
Uno script monolitico che guida l'utente attraverso **20 capitoli didattici** (9 con NLTK + 11 con spaCy), ciascuno con:
- **Introduzione teorica**: spiegazione del concetto e dell'algoritmo
- **Output dettagliato**: risultati stampati nel terminale
- **Spiegazione dell'output**: analisi riga per riga del significato

#### NLTK — Analisi simbolica e statistica
1. **Tokenizzazione frasi e parole** (`sent_tokenize`, `word_tokenize`)
2. **Rimozione stopwords** italiane
3. **Stemming** (`PorterStemmer` per l'inglese, `SnowballStemmer` per l'italiano)
4. **Frequenza lessicale** (`FreqDist` e legge di Zipf)
5. **Concordance** (KWIC — Keyword In Context)
6. **WordNet** (synset, sinonimi, definizioni)
7. **POS Tagging** (Penn Treebank su testo inglese)
8. **Bigrammi e trigrammi**
9. **Classificazione Naive Bayes** (sport vs politica)

#### spaCy — Analisi neurale e industriale
10. **Analisi grammaticale completa** (lemmi, POS, TAG, DEP, TESTA)
11. **Lemmatizzazione contestuale** (es. "fanno" → "fare")
12. **Named Entity Recognition** (ORG, PER, GPE, MONEY)
13. **Dependency Parsing** (albero sintattico)
14. **Similarità semantica** (vettori coseno)
15. **Noun Chunks** (sintagmi nominali)
16. **Matcher** (pattern matching su token)
17. **Visualizzazione con DisplaCy** (grafo HTML delle dipendenze)
18. **Data Anonymization** (pseudonimizzazione entità NER)
19. **Pipeline Custom** (componente medico personalizzato)

### 2. `spacy_101_guida_completa.md` — La guida teorica
Una traduzione, adattamento ed espansione didattica della guida ufficiale [**spaCy 101**](https://spacy.io/usage/spacy-101) in italiano. Contiene:
- Teoria su tokenizzazione, POS, NER, vettori, pipeline, architettura, vocabolario, serializzazione e training
- Tabelle di riferimento per tag, componenti e oggetti spaCy
- Blocchi di codice con link agli script eseguibili corrispondenti

### 3. `101_example/` — Script Python eseguibili per ogni esempio
Ogni capitolo della guida `spacy_101_guida_completa.md` ha il proprio script Python autonomo, testato e funzionante:

| Script | Argomento |
|---|---|
| `ex01_caricamento_pipeline.py` | Caricamento modello e processamento base |
| `ex02_tokenizzazione.py` | Tokenizzazione con eccezioni |
| `ex03_pos_tagging.py` | POS, lemma, dipendenze |
| `ex04_spacy_explain.py` | Decifrare tag e etichette |
| `ex05_named_entities.py` | NER (ORG, GPE, MONEY) |
| `ex06_visualizzazione_displacy.py` | Generazione HTML displaCy |
| `ex07_word_vectors.py` | Vettori di parola e OOV |
| `ex08_similarita.py` | Similarità coseno tra parole e frasi |
| `ex09_pipeline.py` | Componenti pipeline e custom |
| `ex10_vocabolario.py` | StringStore, hash, Lexeme |
| `ex11_serializzazione.py` | Salva/carica modelli e Doc |
| `ex12_training.py` | Training e aggiornamento NER |
| `ex13_riepilogo_completo.py` | Tutte le operazioni in un unico script |

### 4. `esempi_spacy101/` — Esempi originali della guida spaCy 101
Script didattici complementari che coprono i concetti base della guida spaCy 101 in modo autonomo.

---

## Requisiti

```bash
pip install nltk spacy
python -m spacy download en_core_web_sm
python -m spacy download en_core_web_md   # opzionale, per i vettori
python -m spacy download it_core_news_md  # per l'italiano
```

**Nota sui vettori:** `en_core_web_sm` (small) non include word vectors reali. Per la similarità semantica avanzata installa `en_core_web_md` (medium).

---

## Come eseguire

### Laboratorio completo NLTK + spaCy
```bash
python nlp_didattico.py
```

### Guida spaCy 101 con esempi interattivi
Apri `spacy_101_guida_completa.md` in un viewer Markdown (VS Code, Typora, browser).
Per ogni blocco di codice troverai un link allo script eseguibile:

```bash
python 101_example/ex01_caricamento_pipeline.py
python 101_example/ex05_named_entities.py
python 101_example/ex13_riepilogo_completo.py
```

---

## Struttura del repository

```
nlp_w1/
├── README.md                          # Questo file
├── nlp_didattico.py                   # Laboratorio interattivo NLTK + spaCy
├── spacy_101_guida_completa.md        # Guida teorica spaCy 101 (IT)
├── 101_example/                       # 13 script eseguibili per spaCy 101
│   ├── ex01_caricamento_pipeline.py
│   ├── ex02_tokenizzazione.py
│   ├── ...
│   └── ex13_riepilogo_completo.py
├── esempi_spacy101/                   # Esempi autonomi della guida
│   ├── 01_caricamento_pipeline.py
│   ├── ...
│   └── 09_training.py
└── analisi_dipendenze.html            # Output di esempio (DisplaCy)
```

---

## Licenza e Riferimenti

- **NLTK**: [nltk.org](https://www.nltk.org)
- **spaCy**: [spacy.io](https://spacy.io)
- **Guida spaCy 101 originale**: [spacy.io/usage/spacy-101](https://spacy.io/usage/spacy-101)

Questo materiale è pensato per l'apprendimento personale e accademico.
