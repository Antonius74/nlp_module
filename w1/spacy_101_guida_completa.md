# spaCy 101: Guida Completa in Italiano

> **Traduzione, adattamento e implementazione didattica della guida ufficiale [spaCy 101](https://spacy.io/usage/spacy-101)**
>
> Questa guida spiega i concetti fondamentali di spaCy con esempi pratici, codice eseguibile e riferimenti visivi.

---

## Indice

1. [Cos'è spaCy?](#cosè-spacy)
2. [Caratteristiche Principali](#caratteristiche-principali)
3. [Annotazioni Linguistiche](#annotazioni-linguistiche)
   - Tokenizzazione
   - POS Tagging e Dipendenze
   - Named Entities
   - Vettori e Similarità
4. [Pipeline di Elaborazione](#pipeline-di-elaborazione)
5. [Architettura](#architettura)
6. [Vocabolario, Hash e Lexeme](#vocabolario-hash-e-lexeme)
7. [Serializzazione](#serializzazione)
8. [Training](#training)
9. [Dati Linguistici](#dati-linguistici)
10. [FAQ e Community](#faq-e-community)

---

## Prerequisiti

Per seguire questa guida, installa spaCy e un modello linguistico:

```bash
pip install spacy
python -m spacy download en_core_web_sm
python -m spacy download it_core_news_md   # per l'italiano
python -m spacy download en_core_web_md     # per i vettori in inglese
```

---

## Cos'è spaCy?

**spaCy** è una libreria **gratuita e open-source** per l'elaborazione avanzata del linguaggio naturale (NLP) in Python.

È stata progettata specificamente per l'uso **in produzione**: aiuta a costruire applicazioni che processano e "comprendono" grandi volumi di testo. Può essere usata per:

- **Information extraction** (estrazione di informazioni)
- **Natural language understanding** (comprensione del linguaggio naturale)
- **Pre-processing** del testo per il deep learning

### Cosa NON è spaCy

- **Non è una piattaforma o un'API**: non fornisce Software-as-a-Service. È una libreria che usi nel tuo codice.
- **Non è un motore chatbot pronto all'uso**: fornisce le capacità di text processing sottostanti, ma non è progettata specificamente per chatbot.
- **Non è software di ricerca**: è costruita sulle ultime ricerche, ma è progettata per fare le cose in modo pratico. A differenza di NLTK o CoreNLP (creati per insegnamento e ricerca), spaCy è **integrata e opinata**: cerca di evitare di chiedere all'utente di scegliere tra algoritmi equivalenti, per offrire prestazioni e una migliore esperienza per lo sviluppatore.
- **Non è un'azienda**: è una libreria open-source pubblicata dall'azienda [Explosion](https://explosion.ai).

---

## Caratteristiche Principali

| Caratteristica | Descrizione |
|---|---|
| **Tokenization** | Segmentazione del testo in parole, punteggiatura, ecc. |
| **POS Tagging** | Assegnazione di etichette grammaticali (verbo, sostantivo, ecc.). |
| **Dependency Parsing** | Assegnazione di etichette di dipendenza sintattica (soggetto, oggetto, ecc.). |
| **Lemmatization** | Assegnazione della forma base delle parole. Esempio: "was" → "be", "rats" → "rat". |
| **Sentence Boundary Detection (SBD)** | Individuazione e segmentazione delle singole frasi. |
| **Named Entity Recognition (NER)** | Etichettatura di entità del mondo reale: persone, aziende, luoghi. |
| **Entity Linking (EL)** | Disambiguazione di entità testuali verso identificatori unici in una knowledge base. |
| **Similarity** | Confronto di parole, span di testo e documenti per vedere quanto sono simili. |
| **Text Classification** | Assegnazione di categorie o etichette a un intero documento o parti di esso. |
| **Rule-based Matching** | Ricerca di sequenze di token basata sul testo e annotazioni linguistiche, simile alle regex. |
| **Training** | Aggiornamento e miglioramento delle predizioni di un modello statistico. |
| **Serialization** | Salvataggio di oggetti su file o stringhe di byte. |

### Modelli Statistici

Alcune funzionalità richiedono **pipeline addestrate** che consentono a spaCy di **predire** annotazioni linguistiche (es. se una parola è un verbo o un sostantivo).

Una pipeline addestrata può includere:
- **Pesi binari** per il tagger, parser e riconoscitore di entità.
- **Voci lessicali** nel vocabolario (parole e attributi).
- **File di dati** come regole di lemmatizzazione.
- **Vettori di parole** (word vectors).
- **Configurazione** della lingua e del processing pipeline.

---

## Annotazioni Linguistiche

spaCy fornisce annotazioni linguistiche per dare **insight sulla struttura grammaticale** del testo: tipi di parole (part-of-speech) e relazioni tra di esse.

### Caricamento delle Pipeline

Una volta installato un modello, puoi caricarlo con `spacy.load()`. Questo restituisce un oggetto `Language` (solitamente chiamato `nlp`) che contiene tutti i componenti per processare il testo.

```python
import spacy

# Carica il modello inglese
nlp = spacy.load("en_core_web_sm")

# Processa un testo
doc = nlp("Apple is looking at buying U.K. startup for $1 billion")

# Il Doc conserva tutte le informazioni del testo originale
for token in doc:
    print(token.text, token.pos_, token.dep_)
```

> ▶️ **Esegui:** `python 101_example/ex01_caricamento_pipeline.py`

**Output:**
```
Apple PROPN nsubj
is AUX aux
looking VERB ROOT
at ADP prep
buying VERB pcomp
U.K. PROPN compound
startup NOUN dobj
for ADP prep
$ SYM quantmod
1 NUM compound
billion NUM pobj
```

> **Nota:** Anche se il `Doc` è processato (diviso in parole e annotato), conserva **tutte le informazioni del testo originale**, inclusi gli spazi bianchi. Puoi sempre ottenere l'offset di un token nella stringa originale o ricostruire il testo originale.

---

### Tokenizzazione

Durante l'elaborazione, spaCy **tokenizza** il testo: lo segmenta in parole, punteggiatura, ecc. Questo avviene applicando regole specifiche per ogni lingua.

```python
import spacy

nlp = spacy.load("en_core_web_sm")
doc = nlp("Apple is looking at buying U.K. startup for $1 billion")

for token in doc:
    print(token.text)
```

> ▶️ **Esegui:** `python 101_example/ex02_tokenizzazione.py`

**Output:**
```
Apple
is
looking
at
buying
U.K.
startup
for
$
1
billion
```

#### Come funziona il tokenizer

1. Il testo grezzo viene prima diviso sugli spazi bianchi (simile a `text.split(' ')`).
2. Il tokenizer elabora il testo da sinistra a destra.
3. Per ogni sottostringa esegue due controlli:
   - **L'eccezione del tokenizer?** Es. "don't" non contiene spazi, ma deve essere diviso in "do" e "n't". "U.K." invece deve restare un unico token.
   - **Un prefisso, suffisso o infisso può essere separato?** Es. punteggiatura come virgole, punti, trattini, virgolette.

![Processo di tokenizzazione](https://spacy.io/images/tokenization.svg)

> **Nota sulle immagini:** Le immagini sono riprese dalla documentazione ufficiale di spaCy. Se stai visualizzando questo file offline, le immagini richiedono una connessione internet per essere caricate.

**Concetti chiave:**
- **Tokenizer exception**: Regola speciale per dividere una stringa in più token o impedire che un token venga diviso.
- **Prefix**: Carattere/i all'inizio, es. `$`, `(`, `¿`.
- **Suffix**: Carattere/i alla fine, es. `km`, `)`, `!`.
- **Infix**: Carattere/i in mezzo, es. `-`, `--`, `/`.

---

### POS Tagging e Dipendenze (Richiede un modello)

Dopo la tokenizzazione, spaCy può **analizzare** e **taggare** un `Doc`. Qui entrano in gioco la pipeline addestrata e i suoi modelli statistici, che permettono a spaCy di **predire** quale tag o etichetta si applica meglio in un dato contesto.

Le annotazioni linguistiche sono disponibili come **attributi del `Token`**. spaCy codifica tutte le stringhe in **hash values** per ridurre l'uso di memoria. Per ottenere la rappresentazione leggibile, aggiungi un underscore `_` al nome dell'attributo:

```python
import spacy

nlp = spacy.load("en_core_web_sm")
doc = nlp("Apple is looking at buying U.K. startup for $1 billion")

for token in doc:
    print(f"{token.text:12} | {token.lemma_:8} | {token.pos_:6} | {token.tag_:6} | {token.dep_:10} | {token.shape_:8} | {token.is_alpha} | {token.is_stop}")
```

> ▶️ **Esegui:** `python 101_example/ex03_pos_tagging.py`

**Output formattato:**

| Text | Lemma | POS | Tag | Dep | Shape | alpha | stop |
|---|---|---|---|---|---|---|---|
| Apple | apple | PROPN | NNP | nsubj | Xxxxx | True | False |
| is | be | AUX | VBZ | aux | xx | True | True |
| looking | look | VERB | VBG | ROOT | xxxx | True | False |
| at | at | ADP | IN | prep | xx | True | True |
| buying | buy | VERB | VBG | pcomp | xxxx | True | False |
| U.K. | u.k. | PROPN | NNP | compound | X.X. | False | False |
| startup | startup | NOUN | NN | dobj | xxxx | True | False |
| for | for | ADP | IN | prep | xxx | True | True |
| $ | $ | SYM | $ | quantmod | $ | False | False |
| 1 | 1 | NUM | CD | compound | d | False | False |
| billion | billion | NUM | CD | pobj | xxxx | True | False |

**Legenda attributi:**
- **Text**: La parola originale.
- **Lemma**: La forma base.
- **POS**: Il tag part-of-speech semplice (UPOS).
- **Tag**: Il tag part-of-speech dettagliato.
- **Dep**: La dipendenza sintattica (relazione tra token).
- **Shape**: La forma della parola – maiuscole, punteggiatura, cifre.
- **is_alpha**: Il token è un carattere alfabetico?
- **is_stop**: Il token è nella lista delle stop words?

#### Comprendere i tag e le etichette

I tag variano tra le lingue. Usa `spacy.explain()` per ottenere una descrizione breve:

```python
print(spacy.explain("VBZ"))      # verb, 3rd person singular present
print(spacy.explain("nsubj"))    # nominal subject
print(spacy.explain("dobj"))     # direct object
```

> ▶️ **Esegui:** `python 101_example/ex04_spacy_explain.py`

#### Visualizzazione con displaCy

Usando il visualizzatore integrato [displaCy](https://spacy.io/usage/visualizers), ecco come appaiono le dipendenze della frase:

![DisplaCy dependencies](https://spacy.io/images/displacy-long.svg)

> In questa rappresentazione visiva, ogni token è un nodo e le frecce rappresentano le relazioni sintattiche. La freccia verso `looking` da `Apple` indica che Apple è il soggetto (nsubj) del verbo looking.

---

### Named Entities (Richiede un modello)

Una **named entity** è un "oggetto del mondo reale" a cui è stato assegnato un nome: una persona, un paese, un prodotto, un titolo di libro. spaCy può riconoscere vari tipi di entità nominate in un documento.

```python
import spacy

nlp = spacy.load("en_core_web_sm")
doc = nlp("Apple is looking at buying U.K. startup for $1 billion")

for ent in doc.ents:
    print(f"{ent.text:15} | {ent.start:5} | {ent.end:5} | {ent.label_:8} | {spacy.explain(ent.label_)}")
```

> ▶️ **Esegui:** `python 101_example/ex05_named_entities.py`

**Output:**

| Text | Start | End | Label | Description |
|---|---|---|---|---|
| Apple | 0 | 5 | ORG | Companies, agencies, institutions. |
| U.K. | 27 | 31 | GPE | Geopolitical entity, i.e. countries, cities, states. |
| $1 billion | 44 | 54 | MONEY | Monetary values, including unit. |

**Attributi delle entità:**
- **Text**: Il testo originale dell'entità.
- **Start**: Indice di inizio dell'entità nel `Doc`.
- **End**: Indice di fine dell'entità nel `Doc`.
- **Label**: Etichetta dell'entità, cioè il tipo.

#### Visualizzazione NER

Usando displaCy per le entità:

```python
from spacy import displacy

# Genera HTML per la visualizzazione
html = displacy.render(doc, style="ent", page=True)
```

> ▶️ **Esegui la generazione HTML:** `python 101_example/ex06_visualizzazione_displacy.py`

![DisplaCy NER](https://spacy.io/images/displacy-ent.svg)

---

### Vettori di Parola e Similarità (Richiede un modello con vettori)

La **similarità** viene determinata confrontando **word vectors** (o "word embeddings"), rappresentazioni multidimensionali del significato di una parola.

> **Nota importante**: i pacchetti **small** (terminano in `sm`) **non includono word vectors** reali, ma solo tensori sensibili al contesto. Per usare vettori di parole reali, scarica un pacchetto più grande:

```bash
python -m spacy download en_core_web_md
```

```python
import spacy

nlp = spacy.load("en_core_web_md")

tokens = nlp("dog cat banana afskfsd")

for token in tokens:
    print(f"{token.text:12} | has_vector: {token.has_vector} | norm: {token.vector_norm:.4f} | OOV: {token.is_oov}")
```

> ▶️ **Esegui:** `python 101_example/ex07_word_vectors.py`

**Output:**

| Text | has_vector | Vector norm | OOV |
|---|---|---|---|
| dog | True | 7.0297 | False |
| cat | True | 6.5276 | False |
| banana | True | 6.8426 | False |
| afskfsd | False | 0.0000 | True |

**Attributi:**
- **has_vector**: Il token ha una rappresentazione vettoriale?
- **Vector norm**: La norma L2 del vettore (radice quadrata della somma dei quadrati dei valori).
- **OOV**: Out-of-vocabulary (fuori vocabolario).

Le parole "dog", "cat" e "banana" sono comuni in inglese, quindi fanno parte del vocabolario della pipeline e hanno un vettore. "afskfsd" invece è fuori vocabolario: il suo vettore è composto da 300 dimensioni di `0`, quindi è praticamente inesistente.

#### Confronto di similarità

spaCy può confrontare due oggetti e predire **quanto sono simili**:

```python
import spacy

nlp = spacy.load("en_core_web_md")

doc1 = nlp("I like fast food")
doc2 = nlp("I like pasta")
doc3 = nlp("The economy is growing")

print(f"doc1 vs doc2: {doc1.similarity(doc2):.4f}")
print(f"doc1 vs doc3: {doc1.similarity(doc3):.4f}")

# Similarità tra parole
token1 = nlp("king")[0]
token2 = nlp("queen")[0]
token3 = nlp("table")[0]

print(f"king vs queen: {token1.similarity(token2):.4f}")
print(f"king vs table: {token1.similarity(token3):.4f}")
```

> ▶️ **Esegui:** `python 101_example/ex08_similarita.py`

#### Aspettative realistiche sulla similarità

Il calcolo della similarità può essere utile, ma è importante avere aspettative realistiche:

- **Non esiste una definizione oggettiva di similarità**: dipende dall'applicazione. "I like burgers" e "I like pasta" sono simili se parliamo di preferenze alimentari, ma dissimili se analizziamo i cibi specifici.
- La similarità di `Doc` e `Span` è la **media** dei vettori dei token. Il vettore di "fast food" è la media dei vettori di "fast" e "food", che non è necessariamente rappresentativo della frase "fast food".
- La media dei vettori rende il vettore di più token **insensibile all'ordine** delle parole.

---

## Pipeline di Elaborazione

Quando chiami `nlp` su un testo, spaCy prima tokenizza il testo per produrre un oggetto `Doc`. Il `Doc` viene poi processato in diversi passaggi: questa è la **pipeline di elaborazione** (processing pipeline).

La pipeline usata dalle pipeline addestrate include tipicamente un tagger, un lemmatizer, un parser e un entity recognizer. Ogni componente della pipeline restituisce il `Doc` processato, che viene passato al componente successivo.

![Pipeline di elaborazione](https://spacy.io/images/pipeline.svg)

| Nome | Componente | Cosa crea | Descrizione |
|---|---|---|---|
| **tokenizer** | Tokenizer | `Doc` | Segmenta il testo in token. |
| **tagger** | Tagger | `Token.tag` | Assegna i tag part-of-speech. |
| **parser** | DependencyParser | `Token.head`, `Token.dep`, `Doc.sents`, `Doc.noun_chunks` | Assegna le etichette di dipendenza. |
| **ner** | EntityRecognizer | `Doc.ents`, `Token.ent_iob`, `Token.ent_type` | Rileva ed etichetta le entità nominate. |
| **lemmatizer** | Lemmatizer | `Token.lemma` | Assegna le forme base. |
| **textcat** | TextCategorizer | `Doc.cats` | Assegna etichette al documento. |
| **custom** | Componenti custom | `Doc._.xxx`, `Token._.xxx`, `Span._.xxx` | Assegna attributi, metodi o proprietà custom. |

### L'ordine dei componenti è importante?

I componenti statistici come tagger e parser sono tipicamente indipendenti. Tuttavia, i componenti custom possono dipendere da annotazioni impostate da altri componenti. Esempio: un lemmatizer custom potrebbe aver bisogno dei POS tag, quindi deve essere aggiunto **dopo** il tagger.

### Perché il tokenizer è speciale?

Il tokenizer è un componente "speciale" e non fa parte della pipeline regolare. Non compare in `nlp.pipe_names`. Il motivo è che può esistere solo un tokenizer, e mentre tutti gli altri componenti prendono un `Doc` e lo restituiscono, il tokenizer prende una **stringa di testo** e la trasforma in un `Doc`.

---

## Architettura

Le strutture dati centrali in spaCy sono la classe `Language`, il `Vocab` e l'oggetto `Doc`.

- **`Language`**: Usata per processare un testo e trasformarlo in un `Doc`. Tipicamente memorizzata come variabile `nlp`.
- **`Doc`**: Possiede la **sequenza di token** e tutte le loro annotazioni.
- **`Vocab`**: Centralizza stringhe, word vectors e attributi lessicali per evitare copie multiple. Risparmia memoria e assicura una **single source of truth**.

Le annotazioni testuali sono progettate per permettere una singola fonte di verità: il `Doc` possiede i dati, mentre `Span` e `Token` sono **viste che puntano al suo interno**.

![Architettura di spaCy](https://spacy.io/images/architecture.svg)

### Oggetti Contenitori

| Nome | Descrizione |
|---|---|
| `Doc` | Contenitore per accedere alle annotazioni linguistiche. |
| `DocBin` | Collezione di oggetti `Doc` per serializzazione binaria efficiente. |
| `Example` | Contenitore di annotazioni di training (reference + predizioni). |
| `Language` | Classe di processing che trasforma testo in oggetti `Doc`. |
| `Lexeme` | Voce nel vocabolario. È un "tipo di parola" senza contesto. |
| `Span` | Una fetta (slice) di un oggetto `Doc`. |
| `SpanGroup` | Collezione nominata di span appartenenti a un `Doc`. |
| `Token` | Un token individuale: parola, punteggiatura, spazio bianco, ecc. |

### Pipeline di Processing

La pipeline consiste in uno o più **componenti** chiamati sul `Doc` in ordine. Il tokenizer gira prima dei componenti. I componenti possono essere aggiunti con `Language.add_pipe()`.

| Nome | Descrizione |
|---|---|
| `AttributeRuler` | Imposta attributi dei token usando regole di matching. |
| `DependencyParser` | Predice le dipendenze sintattiche. |
| `EditTreeLemmatizer` | Predice le forme base delle parole. |
| `EntityLinker` | Disambigua entità verso nodi in una knowledge base. |
| `EntityRecognizer` | Predice entità nominate (persone, prodotti, ecc.). |
| `EntityRuler` | Aggiunge span di entità usando regole sui token. |
| `Lemmatizer` | Determina le forme base usando regole e lookup. |
| `Morphologizer` | Predice le feature morfologiche e i POS tag coarse-grained. |
| `SentenceRecognizer` | Predice i confini delle frasi. |
| `Sentencizer` | Implementa rilevazione dei confini frase basata su regole. |
| `Tagger` | Predice i tag part-of-speech. |
| `TextCategorizer` | Predice categorie o etichette sull'intero documento. |
| `Tok2Vec` | Applica un modello "token-to-vector" e imposta i suoi output. |
| `Tokenizer` | Segmenta il testo grezzo e crea oggetti `Doc`. |
| `Transformer` | Usa un modello transformer e imposta i suoi output. |

### Matcher

I matcher aiutano a trovare ed estrarre informazioni dai `Doc` basandosi su pattern che descrivono le sequenze cercate.

| Nome | Descrizione |
|---|---|
| `DependencyMatcher` | Match di sequenze basate su alberi di dipendenza (Semgrex). |
| `Matcher` | Match di sequenze di token basato su regole, simile alle regex. |
| `PhraseMatcher` | Match di sequenze di token basato su frasi. |

---

## Vocabolario, Hash e Lexeme

Quando possibile, spaCy memorizza i dati in un vocabolario (`Vocab`) **condiviso tra più documenti**. Per risparmiare memoria, spaCy codifica tutte le stringhe in **hash values**. Esempio: "coffee" ha l'hash `3197928453018144401`. Le etichette di entità come "ORG" e i tag POS come "VERB" sono anch'essi codificati. Internamente, spaCy "parla" solo in hash values.

- **Token**: Una parola, punteggiatura, ecc. *in contesto*, con attributi, tag e dipendenze.
- **Lexeme**: Un "tipo di parola" senza contesto. Include forma, flag (minuscolo, cifra, punteggiatura).
- **Doc**: Contenitore processato di token in contesto.
- **Vocab**: La collezione di lexeme.
- **StringStore**: Il dizionario che mappa hash values a stringhe.

![Doc, Vocab, Lexeme e StringStore](https://spacy.io/images/vocab_stringstore.svg)

### Esempio pratico

```python
import spacy

nlp = spacy.load("en_core_web_sm")
doc = nlp("I love coffee")

print(f"hash value: {nlp.vocab.strings['coffee']}")
print(f"string value: {nlp.vocab.strings[3197928453018144401]}")

lexeme = nlp.vocab["coffee"]
print(f"\nText: {lexeme.text}")
print(f"Orth (hash): {lexeme.orth}")
print(f"Shape: {lexeme.shape_}")
print(f"Prefix: {lexeme.prefix_}")
print(f"Suffix: {lexeme.suffix_}")
print(f"is_alpha: {lexeme.is_alpha}")
print(f"is_digit: {lexeme.is_digit}")
```

> ▶️ **Esegui:** `python 101_example/ex10_vocabolario.py`

**Output:**
```
hash value: 3197928453018144401
string value: coffee

Text: coffee
Orth (hash): 3197928453018144401
Shape: xxxx
Prefix: c
Suffix: fee
is_alpha: True
is_digit: False
```

La mappatura di parole a hash **non dipende dallo stato**. Per assicurarsi che ogni valore sia unico, spaCy usa una funzione di hash basata sulla stringa. L'hash di "coffee" sarà sempre lo stesso, indipendentemente dalla pipeline.

Tuttavia, gli hash **non possono essere invertiti**: non c'è modo di risolvere `3197928453018144401` tornando a "coffee". spaCy può solo cercarlo nel vocabolario. Per questo è essenziale che tutti gli oggetti creati abbiano accesso allo stesso vocabolario. Per prevenire questo problema, spaCy esporta il `Vocab` quando salvi un `Doc` o un oggetto `nlp`.

---

## Serializzazione

Se hai modificato la pipeline, il vocabolario, i vettori, le entità o aggiornato i modelli, vorrai **salvare i progressi**. Devi tradurre il contenuto e la struttura in un formato salvabile (file o byte string). Questo processo si chiama **serializzazione**.

spaCy include metodi di serializzazione integrati e supporta il [Pickle protocol](https://docs.python.org/3/library/pickle.html).

> **Attenzione con Pickle:** Quando deserializzi (unpickle) un oggetto, stai accettando di eseguire qualsiasi codice contenga. È come chiamare `eval()` su una stringa — **non deserializzare oggetti da fonti non attendibili**.

Tutte le classi container (`Language`/`nlp`, `Doc`, `Vocab`, `StringStore`) hanno i seguenti metodi:

| Metodo | Ritorna | Esempio |
|---|---|---|
| `to_bytes` | bytes | `data = nlp.to_bytes()` |
| `from_bytes` | object | `nlp.from_bytes(data)` |
| `to_disk` | - | `nlp.to_disk("/path")` |
| `from_disk` | object | `nlp.from_disk("/path")` |

### Esempi di serializzazione

```python
import spacy

nlp = spacy.load("en_core_web_sm")
doc = nlp("I love coffee")

# Serializza nlp su disco
nlp.to_disk("/tmp/my_nlp")

# Ricarica
nlp2 = spacy.load("/tmp/my_nlp")

# Serializza Doc in bytes
doc_bytes = doc.to_bytes()

# Ricostruisci Doc (richiede lo stesso vocabolario)
doc2 = spacy.tokens.Doc(nlp.vocab).from_bytes(doc_bytes)
```

> ▶️ **Esegui:** `python 101_example/ex11_serializzazione.py`

---

## Training

I componenti di spaCy (tagger, parser, text categorizer) sono alimentati da **modelli statistici**. Ogni "decisione" è una **predizione** basata sui **valori dei pesi** correnti del modello. I pesi sono stimati in base agli esempi visti durante il **training**.

Il training è un processo **iterativo**: le predizioni del modello vengono confrontate con le annotazioni di riferimento per stimare il **gradiente della loss**. Il gradiente viene usato per calcolare il gradiente dei pesi tramite [backpropagation](https://thinc.ai/docs/backprop101). I gradienti indicano come i pesi dovrebbero cambiare per avvicinare le predizioni alle etichette di riferimento.

![Processo di training](https://spacy.io/images/training.svg)

- **Training data**: Esempi e loro annotazioni.
- **Text**: Il testo di input.
- **Label**: L'etichetta che il modello dovrebbe predire.
- **Gradient**: La direzione e il tasso di cambiamento. Minimizzare il gradiente dei pesi dovrebbe avvicinare le predizioni alle etichette di riferimento.

### Generalizzazione

Quando addestriamo un modello, non vogliamo solo che memorizzi gli esempi: vogliamo che trovi una teoria **generalizzabile** a dati mai visti. Il modello deve imparare che "Amazon" in contesti *come questo* è probabilmente un'azienda.

Per questo i dati di training devono essere **rappresentativi** dei dati che vuoi processare. Un modello addestrato su Wikipedia (dove le frasi alla prima persona sono rare) probabilmente performerebbe male su Twitter.

Se vuoi addestrare un modello da zero, hai tipicamente bisogno di almeno qualche centinaio di esempi sia per il training che per la valutazione.

### Configurazione del Training

I file di configurazione includono tutte le **impostazioni e iperparametri** per addestrare la pipeline. Invece di fornire molti argomenti sulla riga di comando, passi solo il tuo file `config.cfg` a `spacy train`.

```bash
spacy train config.cfg --output ./output --paths.train ./train.spacy --paths.dev ./dev.spacy
```

![Ciclo di vita della pipeline](https://spacy.io/images/lifecycle.svg)

### Componenti Addestrabili

La classe `Pipe` di spaCy aiuta a implementare componenti personalizzati che hanno la propria istanza di modello, fanno predizioni su oggetti `Doc` e possono essere aggiornati usando `spacy train`.

![Metodi di Pipe](https://spacy.io/images/trainable_component.svg)

---

## Dati Linguistici

Ogni lingua è diversa, piena di **eccezioni e casi speciali**, specialmente tra le parole più comuni. Il modulo `lang` contiene tutti i dati specifici per lingua, organizzati in semplici file Python.

| Nome | Descrizione |
|---|---|
| **Stop words** | Lista delle parole più comuni utili da filtrare (es. "and", "I"). I token corrispondenti restituiranno `True` per `is_stop`. |
| **Tokenizer exceptions** | Regole speciali per il tokenizer, es. contrazioni come "can't" o abbreviazioni con punteggiatura come "U.K.". |
| **Punctuation rules** | Regex per dividere i token su punteggiatura o caratteri speciali. Include regole per prefissi, suffissi e infissi. |
| **Character classes** | Classi di caratteri per le regex: caratteri latini, virgolette, trattini, icone. |
| **Lexical attributes** | Funzioni custom per attributi lessicali, es. `like_num` con parole specifiche come "ten" o "hundred". |
| **Syntax iterators** | Funzioni che calcolano viste di un `Doc` basate sulla sintassi (usate per noun chunks). |
| **Lemmatizer** | Implementazione custom del lemmatizer e tabelle di lemmatizzazione. |

---

## FAQ e Community

### Il mio codice non funziona!

Prima di segnalare un problema:
1. Cerca se il problema è già stato segnalato.
2. Controlla la [troubleshooting guide](https://spacy.io/usage#troubleshooting).

**Quando qualcosa è sicuramente un bug?**
Qualsiasi errore a livello C (segmentation fault, memory error) **è sempre** un bug di spaCy.

**Dove chiedere aiuto:**
- **Stack Overflow**: Domande d'uso e problemi specifici con il tuo codice.
- **GitHub discussions**: Discussione generale, idee di progetto.
- **GitHub issue tracker**: Bug report e suggerimenti di miglioramento.

> **Nota importante**: Non è possibile fornire supporto individuale via email. L'aiuto è più prezioso se condiviso pubblicamente, così più persone possono beneficiarne.

### Come posso contribuire?

Non devi essere un esperto NLP o un pro Python per contribuire. Un buon punto di partenza è l'etichetta [`help wanted (easy)`](https://github.com/explosion/spaCy/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted+%28easy%29%22) su GitHub.

---

## Riepilogo: Esempio Completo

```python
import spacy
from spacy import displacy

# Carica il modello
nlp = spacy.load("en_core_web_sm")

# Processa un testo
doc = nlp("Apple is looking at buying U.K. startup for $1 billion")

# 1. Tokenizzazione
print("=== TOKEN ===")
for token in doc:
    print(token.text)

# 2. Annotazioni linguistiche
print("\n=== POS E DIPENDENZE ===")
for token in doc:
    print(f"{token.text:12} | {token.pos_:6} | {token.dep_:10} | {token.head.text}")

# 3. Entità
print("\n=== ENTITÀ ===")
for ent in doc.ents:
    print(f"{ent.text:15} | {ent.label_:8} | {spacy.explain(ent.label_)}")

# 4. Salva visualizzazione HTML
html = displacy.render(doc, style="dep", page=True)
with open("displacy_output.html", "w", encoding="utf-8") as f:
    f.write(html)

print("\nVisualizzazione salvata in 'displacy_output.html'")
```

> ▶️ **Esegui:** `python 101_example/ex13_riepilogo_completo.py`

---

> **Riferimenti**
> - Documentazione ufficiale: [spacy.io](https://spacy.io)
> - Corso interattivo gratuito: [course.spacy.io](https://course.spacy.io)
> - Repository GitHub: [github.com/explosion/spaCy](https://github.com/explosion/spaCy)
>
> *Ultimo aggiornamento: basato su spaCy v3.7*
