# spaCy `DependencyParser`: guida didattica completa da zero

Questa guida spiega il componente `DependencyParser` di spaCy a una persona che parte da zero: prima introduce i concetti di base, poi mostra come leggere un albero sintattico, poi documenta ogni funzione e proprieta' dell'API.

Fonti ufficiali usate:

- API `DependencyParser`: <https://spacy.io/api/dependencyparser>
- API `TrainablePipe`, da cui `DependencyParser` eredita diversi metodi: <https://spacy.io/api/pipe>
- Architettura `TransitionBasedParser`: <https://spacy.io/api/architectures#TransitionBasedParser>
- Guida spaCy alle dipendenze sintattiche: <https://spacy.io/usage/linguistic-features#dependency-parse>

## Indice

1. Che problema risolve il dependency parsing
2. Glossario minimo: testo, token, doc, pipeline, componenti
3. Che cosa produce `DependencyParser`
4. Come leggere una dipendenza sintattica
5. Esempio ufficiale spiegato token per token
6. Installazione e primo uso
7. Quando usare e quando non usare il parser
8. Come funziona l'algoritmo
9. Configurazione del componente
10. Annotazioni di training: `heads` e `deps`
11. API completa di `DependencyParser`
12. API ereditata da `TrainablePipe`
13. Serializzazione
14. Errori comuni e debugging
15. Esempio completo: mini parser addestrato da zero

## 1. Che problema risolve il dependency parsing

Una frase non e' solo una sequenza di parole. Le parole hanno relazioni tra loro.

Esempio:

```text
Apple is looking at buying U.K. startup for $1 billion.
```

Una lettura sintattica possibile e':

- `looking` e' il verbo principale della frase;
- `Apple` e' il soggetto di `looking`;
- `is` e' un ausiliare di `looking`;
- `buying` e' collegato a `at`;
- `startup` e' l'oggetto di `buying`;
- `$1 billion` e' un'espressione monetaria collegata alla struttura della frase.

Il dependency parsing serve proprio a costruire questa rete di relazioni. In un parser a dipendenze ogni token, cioe' ogni parola o segno di punteggiatura, dipende da un altro token chiamato `head`. Il collegamento fra token e head ha una label, per esempio `nsubj`, `dobj`, `aux`, `ROOT`.

Questa informazione e' utile per:

- estrarre il soggetto o l'oggetto di un verbo;
- capire a quale parola si riferisce un aggettivo;
- trovare gruppi nominali come `insurance liability`;
- costruire regole linguistiche piu' robuste di una semplice ricerca testuale;
- fare analisi grammaticale;
- preparare feature per classificazione o information extraction;
- segmentare un testo in frasi quando si usa il parser di spaCy.

## 2. Glossario minimo

Prima dell'API servono alcuni concetti fondamentali.

### Testo

Il testo e' una stringa Python:

```python
text = "Apple is looking at buying U.K. startup for $1 billion."
```

Da solo, il testo non ha ancora annotazioni linguistiche. E' solo una sequenza di caratteri.

### Token

Un token e' una unita' linguistica prodotta dal tokenizer. Di solito e' una parola, un numero, un simbolo o un segno di punteggiatura.

Esempio:

```text
Apple | is | looking | at | buying | U.K. | startup | for | $ | 1 | billion | .
```

Nota importante: token non significa sempre "parola separata da spazi". `U.K.` puo' restare un unico token; `$` puo' diventare un token separato; la punteggiatura finale diventa spesso un token.

### Doc

Un `Doc` e' l'oggetto spaCy che contiene il testo tokenizzato e tutte le annotazioni linguistiche. Quando chiami:

```python
doc = nlp("I like NLP.")
```

ottieni un `Doc`. Puoi iterarlo:

```python
for token in doc:
    print(token.text)
```

Ogni elemento dell'iterazione e' un `Token`.

### Pipeline

Una pipeline spaCy e' una sequenza ordinata di componenti che lavorano sul `Doc`.

Esempio semplificato:

```text
testo grezzo
  -> tokenizer
  -> tok2vec
  -> tagger
  -> parser
  -> ner
  -> Doc annotato
```

Il parser non lavora su una stringa grezza. Lavora su un `Doc` gia' tokenizzato e, in molti modelli preaddestrati, usa rappresentazioni prodotte da componenti precedenti come `tok2vec`.

### Componente

Un componente e' un oggetto chiamabile che prende un `Doc`, lo modifica e restituisce un `Doc`. `DependencyParser` e' un componente addestrabile.

### Modello preaddestrato vs pipeline vuota

```python
nlp = spacy.load("en_core_web_sm")
```

carica una pipeline gia' addestrata.

```python
nlp = spacy.blank("en")
parser = nlp.add_pipe("parser")
```

crea una pipeline vuota con un parser non addestrato. Un parser non addestrato non conosce la lingua: prima bisogna inizializzarlo e addestrarlo con esempi annotati.

## 3. Che cosa produce `DependencyParser`

Secondo la documentazione ufficiale, il parser assegna annotazioni a questi campi:

| Campo | Dove si trova | Tipo | Significato |
| --- | --- | --- | --- |
| `Token.dep` | su ogni token | `int` | hash numerico della relazione di dipendenza |
| `Token.dep_` | su ogni token | `str` | label leggibile della relazione, per esempio `nsubj` |
| `Token.head` | su ogni token | `Token` | token da cui il token corrente dipende |
| `Token.is_sent_start` | su ogni token | `bool` | `True` se il token inizia una frase |
| `Doc.sents` | sul documento | iteratore di `Span` | frasi determinate da `Token.is_sent_start` |

Esempio:

```python
import spacy

nlp = spacy.load("en_core_web_sm")
doc = nlp("Autonomous cars shift insurance liability toward manufacturers.")

for token in doc:
    print(token.text, token.dep_, token.head.text, token.is_sent_start)
```

Possibile output:

```text
Autonomous amod cars True
cars nsubj shift False
shift ROOT shift False
insurance compound liability False
liability dobj shift False
toward prep shift False
manufacturers pobj toward False
. punct shift False
```

La cosa importante e' questa:

```python
token.dep_
```

dice il tipo di relazione.

```python
token.head
```

dice a quale token e' collegato.

## 4. Come leggere una dipendenza sintattica

Prendiamo questa riga:

```text
cars nsubj shift
```

Significa:

- il token corrente e' `cars`;
- la relazione e' `nsubj`, cioe' nominal subject;
- la testa sintattica e' `shift`;
- quindi `cars` e' soggetto nominale di `shift`.

In forma grafica:

```text
cars --nsubj--> shift
```

In spaCy si dice spesso:

- `cars` e' il child;
- `shift` e' la head;
- `nsubj` e' la dependency label;
- l'arco etichettato `nsubj` collega child e head.

### Il token `ROOT`

Ogni frase ha un token principale, chiamato `ROOT`. Per convenzione, la head del token `ROOT` e' il token stesso.

Esempio:

```text
shift ROOT shift
```

Vuol dire che `shift` e' la radice dell'albero della frase.

### Albero di dipendenza

Le dipendenze formano un albero. In un albero:

- ogni token ha esattamente una head;
- la root e' il punto principale;
- i token collegati a una stessa head sono i suoi children;
- puoi salire verso la root con `token.ancestors`;
- puoi scendere verso i figli con `token.children`;
- puoi prendere tutto il sottoalbero con `token.subtree`.

## 5. Esempio ufficiale spiegato token per token

La guida spaCy usa spesso questa frase:

```text
Apple is looking at buying U.K. startup for $1 billion.
```

Con un modello inglese, puoi ispezionarla cosi':

```python
import spacy

nlp = spacy.load("en_core_web_sm")
doc = nlp("Apple is looking at buying U.K. startup for $1 billion.")

for token in doc:
    print(token.i, token.text, token.dep_, token.head.text)
```

Cosa leggere nell'output:

- `token.i` e' la posizione del token nel documento;
- `token.text` e' il testo originale del token;
- `token.dep_` e' la relazione sintattica in forma leggibile;
- `token.head.text` e' il testo della head.

Se l'output contiene:

```text
0 Apple nsubj looking
2 looking ROOT looking
```

significa che `looking` e' la root e `Apple` ne e' il soggetto.

Per capire label apparentemente criptiche:

```python
import spacy

print(spacy.explain("nsubj"))
print(spacy.explain("dobj"))
print(spacy.explain("ROOT"))
```

`spacy.explain` non e' una funzione del parser, ma e' molto utile per imparare le label.

## 6. Installazione e primo uso

Installa spaCy:

```bash
python -m pip install spacy
```

Installa un modello inglese piccolo:

```bash
python -m spacy download en_core_web_sm
```

Esegui il primo parse:

```python
import spacy

nlp = spacy.load("en_core_web_sm")
doc = nlp("I like natural language processing.")

for token in doc:
    print(f"{token.text:12} dep={token.dep_:8} head={token.head.text}")
```

Controlla se il documento ha annotazioni di dipendenza:

```python
print(doc.has_annotation("DEP"))
```

Se restituisce `True`, il parser ha scritto `Token.dep`.

Se restituisce `False`, non puoi usare in modo affidabile attributi come `Token.dep_`, `Token.head` o `Doc.sents`.

## 7. Quando usare e quando non usare il parser

### Usa `DependencyParser` quando vuoi

- sapere "chi fa cosa" in una frase;
- trovare il soggetto di un verbo;
- trovare oggetti, modificatori, preposizioni, complementi;
- iterare su frasi con `Doc.sents` usando un modello statistico;
- creare regole linguistiche basate su struttura, non solo su parole;
- addestrare una pipeline su dipendenze custom;
- valutare metriche come attachment score e accuratezza delle label.

### Non usarlo quando basta meno

Non usare il parser se:

- ti serve solo dividere il testo in token: basta il tokenizer;
- ti serve solo dividere in frasi con regole semplici: valuta `sentencizer`;
- ti serve solo POS tagging: basta un tagger o morphologizer;
- devi massimizzare velocita' e non userai mai sintassi;
- stai lavorando con una lingua o dominio senza dati adeguati e non puoi addestrare o validare il modello.

### Disabilitare il parser per velocita'

Nei modelli preaddestrati spaCy il parser e' spesso abilitato di default. Se non ti serve:

```python
nlp = spacy.load("en_core_web_sm", disable=["parser"])
```

Oppure temporaneamente:

```python
with nlp.disable_pipes("parser"):
    doc = nlp("This text is processed without the parser.")
```

## 8. Come funziona l'algoritmo

Questa sezione non serve per usare la funzione base, ma e' importante per capire che cosa il parser sta facendo.

### Parser a transizioni

Il parser di spaCy e' transition-based. Questo significa che non predice l'albero completo in un solo passaggio. Predice una sequenza di azioni.

Un parser a transizioni mantiene uno stato interno, concettualmente simile a:

```text
stack:  token gia' considerati
buffer: token ancora da processare
arcs:   archi di dipendenza gia' creati
```

A ogni passo il modello sceglie un'azione. Le azioni esatte sono implementazione interna, ma concettualmente includono operazioni come:

- spostare un token dal buffer allo stack;
- creare un arco fra due token;
- ridurre un token gia' collegato;
- decidere un confine di frase.

Il parser di spaCy usa una variante del sistema arc-eager non monotono descritto da Honnibal e Johnson (2014). "Arc-eager" significa che il parser puo' creare archi presto, mentre scorre la frase. "Non monotono" significa che il sistema puo' correggere alcune decisioni precedenti invece di essere completamente bloccato da una scelta iniziale.

### Transizione `break`

spaCy aggiunge una transizione `break`. Questa azione serve a fare sentence segmentation: decide dove una frase finisce e dove comincia la successiva. Per questo il parser assegna anche:

```python
Token.is_sent_start
Doc.sents
```

### Pseudo-projective dependency parsing

Alcune lingue o costruzioni producono dipendenze non proiettive, cioe' archi che si incrociano se disegnati sopra la frase.

Molti sistemi a transizioni sono piu' semplici quando l'albero e' proiettivo. spaCy usa la trasformazione pseudo-proiettiva di Nivre (2005): durante il training trasforma temporaneamente strutture non proiettive in una forma che il sistema puo' gestire e poi recupera l'analisi finale.

Conseguenza pratica: il parser puo' gestire anche strutture non proiettive, ma alcune label interne possono codificare informazione aggiuntiva per recuperare la struttura originale. Questo e' uno dei motivi per cui `min_action_freq` puo' influire non solo sulle label ma anche sulla struttura degli attachment.

### Imitation learning

Nel training, il parser non guarda solo la sequenza perfetta di azioni gold. La documentazione dice che segue le azioni previste dai pesi correnti e, a ogni stato, determina quali azioni sono ancora compatibili con il miglior parse raggiungibile da quello stato.

In parole semplici:

1. il parser prova a processare una frase;
2. puo' arrivare in uno stato non perfetto;
3. il training calcola quali azioni sono ancora buone da quello stato;
4. aumenta lo score delle azioni buone;
5. diminuisce lo score delle altre;
6. se piu' azioni sono ugualmente ottimali, il sistema puo' considerarle tutte.

Questo rende il training piu' robusto perche' il modello impara anche a recuperare da stati realistici, non solo dalla traiettoria ideale.

### Architettura neurale `TransitionBasedParser`

L'architettura `spacy.TransitionBasedParser.v2` e' usata per dependency parsing e NER. Per il parser:

- `tok2vec` mappa ogni token in un vettore numerico;
- `lower` costruisce vettori specifici per le feature dello stato;
- `upper`, opzionale, predice score delle azioni a partire dalla rappresentazione dello stato;
- `nO` e' il numero di azioni possibili da predire.

Il punto cruciale: il modello non predice direttamente "questa parola e' soggetto". Predice azioni. La sequenza di azioni produce poi archi e label.

## 9. Configurazione del componente

Di solito non si chiama direttamente il costruttore `DependencyParser`. Si usa:

```python
nlp = spacy.blank("en")
parser = nlp.add_pipe("parser")
```

La factory `parser` crea il componente con configurazione coerente.

Esempio con config:

```python
nlp = spacy.blank("en")
parser = nlp.add_pipe(
    "parser",
    config={
        "update_with_oracle_cut_size": 100,
        "learn_tokens": False,
        "min_action_freq": 30,
    },
)
```

### Parametri della config

| Parametro | Default | Significato | Quando modificarlo |
| --- | --- | --- | --- |
| `moves` | `None` | sistema/lista di transizioni. Se non lo passi, viene inferito dai dati | quasi mai; uso avanzato |
| `update_with_oracle_cut_size` | `100` | durante il training spezza sequenze lunghe in segmenti piu' corti usando stati intermedi dalla storia gold | raramente; utile con frasi molto lunghe |
| `learn_tokens` | `False` | permette al parser di imparare a unire subtokens sovrasegmentati rispetto al gold standard | sperimentale; usalo solo se hai mismatch tokenizzazione/gold |
| `min_action_freq` | `30` | azioni etichettate rare vengono ricondotte a `dep` | abbassalo per mantenere label rare, alzalo per ridurre rumore |
| `model` | `TransitionBasedParser` | modello Thinc che assegna score alle azioni | solo se progetti architetture custom |
| `scorer` | scorer parser | funzione di valutazione | solo se hai metriche custom |

### Dettaglio su `scorer`

Lo scorer predefinito del parser combina due valutazioni:

- dependency scoring, cioe' quanto sono corrette head e label di dipendenza;
- span scoring per le frasi, cioe' quanto sono corretti i confini frase esposti da `Doc.sents`.

La documentazione del costruttore indica che lo scorer default usa `Scorer.score_deps` per l'attributo `dep`, ignorando label come `p` e `punct`, e `Scorer.score_spans` per l'attributo `sents`.

Questo dettaglio e' importante perche' la punteggiatura spesso non viene valutata allo stesso modo delle relazioni sintattiche principali. Se confronti metriche fra esperimenti, devi sapere quali label sono incluse o escluse.

### Dettaglio su `min_action_freq`

Questo parametro sembra legato solo alle label, ma puo' influire anche sulla struttura dell'albero. Motivo: spaCy usa label anche per rappresentare informazione pseudo-proiettiva. Se una label rara viene ricondotta a `dep`, potresti perdere informazione utile a ricostruire un arco.

## 10. Annotazioni di training: `heads` e `deps`

Per addestrare un parser devi fornire esempi in cui ogni token ha:

- una head;
- una dependency label.

In spaCy gli esempi di training usano `Example`.

Esempio:

```python
from spacy.training import Example

text = "I like NLP."
annotations = {
    "heads": [1, 1, 1, 1],
    "deps": ["nsubj", "ROOT", "dobj", "punct"],
}
example = Example.from_dict(nlp.make_doc(text), annotations)
```

Vediamo token per token:

| Indice | Token | Head index | Head token | Dep |
| --- | --- | --- | --- | --- |
| 0 | `I` | 1 | `like` | `nsubj` |
| 1 | `like` | 1 | `like` | `ROOT` |
| 2 | `NLP` | 1 | `like` | `dobj` |
| 3 | `.` | 1 | `like` | `punct` |

La lista `heads` ha la stessa lunghezza dei token. Il valore `heads[i]` indica l'indice della head del token `i`. Per la root, la head e' il token stesso.

Errore tipico:

```python
annotations = {"heads": [1, 1], "deps": ["nsubj", "ROOT"]}
```

Se il testo produce 4 token ma le liste hanno lunghezza 2, il training fallisce.

## 11. API completa di `DependencyParser`

Questa sezione documenta ogni metodo/proprieta' indicato nella pagina ufficiale.

### 11.1 `DependencyParser.__init__`

Scopo: creare un'istanza del parser.

Firma concettuale:

```python
DependencyParser(
    vocab,
    model,
    name="parser",
    moves=None,
    *,
    update_with_oracle_cut_size=100,
    learn_tokens=False,
    min_action_freq=30,
    scorer=None,
)
```

#### Parametri

| Parametro | Significato |
| --- | --- |
| `vocab` | vocabolario condiviso della pipeline |
| `model` | modello Thinc che produce score delle azioni |
| `name` | nome del componente, usato anche come chiave in `losses` |
| `moves` | sistema/lista di transizioni, inferibile dai dati |
| `update_with_oracle_cut_size` | spezzatura delle sequenze lunghe durante training |
| `learn_tokens` | abilita merge di subtokens in training, sperimentale |
| `min_action_freq` | frequenza minima per mantenere azioni etichettate |
| `scorer` | funzione di scoring |

#### Uso consigliato

Non chiamarlo direttamente in codice normale. Usa:

```python
import spacy

nlp = spacy.blank("en")
parser = nlp.add_pipe("parser")
```

`nlp.add_pipe("parser")` chiama la factory spaCy, crea il modello corretto, collega il componente al vocab e lo inserisce nella pipeline.

#### Quando usarlo

- Quasi sempre: tramite `nlp.add_pipe`.
- Diretto: solo se stai lavorando a basso livello su componenti spaCy o su test interni.

#### Da non confondere

Creare un parser non significa addestrarlo. Dopo:

```python
parser = nlp.add_pipe("parser")
```

il parser esiste, ma non sa ancora analizzare frasi in modo utile se non e' stato inizializzato e addestrato.

### 11.2 `DependencyParser.__call__(doc)`

Scopo: applicare il parser a un singolo `Doc`.

Firma:

```python
doc = parser(doc)
```

#### Input

Un oggetto `Doc` gia' tokenizzato.

#### Output

Restituisce lo stesso `Doc`, modificato in-place.

#### Cosa significa "in-place"

Questo:

```python
doc = nlp.make_doc("I like NLP.")
same_doc = parser(doc)
print(doc is same_doc)
```

stampa `True`: non viene creato un documento nuovo. Il parser scrive annotazioni nel documento gia' esistente.

#### Esempio

```python
doc = nlp.make_doc("I like NLP.")
doc = parser(doc)

for token in doc:
    print(token.text, token.dep_, token.head.text)
```

#### Quando usarlo

- quando hai gia' un `Doc` e vuoi applicare solo il parser;
- per debug;
- in esempi didattici;
- in pipeline custom.

#### Quando evitare

Con modelli preaddestrati, non sempre conviene chiamare il parser isolato: potrebbe dipendere da componenti precedenti come `tok2vec`. Nell'uso normale preferisci:

```python
doc = nlp("I like NLP.")
```

cosi' spaCy applica i componenti nel giusto ordine.

#### Meccanismo interno

La documentazione dice che `__call__` delega a:

1. `predict(docs)`;
2. `set_annotations(docs, scores)`.

Quindi concettualmente:

```python
scores = parser.predict([doc])
parser.set_annotations([doc], scores)
```

### 11.3 `DependencyParser.pipe(docs, batch_size=128)`

Scopo: applicare il parser a molti documenti.

Firma:

```python
for doc in parser.pipe(docs, batch_size=128):
    ...
```

#### Input

Un iterabile di `Doc`.

#### Output

Un iteratore che produce `Doc` processati nello stesso ordine.

#### Esempio

```python
docs = [
    nlp.make_doc("I like NLP."),
    nlp.make_doc("You like spaCy."),
]

for doc in parser.pipe(docs, batch_size=2):
    print([(token.text, token.dep_, token.head.text) for token in doc])
```

#### Perche' esiste `batch_size`

I modelli neurali sono piu' efficienti se elaborano piu' documenti insieme. `batch_size` dice quanti documenti accumulare prima di chiamare il modello.

#### Quando usarlo

- molti documenti;
- performance;
- pipeline custom con `Doc` gia' creati.

#### Differenza con `nlp.pipe`

`parser.pipe` applica solo il parser ai `Doc`.

`nlp.pipe` prende testi o `Doc` e applica tutta la pipeline.

Uso comune:

```python
for doc in nlp.pipe(texts, batch_size=100):
    ...
```

### 11.4 `DependencyParser.initialize(get_examples, *, nlp=None, labels=None)`

Scopo: preparare il componente per il training.

Firma:

```python
parser.initialize(get_examples, nlp=nlp, labels=None)
```

Nella pratica si usa spesso:

```python
optimizer = nlp.initialize(lambda: examples)
```

che inizializza tutti i componenti della pipeline.

#### Input

`get_examples` e' una funzione senza argomenti che restituisce esempi annotati:

```python
def get_examples():
    return examples
```

Gli esempi devono essere oggetti `Example`.

#### Cosa fa `initialize`

Fa piu' cose:

- legge gli esempi;
- controlla che il modello abbia shape coerenti;
- inferisce dimensioni mancanti;
- trova le label presenti nei dati;
- prepara le azioni possibili del transition system;
- imposta l'output dimension del modello;
- restituisce/usa informazioni necessarie per il training.

#### Esempio

```python
import spacy
from spacy.training import Example

nlp = spacy.blank("en")
parser = nlp.add_pipe("parser")

example = Example.from_dict(
    nlp.make_doc("I like NLP."),
    {"heads": [1, 1, 1, 1], "deps": ["nsubj", "ROOT", "dobj", "punct"]},
)

optimizer = nlp.initialize(lambda: [example])
```

#### Parametro `labels`

`labels` permette di passare label gia' calcolate, ad esempio generate con `spacy init labels`.

Serve quando:

- vuoi inizializzazione riproducibile;
- il dataset e' grande e non vuoi scansionarlo per estrarre label;
- vuoi essere sicuro che tutte le label siano presenti anche se il campione e' piccolo.

#### Errori comuni

- `get_examples` restituisce una lista vuota;
- le liste `heads` e `deps` non hanno la stessa lunghezza dei token;
- le label di training sono incoerenti;
- si aggiungono label dopo l'inizializzazione senza gestire resizing.

### 11.5 `DependencyParser.predict(docs)`

Scopo: calcolare predizioni interne senza modificare i documenti.

Firma:

```python
scores = parser.predict(docs)
```

#### Input

Un iterabile di `Doc`.

#### Output

Uno stato interno del parser, documentato come helper class per il parse state. Non e' pensato come formato pubblico stabile da interpretare manualmente.

#### Esempio

```python
docs = [nlp.make_doc("I like NLP.")]
scores = parser.predict(docs)
print(type(scores))
```

#### Punto didattico importante

Dopo `predict`, i `Doc` non sono ancora annotati:

```python
docs = [nlp.make_doc("I like NLP.")]
scores = parser.predict(docs)
print(docs[0].has_annotation("DEP"))  # probabilmente False
```

Per scrivere le annotazioni devi chiamare `set_annotations`.

#### Quando usarlo

- debugging interno;
- pipeline custom;
- separare calcolo e scrittura annotazioni;
- capire il ciclo `__call__ = predict + set_annotations`.

#### Quando evitarlo

Nell'uso normale:

```python
doc = nlp("I like NLP.")
```

e' piu' semplice e meno fragile.

### 11.6 `DependencyParser.set_annotations(docs, scores)`

Scopo: scrivere sui `Doc` le predizioni gia' calcolate da `predict`.

Firma:

```python
parser.set_annotations(docs, scores)
```

#### Input

- `docs`: gli stessi documenti passati a `predict`;
- `scores`: oggetto restituito da `predict`.

#### Output

Modifica i documenti in-place. Non usarlo con `scores` provenienti da altri documenti.

#### Esempio

```python
docs = [nlp.make_doc("I like NLP.")]
scores = parser.predict(docs)
parser.set_annotations(docs, scores)

for token in docs[0]:
    print(token.text, token.dep_, token.head.text)
```

#### Quando usarlo

- codice avanzato;
- test;
- debugging;
- se vuoi misurare separatamente predizione e applicazione delle annotazioni.

### 11.7 `DependencyParser.update(examples, *, drop=0.0, sgd=None, losses=None)`

Scopo: aggiornare i pesi del modello usando esempi annotati.

Firma:

```python
losses = parser.update(examples, drop=0.1, sgd=optimizer, losses=losses)
```

In pratica si usa spesso:

```python
nlp.update(examples, sgd=optimizer, drop=0.1, losses=losses)
```

per aggiornare tutta la pipeline.

#### Parametri

| Parametro | Significato |
| --- | --- |
| `examples` | batch di `Example`, cioe' coppie predicted/reference |
| `drop` | dropout rate durante training |
| `sgd` | ottimizzatore Thinc |
| `losses` | dizionario aggiornato con la loss del componente |

#### Esempio

```python
optimizer = nlp.initialize(lambda: examples)

for epoch in range(20):
    losses = {}
    nlp.update(examples, sgd=optimizer, drop=0.1, losses=losses)
    print(epoch, losses)
```

#### Cosa succede internamente

`update` delega a:

1. `predict`;
2. `get_loss`;
3. backpropagation;
4. aggiornamento dei parametri.

#### Quando usarlo

- addestramento da zero;
- fine-tuning;
- esperimenti didattici;
- training loop custom.

#### Quando evitarlo

Per training serio su dataset reali, conviene usare il sistema config di spaCy e il comando CLI `spacy train`, perche' gestisce batching, valutazione, salvataggio, seed, GPU e config.

### 11.8 `DependencyParser.get_loss(examples, scores)`

Scopo: calcolare loss e gradiente a partire da esempi gold e predizioni.

Firma:

```python
loss, gradient = parser.get_loss(examples, scores)
```

#### Input

- `examples`: esempi gold;
- `scores`: output di `predict`.

#### Output

Una tupla:

```python
(loss, gradient)
```

`loss` e' un numero. `gradient` e' un oggetto interno usato per aggiornare il modello.

#### Esempio

```python
scores = parser.predict([example.predicted for example in examples])
loss, gradient = parser.get_loss(examples, scores)
print(loss)
print(type(gradient))
```

#### Quando usarlo

- quasi mai in applicazioni normali;
- debug del training;
- ricerca;
- componenti custom;
- capire perche' la loss non scende.

#### Relazione con `update`

`update` chiama `get_loss`. Se usi `update`, non devi chiamare `get_loss` manualmente.

### 11.9 `DependencyParser.create_optimizer()`

Scopo: creare un ottimizzatore per il componente.

Firma:

```python
optimizer = parser.create_optimizer()
```

#### Output

Un oggetto optimizer Thinc. Secondo la documentazione di `TrainablePipe`, il default e' Adam con impostazioni default.

#### Esempio

```python
optimizer = parser.create_optimizer()
print(type(optimizer))
```

#### Quando usarlo

- training manuale;
- esperimenti;
- test di componenti.

#### Quando evitarlo

Se usi:

```python
optimizer = nlp.initialize(lambda: examples)
```

di solito non ti serve chiamare `create_optimizer` direttamente.

### 11.10 `DependencyParser.use_params(params)`

Scopo: usare temporaneamente parametri diversi del modello.

Firma:

```python
with parser.use_params(params):
    doc = parser(doc)
```

#### Input

`params` e' un dizionario di parametri compatibile con il modello.

#### Cosa fa

Dentro il blocco `with`, il parser usa i parametri passati. Alla fine del blocco, i parametri originali vengono ripristinati.

#### Esempio

```python
params = parser.model.get_param_dict()

with parser.use_params(params):
    doc = nlp("I like NLP.")
    print([(token.text, token.dep_) for token in doc])
```

#### Quando usarlo

- valutare parametri mediati;
- confrontare checkpoint;
- training avanzato;
- esperimenti controllati.

#### Quando evitarlo

Quasi sempre in codice applicativo. Se vuoi caricare un modello, usa `from_disk` o `spacy.load`.

### 11.11 `DependencyParser.add_label(label)`

Scopo: aggiungere una nuova label di dipendenza al componente.

Firma:

```python
result = parser.add_label("nsubj")
```

#### Input

Una stringa label.

#### Output

- `1` se la label era nuova;
- `0` se la label era gia' presente.

#### Esempio

```python
nlp = spacy.blank("en")
parser = nlp.add_pipe("parser")

print(parser.add_label("nsubj"))  # 1
print(parser.add_label("nsubj"))  # 0
print(parser.labels)
```

#### Quando usarlo

- prima dell'inizializzazione;
- in piccoli esempi didattici;
- quando vuoi dichiarare label manualmente.

#### Quando non serve

Se `initialize` riceve esempi rappresentativi:

```python
nlp.initialize(lambda: examples)
```

spaCy estrae automaticamente le label dagli esempi.

#### Attenzione

Aggiungere label dopo che il modello e' gia' inizializzato puo' richiedere resizing dell'output. Se la componente non e' resizable o se lo fai male, puoi ottenere errori o dimenticanza catastrofica.

### 11.12 `DependencyParser.set_output(nO)`

Scopo: cambiare la dimensione di output del modello.

Firma:

```python
parser.set_output(nO)
```

#### Input

`nO`: nuovo numero di output, cioe' il numero di azioni che il modello deve predire.

#### Come funziona

Chiama internamente `resize_output` del modello, se disponibile. Non tutti i componenti o modelli sono resizable.

#### Controllo preliminare

```python
if parser.is_resizable:
    parser.set_output(20)
else:
    print("Questo modello non e' resizable.")
```

#### Quando usarlo

- casi avanzati;
- componenti custom;
- aggiunta controllata di output;
- ricerca.

#### Rischio

Su modelli gia' addestrati puo' causare catastrophic forgetting: il modello perde parte di cio' che aveva imparato.

In pratica, se devi cambiare molte label, spesso e' piu' pulito riaddestrare il componente.

### 11.13 `DependencyParser.to_disk(path, *, exclude=tuple())`

Scopo: salvare il parser su disco.

Firma:

```python
parser.to_disk(path, exclude=())
```

#### Input

- `path`: directory dove salvare;
- `exclude`: campi da escludere.

#### Esempio

```python
from pathlib import Path

parser.to_disk(Path("parser_component"))
```

#### Quando usarlo

- salvare solo il componente parser;
- testare serializzazione;
- distribuire un componente in contesti controllati.

#### Differenza con `nlp.to_disk`

```python
parser.to_disk("parser_component")
```

salva solo il parser.

```python
nlp.to_disk("full_pipeline")
```

salva tutta la pipeline.

### 11.14 `DependencyParser.from_disk(path, *, exclude=tuple())`

Scopo: caricare il parser da disco dentro un oggetto parser esistente.

Firma:

```python
parser.from_disk(path, exclude=())
```

#### Output

Restituisce lo stesso oggetto `DependencyParser`, modificato in-place.

#### Esempio

```python
parser.from_disk("parser_component")
```

#### Quando usarlo

- round-trip di test;
- ripristino di un componente salvato;
- pipeline custom dove hai gia' un componente compatibile.

#### Attenzione

Il componente deve essere compatibile con il vocab e la configurazione in cui lo carichi. Per evitare problemi, nella maggior parte dei casi salva e carica l'intera pipeline con:

```python
nlp.to_disk("model_dir")
nlp = spacy.load("model_dir")
```

### 11.15 `DependencyParser.to_bytes(*, exclude=tuple())`

Scopo: serializzare il parser in una sequenza di byte.

Firma:

```python
data = parser.to_bytes(exclude=())
```

#### Output

Un oggetto `bytes`.

#### Esempio

```python
data = parser.to_bytes()
print(type(data))
print(len(data))
```

#### Quando usarlo

- salvare in database;
- inviare in sistemi custom;
- test senza filesystem;
- cache in memoria.

### 11.16 `DependencyParser.from_bytes(bytes_data, *, exclude=tuple())`

Scopo: caricare il parser da byte.

Firma:

```python
parser.from_bytes(data, exclude=())
```

#### Input

`bytes_data`: output di `to_bytes`.

#### Esempio

```python
data = parser.to_bytes()
parser.from_bytes(data)
```

#### Quando usarlo

- ripristinare da memoria;
- testare serializzazione;
- ambienti in cui non vuoi scrivere su disco.

### 11.17 `DependencyParser.labels`

Scopo: conoscere le label gia' aggiunte al parser.

Firma:

```python
labels = parser.labels
```

#### Output

Una tupla di stringhe.

#### Esempio

```python
print(parser.labels)
```

#### Quando usarlo

- debug;
- documentazione del modello;
- verificare che label come `nsubj`, `ROOT`, `dobj` siano state viste;
- controllare cosa ha imparato `initialize` dai dati.

#### Attenzione

`labels` non dice quanto bene il parser sappia predire una label. Dice solo che la label e' presente nello schema.

### 11.18 `DependencyParser.label_data`

Scopo: ottenere label e metadati interni associati.

Firma:

```python
data = parser.label_data
```

#### Output

Un dizionario con label e metainformazioni interne. La documentazione indica che questo e' il formato generato da `spacy init labels` e usato da `DependencyParser.initialize` con un set di label predefinito.

#### Esempio

```python
print(parser.label_data)
```

#### Quando usarlo

- training riproducibile;
- pipeline grandi;
- inizializzazione con label gia' note;
- debug avanzato.

#### Differenza fra `labels` e `label_data`

`labels` e' semplice e leggibile:

```python
("ROOT", "nsubj", "dobj")
```

`label_data` contiene dettagli interni necessari al componente:

```python
{
    "...": {
        "...": ...
    }
}
```

Per imparare e debuggare, parti da `labels`. Per inizializzazione avanzata, usa `label_data`.

## 12. API ereditata da `TrainablePipe`

`DependencyParser` e' un `TrainablePipe`, cioe' un componente addestrabile. Per questo espone anche metodi definiti nella classe base.

### 12.1 `parser.score(examples, **kwargs)`

Scopo: valutare il parser su esempi annotati.

Firma:

```python
scores = parser.score(examples)
```

#### Input

Un iterabile di `Example`. Ogni `Example` deve contenere:

- un `Doc` predetto;
- un `Doc` reference/gold.

#### Output

Un dizionario di metriche. Per il parser possono comparire metriche come:

- `dep_uas`: unlabeled attachment score, cioe' percentuale di token con head corretta senza considerare la label;
- `dep_las`: labeled attachment score, cioe' percentuale di token con head e label entrambe corrette;
- `dep_las_per_type`: breakdown per label;
- `sents_p`, `sents_r`, `sents_f`: precision, recall e F-score dei confini frase.

I nomi esatti delle chiavi dipendono dallo scorer.

#### Esempio

```python
scores = parser.score(examples)
print(scores)
```

#### Quando usarlo

- valutazione su dev/test set;
- confronto fra modelli;
- test automatici;
- capire se un training sta migliorando.

#### Importante

Non valutare sullo stesso piccolo dataset usato per addestrare e pensare che il modello sia buono. Su dataset piccoli puo' memorizzare esempi. Usa train/dev/test separati.

### 12.2 `parser.set_error_handler(error_handler)`

Scopo: definire cosa succede se il componente genera un errore durante `__call__` o `pipe`.

Firma:

```python
parser.set_error_handler(error_handler)
```

#### Firma dell'handler

```python
def error_handler(name, component, docs, error):
    ...
```

Parametri:

- `name`: nome del componente;
- `component`: componente stesso;
- `docs`: lista di documenti in elaborazione quando e' avvenuto l'errore;
- `error`: eccezione originale.

#### Esempio

```python
def handle_error(name, component, docs, error):
    print(f"Errore nel componente {name}")
    print(f"Documenti coinvolti: {len(docs)}")
    raise error

parser.set_error_handler(handle_error)
```

#### Quando usarlo

- produzione;
- logging custom;
- batch processing;
- debug di documenti problematici.

### 12.3 `parser.get_error_handler()`

Scopo: recuperare l'handler errori attuale.

Firma:

```python
handler = parser.get_error_handler()
```

#### Esempio

```python
handler = parser.get_error_handler()
print(handler)
```

Se non hai impostato un handler custom, spaCy restituisce un handler default che rilancia l'eccezione.

#### Quando usarlo

- test;
- debug;
- verificare configurazione di produzione.

### 12.4 `parser.rehearse(examples, *, sgd=None, losses=None)`

Scopo: fare un aggiornamento di rehearsal.

`rehearsal` significa allenare il modello corrente a restare simile a un modello iniziale, per ridurre il catastrophic forgetting.

Firma:

```python
losses = parser.rehearse(examples, sgd=optimizer, losses=losses)
```

#### Quando serve

Immagina di avere un parser gia' bravo su inglese generale. Vuoi adattarlo a testi legali. Se lo alleni solo su testi legali, potrebbe peggiorare su inglese generale. Il rehearsal prova a preservare il comportamento precedente.

#### Stato dell'API

La documentazione lo indica come sperimentale. Usalo solo se sai perche' ti serve.

#### Esempio concettuale

```python
losses = {}
try:
    parser.rehearse(examples, sgd=optimizer, losses=losses)
except Exception as error:
    print("Rehearsal non configurato per questo esperimento:", error)
```

### 12.5 `parser.finish_update(sgd=None)`

Scopo: applicare gradienti gia' accumulati ai parametri.

Firma:

```python
parser.finish_update(sgd=optimizer)
```

#### Quando usarlo

- training loop molto manuali;
- componenti custom;
- quando gestisci direttamente forward/backward/update.

#### Quando evitarlo

Nel normale training spaCy, usa:

```python
nlp.update(examples, sgd=optimizer, losses=losses)
```

che gestisce gia' l'aggiornamento.

### 12.6 `parser.is_resizable`

Scopo: sapere se l'output del modello puo' essere ridimensionato.

Firma:

```python
print(parser.is_resizable)
```

#### Output

`True` o `False`.

#### Quando usarlo

Prima di:

```python
parser.set_output(nO)
```

#### Esempio

```python
if parser.is_resizable:
    parser.set_output(20)
else:
    print("Serve creare e addestrare un nuovo modello.")
```

### 12.7 Attributo `parser.vocab`

Il vocabolario condiviso della pipeline.

```python
print(parser.vocab)
```

Serve per:

- string store;
- hash delle stringhe;
- condivisione fra componenti.

### 12.8 Attributo `parser.model`

Il modello Thinc usato dal componente.

```python
print(parser.model)
```

Serve per:

- introspezione;
- parametri;
- architettura;
- training avanzato.

### 12.9 Attributo `parser.name`

Nome del componente.

```python
print(parser.name)
```

E' importante perche':

- identifica il componente nella pipeline;
- viene usato come chiave nel dizionario `losses`.

Esempio:

```python
losses = {}
nlp.update(examples, losses=losses)
print(losses["parser"])
```

### 12.10 Attributo `parser.cfg`

Configurazione serializzata del componente.

```python
print(parser.cfg)
```

Serve per:

- vedere parametri come `learn_tokens`;
- capire come il componente e' stato costruito;
- serializzazione.

## 13. Campi di serializzazione

Quando chiami:

```python
parser.to_disk(...)
parser.from_disk(...)
parser.to_bytes(...)
parser.from_bytes(...)
```

puoi usare `exclude`.

Per `DependencyParser`, la documentazione indica questi campi:

| Campo | Contenuto | Escluderlo? |
| --- | --- | --- |
| `vocab` | vocabolario condiviso | solo se sai che sara' fornito altrove |
| `cfg` | config del componente | quasi mai |
| `model` | dati binari del modello | quasi mai |

Esempio:

```python
parser.to_disk("parser_no_vocab", exclude=["vocab"])
```

Attenzione: escludere campi puo' rendere il componente non caricabile o incompleto se non ricostruisci quel campo in altro modo.

## 14. Navigazione dell'albero sintattico

Questa non e' API del parser direttamente, ma e' il modo pratico in cui usi il risultato del parser.

### `token.children`

Figli immediati del token.

```python
for child in token.children:
    print(child.text, child.dep_)
```

### `token.lefts` e `token.rights`

Figli a sinistra e a destra del token nella frase.

```python
print([child.text for child in token.lefts])
print([child.text for child in token.rights])
```

### `token.n_lefts` e `token.n_rights`

Numero di figli a sinistra/destra.

```python
print(token.n_lefts, token.n_rights)
```

### `token.subtree`

Tutti i token dominati dal token corrente.

```python
phrase = " ".join(t.text for t in token.subtree)
```

### `token.ancestors`

Head, head della head, e cosi' via fino alla root.

```python
print([ancestor.text for ancestor in token.ancestors])
```

### `token.left_edge` e `token.right_edge`

Estremi del sottoalbero.

```python
span = doc[token.left_edge.i : token.right_edge.i + 1]
print(span.text)
```

Il `+ 1` serve perche' gli slice Python escludono l'indice finale.

### `token.is_ancestor(other)`

Controlla se un token domina un altro nel tree.

```python
print(root.is_ancestor(doc[0]))
```

## 15. Errori comuni e debugging

### Errore: `Doc.sents` non disponibile

Se nessun componente ha impostato `Token.is_sent_start`, iterare su `Doc.sents` puo' fallire.

Controlla:

```python
print(doc.has_annotation("SENT_START"))
```

Soluzioni:

- abilita il parser;
- aggiungi `sentencizer`;
- usa `senter` se disponibile.

### Errore: il parser non produce output sensato

Possibili cause:

- parser creato ma non addestrato;
- modello non inizializzato;
- pochi dati di training;
- annotazioni `heads` errate;
- tokenizzazione diversa fra testo e annotazioni.

Controlla:

```python
print(parser.labels)
print(doc.has_annotation("DEP"))
```

### Errore: label mancanti

Se alcuni tipi di dipendenza non appaiono negli esempi di inizializzazione, il parser potrebbe non conoscerli.

Soluzioni:

```python
parser.add_label("mia_label")
```

prima dell'inizializzazione, oppure fornisci esempi rappresentativi a `initialize`.

### Confusione tra `dep` e `dep_`

```python
token.dep   # intero hash
token.dep_  # stringa leggibile
```

Usa `dep_` quando vuoi leggere o stampare.

### Chiamare `parser(doc)` isolato su modello preaddestrato

In una pipeline caricata con `spacy.load`, il parser puo' aspettarsi feature prodotte da componenti precedenti.

Uso robusto:

```python
doc = nlp(text)
```

Uso isolato:

```python
doc = nlp.make_doc(text)
doc = parser(doc)
```

va bene soprattutto in pipeline semplici o esempi controllati.

## 16. Esempio completo: mini parser addestrato da zero

Questo esempio non crea un parser di produzione. Serve a capire tutte le fasi.

```python
import random
import spacy
from spacy.training import Example

TRAIN_DATA = [
    (
        "I like NLP.",
        {"heads": [1, 1, 1, 1], "deps": ["nsubj", "ROOT", "dobj", "punct"]},
    ),
    (
        "You like spaCy.",
        {"heads": [1, 1, 1, 1], "deps": ["nsubj", "ROOT", "dobj", "punct"]},
    ),
    (
        "Researchers build parsers.",
        {"heads": [1, 1, 1, 1], "deps": ["nsubj", "ROOT", "dobj", "punct"]},
    ),
]

nlp = spacy.blank("en")
parser = nlp.add_pipe("parser")

examples = [
    Example.from_dict(nlp.make_doc(text), annotations)
    for text, annotations in TRAIN_DATA
]

optimizer = nlp.initialize(lambda: examples)

for epoch in range(30):
    random.shuffle(examples)
    losses = {}
    nlp.update(examples, sgd=optimizer, drop=0.1, losses=losses)
    print(epoch, losses)

doc = nlp("I like spaCy.")
for token in doc:
    print(token.text, token.dep_, token.head.text)
```

### Cosa succede passo passo

1. `spacy.blank("en")` crea una pipeline inglese vuota.
2. `nlp.add_pipe("parser")` aggiunge un parser non addestrato.
3. `Example.from_dict` crea esempi con heads e deps.
4. `nlp.initialize` legge gli esempi e prepara label/output.
5. `nlp.update` aggiorna i pesi per piu' epoche.
6. `nlp("I like spaCy.")` applica tokenizer e parser.
7. Il ciclo finale stampa relazioni predette.

### Perche' non basta per la produzione

Il dataset contiene pochissime frasi. Il parser puo' memorizzare pattern banali e fallire su frasi nuove. Per produzione servono:

- molti esempi annotati;
- split train/dev/test;
- valutazione con `score`;
- config versionata;
- controllo di tokenizzazione;
- salvataggio del modello;
- test su casi reali.

## 17. Esempio pratico: estrarre soggetto e oggetto

```python
doc = nlp("Apple is buying a U.K. startup for $1 billion.")

root = next(token for token in doc if token.dep_ == "ROOT")

subjects = [
    child
    for child in root.children
    if child.dep_ in {"nsubj", "nsubjpass"}
]

objects = [
    child
    for child in root.children
    if child.dep_ in {"dobj", "obj", "attr", "oprd"}
]

print("Root:", root.text)
print("Subjects:", [token.text for token in subjects])
print("Objects:", [token.text for token in objects])
```

Questo esempio mostra il valore pratico del dependency parsing: non cerchi semplicemente parole vicine, ma relazioni grammaticali.

## 18. Checklist finale delle funzionalita'

Metodi/proprieta' specifici di `DependencyParser`:

- `__init__`
- `__call__`
- `pipe`
- `initialize`
- `predict`
- `set_annotations`
- `update`
- `get_loss`
- `create_optimizer`
- `use_params`
- `add_label`
- `set_output`
- `to_disk`
- `from_disk`
- `to_bytes`
- `from_bytes`
- `labels`
- `label_data`

Metodi/proprieta' ereditati da `TrainablePipe` rilevanti sul parser:

- `score`
- `set_error_handler`
- `get_error_handler`
- `rehearse`
- `finish_update`
- `is_resizable`
- `vocab`
- `model`
- `name`
- `cfg`

Attributi scritti sul `Doc` e sui `Token`:

- `Token.dep`
- `Token.dep_`
- `Token.head`
- `Token.is_sent_start`
- `Doc.sents`

Attributi utili per usare l'albero:

- `Token.children`
- `Token.lefts`
- `Token.rights`
- `Token.n_lefts`
- `Token.n_rights`
- `Token.subtree`
- `Token.ancestors`
- `Token.left_edge`
- `Token.right_edge`
- `Token.is_ancestor`
