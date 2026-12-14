---
marp: true
theme: ap-theme
paginate: true
---

<!-- _class: title-slide -->

# Week 12
## Text Classification / Sentiment analysis

---

<!-- _class: red-bg -->
# Herhaling week 11

---

## Herhaling week 11

- **Document-embedding modellen** (SBERT): één vector per document of chunk
- **Semantic search**: zoekt op betekenis via cosinus similariteit en top-k
- **BM25** zoekt op keywords, met lengtenormalisatie en saturatie
- **Hybride zoeken**: BM25 (keywords) + embeddings (betekenis)
- **RAG** = retrieval (top-k context) + generation (prompt + LLM)
- **LangChain** verpakt de pipeline in componenten

---

<!-- _class: red-bg -->
# Sentiment analyse

---

## Sentiment analyse

- De taak om, gegeven een tekst, in te schatten **waar de tekst over gaat**
- Door er labels op te kleven: **positief** of **negatief**
- Typevoorbeeld: **reviews van Amazon**
- Een model voorspelt of zo'n review positief of negatief is

---

<!-- _class: red-bg -->
# Soorten classificatie van tekst

---

## Soorten classificatie van tekst

- **Binary class**: 2 klasses, elke tekst valt in 1 van de 2
  - Voorbeeld: spam/ham
- **Multiclass**: meer dan 2 klasses, exact 1 klasse
- **Single-label**: exact 1 label per tekst
- **Multilabel**: meer dan 2 labels, meerdere per item zijn mogelijk
  - Denk aan 'tags' op sociale media; of topics over een onderwerp

- Wij focussen op **single-label**.

---

## Voorbeeld: DBPedia Dataset 2014

- Classificeert encyclopedie-entries met **1 label**
- De Cambridge-entry krijgt het label **'city'**

```mermaid
flowchart LR
    E[Tekst over Cambridge] --> C[classifier]
    C --> L[label 'city']
```

---

<!-- _class: red-bg -->
# Werking

---

## Werking

- De classifier neemt een document $(x_1, \dots, x_n)$
- $x_i$ is een token, de output is een label $k$
- De tokens worden omgezet in een **vector**

<!-- - **Generatieve modellen**: label $k$ met de grootste kans
- **Discriminatieve modellen**: enkel de decision surface -->

---

## Drie klassieke tekst classifiers

1. **Naive Bayes** (herhaling)
2. **Maximum Entropy Classifier** (= logistic regression)
3. **Support Vector Machine (SVM)** voor tekst

```mermaid
flowchart LR
    T[Tekst] --> NB[Naive Bayes]
    T --> ME[Maximum Entropy]
    T --> SVM[SVM]
```

---

<!-- _class: red-bg -->
# Naive Bayes
## Herhaling

---

## Conditionele kans

- $P(A|B)$: voorwaardelijke kans, de kans op A als B al is gebeurd
- $P(A|B) = \frac{P(A \& B)}{P(B)}$

---

## Regel van Bayes

- $P(A|B) = \frac{P(B|A)\,P(A)}{P(B)}$

In de context van ML:
- B is de data, de feiten
- A is een classificatielabel
- We willen dus $P(\text{label} \mid \text{data})$ berekenen

---

## Spam voorbeeld: moneytransfer?

- $P(\text{mt} \mid \text{spam}) = 0.4$
- $P(\text{mt} \mid \neg \text{spam}) = 0.0001$
- $P(\text{spam}) = 0.45$

- Bayes berekent de kans per label
- De classifier kiest het label met de **grootste kans**: spam

---

## Meerdere woorden screenen

- Vermenigvuldig de kansen van **elk token**
- Vergelijk de tellers voor spam en niet-spam
- Kies het label met de **grootste teller**


---

## Bag of Words (BOW)

- De plaats van een woord doet er **niet toe**
- Je telt wel **hoe vaak** elk woord voorkomt
- BOW is een soort **embedding**, eenvoudiger dan de cosine-similarity uit les 10
- Daar deed de **volgorde** van woorden er wél toe

```mermaid
flowchart LR
    Z[Zin] --> W[Woorden]
    W --> T[Tellen]
    T --> B[BOW vector]
```

---

## Kansen niet gekend?

- Leer ze zelf uit **vorige emails** met hun label
- $P(y=k)$: de verhouding documenten met label $k$
- $P(x_i \mid y=k) = \frac{\#(x_i, y=k)}{\sum_j \#(x_j, y=k)}$
- $\#(x_i, y=k)$: hoe vaak token $x_i$ in label $k$ voorkomt

**Werken met één voorbeeld:**

- Training: 10 emails, waarvan **4 spam** en **6 niet-spam**
  - $P(\text{spam}) = \frac{4}{10} = 0.4$
  - $P(\neg \text{spam}) = \frac{6}{10} = 0.6$
- In de 4 spam-mails: totaal **100 tokens**, waarvan "gratis" **30×** en "koop" **20×**
  - $P(\text{gratis} \mid \text{spam}) = \frac{30}{100} = 0.3$
  - $P(\text{koop} \mid \text{spam}) = \frac{20}{100} = 0.2$
- Elke kans is gewoon **tellen en delen** → zo schat je ze uit data

---

## Probleem: nulkansen

- Als $P(x_i \mid y=k) = 0$ wordt het hele product 0
- Oplossing: tel een klein getal $\delta$ bij
- $P(x_i \mid y=k) = \frac{\delta + \#(x_i, y=k)}{\sum_j (\delta + \#(x_j, y=k))}$
- $\delta$ bepaal je met **cross-validatie**

**Waarom is dat nodig? Zelfde voorbeeld:**

- Een nieuwe email bevat het woord **"crypto"**, dat **nooit** in de spam-training stond
- Zonder smoothing: $P(\text{crypto} \mid \text{spam}) = \frac{0}{100} = 0$
- Het volledige product wordt dan $0$, ook al lijken de andere woorden op spam

**Met smoothing $\delta = 1$** (vocabulaire $V = 10$ woorden):

- Noemer: $\sum_j (1 + \#(x_j, \text{spam})) = 100 + 1 \cdot 10 = 110$
- $P(\text{crypto} \mid \text{spam}) = \frac{1 + 0}{110} \approx 0.009$
- $P(\text{gratis} \mid \text{spam}) = \frac{1 + 30}{110} \approx 0.28$
- Geen nul meer in de teller → het product blijft zinvol, en "crypto" krijgt enkel een klein, reëel kansje

---

## Waarom 'naief'?

- De kansen van woorden zijn **niet onafhankelijk**
- Woorden beïnvloeden elkaar eigenlijk wél
- In de praktijk werkt de classifier **vrij goed**
- Daarom negeren we dat

---

## Naive Bayes in code

```python
from nltk.classify import NaiveBayesClassifier

naive_bayes_classifier = NaiveBayesClassifier.train(train_set)
```

- De library verwacht tupels: `(featureset, label)`

[DEMO] In het labo

---

<!-- _class: red-bg -->
# Maximum Entropy Classifier
## logistic regression

---

## Maximum Entropy: algemeen

- Features $h = (f_0, f_1, \dots, f_n)$ van de input
- BOW is een optie, $f_0 = 1$ per conventie
- Gewichten $w_i$ per feature, per klasse
- Inproduct $w_k h$ per klasse $k$

---

## Maximum Entropy: kansen

- $P(y=k \mid h) = \frac{\exp(w_k h)}{\sum_i \exp(w_i h)}$
- Opnieuw een **softmax** functie

```mermaid
flowchart LR
    F[features h] --> W[gewichten per klasse]
    W --> IP[inproduct]
    IP --> S[softmax kansen]
    S --> L[label k]
```

---

## Maximum Entropy: training

- Kies gewichten zodat de trainingdata **optimaal** past in de kansverdeling
- $w^* = \arg\max_w \sum_i \log\big(P(y=y_i \mid x_i)\big)$
- $y_i$ is het juiste, gekende label van $x_i$
- Achterliggend: **gradient descent**

---

## Waarom de log?

- $\frac{d}{dx}\log f(x) = \frac{1}{f(x)} \cdot \frac{df}{dx}$
- Als $f(x)$ klein is, vergroot die factor de afgeleide
- Dat **versnelt gradient descent**
- Het log maakt van een **product een som**: numeriek stabieler

---

## Maximum Entropy in code

- Maximaliseren van de **log-likelihood**
- = minimaliseren van de **cross-entropy loss**
- Maximaliseren doe je door de tegengestelde functie te minimaliseren

[DEMO] In het labo

---

## Naive Bayes versus Maximum Entropy

| | Naive Bayes | Maximum Entropy |
|---|---|---|
| voordeel | heel simpel, heel snel, makkelijk interpreteerbaar | redelijk simpel, makkelijk interpreteerbaar, niet 'naief' |
| nadeel | 'naief', BOW kan te simpel zijn | langzamer om te trainen, vectorisatie zelf te doen |

---

<!-- _class: red-bg -->
# SVM voor sentiment analysis

---

## SVM voor sentiment analyse

- Een SVM kan ook **multiclass** classificatie, niet multilabel
- Zie de SVM-les uit week 2
- Basis features:
  - **Bag Of Words**
  - **Bag Of n-grams**: n woorden als 1 token

```mermaid
flowchart LR
    T[Tekst] --> F[Bag of Words / n-grams]
    F --> S[SVM]
```

---

<!-- _class: red-bg -->
# Samenvatten

---

## Beste praktijken

- Kies single-label als elk document exact 1 label heeft
- Gebruik multilabel-technieken alleen voor **tagging**
- Gebruik BOW of bag-of-n-grams als features
- BOW negeert de woordvolgorde: kies dit **bewust**
- Voeg smoothing $\delta$ toe bij Naive Bayes om nulkansen te vermijden
- Simpel en snel? Naive Bayes. Meer kwaliteit? Maximum Entropy of SVM

---

## Kernpunten

- Text classificatie: binary / multiclass / multilabel, hier **single-label**
- Naive Bayes: generatief, BOW, product met **Laplace-smoothing** $\delta$
- 'Naief', maar snel en effectief
- Maximum Entropy = **logistic regression**: softmax, getraind via **log-likelihood**
- SVM met BOW of bag-of-n-grams als derde klassieke optie

---

## Vragen?