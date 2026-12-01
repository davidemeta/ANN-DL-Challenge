# Resoconto: la classe "disturbed" in una challenge di classificazione di galassie

Questo documento riassume il problema, i dati, i modelli, tutto quello che è già stato provato e i
risultati. Lo scopo è raccogliere punti di vista nuovi, in particolare idee che non siano già
nell'elenco della sezione 6.

## 1. Il compito

- **Challenge Kaggle universitaria** (corso di Deep Learning). Classificazione di immagini di galassie
  in **10 classi**, metrica **F1 pesato** (weighted F1).
- **Train:** 4.328 immagini 256×256 RGB. Dopo aver tolto i duplicati artificiali (996 copie
  schiarite con etichette scambiate 2↔3 e 5↔6, 332 copie con un oggetto incollato ed etichetta
  casuale, un'immagine vuota e una rotta) restano **2.995 immagini pulite**.
- **Test:** 14.736 immagini. Train non duplicato + test = 17.736 immagini, cioè la dimensione di
  **Galaxy10 DECaLS**: stessa sorgente (survey DECaLS) e stesse 10 classi, con etichette ricavate dai
  voti dei volontari di Galaxy Zoo.
- **Vincolo:** dati esterni **vietati**. Niente Galaxy10, niente Galaxy Zoo, niente Zoobot o modelli
  addestrati su etichette astronomiche. Sono ammessi pesi pre-addestrati generici (ImageNet,
  DINOv2, ecc.).
- **Distribution shift sul test:**
  - rotazione di hue di circa ±120° su circa il 28% delle immagini (equivale a uno shift ciclico dei
    canali RGB);
  - blur leggero (sigma 0.6-1.0) su circa il 20%;
  - più galassie fuori centro e una gamma più ampia di livello del cielo e luminosità.
  
  Per questo la validazione si fa sia su una copia "clean" sia su una copia "shifted" che simula
  hue e blur.

### Classi (quota sul train pulito)

| id | classe | quota | supporto |
|---|---|---|---|
| 0 | **disturbed** | 6,1% | 182 |
| 1 | merging | 10,5% | 313 |
| 2 | round smooth | 14,9% | 446 |
| 3 | in-between round smooth | 11,5% | 343 |
| 4 | cigar-shaped smooth | 1,9% | 56 |
| 5 | barred spiral | 11,6% | 346 |
| 6 | unbarred tight spiral | 10,3% | 309 |
| 7 | unbarred loose spiral | 14,8% | 444 |
| 8 | edge-on without bulge | 8,0% | 239 |
| 9 | edge-on with bulge | 10,6% | 317 |

## 2. Protocollo di validazione

- **Split:** 5 fold condivisi dal team, con OOF (out-of-fold) su tutte le 2.995 immagini, valutati su
  clean e su shifted.
- **Regola di decisione:** una modifica si adotta solo se migliora di almeno **+0.005** la media di
  F1 pesato clean/shifted. Per le combinazioni con parametri si usa la nested CV (parametri scelti su
  4 fold, applicati al quinto) e il bootstrap appaiato (intervallo al 90% sopra zero).
- **Score pubblico Kaggle:** cade di solito fra OOF clean e OOF shifted.

## 3. Modelli attuali

| modello | OOF clean / shifted | pubblico |
|---|---|---|
| EfficientNetV2-S (in21k), 384 px, 5 fold, TTA D4 (il mio) | 0.8458 / 0.8434 | 0.8528 |
| Ensemble del team #1 (ConvNeXtV2 + DINOv2 + altro) | 0.8657 / 0.8611 | 0.8731 |
| Miglior score pubblico del team | - | 0.8747 |

**Ricetta EfficientNet:**
- AdamW (lr 3e-4, wd 0.05), warmup + cosine, 20 epoche, batch 32, label smoothing 0.1, EMA, fp16;
- augmentation: rotazione ad angolo qualsiasi, flip, hue rotation, blur, fotometria, traslazione ±4%;
- TTA: D4 (flip + rotazioni di 90°).

### F1 per classe

| classe | EffNet (clean) | Team #1 (clean) | Team #1 (shifted) |
|---|---|---|---|
| 0 disturbed | **0.515** | **0.562** | **0.540** |
| 1 merging | 0.910 | 0.913 | 0.912 |
| 2 round | 0.923 | 0.936 | 0.938 |
| 3 in-between | 0.926 | 0.933 | 0.930 |
| 4 cigar | 0.796 | 0.850 | 0.833 |
| 5 barred | 0.853 | 0.881 | 0.871 |
| 6 tight | 0.781 | 0.804 | 0.804 |
| 7 loose | 0.739 | 0.763 | 0.758 |
| 8 edge-on | 0.926 | 0.934 | 0.932 |
| 9 edge-on bulge | 0.931 | 0.960 | 0.954 |

### Confusione dell'ensemble del team su disturbed (OOF clean)

- **Riga "vero disturbed" (182):** predette come disturbed 89, merging 7, round 11, in-between 19,
  cigar 5, barred 11, tight 2, **loose 32**, edge-on 1, edge-on bulge 5.
- **Colonna "predetto disturbed" (135):** vero disturbed 89, merging 5, round 1, barred 2,
  **loose 35**, edge-on 2, edge-on bulge 1.
- Il confine **disturbed ↔ loose spiral** è simmetrico e pesante: 32 in una direzione, 35 nell'altra.

## 4. Perché disturbed è la leva principale

- Con disturbed perfetta, l'F1 pesato dell'EffNet salirebbe da 0.8458 a **0.898**. Nessun'altra
  classe vale tanto: per confronto, tight/loose perfette darebbero 0.8726, cigar perfetta 0.8539.
- Disturbed pesa circa il 6% nella media pesata. Per guadagnare +0.005 complessivo, l'F1 di disturbed
  del team deve salire da circa 0.56 a 0.63-0.65, cioè servono circa 15-20 disturbed recuperate in
  più senza aggiungere falsi positivi.

## 5. Cosa sappiamo della classe disturbed

### Come è definita

- Nella documentazione di Galaxy10 DECaLS **non abbiamo trovato una regola esplicita** per la classe 0.
- **Nostra inferenza:** in Galaxy Zoo DECaLS la domanda sul merging/disturbance ("merging / major
  disturbance / minor disturbance / none") viene posta a tutte le galassie, indipendentemente dalla
  morfologia. Per questo "disturbed" si comporta come un **attributo sovrapposto** alla morfologia
  (una spirale disturbata, un'ellittica disturbata) e non come una morfologia a sé.
- La classe 1 "merging" è distinta e il modello la riconosce bene (F1 0.91).

### Struttura nello spazio delle feature

- In un embedding generico (ConvNeXtV2-tiny, non addestrato sulle nostre etichette), l'accordo di
  etichetta dei 10 vicini più prossimi ha per disturbed il lift più basso di tutte le classi:
  **1,9×**.
- I vicini delle disturbed sono loose 22%, in-between 17%, round 12%, ecc. In pratica disturbed **non
  forma un cluster**.

### Sottogruppi delle 182 disturbed (secondo le predizioni OOF dell'EffNet)

| gruppo | n | descrizione |
|---|---|---|
| trovate | 76 | piccole, blu, asimmetriche, aspetto irregolare |
| "a spirale" (predette loose o barred) | 48 | stessa asimmetria e stesso colore delle loose spiral; recuperarle tutte porterebbe l'EffNet a 0.8649 |
| "lisce" (predette round o in-between) | 36 | rosse, asimmetria come le ellittiche (A ≈ 0.075); a occhio non si vede niente di disturbato, nemmeno con stretch asinh del contrasto |
| altre | 22 | sparse fra le altre classi |

- L'ensemble del team recupera 16 delle 48 "a spirale" e solo **3 delle 36 "lisce"**. Le lisce sembrano
  irrecuperabili, probabilmente rumore di etichetta o disturbi troppo deboli per questa risoluzione.
- 83 delle 182 disturbed sono sbagliate sia dall'EffNet sia dal team, e nell'87% dei casi entrambi
  scelgono la stessa classe sbagliata.
- **Rumore di etichetta:** un probe lineare segnala 126-128 immagini pulite come etichetta sospetta,
  soprattutto nelle classi 0 e 7. 37 delle 106 disturbed mancate dall'EffNet sono in quella lista.

### Misure fisiche (AUC "disturbed contro tutte"; 0,5 = nessuna separazione)

- **Asimmetria CAS A** (residuo dopo rotazione di 180°): AUC 0.63 contro tutte, **0.54 contro le loose**.
  Mediane: disturbed 0.20, loose 0.19, merging 0.32, smooth 0.07.
- Concentrazione, clumpiness, colore blu/rosso, gradiente di colore, raggio, luminosità superficiale,
  numero e distanza dei vicini: nessuna separa in modo utile. Le disturbed **non hanno più vicini** delle
  altre classi, quindi l'ipotesi "c'è un compagno vicino" è smentita.
- Per confronto, la `p0` del classificatore ha AUC **0.92** (EffNet) e **0.93** (team; 0.913 contro le sole
  spirali).

## 6. Cosa è già stato provato (e non ha funzionato)

| tentativo | risultato |
|---|---|
| bias sul logit di classe 0, scelto con nested CV | F1 pesato 0.8458 → 0.8449 |
| moltiplicatore sulla probabilità di classe 0 | nessun guadagno |
| anomaly detection (entropia, 1 − max prob) come score di disturbed | AUC 0.73, contro 0.92 della `p0` del classificatore |
| asimmetria CAS + logit in una logistic stacker | 0.8434 contro 0.8439 senza (nulla) |
| togliere le 128 etichette sospette dal training | +0.010 clean / +0.004 shifted in una run, nessun effetto nella run successiva; abbandonato |
| MixUp | peggiora |
| risoluzione 256 → 320 → 384 | aiuta l'EffNet in generale (0.827 → 0.846), non risolve disturbed |
| blend EffNet + ensemble del team | da +0.000 a +0.003, intervallo bootstrap da −0.0015 a +0.0066: non significativo |
| media di run diverse dello stesso modello | nessun guadagno (92% di predizioni identiche) |
| tight/loose: pitch angle da 2D FFT deproiettata | AUC 0.59 (CNN 0.944), circa +5 immagini corrette, rumore |
| cigar: axis ratio dai momenti secondi | AUC 0.96, ma la `p4` della CNN è già 0.992; lo stacker non aggiunge nulla |

**Osservazione generale:** ogni coppia di architetture del team sbaglia insieme circa l'11% delle
immagini. Il modello che aggiunge più diversità all'ensemble è DINOv2 (transformer), con circa +0.01.

## 7. Esperimento pronto ma non ancora eseguito

**Specialista binario disturbed:**
- EfficientNetV2-S a 384 px con un'unica uscita, loss BCE con pos_weight 3;
- addestrato solo su disturbed contro le classi confondenti {merging, in-between, barred, tight, loose},
  togliendo dal training le 29 disturbed che entrambi i modelli scambiano per ellittiche lisce.

**Combinazione con il team:**
- sulle immagini che il team assegna a una classe fra {0, 1, 3, 5, 6, 7}:
  `log p0_team += a · logit_specialista + b`;
- a e b scelti con nested CV.

**Prior:** usando la `p0` dell'EffNet al posto dello specialista, il guadagno è **+0.0009**
(intervallo da −0.0018 a +0.0037). La mia stima di successo (≥ +0.005) è circa del 20-25%.

## 8. Domande aperte per cui cerco idee nuove

1. Esiste un modo, **senza dati esterni**, per capire meglio come sono state assegnate le etichette
   disturbed (per esempio soglie sui voti di Galaxy Zoo) e sfruttarlo?
2. Se disturbed è un attributo sovrapposto alla morfologia, ha senso riformulare il problema (multi-label,
   gerarchico, morfologia + flag "disturbed")? Come lo si addestra con una sola etichetta per immagine?
3. Il confine disturbed ↔ loose spiral (circa 35 errori per lato) è un problema di etichette soggettive o
   c'è un segnale visivo che una CNN a 256 px non coglie (bracci asimmetrici, tidal features a bassa
   luminosità superficiale, distorsioni del disco esterno)?
4. Ci sono preprocessing (stretch del contrasto, residui da modello liscio/simmetrico, maschere della
   galassia, crop centrato) o augmentation che rendano più visibili le perturbazioni deboli?
5. Ci sono tecniche per etichette rumorose (co-teaching, loss robuste, soft label dalla confusione) che
   abbiano senso su una classe di 182 esempi?
6. Ci sono strategie di decisione diverse dall'argmax (soglie per classe, ottimizzazione diretta del
   weighted F1, cost-sensitive) che non siano già coperte dai test della sezione 6?
7. C'è qualcosa di strutturale che stiamo sbagliando nel modo di affrontare il problema?

## 9. Verifica delle etichette ed esperimenti sui cinque fold (30 novembre)

**Decisione.** Per EffNet, le misure della forma portano l'F1 medio di classe 0 da 0,516 a 0,538 sui 2.995 esempi OOF. Per la submission terrei l'ensemble #1. Nessuna delle correzioni provate supera il criterio di adozione sul team.

### Come nasce la classe

Il codice di compilazione di Galaxy10 chiarisce il dubbio della sezione 5. Nella campagna DECaLS AB, la classe richiede oltre il 50% di voti per detriti mareali. Nella campagna C serve oltre il 50% per disturbo maggiore oppure oltre il 70% per disturbo minore. Entrambe richiedono più di dieci voti alla domanda e meno del 20% di voti per merger. Per GZ2/SDSS occorre oltre l'80% e più di otto voti per una delle due risposte, disturbed o irregular, sempre con meno del 20% per merger. Queste sono le regole del dataset sorgente. La corrispondenza con la challenge è un'inferenza. Negli esperimenti si usano soltanto i PNG e le etichette della challenge, le predizioni del team e pesi generici ImageNet. [Notebook di compilazione degli autori](https://github.com/henrysky/Galaxy10/blob/master/Compile-Galaxy10-DES.ipynb)

Un nucleo liscio è compatibile con disturbi nelle regioni esterne. Escludere tutte le 29 immagini lisce individuate dai due classificatori è quindi un'ipotesi da verificare con un'ablation. Il disaccordo con l'etichetta, da solo, non dimostra un errore di annotazione.

### Quanto spazio c'è sul confine con le spirali

Ricalcolando la matrice di confusione dell'ensemble #1 sul clean, le predizioni di classe 0 sono **135**, di cui 89 corrette e 46 falsi positivi. Dei 93 positivi persi, 68 hanno comunque classe 0 in seconda posizione. Degli errori 0 → 7, 25 su 32 hanno 0 in seconda posizione.

Il disaccordo diretto 0 ↔ 7 fra EffNet ed ensemble riguarda 40 immagini clean. EffNet ha ragione su 20, il team su 18, entrambi sbagliano su 2. Sullo shifted i conteggi sono 21, 19 e 2. Un selettore ideale che potesse scegliere la risposta corretta fra le due soltanto in questi disaccordi guadagnerebbe al massimo +0,0070 clean e +0,0074 shifted. Per confronto, correggere sette errori in ciascuna direzione sull'intero confine 0 ↔ 7, conservando tutte le altre decisioni, vale +0,0051 su entrambe le viste. Sono limiti e scenari calcolati con le etichette note.

### Test effettuati

1. **Contorni a più livelli di luminosità.** Si stima il rumore del cielo dal bordo e si segue la componente connessa al nucleo a tre soglie. Le 28 misure includono spostamento del baricentro, asimmetria del contorno, estensione e coerenza angolare in anelli ellittici. Una regressione logistica decide fra 0 e la migliore alternativa usando anche le dieci probabilità OOF. Il controllo usa le sole probabilità. L'idea della maschera dà peso anche ai pixel deboli delle regioni esterne. [Pawlik et al.](https://doi.org/10.1093/mnras/stv2878)
2. **Continuità dei bracci.** Si aggiungono otto misure ottenute seguendo archi a passo costante nei due versi, tracce radiali e coppie di archi opposti. La luminosità deve persistere attraverso più anelli. Un nodo brillante isolato contribuisce poco.
3. **Specialista locale.** I primi quattro stadi di EfficientNetV2-S congelata codificano il centro e il disco esterno. Una SVM distingue 0 da 7. Il controllo usa RGB. La variante usa luce totale, componente simmetrica e residuo positivo a 180°, con stretch asinh. Una terza prova aggiunge i merger come positivi ausiliari. La correzione si applica alle decisioni del modello di base in {0, 7}.
4. **Confronto a coppie.** Per ogni positiva si scelgono le tre spirali loose più simili nell'embedding RGB del solo training fold. Una regressione sulle differenze fra esempi impara a ordinare la vera disturbed sopra la spirale, usando sia RGB sia residuo. La validazione interna sceglie peso zero in tutti i fold per l'ensemble.

| Modello e intervento | F1 classe 0 clean / shifted | F1 pesato clean / shifted | Δ medio pesato [IC 90%] |
|---|---|---|---|
| EffNet 384 | 0,515 / 0,517 | 0,8458 / 0,8434 | riferimento |
| EffNet + soli score | 0,512 / 0,511 | 0,8445 / 0,8416 | −0,0016 [−0,0041, +0,0010] |
| EffNet + contorni e anelli | **0,533 / 0,542** | 0,8466 / 0,8448 | +0,0011 [−0,0019, +0,0042] |
| EffNet + contorni, anelli e archi | 0,530 / 0,514 | 0,8465 / 0,8417 | −0,0006 [−0,0035, +0,0025] |
| Ensemble #1 | 0,562 / 0,540 | 0,8657 / 0,8611 | riferimento |
| Ensemble + contorni e anelli | 0,563 / 0,539 | 0,8657 / 0,8609 | −0,0001 [−0,0027, +0,0028] |
| Ensemble + contorni, anelli e archi | 0,546 / 0,538 | 0,8635 / 0,8604 | −0,0015 [−0,0041, +0,0012] |
| Ensemble + specialista RGB | 0,540 / 0,527 | 0,8636 / 0,8599 | −0,0017 [−0,0046, +0,0011] |
| Ensemble + specialista residuo | 0,553 / 0,541 | 0,8659 / 0,8621 | +0,0005 [−0,0022, +0,0032] |
| Ensemble + residuo con merger ausiliari | 0,556 / 0,532 | 0,8665 / 0,8616 | +0,0006 [−0,0021, +0,0034] |
| Ensemble + confronto a coppie | 0,562 / 0,540 | 0,8657 / 0,8611 | 0,0000 [0,0000, 0,0000] |

Le misure dei contorni recuperano dieci vere disturbed dell'EffNet clean e ne perdono due già corrette. I falsi positivi salgono da 37 a 49. Il Δ di F1 medio di classe 0 è +0,0218 con IC 90% [−0,0056, +0,0519]. Sul team lo stesso intervento porta i veri positivi da 89 a 91 e i falsi positivi da 46 a 50. Nel confronto locale, la AUC clean 0 contro 7 è 0,840 usando RGB e 0,741 usando il residuo. In train_00607 emerge un'estensione su un lato, in train_01831 emerge anche un braccio di una vera loose. [Confronto visivo di sei immagini](../outputs/B_disturbed_structure/disturbed_vs_loose.png)

La scelta dei pesi di fusione usa solo predizioni interne ai quattro fold disponibili per ogni fold esterno. Le viste dello stesso ID restano insieme. Gli IC derivano da 2.000 bootstrap appaiati per galassia sulle predizioni finali. L'analisi riutilizza gli OOF dei classificatori già disponibili e gli stessi fold per più ipotesi. Gli intervalli descrivono la variabilità sulle immagini per questi fit e non includono l'incertezza del riaddestramento o della selezione fra esperimenti. Il punteggio pubblico 0,8747 appartiene a un'altra submission, per cui manca il corrispondente OOF in questa cartella.

### Riproduzione dalla radice del repository

```sh
.venv/bin/python families/B_effnetv2/analysis/disturbed_structure.py
.venv/bin/python families/B_effnetv2/analysis/eval_disturbed_structure.py
.venv/bin/python families/B_effnetv2/analysis/disturbed_patches.py
.venv/bin/python families/B_effnetv2/analysis/eval_disturbed_patches.py
```

I risultati per ID e le metriche complete sono in `outputs/B_disturbed_structure/`. La figura mostra i primi tre ID per etichetta reale fra le immagini che la correzione dei contorni sposta da 7 a 0 sul clean.
