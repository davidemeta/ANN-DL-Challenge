# Piano completo della challenge: cosa è stato fatto e come

Fonte: i 51 notebook in `~/Downloads/notebooks` (più `notebook0fe9fb1158.xpynb`, un file vuoto da 0 byte), letti il 2026-12-07.
I numeri sono quelli stampati negli output dei notebook. **OOF** = out-of-fold, scritto come *clean / shifted*.

---

## 0. Come leggere i numeri

### Tre numerazioni diverse
| Nome | Cosa indica |
|---|---|
| **E1–E4** (senza zero) | Gli esperimenti di augmentation di Elia (notebook `elia-e3-e4`) |
| **E01–E08** (con zero) | Le sezioni dell'Experiments Log in `report/main.tex` |
| **E15–E79** | I notebook Kaggle del team (`batchsize4-eNN-…`) |
| **V2, V4, V7…V13** | La serie di Fatemeh (le sue versioni) |
| **A–L** | I modelli di Fatemeh dentro la serie V (es. D = DINOv2, G, H = studenti pseudo-label, K/L in V13) |
| **sub08, sub09, sub10** | Le submission/ensemble finali di Fatemeh (pipeline privata, dataset `an2dl_predictions`) |

### Glossario dei modelli e dei blend
| Nome | Cos'è | OOF clean / shifted | Public |
|---|---|---|---|
| Baseline Elia | ConvNeXt-Tiny, solo 8 simmetrie | 0.844 / 0.820 | 0.8323 |
| E3 (Elia) | Baseline + hue rotation + blur leggero | 0.847 / 0.846 | 0.8574 |
| **V4** | Ricetta di Fatemeh (ConvNeXt-T 256 px, augmentation "test-like", class weights^0.5, LS 0.1, 25 epoche) sullo split condiviso | 0.859 / 0.851 | 0.8678 |
| ref_256/320/384 | V4 senza class weights e senza linee/rettangoli, a 3 risoluzioni | 0.851–0.854 | 0.8648 / 0.8651 / 0.8656 |
| **E15** | V4 a 384 px | 0.858 / 0.854 | – |
| **D** | DINOv2 ViT-B/14 di Fatemeh (V7), 252 px, layer decay 0.75, lr 1e-4 | 0.8547 / 0.8507 | – |
| E17 | (V4 + E15)/2 + D | 0.866 / 0.861 | 0.8731 |
| V12 (Fatemeh) | 0.6·H + 0.4·V8 (H = studente DINOv2 con soft pseudo-label; V8 = media di A, B, D, E, F) | 0.870 / 0.868 | 0.8742 |
| E23 / E24 / E25 | V4 ripetuto su split 1 e 2 / + copie full-data / + D ripetuto su split 1 e 2 | 0.8666/0.8622 · – · 0.8669/0.8633 | 0.8746 · 0.8754 · 0.8759 |
| **C3** | E25 con ConvNeXt V2-Tiny (E28b) al posto di V4 split 0 | 0.8668 / 0.8640 | **0.8772** |
| **C3+** | C3 + V4 e D sugli split 3 e 4 (E44) | 0.8641 / 0.8623 | 0.8778 |
| **N4** | C3 con il gruppo ConvNeXt = [CV2, CV2n (E37), V4s1, V4s2, A1c (E36 A1)] | 0.8681 / 0.8656 | 0.8761 |
| N4+ | N4 + split 3 e 4 | 0.8649 / 0.8608 | 0.8777 |
| C3+ .5 + sub09 .5 | Il nostro C3+ mediato con sub09 di Fatemeh | 0.8780 / 0.8784 (*) | 0.8810 |
| …+ push classe 0 | Come sopra + β sul log-prob della classe 0 | 0.8784 / 0.8791 (*) | 0.8830 / 0.8831 |
| **Final 1** | Network 2 (specialist {0,5,6,7}) dentro la metà C3+, poi 0.5·quello + 0.5·sub09, push 0.3 | – | **0.8843** |
| **E77** | Come Final 1, ma network 2 riallenato su tutte le immagini del gruppo | – | **0.8848** (miglior public) |

(*) OOF ottimistico: i modelli di Fatemeh con pseudo-label hanno un teacher che ha visto tutte le immagini di training.

**Struttura del blend C3** (fissa per quasi tutta la challenge):
`0.25 · media(ConvNeXt "piccoli") + 0.25 · E15 + 0.5 · media(copie DINOv2 D)`.
Sul test ogni gruppo include anche la copia allenata su tutti i dati (V4full, Dfull).

### Etichette che non coincidono tra notebook (le riporto come scritte, senza riconciliarle)
- **0.8830** = base + push **0.4** (header di E59 ed E62); **0.8831** = stessa base + push **0.3** (header di E64).
- **C3+ .5 + sub10 .5 con push 0.3**: 0.8823 (E53, E54, E57) oppure 0.8825 (E52, "per β 0.2–0.4").

---

## 1. Protocollo comune (vale per quasi tutti i notebook)

- **Dati:** delle 4,328 immagini di `train.csv` ne restano **2,995 pulite**. Sono state tolte 996 copie schiarite con label scambiata (2↔3, 5↔6), 332 copie "alien", 1 immagine vuota, 1 rotta e 3 duplicati ambigui. Le **126 immagini `review`** (label dubbie) restano nel training. Il test ha **14,736** immagini e 10 classi.
- **Split:** `folds.csv` di Elia (StratifiedKFold seed 42) = **split 0**, mai ricalcolato. **Split 1–4** = StratifiedKFold seed 1–4 sulle stesse immagini.
- **Due validazioni:** *clean* e *shifted*. La shifted sono le stesse immagini con un piano fisso (`val_shift_plan.csv`): hue rotation ±100–140° sul ~27%, blur σ 0.6–1.0 sul ~20%; in totale cambia il 41.9% delle immagini.
- **Modello finale = ultima epoca** (nessun early stopping sul fold). **TTA a 8 viste** (4 rotazioni × flip).
  Test = media di 5 fold × 8 viste. Spesso si aggiunge una copia allenata su tutte le 2,995 immagini (usata solo sul test).
- **Regola fissata prima del run**: ogni notebook la scrive in testa, e ogni confronto è appaiato sulle stesse immagini con bootstrap (1000 ricampionamenti). Da E44 in poi la regola è: "migliore su **entrambe** le viste con bootstrap ≥ 80%". Ogni blend si controlla in un notebook **CPU** separato (`…cpu…`), senza allenare nulla.
- **Lezioni sul protocollo (Elia, notebook 12 e 14):**
  - Il rumore tra due run è fino a **±0.02 su un fold** e pochi millesimi sull'OOF.
  - Tra modelli già augmentati, il public segue la vista **clean** più della shifted.
  - Uno split singolo può mostrare guadagni spuri di circa 0.005 (E28a→E30a, E33→E34).
- **Hardware:** Elia ha usato una RTX 5070 Ti locale; tutti gli altri Kaggle T4 ×2, con due fold in parallelo, uno per GPU, ognuno in un subprocess.

---

## 2. Timeline dei punteggi public

| Public | Submission | Notebook |
|---|---|---|
| 0.8323 | Baseline ConvNeXt-T | elia-baseline |
| 0.8574 | E3 hue + blur (E4: 0.8562) | elia-e3-e4 |
| 0.8678 | V4 | (Fatemeh, citato) |
| 0.8645 | E3 + V4 | elia-e3-v4-ensemble |
| 0.8648–0.8656 | ref_256/320/384 | elia-ref |
| 0.8731 | E17 | (report) |
| 0.8742 | V12 | (Fatemeh, citato in V13) |
| 0.8746 → 0.8754 → 0.8759 | E23 → E24 → E25 | E25 |
| 0.8736 | E26b (metà D solo pseudo, senza media) | citato in E31cpu |
| 0.8762 | G2 (blend con pseudo label, E07) | lista submission |
| **0.8772** | C3 | E28cpu (file C3) |
| 0.8761 | N4 | lista submission |
| 0.8778 / 0.8777 | C3+ / N4+ | citati in E46 |
| 0.8783 | modelli round-2 di Fatemeh da soli (con bias) | lista submission |
| 0.8789 / 0.8802 | E58 (pesi offline: il public conferma di non fidarsi) | lista submission |
| 0.8808 | E62 (pesi per famiglia) | lista submission |
| 0.8796 / 0.8798 | C3+ + sub10 / C3+ .5 + sub08 .5 | E52 / E50 |
| 0.8810 | C3+ .5 + sub09 .5 | E51 |
| 0.8823 (o 0.8825) | C3+ .5 + sub10 .5, push 0.3 | E52–E57 |
| 0.8830 / 0.8831 | C3+ .5 + sub09 .5 + push 0.4 / 0.3 | E59, E64 |
| 0.8817 / 0.8831 / 0.8830 / 0.8826 | stesso blend, sweep di β = 0.2 / 0.3 / 0.4 / 0.5 | lista submission |
| **0.8843** | Final 1 (E66, notebook non presente) | lista submission |
| 0.8837–0.8843 | Altre versioni di network 2 (seed, block cut, hard gate; E72 e varianti) | lista submission |
| **0.8848** | E77: network 2 riallenato su tutte le immagini del gruppo | lista submission |

---

## 3. Le schede, per fase

Ogni scheda segue lo stesso schema: **Obiettivo**, **Come** (cosa cambia rispetto al controllo), **Regola**, **Risultato** e **Verdetto**.
**Chi** viene dai path dei kernel e dalle righe "run by":
- `elia-*`: Elia, eseguiti in locale;
- `batchsize4-*`: kernel di Sajad, salvo dove indicato (E31 lanciato da Elia; V13 di Fatemeh; E33/E34 di Davide).

### Fase 1: baseline, augmentation, risoluzione (Elia)

**elia-baseline-convnext-tiny (notebook 10)**
- **Obiettivo:** primo modello completo (training → due validazioni → submission). Tutti gli esperimenti successivi si confrontano con questo.
- **Come:**
  - ConvNeXt-Tiny ImageNet-22k→1k a 256 px, fine-tuning completo.
  - Solo le 8 simmetrie del quadrato. Niente colore né blur, **di proposito**, per misurare il danno dello shift.
  - CE + label smoothing 0.1; AdamW lr 2e-4, wd 0.05, 1 epoca di warmup + coseno, 20 epoche, batch 64, drop_path 0.1.
  - Ultima epoca; TTA 8 viste.
  - Il numero di epoche si sceglie una volta sola, dalla curva media dei 5 fold (plateau a 10–12 epoche).
- **Risultato:** OOF 0.844 / **0.820**; public **0.8323**. Il gap clean–shifted (0.024) è il danno dello shift del test.

**elia-e3-e4 (notebook 11: augmentation contro lo shift)**
- **Obiettivo:** chiudere il gap clean/shifted mostrando in training le alterazioni del test.
- **Come:** baseline + una modifica alla volta.
  - E1: hue rotation (p 0.5, ±180°).
  - E2: blur gaussiano (p 0.25, σ 0.1–1.2).
  - E3: E1 + E2.
  - E4: E3 + brightness/contrast + rumore.
  - Implementazione su GPU, con range **più larghi** della validazione shifted, per non "studiare le domande d'esame".
- **Regola:** shifted ≳ +0.01, clean ≥ −0.01, la classe Penne non deve crollare.
- **Risultato:** E1 +0.017 shifted, E2 +0.011, **E3 +0.026** (0.847 / 0.846, gap ≈ 0), E4 ≈ E3.
  - Guadagnano di più Penne, Fusilli stretti e Spaghetti: il modello usava il colore come scorciatoia.
  - Public E3 **0.8574** (+0.025, uguale al guadagno shifted OOF), E4 0.8562.
- **Verdetto:** E3 diventa la configurazione di riferimento. Spaghetti resta il problema principale (40% di recall, il 26% predetto Riccioli).

**elia-e3-v4-ensemble (notebook 12)**
- **Obiettivo:** capire se la media di E3 e V4 batte il migliore dei due.
- **Come:** media delle probabilità già salvate (OOF e test), w = 0.5 fissato prima; curva su w solo informativa. Gira su CPU.
- **Risultato:**
  - I due modelli fanno la stessa predizione sul 92% delle immagini.
  - Ensemble 0.8581 / 0.8569: +0.0056 shifted su 5/5 fold, pari su clean.
  - Public **0.8645** (V4: 0.8678), cioè pareggio.
  - Spaghetti scende da 0.561 a 0.484: diluisce i class weights di V4.
- **Lezione:** tra modelli già augmentati il public segue la clean. Due ConvNeXt-T a 256 px sono troppo simili per guadagnare dalla media; serve diversità (risoluzione, backbone, dati).

**elia-ref-256-ref-320-ref-384 (notebook 14: risoluzione)**
- **Obiettivo:** capire se l'upsampling a 320 o 384 px aiuta i dettagli fini.
- **Come:**
  - Ricetta di riferimento (V4 senza class weights e senza linee/patch, 25 epoche, batch 32).
  - Augmentation applicata a 256 px **prima** dell'upsampling.
  - Stesso preprocessing su train, validazioni e test.
- **Regola:** ≳ +0.01 su entrambe le viste.
- **Risultato:** 0.8510/0.8452 → 0.8539/0.8507 → 0.8537/0.8534.
  - Il guadagno viene quasi tutto dal fold 1, dove ref_256 era sfortunato.
  - Le confusioni tra Fusilli con la sbarra, Fusilli stretti e Riccioli restano identiche.
  - Public 0.8648 / 0.8651 / 0.8656, tutto dentro il rumore.
- **Verdetto:** si resta a 256 px. ConvNeXt-T è su un plateau intorno a 0.85.
  - Rumore misurato: fino a ±0.02 su un fold.
  - Il limite sta nell'informazione e nelle label, non nella lettura dell'immagine.

### Fase 2: blend con due famiglie e copie su più split (E17–E25; già nel report, E02–E06)

**E25 · D ripetuto su 2 nuovi split** (`batchsize4-e25-repeatedcv-dinov2-d`)
- **Obiettivo:** D (DINOv2) è metà del blend ma veniva solo dallo split 0. Serve averlo su 3 split, perché il guadagno si possa misurare offline.
- **Come:**
  - Codice di D invariato: vit_base_patch14_dinov2, 252 px, 25 epoche, batch 32, lr 1e-4, layer decay 0.75, wd 0.05, drop_path 0.1, LS 0.1, class weights^0.5.
  - Augmentation GPU: rotazione libera, flip, zoom 0.75–1.25, shift ±15%, hue rotation, saturazione, gain per canale, channel shuffle, blur, rumore, linee e rettangoli colorati.
  - Split StratifiedKFold seed 1 e 2: 10 nuovi modelli.
- **Risultato:** D split 1 0.8571 / 0.8557, split 2 0.8543 / 0.8546. Dx3 da solo 0.8622 / 0.8609. Blend E25 0.8669 / 0.8633 (+0.0011 shifted, bootstrap 66%).
- **Public:** **0.8759**.

### Fase 3: pseudo-label sul test (consentite dall'host: niente etichettatura manuale, label solo dai nostri modelli)

**E26 · Pseudo-label "fold-safe" per D, split 1**
- **Obiettivo:** il test è 5× il training; usare le predizioni più sicure come immagini extra.
- **Come:**
  - Per il fold k il teacher è (V4 + D) dello split 1 **fold k**: non ha mai visto la validazione del fold k, quindi la validazione resta onesta.
  - Per classe si prendono le predizioni più sicure (conf ≥ 0.6), circa 3,000 immagini con le quote di classe del training.
  - Training di 2,396 reali + 3,002 pseudo con label hard.
- **Risultato:** D-pseudo **0.8653 / 0.8636** contro D 0.8571 / 0.8557 (+0.008, bootstrap 98–99%).
  - Nel blend: E26-main 0.8684 / 0.8629 (pari); E26b (metà D solo pseudo) 0.8692 / 0.8685.
  - Public E26b **0.8736**: peggio, perché ha tolto la media sulle 4 copie di D.

**E26cpu · G di Fatemeh dentro E25**
- **Come:** G (V9, DINOv2 con pseudo-label) aggiunto al gruppo D con due pesi.
- **Risultato:** G2 0.8681 / 0.8661 (+0.003 shifted, bootstrap 95%).
- **Cautela:** l'OOF di G è un po' ottimistico, e da solo G aveva fatto 0.8718 public.

**E27cpu · EfficientNetV2-S di Davide (run 3) dentro E25**
- **Come:** B (tf_efficientnetv2_s in21k, 384 px, 128 label rumorose escluse; 0.8458 / 0.8434, public 0.8528) aggiunto in 3 modi.
- **Risultato:** nessun miglioramento su clean (da −0.0006 a −0.0019). B ed E25 sono in disaccordo sul 9.1% delle immagini, ma E25 ha ragione più spesso (143 contro 86).
- **Verdetto:** famiglia esclusa, peso 0.

**E31 · Conferma delle pseudo-label su split 2 + copia full-data** (lanciato da Elia)
- **Come:** ricetta di E26 sullo split 2; per la copia full-data il teacher è la media dei 10 teacher di fold.
- **Risultato:** D-pseudo 0.8642 / 0.8625 contro D 0.8543 / 0.8546 (+0.010 / +0.008, bootstrap 99–100%). **Confermato.**

**E31cpu · Le copie pseudo dentro C3**
- **Risultato:** la metà D da sola sale a 0.8670 / 0.8670, ma il blend non migliora: G1 −0.0006 / −0.0014, G2 +0.0002 / −0.0016.
- **Lezione:** si muove solo metà del blend, e il teacher è il blend stesso, quindi lo studente ne copia gli errori.

**E32 · Soft pseudo-label su TUTTO il test, per entrambe le famiglie (split 1)**
- **Come:**
  - Teacher fold-safe = 0.5·V4 + 0.25·D + 0.25·D-pseudo.
  - Ogni step: 16 immagini reali (loss originale) + 16 di test con **soft cross-entropy** `-(q·log_softmax).sum`.
  - Ogni immagine di test viene vista circa 4 volte.
- **Risultato:**
  - ConvNeXt-PL 0.8606 / 0.8549 contro V4 0.8501 / 0.8455 (**+0.0106 / +0.0094**, 100%).
  - DINOv2-PL non batte D-pseudo (−0.002).
  - La coppia vale +0.006 shifted rispetto alla coppia vecchia.

**V13 (Fatemeh) · SigLIP 2 ed EVA-02 con soft pseudo-label da V12**
- **Obiettivo:** aggiungere due famiglie di pretraining nuove.
  - K = SigLIP 2 ViT-B/16, 256 px, pretraining immagine-testo.
  - L = EVA-02 ViT-B/14, 252 px, MIM con target CLIP.
- **Come:**
  - Ricetta di H: soft pseudo-label sul ~92% del test con conf ≥ 0.5; 16 + 16 per batch.
  - Teacher fold-safe 0.6·H + 0.4·V8.
  - Peso nel blend scelto fold per fold.
- **Regola:** +0.002 honest shifted rispetto a V12.
- **Risultato:** K 0.8498 / 0.8498, L 0.8541 / 0.8549; il peso scelto è sempre **0**.
- **Verdetto:** la submission resta V12.

### Fase 4: modifiche di ricetta e nuove famiglie, controllate su un secondo split (E28–E43)

**E28a · D + stretch arcsinh (+ EMA)**
- **Idea:** l'ipotesi è che la classe Spaghetti si distingua per dettagli deboli vicino al livello del cielo. Lo stretch astronomico `asinh(x/0.2)/asinh(5)` alza i pixel deboli; si aggiunge una copia EMA dei pesi (decay 0.998).
- **Risultato:** split 0: 0.8600 / 0.8547 contro D 0.8547 / 0.8507 (+0.005, bootstrap 92%).
- **E28cpu:** dentro E25 peggiora su clean (C1 −0.0019, C2 −0.0012). **Bocciato.**

**E28b · V4 con ConvNeXt V2-Tiny (pretraining FCMAE)**
- **Risultato:** da solo 0.8485 / 0.8453, sotto V4. Al posto di V4 split 0 nel blend dà però **C3** (0.8668 / 0.8640), **public 0.8772**: la diversità conta più del punteggio singolo.

**E29a · ConvNeXt V2 con LLRD 0.75 + drop_path 0.2 + arcsinh**
- **Risultato:** 0.8497 / 0.8472.
- **E29cpu:** sostituendo E28b in C3 si ottiene +0.0005 / −0.0005; aggiungendolo, −0.0017.

**E29b · CAFormer-S18 (MetaFormer)**
- **Risultato:** 0.8474 / 0.8463, sotto la soglia di 0.849.
- **E29cpu:** nel blend al massimo +0.0003 shifted.

**E30a · D-arcsinh-EMA su split 1 + full data**
- **Risultato:** 0.8520 / 0.8540 contro D split 1 0.8571 / 0.8557 (−0.005). **Il guadagno di E28a era fortuna dello split.**

**E30L · DINOv2 ViT-L/14 (304 M), solo fold 0 e 1**
- **Come:** ricetta E28a, layer decay 0.85, drop_path 0.2, gradient checkpointing.
- **Risultato:** sulle stesse 1,198 immagini, ViT-L 0.8722 / 0.8659 contro ViT-B 0.8742 / 0.8680. **Bocciato.**

**E34 (Davide) · D a 364 px e con meno regolarizzazione, su split 1**
- **Risultato:** sullo split 0 entrambe le varianti avevano vinto (E33); sullo split 1 r364 −0.0002 e lowreg −0.0035. **Non confermati.**

**E35 · "Idee di Ali": augmentation calibrata sul dominio + head diversa (DINOv2, split 1)**
- **Come:**
  - Si misurano 7 statistiche aggregate train/test: luminosità, rumore MAD, varianza del Laplaciano, densità di bordi, colorfulness, fondo, contrasto.
  - Si cerca la trasformazione che avvicina il train al test: distanza 0.272 → 0.202 con blur σ 0.5.
  - Step "test-like" con p 0.7: σ 0.25–0.75, gain 0.97–1, gamma 1–1.05, saturazione 0.95–1.
  - H1 = head con CLS + media dei patch token → LayerNorm → Linear.
- **Risultato:** A1 +0.0014 / +0.0017 (65–68%), H1 +0.001, C1 peggio. Nulla di confermato.

**E36 · Stesse idee su ConvNeXt (V4, split 1)**
- **Come:** H1 = GeM pooling → LN → MLP.
- **Risultato:**
  - **A1 +0.0064 / +0.0039** (bootstrap 95% / 85%), confermato.
  - H1 +0.003 solo su clean; C1 peggio.
- **Uso:** A1 entra in N4.

**E37 · Ricostruire la metà ConvNeXt di C3 con lo step test-like**
- **Risultato:**
  - CV2 +0.0058 / +0.0051 (94% / 90%) → diventa CV2n in N4.
  - E15 −0.005.
  - V4s2 ≈ 0.

**E39 · FixMatch su ConvNeXt (le immagini di test usate durante il training)**
- **Come:**
  - Ogni step prende 64 immagini di test, una copia debole (rotazione/flip) e una forte (colore, blur, step test-like, artefatti).
  - Se la confidenza sulla debole è ≥ 0.85, la forte deve dare la stessa classe.
  - Controllo = E36 A1.
- **Risultato:** −0.0063 / −0.0024. **Bocciato.**

**E41 · Ricerca iperparametri con Optuna (TPE)**
- **Come:** 24 trial (ConvNeXt, 15 epoche) e 16 trial (DINOv2, 12 epoche) sul fold 0 dello split 1. Il migliore viene poi confermato su 5 fold.
- **Risultato:**
  - ConvNeXt tuned (lr 1.85e-4, wd 0.019, drop_path 0.08, LS 0.196, cw power 0.21): **+0.006 / +0.006** (95% / 94%).
  - DINOv2 tuned: **−0.011 / −0.010**. Il migliore su un fold era fortuna.
  - Parametri più importanti: wd e lr.

**E43 · DIET-CP: pretraining self-supervised continuato su train + test (approvato dai TA)**
- **Come:**
  - Stadio 1 (DIET): ognuna delle 17,731 immagini è una classe a sé. Il modello deve riconoscere quale immagine è da una copia ruotata, colorata e sfocata. 40 epoche al massimo, LS 0.3, cap di 4 h.
  - Stadio 2: ricetta D partendo dal backbone DIET.
- **Risultato:** la SI del nearest neighbour sale da 0.428 a 0.452, ma DIET-D fa **−0.010 / −0.012**. **Bocciato.**

### Fase 5: altre copie e trucchi di fine-tuning, dentro C3+/N4+ (E44–E55)

Regola da qui in poi: dentro C3+ oppure N4+ (al posto di Ds1 oppure in aggiunta), migliore su entrambe le viste con bootstrap ≥ 80%.

**E44 · V4 e D su split 3 e 4 (20 modelli)**
- **Risultato:**
  - D s3 0.8585 / 0.8556, D s4 0.8596 / 0.8574; V4 s3 0.8540 / 0.8506, V4 s4 0.8537 / 0.8538.
  - C3+ e N4+ **peggiorano l'OOF** (bootstrap 2–13%): non passano la regola.
- **Uso:** sono stati sottomessi comunque e sono diventati la base per il **public** (0.8778 / 0.8777).

**E45 · LP-FT + media dei pesi (D, split 1)**
- **Come:** 5 epoche con solo la head e il backbone congelato, poi fine-tuning completo; variante con la media dei pesi delle epoche 16–25.
- **Risultato:** DLP 0.8603 / 0.8571; DLPA 0.8577 / 0.8558. Nel blend non passa.

**E46 · Probe del Separation Index (SI) + filtri di denoising**
- **Come:**
  - SI = accuratezza 1-NN leave-one-out, misurata strato per strato.
  - Backbone congelati: DINOv2-B, il backbone DIET, ConvNeXt-T.
  - 6 filtri: nessuno, FFT low-pass σ 0.7/1.5, Wiener 3/5, Haar.
  - Più un linear probe.
- **Risultato:**
  - Nessun filtro passa: su DINOv2 il probe migliora lo shifted di +0.007 ma perde 0.008 su clean.
  - La SI cala al blocco 10 di DINOv2.
  - Nello stadio 3: DLPA al posto di Ds1 dentro C3+ passa per poco (clean 96%, shifted 80.4%).

**E47 · Ricetta del libro di Chollet (blocchi 0–7 congelati)**
- **Risultato:** DPF da solo è molto peggio (0.8292 / 0.8291), ma ha predizioni diverse (accordo 90.7%), quindi dentro N4+ passa (bootstrap 91–100%).
- **E50cpu:** dentro il blend migliore (C3+ .5 + sub08 .5) non aggiunge nulla di significativo.

**E49 · Loss "soft-SI" (tipo NCA) aggiunta a D**
- **Come:** CE + 0.2·(−log soft-SI), con τ 0.1 e una bank di 1024 feature.
- **Risultato:** 0.8580 / 0.8577 (+0.001 / +0.002). Nel blend non passa.

**E55 · Ultimi 2 blocchi di DINOv2 re-inizializzati**
- **Risultato:**
  - DRI2 0.8509 / 0.8499 (−0.006).
  - Dentro N4+ passa solo come sostituto di Ds1.
  - La SI per blocco dopo il fine-tuning sale fino a circa 0.78.

### Fase 6: blend con la pipeline di Fatemeh e correzioni a inference (E48–E62, quasi tutti CPU)

Avvertenza scritta in tutti questi notebook: i modelli pseudo-label di Fatemeh (sub08/09/10) hanno un OOF **ottimistico** (il teacher ha visto i fold di validazione), e la sua vista shifted usa la **sua** corruzione. Un "pass" è un candidato per il public, non una prova.

**E48cpu · C3+ con i 9 run di Fatemeh**
- **Come:** 2,995 immagini allineate per id, label identiche al 99.97%.
- **Risultato:** sub08 da solo 0.8819 / 0.8763 (ottimistico). C3+ .5 + sub08 .5 vale 0.8754 / 0.8741, **public 0.8798**.

**E51cpu · Round 2 di Fatemeh (sub09 = final_dinob + final_effv2s)**
- **Risultato:** C3+ .5 + sub09 .5 vale 0.8780 / 0.8784, **public 0.8810**.

**E52cpu · Push della classe 0 (β sul log-prob prima dell'argmax)**
- **Come:** β 0.2–0.4 scelto sul public da Fatemeh; qui lo si controlla in nested CV.
- **Risultato:**
  - Su C3+ nessun guadagno (nested −0.002 / −0.003, 0% positivo).
  - Sulla base con sub09 +0.0016 / +0.0009 a β 0.2, ma nested −0.0009.
  - **PASSED: none.**
- **Uso:** adottato comunque per l'evidenza public (0.8823 / 0.8830 / 0.8831).

**E53 · ConvNeXt V4 imparato dal teacher di Fatemeh (sub10), pseudo-label incrociate**
- **Come:**
  - Round 1: pool = test dove C3+ e sub10 concordano (95.1%), label soft = sub10.
  - Round 2: ricostruisce solo la parte di classe 0.
- **Risultato:** round 1 0.8751 / 0.8705 (+0.025 su V4, ottimistico); round 2 non aggiunge nulla.
- **E54cpu:** dentro i blend migliori non passa.

**E57cpu · Stacking (LR / MLP sulle log-probabilità di 6 gruppi)**
- **Come:** nested CV per immagine.
- **Risultato:** tutte le varianti peggiorano (S4 MLP 0.866). **Bocciato.**

**E58cpu · Push sulla base sub10, pesi del blend, forma 6 vs 7**
- **Risultato:**
  - Push: al massimo circa +0.001.
  - Pesi: "4 famiglie × 0.25" e C3+ .4 + sub10 .6 sembrano migliori offline, ma danno più peso ai modelli ottimistici: riportati, non creduti.
  - Forma: l'axis ratio separa poco 6 da 7 (AUC 0.605) e non aggiunge nulla al margine del blend.

**E59cpu · Correzione dei prior con EM (Saerens 2002)**
- **Come:**
  - V1: EM sulle probabilità grezze. Esplode verso la classe 4 (q/π = 5.7) e su OOF peggiora (−0.008 / −0.011).
  - V2: temperatura 0.774 (il blend è troppo morbido), poi EM. Classe 0 q/π 0.72; OOF −0.001 / −0.004.
- **Uso:** la temperatura viene riusata in E60.

**E60 · Noisy Student: DINOv2 ViT-L + 4 register che impara da tutto il test**
- **Come:**
  - Teacher = blend 0.8810, calibrato (T 0.774) e bilanciato alle quote del training.
  - 16 reali + 16 test per step; rumore forte (augmentation test-like, drop_path 0.25).
  - Shift ±4 px e TTA con zoom centrale: la label è sempre la galassia al centro (E61).
  - 224 px, split 1, più una copia full-data.
- **Risultato:** **0.8719 / 0.8729** contro Ds1 0.8571 / 0.8557 (+0.015 / +0.017). Ottimistico.
- **E62cpu:** nei blend nessuna variante passa.

**E61cpu · Galassie vicine**
- **Obiettivo:** capire se gli errori aumentano quando c'è un secondo oggetto vicino alla galassia al centro.
- **Risultato:**
  - Il tasso d'errore è simile in tutte le fasce (0.12).
  - Errori più alti con un vicino nelle classi 5 (0.175 contro 0.064), 8 e 4.
  - La soglia di decisione (≥ 1.5× su ≥ 10% del test) non è raggiunta.
  - Il vicino non è un problema generale; si riducono comunque lo shift e lo zoom in E60.

### Fase 7: seconda rete in serie per le classi deboli {0, 5, 6, 7}

**SP · Specialist ConvNeXt (384 px, blur più leggero, 30 epoche) dentro C3**
- **Come:**
  - C3 decide la massa totale del gruppo m = p0 + p5 + p6 + p7.
  - Dentro il gruppo: (1 − α)·split di C3 + α·split dello specialist, con α scelto fold-honest.
  - Modalità "screen" su fold 0–1.
- **Risultato:** −0.0007 / −0.0009. **STOP** (regola ≥ +0.003).

**E64A · Network 2 DINOv2 ViT-B a 336 px, solo label vere**
- **Come:** blur più leggero, shift ±4 px, zoom 0.85–1.35; split 0 di Elia. Combinazione con gate soft e hard; α in nested CV (5 × 5).
- **Risultato:**
  - Accuratezza nel gruppo 0.824, contro 0.846 della base.
  - **Dentro il blend 0.8831: α = 0, PASSED none.**
  - Nell'ultima cella di E74A/E79, **sulla sola metà onesta C3+**, il nested gain è **+0.004 / +0.003**.
- **Uso:** questo è il meccanismo di **Final 1 = 0.8843** (E66/E72, non nella cartella): network 2 dentro la metà C3+, poi 0.5 + sub09 0.5 e push 0.3.

**E64B · Come E64A + fino a 3 round sulle immagini difficili**
- **Come:** peso 2–3 sulle immagini incerte o sbagliate. Mai su quelle sbagliate con confidenza ≥ 0.8, probabilmente mal etichettate. Stop guidato da un 15% interno.
- **Risultato:** peggio (gain ≈ 0, α = 0).

**E74A · Network 2 con EVA-02-B (224 px)**
- **Risultato:** nested +0.0012 / −0.0008. La media con A non batte A.

**E79 · Network 2 a 448 px**
- **Risultato:** +0.0017 / +0.0025, contro A +0.0042 / +0.0033. Non batte A.

---

## 4. Lezioni principali (utili per Discussione e Conclusioni)

1. **Ha funzionato:**
   - l'augmentation che imita lo shift del test (E3: +0.025 public; E36/E37 piccola ma confermata);
   - la diversità di famiglie nel blend (DINOv2 + ConvNeXt; ConvNeXt V2 → C3);
   - le copie dello stesso modello su più split e su tutti i dati;
   - le pseudo-label sul test per il **singolo** modello (+0.008/+0.010 su 2 split; soft su ConvNeXt +0.010);
   - l'ensemble con la pipeline di Fatemeh (+0.003–0.004 public);
   - network 2 sulle classi deboli (0.8843).
2. **Non ha funzionato:**
   - risoluzione più alta;
   - backbone più grandi in fine-tuning (ViT-L, E30L);
   - arcsinh/EMA, 364 px e lowreg (spuri su uno split);
   - head diverse, FixMatch, DIET, filtri di denoising, LP-FT, partial freeze, soft-SI, re-init;
   - stacking, EM, bias per classe;
   - specialist su C3 e SigLIP/EVA-02 in V13.
3. **Sul metodo:**
   - il guadagno di un singolo modello quasi mai si trasferisce al blend (E26, E31, E32, E45, E60);
   - uno split solo mente di circa 0.005 (E28a/E30a, E33/E34, E41 DINOv2);
   - due scelte sono state adottate per il public contro la regola offline: C3+/N4+ (E44) e il push della classe 0 (E52). Va detto nel report.
4. **Limite strutturale:**
   - Spaghetti (F1 ≈ 0.54–0.58) e la confusione Fusilli stretti / Riccioli;
   - le 126 immagini `review` hanno accuratezza OOF 0.43–0.46 contro 0.87 delle altre: label rumorose ai confini tra classi.

---

## 5. Mappa notebook → sezioni del report (`report/main.tex`)

| Già nel report | Sezione |
|---|---|
| Baseline, E1–E4 di Elia, notebook 12 e 14 | E01, E02 |
| V4, E15, D, E17 | E02, E03 |
| EfficientNetV2-S (Davide), E27cpu | E04 |
| E16 (Spaghetti), bias, EM | E05 |
| E22–E25, C3, E29 | E06 |
| E26, E31, E32 | E07 (c'è un TODO di Elia) |
| E28a, E30a, E33, E34, E36 | E08 (il `TODO Sajad` su E36: A1 è entrato in **N4**, vedi E44) |

**Nuovo, non ancora nel report:**
- V13;
- E35, E37, E39, E41, E43;
- E44–E55 (copie split 3–4, LP-FT, SI/filtri, partial freeze, soft-SI, re-init);
- E48–E62 (blend con Fatemeh, push, stacking, EM, Noisy Student, vicini);
- SP, E64A/B, E74A, E79 (network 2);
- e la submission finale da 0.8843.

## 6. Cosa manca nella cartella (da recuperare se serve per il report)

- **E09–E24:** in parte sono già nel report; i notebook non ci sono (V4, E15, E16, E17, E19, E20, E21, E22, E23, E24).
- **E33** (Davide, ce l'hai in `report/contributions`), **E38, E40, E42, E56, E63, E65–E73, E75–E78.**
- **E66 / E70 / E72 / E77:** i notebook mancano, ma ora la loro costruzione e il public sono noti dalle descrizioni delle submission (E66 0.8843, E72 0.8837–0.8843, E77 0.8848). Resta da recuperare E70 ("network 2 aiuta quando i suoi errori sono diversi da quelli di C3+").
- **La pipeline di Fatemeh:** V2, V7 (D), V8, V9 (G), V10 (H), V11 (ViT-L), V12 e la costruzione di sub08/09/10.
- **Il notebook che ha prodotto i file di C3+/N4+** per il public, e la seconda submission finale su Kaggle (la prima è Final 1, 0.8843).
