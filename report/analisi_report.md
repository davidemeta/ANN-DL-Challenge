# Analisi del report (`report/main.tex`, versione del 7 dicembre, 16:43)

Fonti usate per il confronto: `~/Downloads/ann/` (Team_Log.pdf fino alla sezione 64, experiments.md righe 1–96,
Fatemeh_log.md, Sajad_log.md, i 51 notebook), `report/contributions/davide_meta.md`, `report/notebooks_overview.md`.
I numeri di riga si riferiscono a `report/main.tex`. Il PDF compilato è aggiornato (stessa ora del .tex), ha 6 pagine
e il corpo principale finisce a pagina 3, quindi il limite è rispettato ma **non c'è spazio libero**: ogni aggiunta
richiede un taglio (vedi sezione 8).

**Aggiornamento (7 dicembre, sera):** applicati in `main.tex` i punti 2.1–2.13 (2.11 risolto passando la tabella di
E10 a quattro decimali) e la parte documentata di 2.14 (righe di Elia). Per stare in 3 pagine E05 è stato accorciato
senza togliere informazioni. Non toccati: "augmentation study with Elia Awad" nella riga di Davide, sezioni 1, 3, 4, 5.
I numeri di riga qui sotto si riferiscono alla versione precedente.

---

## 0. Giudizio sintetico

Il report è solido: i numeri delle tabelle E02–E10 coincidono con experiments.md e con il Team Log, la
cronologia regge, e le scelte prese sul public contro la regola offline sono dichiarate (E08, E09).
I problemi sono di tre tipi:

1. **cose che bloccano la consegna** (ID mancanti, seconda submission finale non scritta, TODO aperti);
2. **una decina di affermazioni che non coincidono con le fonti** (quasi tutte piccole, una sola cambia il senso: la colonna "shifted" di E01);
3. **punti in cui il corpo principale non è autosufficiente**: metà del blend finale (la pipeline di Fatemeh) fa
   l'opposto di quanto scritto nel pre-processing, e lo si scopre solo in appendice; inoltre la tabella E09/E10 mette
   OOF ottimistici e OOF onesti nella stessa colonna.

---

## 1. Bloccanti per la consegna (scadenza 8 dicembre, 23:59)

| # | Riga | Problema | Cosa fare |
|---|---|---|---|
| 1.1 | 6, 8 | "Student ID" al posto della matricola di Elia e di Fatemeh: compare nell'intestazione del PDF. | Chiedere le matricole. |
| 1.2 | 67 | `% TODO: second final pick.` Il report descrive solo la prima finale (0.8848). Sajad: non ancora decisa, piano attuale E68 (C3+ con network 2 + sub10, push 0.3, public 0.8826), perché differisce dalla 0.8848 sull'1.2% delle etichette mentre la 0.8843 ne differisce solo per 64. Decisione prevista l'8 dicembre dopo i seed 10a/10b ed E78. | Aggiungere una frase con la seconda finale e il motivo (copertura del rischio, non miglior public). |
| 1.3 | 189, 284, 291 | TODO aperti: wording E31/E32 (Elia), conferma delle righe dei contributi (Fatemeh, Elia), strumenti AI degli altri membri. | Chiudere con i compagni. Sajad ha già risposto per l'AI: Claude Opus 5.5 via Claude Code. |
| 1.4 | 57, 263 | Commenti vecchi ("Placeholders marked TODO wait for…", "Renumber the EfficientNetV2-S…"): non si vedono nel PDF ma vanno tolti. | Cancellare. |

---

## 2. Affermazioni che non coincidono con le fonti

Ordinate per importanza.

**2.1 E01, la seconda colonna non è la vista "shifted" (righe 92–96).**
L'introduzione (righe 68–69) definisce "clean / shifted" come la vista di Elia della sezione 2 (hue 100–140° sul 27%,
blur σ 0.6–1.0 sul 20%). I valori 0.696 e 0.761 di E01 vengono invece dalla vista "test-like" di v3 (Team Log §7:
blur p 0.5 con σ 0.8–2.0, colour cast p 0.35, shift fino a ±24 px), su un solo fold, con dati che contenevano ancora
le 996 copie con etichetta sbagliata. Non sono confrontabili con le altre tabelle. Basta mezza frase in E01
("the second number uses our first, harsher test-like view").

**2.2 E01 rifiuta i class weights, ma la ricetta V4 li usa (riga 90 contro riga 299).**
E01: "class weights (0.800 / 0.662) lower the score". Il peso testato in v3d era √(n_max/n_c) (classe 4: 3.81), cioè
proprio la potenza 0.5 che il glossario attribuisce a V4. Un lettore attento vede una contraddizione. Spiegazione dalle
fonti: E01 era su EfficientNet-B0 con il 25% di etichette sbagliate; in V4 i pesi non sono mai stati ritestati da soli
(Fatemeh: "principled default, not a tuned value"; E41 Optuna li spinge verso 0.2–0.27). Basta "on the noisy data" in E01.

**2.3 E10, "adds about one public image" (riga 237).**
E77: 0.8843 → 0.8848 = +0.0005. Il Team Log §64 dice "about two images" (un'immagine vale 0.0002–0.0003,
experiments.md riga 89). Correggere in "about two public images".

**2.4 E08, "passes this check" è più forte delle fonti (righe 204–206).**
Il controllo definito una riga prima è "la stessa modifica deve reggere su un secondo split". Le fonti dicono:
E36 (ConvNeXt-T, split 1) +0.0064 / +0.0039, confermato; E37 (ConvNeXt V2, split 0) +0.0058 / +0.0051; ma nella
stessa E37 V4 split 2 ≈ 0 e E15 a 384 px −0.0052 / −0.0046, e su DINOv2 (E35) +0.0014 / +0.0017, rumore.
Quindi l'augmentation aiuta i due CNN piccoli, non DINOv2 né il 384 px. Formulazione più onesta: "helps the two small
CNNs (E36, E37) but not DINOv2 (E35) or the 384 px model".

**2.5 Appendice C.3, riga "Stacking, EM, a ViT-L student, family weights (E57 to E62)" con public 0.8789–0.8808 (riga 334).**
Stacking (E57) ed EM (E59) non sono mai stati sottomessi: hanno fallito offline. L'intervallo 0.8789–0.8808 copre solo
i pesi per famiglia (E58: 0.8802 con push, 0.8789 senza) e lo studente ViT-L (E62: 0.8808). L'EM sottomesso è E80
(public 0.8810), fuori da quell'intervallo. Separare le righe o scrivere "–" per stacking ed EM.

**2.6 E01, "trained on 3,994 images" (riga 87).**
Il run Kaggle da 0.5359 ha tenuto 4,011 immagini (il detector ha trovato 315 alieni invece di 332, experiments.md
riga 2; Team Log §4). Le righe successive della tabella sono invece sulle 3,994. Basta togliere il numero o scrivere
"about 4,000".

**2.7 E10, "E72 to E79" (riga 236).**
Il secondo seed è E69 e il taglio al blocco 9 è E70. L'intervallo giusto è "E69 to E79".

**2.8 E02, EfficientNetV2-S 0.815 (righe 107–108).**
Il valore è di V3 sulle fold di Fatemeh (2,997 immagini), non sullo split condiviso; lì ConvNeXt faceva 0.856, non 0.859.
Inoltre la frase "It becomes the reference, since EfficientNetV2-S scores 0.815 with it" mescola due cose: V4 diventa
il riferimento perché batte la baseline di Elia; il confronto con EfficientNetV2-S giustifica il backbone. E rischia di
confondersi con E04, dove EfficientNetV2-S arriva a 0.846 con la sua ricetta.

**2.9 E07, "every class except Spaghetti" (righe 184–186).**
Sajad scrive "0.83–1.00 for most classes (class 0: 0.57–1.00)". "Every" è più forte di "most". Scrivere "most classes".

**2.10 E08, "gain about 0.005" (riga 201).**
Vale per E28a (+0.0053 / +0.0040), ma E33 a 364 px guadagna +0.0061 / +0.0084 (la tabella stessa mostra 0.861 / 0.859
contro 0.855 / 0.851). Scrivere "0.005 to 0.008".

**2.11 E10, tabella, riga "same, with β = 0.3": 0.879 / 0.878 (riga 242).**
La fonte (experiments.md riga 70, E66) dà 0.8795 / 0.8778. Arrotondato a tre cifre è 0.880 oppure 0.879 a seconda
delle cifre successive; da verificare, oppure usare quattro decimali in questa tabella.

**2.12 Contributi di Sajad, "experiments E8 to E81" (righe 269–272).**
"E8" è la numerazione di experiments.md (V3), ma nel report "E08" è una sezione: il lettore legge "dalla sezione E08".
In più E31, E32, E35, E39, E43 sono stati eseguiti da Elia, E33, E34, E36, E41 (DINOv2) da Davide, E64B ed E69 da
Fatemeh: le stesse sigle compaiono in due righe di contributo. Proposta: "designed and built the notebooks E15 to E81
(run by teammates where noted in their lines)". Manca anche la baseline EfficientNet-B0 e gli scenari v3 (E01), che
nel Team Log (§9, "our v3/v4 (Sajad)") sono suoi.

**2.13 Contributi di Davide, "the E81 check" (riga 283).**
E81 è una proposta di Davide ("Davide's offline-only pick") ma il kernel è di Sajad
(`polimisajadghadiri/batchsize4-e81cpu-...`). Più preciso: "the proposal of E81". Se il seed `final_effv2s_s2`
entra nella seconda finale, va aggiunto qui.

**2.14 Contributi di Elia (righe 264–267): mancano lavori documentati.**
Il notebook di augmentation E1–E4 (public 0.8574), lo studio di risoluzione ref_256/320/384, la curva dati
25–100% (Team Log §31), l'esecuzione di V13 e dei seed 10a/10b di Fatemeh, il centre crop. Da far confermare a Elia
(c'è già il TODO). Da verificare anche "augmentation study with Elia Awad" nella riga di Davide: le fonti mostrano
due studi separati (run 1 di Davide su EfficientNetV2-S, E1–E4 di Elia su ConvNeXt).

---

## 3. Il corpo principale non è autosufficiente

Il template dice che l'appendice può essere ignorata e che il corpo deve reggersi da solo. Tre punti non reggono.

**3.1 Pre-processing contro pipeline di Fatemeh (righe 41–43 contro riga 303).**
La sezione 2 dice "we drop all 1,333 corrupted images rather than relabel them". Metà del blend finale (sub09) fa il
contrario: tiene le copie schiarite con l'etichetta corretta, usa 3,996 immagini, fold proprie e circa 12,600 pseudo
label sul test. Lo si legge solo nel glossario. Inoltre la frase "so we drop … rather than relabel" non dà il motivo
(le copie sono quasi duplicati di immagini pulite e non aggiungono informazione; tenerle crea rischio di leakage tra
fold). Proposta: in E09 una frase sola, "This pipeline keeps the brightened copies with corrected labels and
trains on 12.6k pseudo labelled test images", e in sezione 2 il motivo del drop.

**3.2 Uso delle immagini di test.**
Il Team Log §21 riporta la risposta dell'host (29 novembre): usare il test nel training è permesso senza etichettatura
manuale, e il processing sul test va descritto nel report. Il report descrive pseudo label, TTA e bias, ma non dice
che è stato autorizzato. Mezza frase in E07 ("allowed by the host, with no manual labels") previene la domanda.

**3.3 EfficientNetV2-S ha peso zero (E04), ma sta nel blend finale.**
E04 chiude con "gets weight zero in the blends (E27)", poi la submission finale contiene un EfficientNetV2-S dentro
sub09 (E09 lo dice, ma non collega le due cose). Il lettore può pensare a una contraddizione. Basta "our EfficientNetV2-S"
in E04 oppure "unlike our own EfficientNetV2-S (E04), this one is trained on pseudo labels" in E09.

---

## 4. Rigore dei numeri e delle scelte

**4.1 OOF ottimistici e onesti nella stessa colonna (tabella di E10, righe 241–243).**
I valori 0.878–0.881 includono metà sub09, il cui OOF è ottimistico (teacher che ha visto tutto il training). Il testo
di E09 lo dice, la tabella no: confrontati con lo 0.864 della riga di E08, sembrano un salto di +0.015. Proposta:
un asterisco con nota "optimistic, half of the blend has a leaky OOF". Inoltre il guadagno onesto della network 2,
citato nel testo ("gains 0.004 / 0.003 in our honest extended ensemble"), non compare in nessuna tabella. La riga
di E81 lo mostrerebbe: C3+ 0.864 / 0.862 → 0.869 / 0.866, public 0.8753.

**4.2 Le scelte finali si appoggiano al public dentro la banda di rumore.**
Il report stesso fissa il rumore del public a ±0.0045 (riga 74). Poi:
- C3 sceglie ConvNeXt V2 per +0.0013 public con OOF uguale (E06, righe 167–169), senza dirlo;
- C3+ è tenuto contro la regola offline per +0.0006 (E08, dichiarato);
- β = 0.3 è scelto sul public (E09, dichiarato);
- E77 è scelto per +0.0005 senza alcun controllo offline (E10).
Ognuna è difendibile, ma manca una frase che dica la logica comune. Le fonti la danno: le modifiche "di principio"
(più copie, più dati, più seed) riducono la varianza anche quando l'OOF non lo vede (winner's curse sul base, Team Log
§36 e §41); le modifiche di ricetta invece devono passare offline su due split. Questa frase, insieme alla seconda
finale come copertura, chiuderebbe il report in modo coerente.

**4.3 "Each experiment changes one thing" (righe 70–71).**
E02 cambia dati, backbone, augmentation e ricetta insieme; la tabella confronta la baseline di Elia con V4 sugli
stessi 2,995, quindi l'effetto della pulizia delle etichette non è isolato. Inoltre la riga "ConvNeXt-T recipe, clean
labels, …" fa pensare che la riga sopra non avesse etichette pulite, invece anche la baseline di Elia era sui 2,995
puliti. Proposte: "Most experiments change one thing"; togliere "clean labels" dalla riga della tabella.

**4.4 Default dichiarati e eccezioni non dichiarate (righe 76–79).**
"Unless a section says otherwise, all models use AdamW with cosine decay for 25 epochs, … the weights of the last
epoch": E01 usa 15 epoche, one-cycle e la migliore epoca; E04 usa EMA e 20–30 epoche. E04 dice "its own recipe", E01
no. Anche "TTA over 8 rotations and flips" è impreciso: sono 4 rotazioni × 2 flip (il glossario lo dice giusto).

**4.5 Sezione 1, "996 brightened noisy copies … with wrong labels" (riga 31).**
La sezione 2 dice che 890 su 996 sono copie verificate con etichetta scambiata. Per le altre 106 l'etichetta sbagliata
è un'inferenza. Piccolo, ma "most of them with wrong labels" sarebbe esatto.

**4.6 E05 confronta con E17 a tre cifre: lo specialist binario "lowers the score" ma sul shifted fa 0.861 come E17**
(0.8607 contro 0.8611). È un pareggio sul shifted e un calo sul clean; "do not improve" è più preciso di "lower".

**4.7 Precisione e ± non uniformi.**
E06 usa quattro decimali, le altre tabelle tre; E08 confronta il proprio 0.864 con lo 0.8668 di E06. Il ± dichiarato
nell'introduzione compare solo in E03 ed E04. Scegliere una regola (tre decimali ovunque, quattro solo dove le
differenze sono sotto 0.001) e dirla.

---

## 5. Regole del template

| Regola | Stato |
|---|---|
| Corpo principale ≤ 3 pagine, `\mainbodyend` presente, `an2dl.sty` non modificato | OK (finisce a pagina 3, piena). |
| `\showrules` rimosso, nessun testo grigio `\guide` | OK. |
| Esperimenti in ordine cronologico, una sottosezione ciascuno | OK nell'insieme (E04 ed E05 si sovrappongono nel tempo con E03 ed E06, accettabile). |
| **Ogni sottosezione con breve descrizione e tabella `results`** | **No per E05 ed E09.** E05 non ha tabella; la tabella di E09 è stata fusa in quella di E10 (le prime due righe di E10 si chiamano "E09, …"). Un correttore pignolo può notarlo. Opzioni: unire E09 ed E10 in una sola sottosezione con un titolo unico, oppure rimettere due righe sotto E09; per E05 i numeri sono già nel testo (bias 0.862 / 0.857, specialist 0.863 / 0.861, E17 0.866 / 0.861) e possono diventare una tabella di tre righe al posto delle parentesi. |
| Non spiegare metodi standard | OK nel corpo. Il glossario in appendice spiega OOF, TTA, label smoothing, EMA, LP-FT: ammesso (appendice opzionale), ma i correttori possono ignorarlo. |
| Appendice con Team Contributions e Use of AI | Presenti, con TODO aperti (sezione 1). |
| Squadra da 3 a 5, ordinata per cognome | OK. |

---

## 6. Stile e chiarezza

Il testo rispetta la scelta di evitare due punti e trattini nella prosa. Frasi da sistemare:

- Riga 39: "agree on the corrupted images up to two of them" → "agree on all but two of the corrupted images".
- Riga 80–81: "Codes in brackets from E15 on name our notebooks". Nel report convivono tre numerazioni (sezioni E01–E10,
  notebook E15–E81, "E8" nei contributi). Più chiaro: "Section numbers E01 to E10 are for this report; codes in
  brackets such as (E26) name our notebooks."
- Riga 234: "splits again their total probability" non si capisce → "re-splits the probability that the ensemble
  gives to these four classes".
- Riga 234: "It is useless on the whole blend (E64)" è colloquiale e non spiega perché poi viene usato. Motivo dalle
  fonti: in E64 la base conteneva sub09, il cui OOF ottimistico rendeva il confronto sfavorevole (E65). Proposta:
  "It fails against the whole blend, whose OOF is optimistic (E64), but gains …".
- Riga 237: "adds about one public image" (oltre al numero sbagliato, 2.3) è colloquiale.
- Riga 145: "without 128 flagged images" non è spiegato nel testo di E04. Tre parole: "(likely mislabelled, no effect)".
- Riga 241: la riga "E09, extended ensemble …" dentro la tabella di E10 confonde (vedi sezione 5).
- Riga 329 e seguenti (C.3): la colonna "Offline" mescola differenze (+0.006) e valori assoluti. Mettere "Δ" nelle
  celle. La riga "Optuna, ConvNeXt-T +0.006" sembra un successo: aggiungere "alone, weight 0 in the blend".

---

## 7. Verificato e corretto

Questi punti coincidono con le fonti (a meno di arrotondamenti), non serve toccarli.

- **Sezione 1:** 4,328 / 14,736 immagini; classi da 83 (Penne) a 744 (Gnocchi); 332 + 996 + 3 + 1 + 1 = 1,333 =
  30.8% del training; 2,995 puliti, da 56 (Penne) a 446 (Gnocchi).
- **Sezione 2:** scambi 2↔3 e 5↔6; nessuna corruzione nel test (Elia, Team Log §40); piano shifted 27% hue
  100–140°, 20% blur σ 0.6–1.0; 28% e ±120° vengono dal fit di Elia (`families/B_effnetv2/DECISIONS.md`).
- **Introduzione:** composizione della finale 0.8848 (E77); rumore di un fold fino a 0.02 (Elia); public ±0.0045
  (E16); bootstrap da 1,000; seed 1–4; GPU.
- **E01:** 0.605 / 0.5359; 0.809 / 0.696; 0.806 / 0.761; normalizzazione 0.795 → 0.766; class weights 0.800 / 0.662.
- **E02:** 0.844 / 0.820, public 0.8323; V4 0.859 / 0.851, public 0.8678; V2 public 0.8654; guadagno doppio sul
  shifted (+0.031 contro +0.015).
- **E03:** E15 0.858 / 0.854, 1.7× il costo; V4 + E15 0.863 / 0.855; D 0.855 / 0.851; E17 0.866 / 0.861, public
  0.8731, +0.006 shifted su 5 fold su 5; ± da `fold_std.csv`.
- **E04:** blur +0.040; run 1 0.827 / 0.829, public 0.8475; run 3 0.846 / 0.843, public 0.8528; run 5 e run 6 negativi;
  E27 nessun guadagno.
- **E05:** 53% degli errori nelle classi 0 e 7 (E16); F1 Spaghetti 0.54–0.56, AUC 0.93; bias, specialist ed EM
  (146 etichette) come in `davide_meta.md`.
- **E06:** −0.008 sui nuovi split; nessun leakage (E22); E23 public 0.8746; E25 0.8669 / 0.8633, public 0.8759;
  C3 0.8668 / 0.8640, public 0.8772.
- **E07:** teacher fold-safe; circa 3,000 per fold, soglia 0.6, quote di classe fissate prima (Sajad); E26 e E31
  +0.008 / +0.010; G2 public 0.8762; E32 +0.0106 / +0.0094; valori della tabella.
- **E08:** E28a ed E33 su split 0, E30a ed E34 su split 1; public 0.8761–0.8766 contro 0.8772; E44 0.8641 / 0.8623,
  public 0.8778.
- **E09:** sub09 public 0.8783; Spaghetti predetto 4.1% contro 6.1%; sweep β 0.2 / 0.3 / 0.4 / 0.5 = 0.8817 / 0.8831 /
  0.8830 / 0.8826.
- **E10:** network 2 DINOv2-B 336 px su {0, 5, 6, 7}, α 0.7; E64 negativo, E66 +0.0042 / +0.0033; E81 public 0.8753;
  righe 0.8810, 0.8831, 0.8843 (0.8813 / 0.8806), 0.8848.
- **Glossario:** composizione di C3 e C3+; ricetta di D (lr 1e-4, layer decay 0.75, 252 px); EMA 0.998; regola
  bootstrap ≥ 80% da E44; hard gate sul 31% (31.3% nel notebook E64A); blocco 9 da E46.

---

## 8. Non verificabile da questa cartella

- **890 copie di 652 immagini e AUC 0.94 (righe 40–41 e 46–47):** si trovano in `eda/EDA_GUIDE_davide.md`, cioè nell'EDA
  di Davide. L'EDA di riferimento del team è quella di Elia, che qui non c'è (il Team Log riporta un AUC 0.87, ma su 6
  statistiche e contro il training non pulito, quindi non è lo stesso test). Da confermare con Elia.
- **Dettagli di sub09 nel glossario (riga 303):** 336 / 288 px, 12,645 e 11,524 pseudo label, 3,996 immagini,
  β 0.4 con plateau 0.3–0.5, sub10 public 0.8797. Fatemeh_log.md dice "NOT FOUND" per sub08–sub10: vengono dalle sue
  risposte successive (commit 4147011), non da file qui.
- **"public 0.8783 alone" (riga 221):** `notebooks_overview.md` lo indica "con bias", mentre il glossario dice che nei
  nostri blend la pipeline entra senza β. Chiedere a Fatemeh se lo 0.8783 include β = 0.4; se sì, scriverlo.
- **"Three independent audits … up to two" (riga 39):** plausibile (2,997 di Fatemeh contro 2,995 di Elia), ma nessuna
  fonte qui nomina tre audit.
- **Matricole e nickname Kaggle** di Elia e Fatemeh.

---

## 9. Dove trovare spazio (la pagina 3 è piena)

Le correzioni della sezione 2 sono quasi tutte a costo zero (stessa lunghezza). Servono invece righe nuove per: la
seconda finale (1.2), la frase sulla pipeline di Fatemeh (3.1), l'eventuale tabella di E05 e la frase finale sulla logica
delle scelte (4.2). Candidati al taglio, in ordine di danno minimo:

1. E03, "the multiple of its 14 px patch closest to 256 px" (dettaglio implementativo, il glossario basta).
2. E04, "and 512 px or an arcsinh stretch do not help Spaghetti" (il tema Spaghetti è già in E05).
3. E10, la frase "Other seeds, a hard gate, a cut after block 9, EVA-02 or 448 px do not beat it (E69 to E79)" può
   diventare una riga di C.3.
4. E06, prima frase accorciata a "ConvNeXt-T scores 0.008 less on two new splits, with no copies across folds (E22)."
5. Introduzione, l'elenco completo dell'augmentation (righe 77–79): il glossario di V4 lo ripete.
