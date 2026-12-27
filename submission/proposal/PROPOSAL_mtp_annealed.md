# Experiment proposal

**Esperimento:** MTP senza parametri che si spegne durante il training (traccia A). Autore: Flavio. Le sezioni seguono `templates/PROPOSAL.md` di `spindro/miniple-challenge`; il testo è in italiano. Stato attuale, deviazioni dal piano ed esito sono nelle appendici dopo il registro.

- Team / authors: Flavio
- Primary track (A/B/C/D/E/F; specify D objective or F starting condition): **A**: CE più bassa a parità di token (2.999.910.400), da pesi casuali, seed 1337.
- One-sentence research question: A parità di modello, dati, token e schedule, aggiungere alla loss di training i target t+2 e t+3 (stesse logit, pesi che scendono a zero entro 2/3 del training) abbassa la CE di validazione next-token finale di MiniPLE?
- Hypothesis and mechanism:
  - **Perché potrebbe aiutare.** Ogni posizione riceve più segnale (3 target invece di 1) e la rappresentazione h_t è spinta a contenere informazione sul futuro vicino. [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437v2) (§2.2) motiva l'MTP proprio così: "an MTP objective densifies the training signals and may improve data efficiency".
  - **Perché la versione standard non basta.** Il paper Soft-MTP letto per il corso ([Teoh, arXiv:2610.38331v1](https://arxiv.org/abs/2610.38331v1), Tabella 3) mostra che a 167M, con teste MTP e peso costante λ=1, sia l'MTP sia Soft-MTP **peggiorano** la perplexity next-token: FineWeb-Edu 15,983 e 15,952 contro 15,230 del modello normale. Soft-MTP supera il modello normale solo da 689M in su.
  - **Perché questa variante dovrebbe evitarlo.** Spegnendo i pesi, l'ultimo terzo del training ottimizza solo l'obiettivo che viene valutato. Nel [record di modded-nanogpt del 22/12/2025](https://github.com/KellerJordan/modded-nanogpt/tree/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_1_short/2025-12-22_MultiTokenPrediction) (GPT-2 small, 124M; ablazione dalla [PR #178](https://github.com/KellerJordan/modded-nanogpt/pull/178)), questa stessa ricetta ha un'ablazione misurata: togliendo l'MTP la val loss sale da ~3,279 a 3,2855 (5 run, deviazione standard 0,0010), cioè circa **+0,0066**.
  - **Cosa è nuovo qui.** La ricetta non è mai stata provata con la softmax campionata ([modded-nanogpt PR #360](https://github.com/KellerJordan/modded-nanogpt/pull/360)), con le PLE, né su 3B token. In più, l'ablazione con target mescolati (sotto) non esiste nella fonte.
- Primary metric and exact success criterion:
  - CE full-vocabulary next-token sul protocollo congelato 128×2048 (`scripts/evaluate_loss.py`, batch 20, BF16).
  - Effetto atteso: qualche millesimo di nat (la fonte misura ~0,0066 in un setting diverso). È una stima, non una promessa.
  - Rumore ε = |CE(R0') − 3,0082|, dove R0' è la nostra ripetizione del controllo (vedi tabella).
  - **Supportata** se CE(R1) < 3,0082 − ε **e** CE(R1) < CE(R2) − ε.
  - **Smentita** se CE(R1) ≥ 3,0082.
  - **Inconcludente** negli altri casi, o se R0' non viene eseguito (in quel caso il risultato si riporta come "singolo run, rumore non misurato").
  - Criterio fissato prima di vedere i risultati.
  - **Precondizione: parità dell'ambiente.** Confrontare R1 con 3,0082 ha senso solo se il nostro software dà le stesse curve della baseline fornita, che è stata addestrata su un'altra macchina e con un altro ambiente. Per questo il pilot P0 (codice invariato, 500 update) deve riprodurre la CE di validazione della baseline a 250 e 500 update (5,43700568 e 4,40696581, da `baselines/3b/metrics.jsonl`). **Tolleranza (fissata il 7/12/2026, prima di P0): |CE(P0) − 4,40696581| ≤ 0,003 a 500 update.** La CE a 250 update si registra ma non decide. Motivazione: il run storico in `baselines/historical_3b_20261022/` (stessa ricetta e seed, porzioni di dati di training diverse) differisce dalla baseline attuale di +0,0012 a 250 update, +0,0028 a 500 e −0,00008 alla fine. P0 usa gli stessi dati, quindi dovrebbe stare dentro questa banda. La soglia è più larga di 0,001, che nel corso è la tolleranza trainer contro evaluator sullo stesso checkpoint, e ben sotto l'effetto atteso (~0,0066 nella fonte). È una scelta motivata su un solo confronto, non una misura del rumore. Se P0 non la rispetta, il controllo va rieseguito sul nostro ambiente (R0' diventa obbligatorio e R1 si confronta con R0', non con 3,0082). Se R0' viene eseguito, R1 si confronta comunque anche con CE(R0'), come chiede il protocollo per le differenze vicine alla soglia.
  - **Applicazione dopo P0 (9/12/2026, prima di qualsiasi risultato di R1).** P0 è fuori tolleranza (+0,00344 a 500 update), quindi, come previsto sopra, il controllo diventa R0' eseguito sulla stessa macchina. La regola si applica sostituendo 3,0082 con CE(R0'): **supportata** se CE(R1) < CE(R0') − ε e CE(R1) < CE(R2) − ε; **smentita** se CE(R1) ≥ CE(R0'); altrimenti inconcludente. ε resta |CE(R0') − 3,0082|, che ora contiene anche la differenza d'ambiente: è una soglia più prudente. Il confronto con 3,0082 si riporta comunque, etichettato come "ambiente diverso". Se si mantiene l'ablazione condizionata, R2 si esegue se CE(R1) < CE(R0').
  - **Limite della stima del rumore.** R0' usa lo stesso seed 1337, quindi ε misura solo il non-determinismo di kernel e ambiente, non la variabilità tra inizializzazioni. Con kernel quasi deterministici ε può risultare molto piccolo. Il protocollo suggerisce di ripetere controllo e candidato con i seed 1338 e 1339 se il budget lo permette; senza queste ripetizioni il risultato si dichiara **preliminare (singolo seed)**.
- Control and treatment (what changes, what is held fixed):
  - **Fisso:** architettura e parametri, dati e ordine, miscela, schedule della softmax campionata, LR e cooldown lineare, batch 163.840, seed 1337, validazione.
  - **Cambia solo:** la loss di training negli update 0-12.206.
  - **Convenzione sulla numerazione.** In tutta la proposta "update s" è l'indice 0-based del ciclo di training (`step` in `train.py`); il numero di update completati è s+1. La documentazione del corso usa gli update completati: per esempio "softmax P=10.240 negli update 1–10.437" corrisponde a s = 0–10.436. Così l'MTP con t+3 attivo copre s = 0–6.103 (6.104 update completati) e con t+2 attivo s = 0–12.206 (12.207 update completati), con x = s / 18.310.
  - Gli insiemi di candidati della softmax campionata dipendono solo dai target t+1 del microbatch, quindi restano **identici** al controllo, negativi compresi. I target t+2 e t+3 sono già dentro quell'insieme (test T1), quindi non serve cambiare il campionamento.
- Parameters: total / trainable / active / auxiliary; expected peak VRAM: totali = addestrabili = attivi **146.496.016**; parametri ausiliari **0** (test T8). VRAM: stimata poco sopra il picco della baseline in fase campionata (19,16 GiB), da misurare nel pilot (soglia 23 GiB).
- Starting seed or checkpoint SHA256 and inherited training budget: seed 1337, inizializzazione casuale, nessun checkpoint di partenza, budget ereditato 0 token.
- Data sources/revisions, tokenizer, splits, mixture, planned repeat exposure: corpus preparato 3B (`python scripts/download_data.py`), con i 4 SHA256 verificati contro `baselines/3b/data.sha256`. Tokenizer e validazione congelati, miscela invariata, nessuna esposizione ripetuta.
- Training token budget, evaluation grid, learning-rate schedule:
  - Learning rate invariato rispetto alla baseline: WSD con warmup di 62 update (10M token), stabile fino all'update 12.817, cooldown lineare a zero fino al 18.310; AdamW 6e-4, Muon 8e-4 (`scripts/train.sh`).
  - Token di input: 2.999.910.400, contati una volta sola come da protocollo.
  - Target ausiliari, registrati a parte: t+2 = 1.999.018.320; t+3 = 999.102.720. Le ultime posizioni di ogni riga non hanno target futuro e sono escluse: nessun token di corpus letto in più.
  - Valutazione ogni 250 update e allo step finale, come la baseline.
  - Pesi MTP (stesse frazioni della fonte, adattate a 18.310 update; verificati da T7):

| Update | Pesi [t+1, t+2, t+3] | Softmax |
|---|---|---|
| 0 | [1; 0,5; 0,25] | campionata P=10.240 |
| 3.000 | [1; 0,5; 0,127] | campionata |
| 6.104 | [1; 0,5] (t+3 spento) | campionata |
| 9.155 (cambio miscela) | [1; 0,25] | campionata |
| 12.207 | [1]: next-token puro | campionata P=14.336 |
| 12.817-18.309 (cooldown) | [1] | completa |

  Ogni termine è la media sulle sue posizioni valide, poi pesato: L = CE₁ + w₂·CE₂ + w₃·CE₃, come nel codice della fonte (somma pesata, non divisa per la somma dei pesi: `loss = (cross_entropy * mtp_weights).sum()`, riga 1166 del log del record, ricontrollata il 9/12/2026). Unica differenza voluta: la fonte somma su tutte le posizioni, qui ogni termine è la media sulle sue posizioni valide come la loss next-token di MiniPLE; il rapporto fra i termini cambia di (2048−k+1)/2048, meno dello 0,1%. L'MTP finisce **prima** del passaggio alla softmax completa, quindi non costa nulla nella fase più cara.
- GPU model/allocation, estimated per-run and total GPU-hours: 1× RTX 3090 a noleggio (on-demand), nessun limite di GPU-ore fissato. Usata: Vast.ai, driver 580, Ubuntu 24.04, Python 3.12.16, torch 2.8.0+cu128, FlashAttention e Liger da `scripts/install.sh` (`environment.txt`, `environment_eval.txt`). Piano a tappe, con le stime fatte prima dei run:

| Run | Cosa | GPU-ore (stima) | Quando |
|---|---|---:|---|
| R0 | Controllo: baseline fornita (3,0082) | 0 | se i 4 SHA256 dei dati coincidono |
| — | Rivalutazione di `baselines/3b/final_l3_mix.pt` con `evaluate_loss.py` sulla macchina noleggiata | pochi minuti (stima) | prima dei pilot; stop se la differenza da 3,0082 supera 0,001 |
| P0 | Pilot di parità: codice **invariato**, 500 update, CE a 250/500 contro la baseline | ~0,3 | prima di tutto |
| P | Pilot MTP ~500 update + verifica del percorso Liger su GPU (solo funzionale) | ~0,3 | dopo P0 |
| R1 | MTP che si spegne | ~11,2 | dopo il pilot |
| R2 | Ablazione: stessi pesi, target t+2/t+3 mescolati | ~11,2 | solo se R1 < 3,0082, oppure sempre (da decidere prima della fine di R1) |
| R0' | Ripetizione del controllo (rumore) | ~10,6 | come R2; obbligatorio se P0 è fuori tolleranza o se gli SHA256 non coincidono |

  Stima di R1: 10,6 h della baseline + ~0,65 h per le chiamate CE in più (+6% di FLOP per target extra con P=10.240, +9% con P=14.336, solo nei primi due terzi). Il costo reale si misura nel pilot.
  **Minimo:** ~11,8 h (P0 + P + R1), e ci si ferma lì se R1 non batte 3,0082. **Completo:** ~33,6 h più setup e valutazione (stime). Seed aggiuntivi 1338/1339 per controllo e candidato: ~44 h in più, solo se il budget lo permette.
- Pilot, correctness check, and ablation:
  - **Fatto su CPU** (`check_mtp_cpu.py`, modello piccolo in float64, codice MiniPLE al commit 99aa2da, 10/10 PASS):
    - T1: i target t+2/t+3 sono sempre dentro l'insieme dei candidati, per P=10.240 e 14.336.
    - T2/T3: loss e **tutti i gradienti** coincidono con un calcolo esplicito sulle logit (errore relativo ~1e-15 in float64; ~1e-7 nel backend `chunked`, che per costruzione calcola la CE in float32).
    - T4: con pesi [1] la loss è identica bit per bit a quella attuale.
    - T5: l'ablazione mescola i target in modo deterministico e mantiene gli stessi token.
    - T6: cambiare i token futuri non cambia gli stati precedenti (causalità).
    - T7: schedule e conteggio dei target ausiliari.
    - T8: 146.496.016 parametri.
  - **Fatto su CPU nei test della patch** (`tests/test_mtp.py`, 28 test, eseguiti il 7/12 sul Mac e il 9/12 su un clone pulito):
    - Resume: un run fermato e ripreso dà pesi e loss identici bit per bit a un run continuo; la schedule MTP è salvata nel checkpoint e un resume con schedule diversa viene rifiutato.
    - Accumulo: 4 microbatch da 1 riga divisi per 4 danno gli stessi gradienti di 1 microbatch da 4 righe.
    - Opzione spenta: con `--mtp-schedule off` pesi finali e loss sono identici bit per bit al `train.py` originale del commit 99aa2da.
    - Compilazione: con `torch.compile` termini e gradienti coincidono con la modalità eager (test opzionale, OK il 9/12).
  - **Su GPU (fatto il 9/12/2026):** stessa verifica di T2/T3 col backend Liger. In fp32 i due test passano; in bf16 un test fallisce su un solo parametro, e la diagnosi lo attribuisce alla tolleranza (vedi Appendice C, punto 1). Piano originale: stessa verifica di T2/T3 col backend Liger in BF16. Su CUDA anche la softmax campionata passa da Liger (`model.py`, `_linear_ce` con i pesi dei candidati), quindi i termini t+2/t+3 useranno Liger per tutta la fase MTP.
  - **Pilot P0** (codice invariato): verifica di parità dell'ambiente descritta sopra.
  - **Pilot P (MTP):** controllo **funzionale**, non di qualità. Misura velocità, memoria e divergenza e registra a parte la CE next-token, i termini t+2/t+3 e quante volte scatta il clipping. La CE di validazione a 250/500 update si registra ma non decide nulla, perché con l'MTP può essere peggiore all'inizio anche se alla fine il run migliora.
  - **Ablazione (R2):** stessi pesi, stessa schedule, stesso costo, ma i target t+2/t+3 vengono mescolati tra le posizioni del microbatch. Il segnale "extra" resta, l'informazione sul futuro sparisce. Se R2 ≈ R1, il guadagno viene da una regolarizzazione e non dalla previsione del futuro.
  - **Perché l'ablazione era condizionata.** La traccia A mette un'ablazione tra le prove minime. Nella versione 2, R2 si eseguiva solo se R1 < 3,0082: se l'MTP non migliora la CE, non c'è un guadagno di cui spiegare il meccanismo, e ~11 GPU-ore andrebbero spese su una domanda senza oggetto. Il motivo era il costo. Con la GPU a noleggio e nessun limite di ore fissato, la scelta di eseguire R2 e R0' **sempre** è aperta e va fissata prima della fine di R1, cioè prima di conoscerne il risultato. La regola di decisione non cambia.
- Stopping conditions and target-checkpoint saving:
  - Stop del pilot se la loss diverge o se velocità/memoria superano le soglie.
  - Stop del piano dopo R1 se CE(R1) ≥ 3,0082: risultato negativo, da riportare.
  - Checkpoint come la baseline (`mix_start.pt`, `stage1_end.pt`, `latest.pt` ogni 1.000 update, finale).
- Final evaluation / untouched test plan: `scripts/evaluate_loss.py` batch 20 BF16 sui checkpoint finali, registrando precisione, backend e batch, più i 4 benchmark senza `--limit`: HellaSwag acc_norm, PIQA acc, ARC-E acc, ARC-C acc_norm (riportando accuratezza grezza e normalizzata con i loro nomi).
  - **Development set.** La validazione pubblica 128×2048 è un set di sviluppo e si può sovra-adattare con decisioni ripetute. Tutti i risultati si etichettano come "development set" finché il docente non fornisce il test set separato; se arriva, la valutazione finale si ripete lì senza altre modifiche.
  - **Ambiente da registrare per ogni run:** modello e UUID della GPU, driver, versioni di Python, PyTorch/CUDA, FlashAttention e Liger (`pip freeze > environment.txt`), precisione, flag di compilazione, numero di thread, memoria di picco allocata e riservata, revisione del sorgente o patch. I test CPU sono stati eseguiti sul Mac con Python 3.13 e torch 2.15 (CPU); i run GPU useranno l'ambiente di `scripts/install.sh` (Python 3.12, torch 2.8.0 cu128). Le due versioni vanno dichiarate entrambe.
- Primary references and code revisions:
  - modded-nanogpt, [record `records/track_1_short/2025-12-22_MultiTokenPrediction`](https://github.com/KellerJordan/modded-nanogpt/tree/4ea6b937337a4889b8cfe3f38a93d120048d8f71/records/track_1_short/2025-12-22_MultiTokenPrediction) (README e codice nel log `17aaf854-….txt`, righe 1157-1166 per la loss e 1519-1530 per la schedule), letto al commit `4ea6b937337a4889b8cfe3f38a93d120048d8f71`; ablazione `no_mtp` dalla [PR #178](https://github.com/KellerJordan/modded-nanogpt/pull/178).
  - Teoh, *Multi-Token Prediction Done Right*, [arXiv:2610.38331v1](https://arxiv.org/abs/2610.38331v1), Tabelle 3 e 5.
  - DeepSeek-AI, *DeepSeek-V3 Technical Report*, [arXiv:2412.19437v2](https://arxiv.org/abs/2412.19437v2): §4.2 "The MTP loss weight λ is set to 0.3 for the first 10T tokens, and to 0.1 for the remaining 4.8T tokens"; §2.2 "an MTP objective densifies the training signals and may improve data efficiency" e moduli MTP scartati in inferenza; ablazione §4.5.1 su 15,7B e 228,7B.
  - DeepSeek-V4: [blog Hugging Face, 24/4/2026](https://huggingface.co/blog/deepseekv4), blocco MTP alla fine dello stack.
  - Gloeckle et al., *Better & Faster LLMs via Multi-token Prediction*, arXiv:2404.19737v1: l'MTP diventa più utile al crescere del modello.
  - Aynetdinov & Akbik, *Pre-Training Curriculum for Multi-Token Prediction in Language Models*, ACL 2025 ([2025.acl-long.1243](https://aclanthology.org/2025.acl-long.1243), arXiv:2505.22757v1): il "curriculum inverso" (da MTP a next-token) è il lavoro pubblicato più vicino a questa idea. Batte l'MTP fisso; contro il next-token puro il risultato è misto (Tabella 3, 1,3B: subword MiniPile BPB 1,09 contro 1,08; byte 1,12 contro 1,14).
  - Aynetdinov & Akbik, *Babies Learn to Look Ahead: Multi-Token Prediction in Small LMs*, BabyLM Workshop 2025 ([2025.babylm-main.41](https://preview.aclanthology.org/setup/2025.babylm-main.41.pdf)): l'abstract dice che "even 130M-parameter models benefit" dall'MTP con curriculum. Letto solo l'abstract, numeri da verificare.
  - MiniPLE: `model.py` e `sampled_softmax.py` identici al commit `99aa2da1d91f8873be886a2662cdc4d8d21f2547`.
- Known risks or uncertainties:
  1. **Trasferimento.** La fonte è un GPT-2 da 124M con una ricetta molto diversa e molto più corta (8×H100, circa 2 minuti), softmax completa con softcap. Su 3B token, con softmax campionata e PLE, il guadagno può sparire.
  2. **Scala piccola.** Il paper Soft-MTP ([Teoh, arXiv:2610.38331v1](https://arxiv.org/abs/2610.38331v1), Tabella 3) mostra che l'MTP a peso costante fa male a 167M. Se l'ultimo terzo non basta a recuperare, R1 sarà peggio: è proprio il risultato che smentirebbe l'ipotesi.
  3. **Prove pubblicate miste.** Nel lavoro pubblicato più vicino (curriculum inverso, [Aynetdinov & Akbik, ACL 2025](https://aclanthology.org/2025.acl-long.1243)), con token subword come i nostri, a 1,3B il modello resta appena dietro al next-token puro (MiniPile BPB 1,09 contro 1,08). Le loro "teste" però sono layer tolti al modello principale, mentre qui non si toglie nulla.
  4. **Effetto piccolo.** Pochi millesimi di nat sono vicini al rumore tra run; senza R0' non si può dichiarare un successo, e con un solo seed il risultato resta preliminare.
  5. **Ambiente diverso dalla baseline.** Il controllo fornito usa il sorgente `ab78ea3` (stesso codice di training del main attuale, a parte 6 righe di commento) ma un altro ambiente. P0 serve a verificare che questa differenza non sposti le curve.
  6. **Softmax campionata.** La matematica è verificata (T1-T3), l'effetto sull'apprendimento no.
  7. **Clipping.** La loss in più alza la norma del gradiente all'inizio. Nella baseline, tra le norme registrate (una ogni 10 update), solo 2 su 1.832 superano la soglia di clipping 1,0, agli update 1 e 10. Va registrato.
  8. **Backend Liger** non testabile su CPU: va verificato su GPU prima del run.

## Experiment ledger

| Run | Change / hypothesis | Seed | Tokens | GPU-hours | Result / status | Next decision |
|---|---|---:|---:|---:|---|---|
| setup (Mac) | clone + `check_starter.py` + `verify_artifacts.py --checkpoints none` + test CPU | — | 0 | 0 | PASS, PASS, 44/44 OK (commit 99aa2da, 7/12/2026) | passare alla proposta e al codice |
| implementazione (CPU) | patch `--mtp-schedule` su 99aa2da, SHA256 `32c605a5ec0408342b7f78f2cd42192933ba1e82441c18bd32074fa536ed9460` (`traccia_A/mtp_codice/`) | — | 0 | 0 | su copia pulita: `check_starter.py` PASS, `verify_artifacts.py` PASS, 72 test (68 OK, 4 saltati: GPU e compile opzionale); `off` identico bit per bit all'originale; percorso GPU non provato (7/12/2026) | rifare i test sul Mac, poi i test GPU prima di P0 |
| test sul Mac (CPU) | patch applicata su 99aa2da, branch `mtp-schedule`, commit `42e7ea0` (7 file, +1.144/−14); hash della patch verificato | — | 0 | 0 | `check_starter.py` PASS (19 file), `verify_artifacts.py --checkpoints none` PASS, 72 test in 23,9 s: OK (4 saltati: 3 GPU, 1 compile opzionale) (7/12/2026) | test GPU sulla 3090 prima di P0 |
| riverifica (CPU) | patch completa su un clone pulito del main del 9/12 (ancora 99aa2da); SHA256 della patch verificato | — | 0 | 0 | `git apply` OK, `check_starter.py` PASS (19 file), `verify_artifacts.py --checkpoints none` PASS, 72 test OK (4 saltati), test di compilazione OK, `check_mtp_cpu.py` 10/10 (9/12/2026; Python 3.13, torch 2.15.0 CPU) | noleggio della 3090 e setup |
| setup + test GPU (Vast.ai 3090) | clone main 99aa2da, install.sh, dati, patch applicata (commit `f6cbbf9e3a32d82f91bb9e2e48b15efd00d16d3c`, 7 file +1.144/−14) | — | 0 | in corso (setup e test, minuti) | driver 580, torch 2.8.0+cu128, Ubuntu 24.04, Python 3.12.16; 6/6 SHA256 OK; rivalutazione di `baselines/3b/final_l3_mix.pt`: 3,0082439556717873 (identica); test: 72 eseguiti, 1 fallito (`LigerGpuTests.test_liger_sampled_softmax_bf16`, solo `blocks.1.attn.sink_logits`: errore 2,45e-7 contro soglia 1,63e-7), 1 saltato (compile opzionale). Diagnosi (`risultati_gpu/diagnosi_liger_3090_20261209.txt`): in fp32 Liger e chunked, con e senza MTP, coincidono col calcolo esatto in float64 entro 8e-6 su tutti i parametri; in bf16 l'errore è dell'1-3% ovunque anche col codice del corso senza MTP, e su quel gradiente minuscolo (norma 5,5e-6) è del 4-9% sia con Liger sia col riferimento chunked. Conclusione: tolleranza del test bf16 troppo stretta per quel parametro, non un errore del percorso MTP. Test non modificato; il fallimento resta documentato (9/12/2026) | P0, poi P |
| escluso: cooldown 1−sqrt | altro candidato (forma del cooldown), implementato e testato solo su CPU | — | 0 | 0 | escluso da Flavio il 9/12/2026 prima di qualsiasi run; nessun tentativo sul set di validazione (file in `archivio/`) | nessuna |
| control (R0) | baseline fornita | 1337 | 2.999.910.400 | 0 (fornita) | CE 3,0082439556717873 | valida come controllo solo se i 4 SHA256 coincidono |
| pilot (P0) | codice invariato (`MTP_SCHEDULE=off`, `STOP_AFTER_STEPS=500`), parità dell'ambiente, `runs/p0_off_500` | 1337 | 81.920.000 | misurate dai log (non ancora annotate) | **criterio di parità NON rispettato** (9/12/2026): CE@250 5,43664159 (baseline 5,43700568, −0,00036); CE@500 4,41040395 (baseline 4,40696581, **+0,00344 > 0,003**). 85.051 tok/s mediani; picco 19,17 GiB; norme > 1,0: 2 su 51 log (update 1 e 10, come la baseline); status `stopped after 500 updates (pilot)` | come fissato prima di P0: **R0' obbligatorio** sulla stessa macchina e R1 si confronta con R0' |
| pilot (P) | MTP (`MTP_SCHEDULE=anneal`, `STOP_AFTER_STEPS=500`), controllo funzionale, `runs/p_mtp_500` | 1337 | 81.920.000 (+ ausiliari t+2 81.880.000, t+3 81.840.000, come previsto) | misurate dai log (non ancora annotate) | **superato** (9/12/2026): nessun errore, status `stopped after 500 updates (pilot)`, termini MTP tutti finiti, picco 19,30 GiB (< 23), 75.920 tok/s mediani (−10,7% rispetto a P0 con t+2 e t+3 attivi). Osservazione: norme del gradiente > 1,0 in 5 log su 51 (update 1, 10, 20, 30, 40) contro 2 di P0 e della baseline: l'obiettivo più grande fa scattare il clipping più spesso all'inizio; da seguire in R1. CE di validazione (non decide): 5,61474510 a 250 (+0,178 sulla baseline), 4,75544699 a 500 (+0,348). Ultimo log: objective 9,1573, w2 0,5, w3 0,2296, CE t+2 6,1909, CE t+3 6,9602 | lanciare R1 |
| candidate (R1) | MTP senza parametri, pesi a zero entro l'update 12.207 | 1337 | 2.999.910.400 (+ ausiliari t+2 1.999.018.320, t+3 999.102.720) | ~10,9 dai timestamp dei file (lock 16:47 UTC del 9/12, checkpoint finale 03:43 UTC del 10/12; da confermare con i log). Stima prima del run: durata di R0' su questa macchina + ~0,4 h nel primo terzo (−10,7% misurato in P) + una quota non misurata nel secondo terzo (solo t+2) | **completato** il 10/12/2026 alle 04:43 (ora italiana). **CE di validazione congelata misurata: 3,0004735440015793** (`scripts/evaluate_loss.py`, 128×2048, batch 20, BF16, backend Liger, CUDA, torch 2.8.0+cu128; `runs/r1_mtp_anneal/validation.json`, 10/12/2026 08:19), cioè −0,00777 rispetto alla baseline fornita 3,0082439556717873, misurata però in un ambiente che in P0 era fuori parità: **nessun verdetto finché non c'è CE(R0')**. Rivalutata il 10/12 dopo R0': stesso valore identico (copia della prima in `validation_20261210_0819.json`). `evaluation.json` (benchmark) e `final_l3_mix.sha256` salvati. Dettagli del run: status `complete`, `final_l3_mix.pt` 1.407.274.183 byte; durata circa 10,9 h dal lancio, da misurare esattamente dai log); lanciato il 9/12/2026 alle 17:48 in `runs/r1_mtp_anneal`, in catena con R0' e con le valutazioni (`evaluate_loss.py` batch 20, `evaluate.py`, SHA256) di entrambi. Pacchetti dei benchmark installati prima del lancio; `environment.txt` (prima) e `environment_eval.txt` (dopo). Primi log: schedule e totali ausiliari corretti nell'intestazione; loss all'update 1 = 9,3655, come la baseline (9,365548: stessa inizializzazione e stessi dati); ~77.200 tok/s; picco 19,30 GiB; clipping agli update 1, 10, 20 (norme 1,59 / 1,38 / 1,28) | confronto con R0' |
| ablation (R2) | stessi pesi, target futuri mescolati | 1337 | come R1 | ~11,2 stimate | **lanciato** il 10/12/2026 verso le 15:48 (ora italiana), su decisione di Flavio presa dopo aver visto CE(R1) e CE(R0'): `MTP_SCHEDULE=anneal-shuffled`, `runs/r2_mtp_shuffled`, valutazioni in coda. La condizione CE(R1) < CE(R0') era comunque soddisfatta | verdetto finale con la regola |
| noise / controllo locale (R0') | ripetizione del controllo: codice invariato, `MTP_SCHEDULE=off`, seed 1337, stessa macchina e stesso ambiente di R1 | 1337 | 2.999.910.400 | da misurare dai log (stima ~10,6 + ~0,3 rigiocate) | **training completato** il 10/12/2026 (18.310 update; validazione intermedia all'update 18.250: 3,0104, non ufficiale). **CE finale congelata: 3,0101258978247643** (`evaluate_loss.py`, batch 20, BF16, Liger, 10/12/2026), cioè +0,00188 sulla baseline fornita: coerente con P0 fuori parità. `evaluation.json` e `final_l3_mix.sha256` salvati. Storia: **interrotto per errore** (Ctrl-C) il 10/12/2026 verso le 08:16 (ora italiana) all'update 6.560 di 18.310; partito in coda a R1 alle 04:43. Ultimo `latest.pt` all'update 6.000: alla ripresa gli update 6.001–6.560 vengono ripetuti (91.750.400 token rigiocati, circa 0,3 GPU-ore stimate); log originali conservati, segmenti duplicati da riconciliare. Ripreso con `--resume` in catena con le valutazioni di R1 e R0' | è il controllo di riferimento per R1: verdetto con la regola della Appendice C, punto 2 |

## Appendice A. Stato e storia delle versioni

**Stato al 10/12/2026 (versione 4).** La parte "Proposta" qui sotto è il piano **fissato prima dei run** (versioni 2 e 3, 7 e 9/12/2026) e non è stata riscritta dopo aver visto i risultati. Quello che è successo davvero durante l'esecuzione è nell'Appendice C e nel registro.

- **Fatto:** P0 (fuori dalla soglia di parità), P (superato), R1 e R0' completati e valutati: CE(R1) 3,0004735, CE(R0') 3,0101259 (Appendice D).
- **In corso:** R2 (ablazione), lanciato il 10/12/2026 verso le 15:48 (ora italiana).
- **Esito provvisorio:** inconcludente in attesa di R2; il verdetto finale si dà con la CE di R2.

Storia delle versioni: v2 (7/12) pilot di parità P0, limiti della stima del rumore, "development set", numerazione degli update, test di resume e accumulo; v3 (9/12) MTP unico esperimento (cooldown 1−sqrt escluso, 0 GPU-ore), patch riverificata, somma pesata confermata nel codice della fonte, rivalutazione del checkpoint 3B; v4 (10/12) deviazioni ed esecuzione.

## Appendice B. L'idea in breve

Nel training normale ogni posizione impara solo dal token successivo (t+1). Qui, nei primi due terzi del training, la stessa previsione deve anche "dare probabilità" ai token t+2 e t+3. È la *multi-token prediction* (MTP), usata in [DeepSeek-V3](https://arxiv.org/abs/2412.19437v2) e [DeepSeek-V4](https://huggingface.co/blog/deepseekv4), con due differenze pensate per un modello piccolo:

1. **Nessuna testa in più.** I token futuri vengono valutati con le stesse logit del token successivo. Il modello resta identico: 146.496.016 parametri, stessa validazione, stessa inferenza.
2. **I pesi si spengono.** Il peso di t+3 scende a zero nel primo terzo, quello di t+2 nel secondo terzo. L'ultimo terzo, cioè tutto il cooldown, è next-token puro come nella baseline.

## Appendice C. Deviazioni dal piano (registrate durante l'esecuzione)

1. **Test Liger bf16 fallito (9/12/2026, prima dei pilot).** `LigerGpuTests.test_liger_sampled_softmax_bf16` fallisce su un solo parametro, `blocks.1.attn.sink_logits` (errore 2,45e-7 contro soglia 1,63e-7; gradiente di norma ~5e-6). La diagnosi `diagnosi_liger.py` (`risultati_gpu/diagnosi_liger_3090_20261209.txt`) confronta Liger e chunked, con e senza MTP, con un calcolo esatto in float64. In fp32 tutti i percorsi coincidono entro 8e-6. In bf16 anche il codice del corso senza MTP sbaglia dell'1-3%, e su quel gradiente minuscolo sbagliano del 4-9% sia Liger sia il riferimento chunked. Conclusione: tolleranza troppo stretta per quel parametro, non un errore del percorso MTP. Il test **non è stato modificato** e il fallimento resta documentato.
2. **P0 fuori dalla soglia di parità (9/12/2026).** CE a 500 update 4,41040395 contro 4,40696581 della baseline: +0,00344, sopra la soglia di 0,003 fissata prima di P0. Come previsto dal piano, **R0' è diventato obbligatorio** e R1 si confronta con R0' e non con 3,0082. Prima di qualsiasi risultato di R1 la regola è stata scritta così: supportata se CE(R1) < CE(R0') − ε e CE(R1) < CE(R2) − ε; smentita se CE(R1) ≥ CE(R0'); altrimenti inconcludente, con ε = |CE(R0') − 3,0082|. La rivalutazione del checkpoint fornito su questa macchina dava invece esattamente 3,0082439556717873: l'evaluator è allineato, quindi la differenza viene presumibilmente dal training (software o hardware).
3. **Interruzione di R0' (10/12/2026).** R0' è stato fermato per errore (Ctrl-C) all'update 6.560 e ripreso con `--resume runs/r0b_control_off/latest.pt` dall'update 6.000. Sono stati rigiocati 560 update (91.750.400 token, circa 0,3 GPU-ore stimate). I log originali sono conservati; prima dei grafici vanno tolti i record duplicati degli update 6.001-6.560 del primo segmento. Su GPU la ripresa ripristina pesi, ottimizzatore, posizione nei dati e generatori casuali, ma non è garantita identica bit per bit, perché alcuni kernel non sono deterministici.
4. **R2 (ablazione): decisione presa in ritardo.** Lanciato il 10/12/2026 dopo aver visto CE(R1) e CE(R0'); la condizione equivalente CE(R1) < CE(R0') era soddisfatta, quindi la scelta coincide con la regola condizionata della versione 2. Testo originale del punto: Nella versione 2 era condizionato (R1 < 3,0082); nella versione 3 la scelta "sempre o solo se R1 batte il controllo" doveva essere presa prima della fine di R1, e non lo è stata. Dopo P0 la condizione equivalente è CE(R1) < CE(R0'). Senza R2 la parte "CE(R1) < CE(R2) − ε" della regola non si può verificare, quindi il risultato potrà essere al massimo "inconcludente". La traccia A chiede comunque un'ablazione tra le prove minime.
5. **R0' lanciato in coda a R1** sulla stessa riga di comando (9/12/2026), con le valutazioni in coda: scelta pratica per non lasciare la GPU ferma di notte. R0' ha trovato la cache di compilazione già calda: è irrilevante per la CE, ma i suoi tempi non vanno usati per confronti di velocità.

## Appendice D. Applicazione della regola (10/12/2026, senza R2)

| | CE congelata (development set) |
|---|---:|
| R0' (controllo, stessa macchina) | 3,0101258978247643 |
| R1 (MTP che si spegne) | 3,0004735440015793 |
| Baseline fornita (altro ambiente) | 3,0082439556717873 |

- ε = |CE(R0') − 3,0082| = **0,00188**.
- CE(R1) − CE(R0') = **−0,00965**, cioè più di 5 volte ε: la prima condizione, CE(R1) < CE(R0') − ε = 3,00824, è **soddisfatta**.
- "Smentita" (CE(R1) ≥ CE(R0')): **no**.
- Seconda condizione, CE(R1) < CE(R2) − ε: **non verificabile**, perché R2 non è stato eseguito.
- **Esito formale con la regola fissata: inconcludente in attesa di R2.** Il miglioramento rispetto al controllo è misurato, ma non è ancora attribuito al meccanismo "prevedere il futuro".
- Limiti: un solo seed (1337); ε misura il non-determinismo e la differenza d'ambiente, non la variabilità tra inizializzazioni; tutti i numeri sono sul development set. Anche contro la baseline fornita R1 è più basso (−0,00777), ma quel confronto mescola due ambienti diversi.

## Appendice E. Perché questa idea e non le altre

- **Soft-MTP con teste (suggerito dal corso):** a 167M peggiora la CE rispetto al modello normale nel paper stesso.
- **Gated attention:** provata da 1,7B in su; MiniPLE ha già i *sink* di attenzione, che coprono parte dello stesso problema.
- **Tabelle n-gram / memoria tipo Engram:** nel paper MoME ([arXiv:2609.15126v1](https://arxiv.org/abs/2609.15126v1)) a 135M il guadagno arriva aggiungendo ~151M parametri di tabella, molto oltre il margine di +14,6M consentito.
- **Hyper-connections (mHC, DeepSeek-V4):** tengono più copie del flusso residuo invece di una; sulla 3090 da 24 GB, con la baseline già a ~19 GB, la memoria in più non entra senza ricalcolo delle attivazioni.
- **Canon layers:** le prove sono su compiti sintetici; l'autore stesso dice che a 1,3B i confronti reali sono troppo rumorosi.
