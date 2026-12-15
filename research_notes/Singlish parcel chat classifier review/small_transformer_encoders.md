# Small transformer encoders (fine-tuned) and zero/few-shot encoder methods for short-text classification and extraction

Scope: BERT, DistilBERT, DeBERTa-v3, mDeBERTa, XLM-R, ModernBERT (and mmBERT), multilingual MiniLM, NLI zero-shot classification, SetFit, GLiNER/GLiNER2. Current as of 15 December 2026.

Access note for the report writer: arxiv.org, aclanthology.org and huggingface.co could not be reached by the web-fetch tool in this session. I read full papers through Hugging Face's paper mirror (`https://huggingface.co/papers/<arXiv id>.md`), model cards (`https://huggingface.co/<model>/raw/main/README.md`), Hugging Face blog pages and raw GitHub READMEs, all fetched with curl. I cite the canonical arXiv/blog/model-card URL for each claim. Some numbers come only from web-search snippets because the original page could not be fetched. Those are marked "(search snippet, not verified against full text)".

Use-case shorthand used in the relevance ratings: **custom labels, short noisy Singlish chat, multi-label event tagging plus extraction of a location span, past-event vs request/plan distinction, 4-core CPU with no GPU.**

---

## Q1. Do fine-tuned small encoders beat zero/few-shot LLMs on text classification (2023-2026)? By how much, with how many examples, on which datasets?

### Takeaway
Yes, in most published comparisons, and the margin is largest on non-standard or custom tasks. Fine-tuned RoBERTa-large or DeBERTa-v3 beat zero-shot GPT-3.5, GPT-4 and Claude Opus on all four of Bucher & Martini's custom social-science tasks. On two of those tasks the zero-shot LLMs scored barely above, or no better than, a majority-class baseline. Fine-tuned performance saturated at about 200-500 labelled examples. On standard, well-known tasks (sentiment, news topic, irony) zero-shot GPT-class models get close and occasionally win. The evidence is weakest for 2025-2026 frontier LLMs: most head-to-head studies use GPT-3.5, GPT-4 or GPT-4o.

### Cited Findings
- **Bucher & Martini (arXiv, June 2024, revised Aug 2024; preprint):** fine-tuned "small" models (RoBERTa-base/large, DeBERTa-v3, ELECTRA-large, XLNet-large) "consistently and significantly outperform" zero-shot GPT-3.5, GPT-4 and Claude Opus (plus BART-large-MNLI) on 4 tasks: NYT economy sentiment, Kavanaugh-nomination stance tweets, German anger detection and EU-position stance. — [Bucher & Martini 2024, arXiv:2406.08660](https://arxiv.org/abs/2406.08660)
  - Kavanaugh stance tweets (N=1,173, balanced): DeBERTa-v3 scored about 0.94 and RoBERTa-large about 0.92 "across metrics". BART, ChatGPT and Claude "score only marginally above the naive majority vote baseline". — [arXiv:2406.08660](https://arxiv.org/abs/2406.08660)
  - EU positions (N=3,349, 83% in one class): DeBERTa-v3 scored "well above 0.90 for most metrics", while BART, ChatGPT and Claude "do not exceed the naive baseline classifier". — [arXiv:2406.08660](https://arxiv.org/abs/2406.08660)
  - Data efficiency: RoBERTa-large trained on N = 50, 100, 200, 500 and 1,000 starts to beat zero-shot BART once N exceeds 200. "The sweet-spot tends to lie between 200 and 500 training observations". Performance levels off above 500. — [arXiv:2406.08660](https://arxiv.org/abs/2406.08660)
  - The gap is "especially pronounced for more specialized, non-standard classification tasks". In the authors' exploratory runs, few-shot prompting did not improve the LLMs. — [arXiv:2406.08660](https://arxiv.org/abs/2406.08660)
- **Edwards & Camacho-Collados (LREC-COLING 2024):** across 16 datasets, the average for RoBERTa-large fine-tuned on the full training set was micro-F1 .727 / macro-F1 .657. Zero-shot Flan-T5 averaged .416 / .378 and zero-shot LLaMA-2-7B .309 / .263. One-shot fine-tuned RoBERTa-large reached only .338 / .278, and fastText on full data .505 / .419. — [Edwards & Camacho-Collados 2024, arXiv:2403.17661](https://arxiv.org/abs/2403.17661)
  - Zero-shot GPT-3.5-turbo was run on only 6 datasets. It beat full fine-tuning only on irony (.727 vs .508). It lost on offense (.635 vs .705), BBC (.913 vs .989 macro-F1), Reuters (.718 vs .869 macro), PCL (.117 vs .592 macro) and Safeguard (.340 vs .895 macro). — [arXiv:2403.17661](https://arxiv.org/abs/2403.17661)
- **Yu et al. (arXiv Aug 2023):** across 8 datasets (NER, political party prediction, misinformation), "supervised smaller models, like RoBERTa, can achieve similar or even greater performance in many datasets compared to generative LLMs", but "closed models maintain an advantage in hard tasks that demand the most generalizability". — [Yu et al. 2023, arXiv:2308.10092](https://arxiv.org/abs/2308.10092)
- **Code-switched text (EMNLP 2023):** zero/few-shot multilingual LLMs "still underperform in comparison to fine-tuned models of much smaller scales" on code-switched sentiment, MT, summarisation and language ID. Numbers are under Q6. — [Zhang et al. 2023, arXiv:2305.14235](https://arxiv.org/abs/2305.14235)
- **Short noisy social-media text (crisis tweets, 2026 preprints; search snippets, not verified against full text):** on HumAID, averaged over 10 disaster events, zero-shot GPT-4o scored about 0.61-0.64 F1 against 0.678 for fully supervised BERTweet. Smaller supervised models beat zero-shot GPT-4o only on some events. — [arXiv:2605.08448](https://arxiv.org/pdf/2605.08448). A separate preprint reports Llama-3.1-8B at 41.83% accuracy zero-shot and 79.62% after LoRA fine-tuning on HumAID humanitarian classes. — [arXiv:2602.12284](https://arxiv.org/html/2602.12284). Another found that "requests or urgent needs" information types are hard for all models, with every GPT model below 0.60 F1. — [arXiv:2412.10413](https://arxiv.org/pdf/2412.10413)
- **Ensembles (Oct 2026 preprint; details only from an aggregator, not verified):** on 16-class survey-text classification, RoBERTa scored F1 ≈ 96 against ≈ 79 for zero-shot GPT-3.5. A RoBERTa + GPT-3.5 ensemble reached F1 97.5% at 4.4% of standalone GPT-3.5 inference cost. — [Mathur et al., arXiv:2610.24260](https://arxiv.org/pdf/2610.24260) via [OpenTrain summary](https://www.opentrain.ai/papers/best-of-both-worlds-fine-tuned-small-models-complement-llms-for-cost-and-perform--arxiv-2610.24260/)
- **Zero-shot LLMs as one family among others (BTZSC, Mar 2026):** in a purely zero-shot benchmark, Qwen3-8B (macro-F1 0.66) and Mistral-Nemo-12B (0.67) beat the best NLI cross-encoder, deberta-v3-large-nli (0.59). Small LLMs did badly: gemma-3-270m 0.28, gemma-3-1b 0.36, Llama-3.2-3B 0.43, Phi-4-mini 0.43. This is zero-shot vs zero-shot; no fine-tuned baseline was included. — [Aarab et al. 2026, arXiv:2603.11991](https://arxiv.org/abs/2603.11991)

### Methodology cards
**Bucher & Martini 2024 (arXiv:2406.08660)**
- (a) Design: 4 real, human-coded datasets from prior social-science studies. These were NYT economy paragraphs (3SU, coded by undergraduates, binarised), tweets with stance labels, German political-text anger snippets (N=7,969, 2,293 positive), and EU-position newspaper snippets (N=3,349, 3 classes, 83% majority class). Labels are custom and task-specific, which is not the case for GLUE-style benchmarks. Fine-tuning used gradient accumulation of 8 steps at batch size 4 (DeBERTa-v3 at batch size 2), and each model was trained with 3 seeds. The zero-shot LLMs got a prompt with a dataset description and category list and labelled the **full** dataset; prompts are in the appendix.
- (b) Measurement: accuracy, precision, recall, F1 (macro and weighted), reported as mean ± SD over 3 seeds. The test set was N=200. No significance tests or CIs beyond the seed SD were reported, and no speed or cost measurement.
- (c) Relevance: **High**. Custom labels, informal tweets, imbalanced classes, plus a data-size ablation that answers "how many labels do we need".
- (d) Limitations: a test set of only 200 means wide CIs, roughly ±4-7 points at F1 ≈ 0.9 (my estimate). LLMs were evaluated on the full data and fine-tuned models on a held-out 200, so the evaluation sets differ. Only GPT-3.5, GPT-4 and Claude Opus (early 2024) with no prompt optimisation. English and German only. Preprint.

**Edwards & Camacho-Collados 2024 (arXiv:2403.17661, LREC-COLING 2024)**
- (a) Design: 16 public benchmark datasets across binary, multiclass and multilabel tasks in 7 domains (TweetEval irony/offense/hate/emoji/sentiment, BBC, Reuters, 20 Newsgroups, Ohsumed, toxic, legal, cancer, PCL, Safeguard, IMDB, AG News). Prompted models were Flan-T5, LLaMA-1/2-7B and GPT-3.5-turbo, each with 3 prompt types and zero- and one-shot settings. RoBERTa-base/large, T5 and fastText were fine-tuned on one example or on the full data.
- (b) Measurement: micro- and macro-F1, plus a "wrong/missing label" rate for malformed generative outputs. ± values were reported for one-shot runs. No significance tests and no speed measurements.
- (c) Relevance: **Medium**. It covers multilabel, many-label settings and tweets, but the labels are standard. It also shows that LLM format failures are measurable (up to 0.4-0.9 missing-label rates).
- (d) Limitations: GPT-3.5 was tested on only 6 datasets, and contamination is acknowledged (IMDB and AG News were in Flan-T5 training). The one-shot fine-tuning baseline is a strawman. Only 7B open models were used.

**BTZSC benchmark 2026 (arXiv:2603.11991)**
- (a) Design: 22 public datasets in 4 families (sentiment, topic, intent, emotion) and 38 checkpoints (NLI cross-encoders, rerankers, embedding models, instruction-tuned LLMs). It is strictly zero-shot, with hand-written label verbalisations such as "The overall sentiment within the Amazon product review is {label}".
- (b) Measurement: macro-F1 as the main metric plus micro-accuracy. Across-dataset SD is reported, and the figures show 95% CIs. Speed was "normalized inference throughput (1/wall time) on a standard test set". I did not capture hardware or batch details from the text.
- (c) Relevance: **Medium**. It is the best recent apples-to-apples zero-shot comparison and includes intent (MASSIVE, 59 classes) and emotion tasks on short utterances. It is English-only and has no extraction task.
- (d) Limitations: public datasets carry contamination risk for the LLMs. Verbalisations were hand-tuned per dataset. There is no fine-tuned or few-shot baseline.

### Inferences
- Taken together, Bucher & Martini's "sweet spot" (200-500 labelled examples) and SetFit's results (Q2) suggest that a few hundred labelled Singlish messages per label set should be enough for a fine-tuned encoder to overtake zero-shot prompting. The parcel taxonomy (5 event types + none, with an "actually happened" condition) is a non-standard, context-specific task, which is the regime where fine-tuned models win most clearly.
- On "requests vs reports": the crisis-tweet finding that "requests/urgent needs" types are hardest for GPT models, and the AmazonCF counterfactual results in Q2, suggest that detecting factuality or modality is a weak spot for zero-shot methods in general. This is inferred, not shown for this domain.

### Gaps
- I found no study comparing fine-tuned encoders with 2025-2026 frontier LLMs (GPT-5-class, Claude 4-class, Gemini 2.5/3) on custom short-text classification under controlled conditions. Most comparisons use GPT-3.5, GPT-4 or GPT-4o.
- A search snippet cited a "Walmart" study reporting RoBERTa F1 96% vs GPT-3.5 83%, but I could not identify or verify the source paper, so it is excluded.
- There is a December 2026 preprint titled "When Does Fine-Tuning Overtake Prompting? An Accuracy and Cost Analysis of Small Language Models on Narrow Tasks" ([arXiv:2612.05231](https://arxiv.org/pdf/2612.05231)). I saw only the title and could not read it.

---

## Q2. SetFit few-shot results (8/16/64 per class) vs full fine-tuning and LLM prompting; speed and cost figures

### Takeaway
With 8 labelled examples per class, SetFit-MPNet (110M) averaged 62.3 on 5 test datasets. RoBERTa-large fine-tuned on the same 8 scored 43.0 (+19.3 points for SetFit). At 64 per class the scores were 75.3 vs 69.7 (+5.6), against 84.8 for full-data fine-tuning. So SetFit buys roughly 2-3x data efficiency at the low end but does not reach full-data accuracy. Training on a V100 took about 30 s per run and cost about $0.025 at 2022 AWS prices. The often-quoted "123x" inference speed-up is a FLOPs estimate, not a measured wall-clock figure. On a Xeon CPU an INT8 bge-small SetFit model ran at 4.55 ms per sentence at batch 1, against 15.69 ms in fp32.

### Cited Findings
- SetFit Table 2. Scores are the paper's dataset-specific metrics, mean ± SD over 10 random training splits. The average excludes AG News.

  | Method | N/class | SST-5 | AmazonCF | CR | Emotion | EnronSpam | AGNews | Avg† |
  |---|---|---|---|---|---|---|---|---|
  | RoBERTa-large fine-tune | 8 | 33.5 | 9.2 | 58.8 | 28.7 | 85.0 | 81.7 | 43.0 |
  | ADAPET | 8 | 50.0 | 19.4 | 91.0 | 46.2 | 85.1 | 85.1 | 58.3 |
  | T-Few 3B | 8 | 55.0 | 19.0 | 92.1 | 57.4 | 93.1 | — | 63.4 |
  | SetFit-MPNet (110M) | 8 | 43.6 | 40.3 | 88.5 | 48.8 | 90.1 | 82.9 | 62.3 |
  | RoBERTa-large fine-tune | 64 | 45.9 | 52.8 | 88.9 | 65.0 | 95.9 | 88.4 | 69.7 |
  | T-Few 3B | 64 | 56.0 | 34.7 | 93.1 | 70.9 | 97.0 | — | 70.3 |
  | SetFit-MPNet | 64 | 51.9 | 61.9 | 90.4 | 76.2 | 96.1 | 88.0 | 75.3 |
  | RoBERTa-large fine-tune | full | 59.8 | 80.1 | 92.4 | 92.6 | 99.0 | 93.8 | 84.8 |

  — [Tunstall et al. 2022, arXiv:2209.11055](https://arxiv.org/abs/2209.11055)
- "SetFit-MPNet significantly outperforms the FINETUNE baseline for N = 8 by an average of 19.3 points … as the number of training samples increases to N = 64, the gap decreases to 5.6 points". At N=64 SetFit beats T-Few 3B by 5 points "despite being prompt-free and more than 27 times smaller". — [arXiv:2209.11055](https://arxiv.org/abs/2209.11055)
- On CR (customer reviews), SetFit with 8 examples per class "is competitive with fine-tuning RoBERTa Large on the full training set of 3k examples". — [HF blog, 26 Sep 2022](https://huggingface.co/blog/setfit)
- RAFT leaderboard (Sept 2022; 11 real-world tasks, 50 training examples each): SetFit-RoBERTa-large (355M) 71.3, PET 69.6, SetFit-MPNet 66.9, GPT-3 (175B, in-context) 62.7, T-Few 11B 75.8, human baseline 73.5. — [arXiv:2209.11055](https://arxiv.org/abs/2209.11055); [HF blog](https://huggingface.co/blog/setfit)
- AmazonCF (counterfactual detection, "statements that denote something that did not happen") is the closest analogue to the "did it actually happen?" condition. At N=8 SetFit scored 40.3 vs 9.2 for RoBERTa-large fine-tuning and 19.0 for T-Few 3B. At N=64 it scored 61.9 vs 52.8. Full-data fine-tuning reached 80.1. — [arXiv:2209.11055](https://arxiv.org/abs/2209.11055)
- Multilingual (MARC Amazon reviews in en/de/ja/zh/fr/es; 5-star rating; MAE×100, lower is better): at N=8 per class, SetFit (paraphrase-multilingual-mpnet-base-v2) averaged 86.4-88.3. Fine-tuned XLM-R-base averaged 117.2-121.9 and ADAPET 134.9-152.0. Full-data XLM-R fine-tuning on 20,000 samples scored 47.7-56.2. Chinese and Japanese were worst for SetFit (zh 93.9-97.4, ja 93.2-97.1). — [arXiv:2209.11055](https://arxiv.org/abs/2209.11055)
- Distillation: a SetFit-MiniLM-L3 student (15M) beat a same-size standard transformer student by 24.8, 25.1 and 8.9 accuracy points on AG News, Emotion and SST-5 when only 8 unlabelled examples were available. The two were on par at about 1K unlabelled examples. — [arXiv:2209.11055](https://arxiv.org/abs/2209.11055)
- Compute (Table 5, N=8): estimated inference FLOPs per example were 1.6e11 for T-Few 3B, 8.3e9 for SetFit-MPNet ("19x") and 1.3e9 for distilled SetFit-MiniLM ("123x", avg score 60.3 vs 62.3). These are FLOPs-per-token estimates at a median sequence length of 38 tokens, not measured latency. Storage: 70 MB / 420 MB vs 11.4 GB for T0-3B. — [arXiv:2209.11055](https://arxiv.org/abs/2209.11055)
- Training wall clock: SetFit-MPNet takes "approximately 30 seconds to train on a p3.2xlarge AWS instance (16GB GPU memory), at a cost of $0.025 per split". T-Few 3B needs ≥40 GB GPU memory and about 700 s on p4d.24xlarge (~$0.7). The blog says SetFit can be trained "on CPU in just a few minutes". — [arXiv:2209.11055](https://arxiv.org/abs/2209.11055); [HF blog](https://huggingface.co/blog/setfit)
- CPU inference with Optimum Intel (Intel + HF authors, 3 Apr 2024). A SetFit model on bge-small-en-v1.5 for SST-2, batch size 1: fp32 PyTorch 127.32 MB, 88.4% accuracy, 15.69 ± 0.57 ms. IPEX bf16: 63.74 MB, 88.4%, 5.67 ± 0.66 ms. Optimum INT8 static PTQ: 44.65 MB, 88.1%, 4.55 ± 0.25 ms. That is a 3.45x latency reduction and 7.8x peak throughput (best batch size). Calibration used 100 unlabelled samples. — [HF blog: Blazing Fast SetFit Inference with Optimum Intel on Xeon](https://huggingface.co/blog/setfit-optimum-intel)
- The same Intel/HF blog claims "SetFit outperforms GPT-3.5 in 3-shot prompting and with 5 shot it also outperforms 3-shot GPT-4 on the Banking 77 financial intent dataset". No numbers or protocol are given in the post (vendor claim). — [HF blog](https://huggingface.co/blog/setfit-optimum-intel)
- Adoption (vendor-reported, April 2024): about 100k downloads per month and about 1,500 SetFit models on the Hub. — [HF blog](https://huggingface.co/blog/setfit-optimum-intel)

### Methodology cards
**SetFit paper (Tunstall et al., arXiv:2209.11055, Sept 2022; ENLSP NeurIPS 2022 workshop)**
- (a) Design: public benchmark datasets. Test sets were SST-5, AmazonCF (English), CR, Emotion (tweets), EnronSpam and AG News; RAFT was used for leaderboard comparison and MARC for multilingual experiments. Training sets were sampled at N = 8 or 64 per class, using 10 random splits per size shared across methods. Labels are standard benchmark labels. SetFit runs contrastive pair fine-tuning (R=20 pairs per example, 1 epoch, LR 1e-3, batch 16, max length 256) and then a logistic-regression head. The RoBERTa-large baseline was given an epoch search from 25 to 75 on a validation split carved out of the train split.
- (b) Measurement: dataset-specific metric (Table 6 in the appendix gives the details; I did not capture the per-dataset metric), mean ± SD over 10 splits. MAE for MARC. Speed is a FLOPs estimate (2N·ℓ), not measured. Training time was measured once on AWS GPU instances.
- (c) Relevance: **High** for data efficiency with custom labels (8-64 examples per class) and multilingual transfer. It does not cover multi-label or span extraction.
- (d) Limitations: written by the SetFit authors (HF, Intel Labs, UKP). T-Few was contaminated on AG News and SST-5 inputs (the authors flag this). The baseline is RoBERTa-large rather than a modern few-shot-friendly encoder such as DeBERTa-v3. No modern-LLM in-context baseline beyond the GPT-3 RAFT entries.

**SetFit + Optimum Intel blog (Apr 2024)**
- (a) Design: one model (bge-small SetFit) and one dataset (SST-2 validation, movie-review sentences). Static INT8 PTQ with a 100-sample calibration set from rotten_tomatoes, padded to max_length 512 during calibration.
- (b) Measurement: latency mean ± SD at batch 1 and throughput across batch sizes, computed by a notebook `PerformanceBenchmark` class. The text names "Intel Xeon" and AMX/bf16 acceleration but no core count or generation in what I extracted. No network involved.
- (c) Relevance: **Medium**. It gives the order of magnitude for a small SetFit body on CPU, but the server-class Xeon with AMX is not a 4-core commodity CPU.
- (d) Limitations: vendor-authored by Intel and HF. bf16/AMX gains need 4th-gen Xeon or newer. Single dataset.

### Inferences
- With about 8-64 labelled Singlish messages per event type, SetFit on a multilingual sentence-transformer (for example paraphrase-multilingual-mpnet-base-v2 or a multilingual MiniLM) is the likely best low-label encoder option. Expect it to trail a fully fine-tuned model by roughly 5-10 points until labels reach the hundreds.
- SetFit's standard head is single-label logistic regression. Multi-label event tagging needs a one-vs-rest or multi-output head, and SetFit does not extract locations, so a span extractor (GLiNER or token classification) is still required.
- bge-small runs at 4.5-16 ms per message at batch 1 on a Xeon. On a 4-core consumer CPU without AMX, plausibly about 5-30 ms per message (extrapolated, not measured).

### Gaps
- I found no published SetFit result on code-switched or Singlish text, and none for multi-label SetFit on short chat.
- I found no independent (non-HF, non-Intel) CPU latency benchmark for SetFit.
- The paper's per-dataset metric table (Table 6) was not captured, so the metric for AmazonCF is not stated here.

---

## Q3. Accuracy of zero-shot NLI classification (bart-large-mnli, MoritzLaurer DeBERTa-v3 zeroshot, mDeBERTa-xnli) and degradation on informal or code-switched text

### Takeaway
NLI zero-shot works well on simple binary sentiment (0.84-0.99 F1) but poorly on many-class intent and fine-grained custom labels. On Laurer's 28-dataset suite, bart-large-mnli averaged macro-F1 0.497. The best DeBERTa-v3-large zeroshot-v2.0 model reached 0.676 zero-shot, and **0.846 once ≤500 examples per class were added**. The jump from about 0.67 to 0.85 shows how much even modest task data adds. In BTZSC (2026), NLI cross-encoders reach 0.51-0.60 macro-F1 and trail modern rerankers, embedding models and 4-12B LLMs. Cost grows linearly with the number of labels: one forward pass per label. The multilingual NLI models are "worse than English-only" per their author, and I found no published code-switched NLI zero-shot evaluation.

### Cited Findings
- Laurer zeroshot-v2.0 model card (dated 3 Apr 2024; 28 text-classification datasets; macro-F1). The mean over all datasets was 0.497 for bart-large-mnli, 0.587 for roberta-base-zeroshot-v2.0-c, 0.622 for roberta-large-c, 0.619 for deberta-v3-base-c and 0.676 for deberta-v3-large-c. deberta-v3-large-v2.0 scored 0.673 zero-shot and 0.846 with up to 500 training examples per class. deberta-v3-base-v2.0 scored 0.643 zero-shot and 0.834 few-shot. The multilingual bge-m3-zeroshot-v2.0-c scored 0.59, and bge-m3-v2.0 0.803 few-shot. — [MoritzLaurer/deberta-v3-large-zeroshot-v2.0 model card](https://huggingface.co/MoritzLaurer/deberta-v3-large-zeroshot-v2.0)
  - Hard, many-class or short-utterance tasks, zero-shot (bart → deberta-v3-large-c → large-v2.0 few-shot): banking77 (72 intents) 0.312 → 0.513 → 0.766; MASSIVE (59 intents) 0.43 → 0.526 → 0.789; emotion-DAIR (6) 0.455 → 0.499 → 0.688; empathetic (32) 0.371 → 0.447 → 0.555; spam (2) 0.505 → 0.74 → 0.983; wellformedquery (2) 0.407 → 0.334 → 0.815. — [same card](https://huggingface.co/MoritzLaurer/deberta-v3-large-zeroshot-v2.0)
  - Easy binary sentiment, zero-shot: yelp 0.948 → 0.988; amazonpolarity 0.937 → 0.952. — [same card](https://huggingface.co/MoritzLaurer/deberta-v3-large-zeroshot-v2.0)
  - "-c" models were trained on Mixtral-8x7B-generated synthetic data (500+ tasks across 25 professions) plus MNLI and FEVER-NLI. Non-"-c" models also used ANLI, WANLI, LingNLI and others. — [same card](https://huggingface.co/MoritzLaurer/deberta-v3-large-zeroshot-v2.0)
  - Author guidance: "multilingual models perform worse than English-only models". Users can machine-translate to English first. DeBERTa-v3 "performs clearly better than roberta, but it is a bit slower". Inputs longer than about 400 words reduce both speed and performance. — [same card](https://huggingface.co/MoritzLaurer/deberta-v3-large-zeroshot-v2.0)
- Laurer et al., "Building Efficient Universal Classifiers with NLI" (arXiv Dec 2023): trained on 33 datasets with 389 classes. Mixing non-NLI tasks into NLI training gives "+9.4% on average" zero-shot over NLI-only models on held-out tasks. The main metric is balanced accuracy. Training on about 9M pairs takes about 5 h for DeBERTa-v3-base and about 10 h for large on one A100-40GB. Listed limitations include "All datasets are only in English" and "each additional class requires an additional forward pass". The paper does "not compare … to larger generative LLMs". — [Laurer et al. 2023, arXiv:2312.17543](https://arxiv.org/abs/2312.17543)
- mDeBERTa-v3-base-xnli-multilingual-nli-2mil7: XNLI test accuracy was en 0.871, zh 0.803, vi 0.793, hi 0.769, ar 0.794, sw 0.746 and ur 0.744. The three languages held out of NLI fine-tuning scored bg 0.822, el 0.809 and th 0.786. Speed was 877-1,887 texts/s on an A100 GPU. NLI training data was machine-translated into 26 languages (including id, zh, ta, hi; **Malay is not among them**). — [MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7 card](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7)
- BTZSC (Mar 2026) average macro-F1 over 22 datasets. bart-large-mnli 0.51 (topic 0.37, sentiment 0.84, intent 0.43, emotion 0.41). deberta-v3-base-nli 0.55; deberta-v3-large-nli 0.59 (intent 0.48, emotion 0.44); deberta-v3-large-nli-triplet 0.60; modernbert-large-nli 0.55. Comparison points: base encoders without NLI training 0.27-0.30; gte-large-en-v1.5 embeddings 0.62; Qwen3-Reranker-8B 0.72 (intent 0.70); Qwen3-Embedding-0.6B 0.58; Qwen3-Reranker-0.6B 0.61. The authors conclude that "NLI cross-encoders remain competitive but show diminishing returns" and that "strong embedding models offer the most attractive accuracy-latency trade-off". — [arXiv:2603.11991](https://arxiv.org/abs/2603.11991)
- GLiNER2 paper (EMNLP 2025 demo), zero-shot classification on 7 benchmarks, average accuracy-type score: GPT-4o 0.84, MoritzLaurer DeBERTa-v3-large-zeroshot-v2.0 0.69, GLiClass-base 0.63, GLiNER2 0.72. Banking77: 0.78 / 0.42 / 0.21 / 0.70. — [Zaratiana et al. 2025, arXiv:2507.18546](https://arxiv.org/abs/2507.18546)
- CPU cost of NLI with many labels (GLiNER2 paper; CPU hardware not stated). Latency of the DeBERTa NLI zero-shot classifier was 1,714 ms at 5 labels, 3,404 ms at 10, 6,758 ms at 20 and 16,897 ms at 50. GLiNER2 took 130-208 ms and GLiClass 131-190 ms. GPT-4o via the API took 358-463 ms. — [arXiv:2507.18546](https://arxiv.org/abs/2507.18546)
- In Bucher & Martini, zero-shot BART-large-MNLI was "arguably the most consistent of the zero-shot approaches", ahead of GPT-3.5, GPT-4 and Claude Opus, but was beaten by fine-tuned RoBERTa-large once N > 200. — [arXiv:2406.08660](https://arxiv.org/abs/2406.08660)

### Methodology cards
**Laurer zeroshot-v2.0 card and the universal-classifier paper (arXiv:2312.17543)**
- (a) Design: 28 public English classification datasets, all held out for the zero-shot numbers. The few-shot column used up to 500 training examples per class. Training data was human NLI sets plus Mixtral-generated synthetic data (LLM-labelled). Labels are standard benchmark labels verbalised as hypotheses ("This text is about {}").
- (b) Measurement: macro-F1 on the card and balanced accuracy in the paper. No CIs. The card reports no speed for these models (the mDeBERTa card gives A100 texts/s only).
- (c) Relevance: **Medium**. It is the most complete zero-shot NLI accuracy record and includes intent and short-utterance tasks, but it is English-only with no code-switching.
- (d) Limitations: the author built and evaluated the models. Synthetic training data comes from an LLM. The few-shot column mixes all 28 tasks' data into training, so it is multi-task, not single-task, few-shot.

**mDeBERTa-xnli card**
- (a) Design: XNLI test, 5,010 texts per language × 15 languages, which is professionally translated, formal text. Training data was MT-translated NLI.
- (b) Measurement: accuracy, plus A100 GPU throughput in texts/s with no batch size stated.
- (c) Relevance: **Low-Medium**. It shows cross-lingual NLI capacity but on formal, translated text, with no Malay or code-switching.
- (d) Limitations: NLI accuracy is not zero-shot classification accuracy. Training data is MT-generated.

### Inferences
- With 6 event labels (5 + none) plus multi-label scoring and a "happened vs planned" condition, NLI zero-shot needs at least 6 forward passes per message. On the GLiNER2 paper's CPU, DeBERTa-large NLI took about 1.7 s at 5 labels. A base or xsmall NLI model with ONNX INT8 on 4 cores would be much faster but still scales linearly with labels. This is inferred: no published number exists for that configuration.
- NLI hypotheses could express the past-event condition ("The driver reports that the parcel has already been picked up"). Whether NLI models separate "pls PO at 3pm" from "PO done" reliably is untested in the literature I found. The weak results on intent-style tasks (banking77 0.51, MASSIVE 0.53) suggest zero-shot NLI will not be accurate enough for the final classifier, though it could bootstrap labelling.
- For Singlish with Malay and Hokkien loanwords and acronyms (PO, DO, RTS), NLI models trained on formal MNLI-style text will probably misread domain acronyms unless label verbalisations spell them out. This is a reasoned expectation, not measured.

### Gaps
- I found no published evaluation of NLI zero-shot classification on code-switched text (Hinglish, Spanglish, Singlish) or on typo-heavy chat.
- I found no CPU latency benchmark for bart-large-mnli or MoritzLaurer models on stated hardware, apart from the GLiNER2 table, which does not state its CPU.

---

## Q4. GLiNER / GLiNER-multi zero-shot NER accuracy, CPU speed, and evidence on extracting locations/addresses from informal text

### Takeaway
GLiNER-L (DeBERTa-v3-large) averaged 60.9 F1 zero-shot on the 7-dataset CrossNER/MIT benchmark. That compares with 47.5 for ChatGPT, 53.7 for UniNER-7B and 58.0 for GoLLIE-7B, and the small 50M GLiNER-S scored 52.7. However, GLiNER is markedly weaker on informal and location-heavy text. It scored only **22.7 F1 on HarveyNER**, which is disaster tweets with fine-grained locations, and 41.4 on TweetNER7. The authors flag "informal, colloquial, or noisy data" as a weakness. GLiNER-Multi averaged 32.9 F1 zero-shot on MultiCoNER (Chinese 24.3), against 54.9 for supervised XLM-R. GLiNER2 (205M) reports about 130-210 ms per classification call on an unspecified CPU. I found no independent CPU NER latency benchmark.

### Cited Findings
- GLiNER (NAACL 2024; arXiv Nov 2023). OOD zero-shot NER F1, averaged over MIT Movie, MIT Restaurant and CrossNER AI, Literature, Music, Politics and Science: Vicuna-7B 13.0, Vicuna-13B 17.5, USM 37.8, ChatGPT 47.5, InstructUIE-11B 47.2, UniNER-7B 53.7, UniNER-13B 55.6, GoLLIE-7B 58.0, GLiNER-S (50M) 52.7, GLiNER-M (90M) 55.4, GLiNER-L (0.3B) 60.9. — [Zaratiana et al. 2023, arXiv:2311.08526](https://arxiv.org/abs/2311.08526)
- GLiNER zero-shot on 20 NER datasets (ChatGPT / UniNER-7B / GLiNER-L): average 36.5 / 45.7 / 47.8. Selected rows:
  - **HarveyNER** (Hurricane Harvey tweets annotated with fine-grained locations; this description is my background knowledge and the GLiNER paper does not describe the dataset): 11.6 / 18.2 / **22.7**
  - Broad Twitter: 61.8 / 67.9 / 61.2
  - TweetNER7: 40.1 / 42.7 / 41.4
  - CoNLL03: 52.5 / 72.2 / 64.6
  - WikiANN: 52.0 / 55.4 / 58.9

  The paper notes that GLiNER underperforms UniNER on "tweet-based NER datasets. This highlights potential areas for improvement in GLiNER's ability to process informal, colloquial, or noisy data, typical of social media content". — [arXiv:2311.08526](https://arxiv.org/abs/2311.08526)
- Multilingual zero-shot on MultiCoNER (Supervised XLM-R / ChatGPT / GLiNER-En / GLiNER-Multi on mDeBERTa-v3-base): average 54.9 / 29.9 / 23.6 / 32.9. English 62.7 / 37.2 / 42.4 / 41.7. Chinese 53.1 / 18.8 / 6.59 / 24.3. Hindi 47.8 / 27.3 / 11.3 / 27.8. Pile-NER, the training set, is English-only. — [arXiv:2311.08526](https://arxiv.org/abs/2311.08526)
- Backbone ablation: DeBERTa-v3 was best by "a clear margin". BERT-base still reached about 49 F1 on the OOD benchmark, and XLNet failed (≤3 F1). — [arXiv:2311.08526](https://arxiv.org/abs/2311.08526)
- Supervised fine-tuning, pretrained on Pile-NER and then trained on up to 10k examples per dataset across 20 datasets, beat InstructUIE by 0.9 F1 on average despite being about 30x smaller. Pile-NER pretraining helps most when supervised data is scarce: 100 to 10,000 samples per dataset are plotted in Fig. 5. — [arXiv:2311.08526](https://arxiv.org/abs/2311.08526)
- Model sizes on the card: gliner_small/medium/large v2.1 have 166M, 209M and 459M parameters, and gliner_multi-v2.1 has 209M. The v2.x models are Apache-2.0; v0 and v1 are CC-BY-NC. — [urchade/gliner_multi-v2.1 card](https://huggingface.co/urchade/gliner_multi-v2.1)
- GLiNER library (README, 2026): "optimized to run on CPUs and consumer hardware". torch.compile gives "up to ~1.5x speedup". FP16 with compile gives "~1.9x faster GPU inference". "INT8 quantization … models need to be trained with Quantization-Aware Training (QAT) to preserve accuracy". ONNX export is supported. — [GLiNER GitHub README](https://github.com/urchade/GLiNER)
- GLiNER2 (Fastino AI; arXiv July 2025; EMNLP 2025 System Demos). One 205M model handles NER, single- and multi-label classification and hierarchical structured extraction (parent "structures" with child fields, a count head for up to 20 instances), composable in one forward pass. — [arXiv:2507.18546](https://arxiv.org/abs/2507.18546); [ACL Anthology 2025.emnlp-demos.10](https://aclanthology.org/2025.emnlp-demos.10)
  - CrossNER zero-shot F1 average: GPT-4o 0.599, GLiNER-M 0.615, GLiNER2 0.590. — [arXiv:2507.18546](https://arxiv.org/abs/2507.18546)
  - CPU latency for classification (ms) at 5 / 10 / 20 / 50 labels: GLiNER2 130 / 132 / 163 / 208; GLiClass 137 / 131 / 140 / 190; DeBERTa NLI 1,714 / 3,404 / 6,758 / 16,897; GPT-4o API 358 / 382 / 425 / 463. — [arXiv:2507.18546](https://arxiv.org/abs/2507.18546)
  - Training data: 254,334 examples. 135,698 are real documents (news, Wikipedia, legal, PubMed, arXiv) annotated by GPT-4o. 118,636 are GPT-4o-generated synthetic examples including "emails, text messages … social media posts, e-commerce orders". — [arXiv:2507.18546](https://arxiv.org/abs/2507.18546)
- GLiNER2 model line-up (README, 2026): gliner2.5-small-v1 (74M, DeBERTa-v3-xsmall, "Fast CPU / edge"); gliner2-multi-v1 (~205M, mDeBERTa-v3-base); gliner2.5-multi-v1 (287M, multilingual multi-task); a character-level splitter for Chinese; a "CPU first" design. The 2.5 checkpoints are not described in the paper. — [GLiNER2 GitHub README](https://github.com/fastino-ai/GLiNER2)
- GLiNER multi-task (Knowledgator; arXiv June 2024): claims SoTA zero-shot NER plus QA, summarisation and relation extraction. Training data came from Llama labelling, and self-learning gave "up to a 12% increase in F1" on hard topics. Model card CrossNER+MIT 7-dataset average for gliner-multitask-large-v0.5: 0.6276, vs 0.6196 for NuNER-Zero-span (labels lowercased). — [Stepanov & Shtopko 2024, arXiv:2406.12925](https://arxiv.org/abs/2406.12925); [knowledgator/gliner-multitask-large-v0.5 card](https://huggingface.co/knowledgator/gliner-multitask-large-v0.5)

### Methodology cards
**GLiNER (arXiv:2311.08526, NAACL 2024)**
- (a) Design: trained on Pile-NER, which is 50k Pile texts labelled by ChatGPT (LLM-labelled, about 13k entity types). Evaluated zero-shot on public NER benchmarks (CrossNER, MIT, 20 standard datasets, MultiCoNER). Entity labels are the benchmark's own type names.
- (b) Measurement: entity-level F1. No CIs or seeds reported in the tables. Baseline numbers were copied from other papers (UniNER, InstructUIE, GoLLIE), so prompting and evaluation conditions differ. No latency measurements, only an O(n log n) decoding claim.
- (c) Relevance: **High** for the location-span part. HarveyNER (tweet locations) and TweetNER7 are the closest public analogues to "location in a noisy chat message", and both are weak points.
- (d) Limitations: built by the authors of the method. Training labels are LLM-generated. Baselines are not re-run. Contamination is possible (Pile overlaps with some evaluation sources).

**GLiNER2 (arXiv:2507.18546, EMNLP 2025 demo)**
- (a) Design: 254k GPT-4o-annotated or GPT-4o-generated training examples. Zero-shot evaluation on 7 public classification datasets and the 5 CrossNER domains. Hierarchical extraction was **not evaluated** ("absence of established zero-shot benchmarks").
- (b) Measurement: F1 or accuracy per dataset with no CIs. CPU latency in ms vs number of labels, with hardware, threads, batch size and text length not stated in the text I read. GPT-4o latency includes the network round trip.
- (c) Relevance: **High**. It is the only encoder method offering classification plus span extraction plus structured multi-instance output in one CPU pass, which matches the parcel-event JSON schema. The evidence is thin.
- (d) Limitations: authored by the vendor (Fastino). The baseline description is inconsistent: it calls the NLI model "DeBERTa-v3-base-zeroshot" while citing deberta-v3-**large**-zeroshot-v2.0 at 435M. Unspecified CPU hardware. Labels for training are LLM-generated.

### Inferences
- For location extraction from Singlish chat (block numbers, "blk 123 AMK", postal codes, mall names, "lobby", "guardhouse"), zero-shot GLiNER will probably perform near its HarveyNER or tweet level, that is 20-45 F1. That is far below what production needs, so fine-tuning GLiNER, or a token-classification head, on a few hundred labelled messages is the likely path. The GLiNER paper's Fig. 5 shows the biggest gains from Pile-NER pretraining in exactly this 100-1,000-sample range. This is inferred from adjacent benchmarks, not measured on Singapore addresses.
- GLiNER-Multi zero-shot on Chinese (24.3 F1) suggests Chinese-character place names inside Singlish messages will be poorly handled zero-shot.
- GLiNER2's schema mode (structure: event with fields type and location; count head up to 20) maps directly onto "multiple events per message, each with a location". Its untested hierarchical-extraction accuracy is the main risk.

### Gaps
- I found no independent CPU latency or throughput benchmark for GLiNER or GLiNER-multi NER on stated hardware such as a 4-core CPU.
- I found no evaluation of GLiNER on addresses, postal codes or Southeast Asian place names, or on code-switched text.
- No accuracy figures for GLiNER2 hierarchical extraction or for the gliner2.5 checkpoints.

---

## Q5. Published CPU (and GPU) latency/throughput for BERT-base, DistilBERT, MiniLM, ModernBERT, with ONNX Runtime / INT8 / Optimum results and hardware

### Takeaway
Short-sequence encoder inference on a few CPU cores is cheap. Measured examples:
- DistilBERT under vanilla Transformers took about 20 ms per 16-token request on 2 Ice Lake cores (50 req/s), and about 4.7 ms (212 req/s) with HF's optimised runtime.
- A SetFit bge-small took 4.55 ms with INT8 on a Xeon.
- An INT8 sparse DistilBERT ran at 1.3-2.8 ms per 32-token sample on a 24-core c6i.12xlarge.
- ONNX INT8 gave about a 3.1x speed-up on short texts on an i7-13700K desktop.

ModernBERT's published speed advantage is GPU-only (RTX 4090 with FlashAttention-2 and unpadding). I found **no published ModernBERT CPU benchmark**. At padded 512-token fixed length on GPU it is *slower* than BERT-base (148k vs 180k tokens/s).

### Cited Findings
- **HF Infinity (Jan 2022; HF commercial product, discontinued Dec 2022).** Hardware: AWS c6i (Ice Lake), **2 physical cores**, batch size 1, DistilBERT sequence classification. Infinity vs vanilla Transformers throughput by sequence length:

  | Seq len | Infinity (req/s) | Vanilla (req/s) |
  |---|---|---|
  | 8 | 248 | 49 |
  | 16 | 212 | 50 |
  | 32 | 150 | 40 |
  | 64 | 97 | 28 |
  | 128 | 55 | 18 |
  | 256 | 27 | 9 |
  | 512 | 12 | 4 |

  The post claims up to "800% better latency & throughput compared to vanilla transformers". — [HF blog: Case Study: Millisecond Latency using Hugging Face Infinity and modern CPUs](https://huggingface.co/blog/infinity-cpu-performance)
- HF/Intel BERT CPU scaling series (2021): benchmarks of bert-base-cased on c5.metal (2× Xeon Platinum 8275CL, 48 cores, 96 threads) for PyTorch, TF and ONNX Runtime at batch 1-64 and sequence lengths 32-512. "For small-sized problems & medium-sized problems using only one socket would give the best performance". Running multiple model instances pinned to disjoint cores raises throughput. Part 2 says Ice Lake is "up to 75% faster" than Cascade Lake. Most numbers are in figures that I did not extract. — [HF blog part 1](https://huggingface.co/blog/bert-cpu-scaling-part-1); [part 2](https://huggingface.co/blog/bert-cpu-scaling-part-2)
- **Fast DistilBERT on CPUs (Intel; NeurIPS 2022 ENLSP workshop).** Block-sparse plus INT8 DistilBERT on SQuAD v1.1 lost no accuracy: F1 85.80% for the fp32 dense baseline and 86.07% for INT8 sparse. At sequence length 32 on an AWS c6i.12xlarge:
  - ONNX Runtime INT8 sparse: max throughput 1,920 samples/s, minimum latency 2.76 ms
  - Neural Magic: 5,904 samples/s, 1.24 ms
  - Intel engine: 6,002 samples/s, 1.27 ms

  Intel's engine was "3.6x-4.1x over ONNX Runtime" under a 10 ms latency constraint. — [Shen et al. 2022, arXiv:2211.07715](https://arxiv.org/abs/2211.07715)
- **sentence-transformers backend benchmark, v3.2 docs (Oct 2024).** CPU was an i7-13700K desktop. Results are averaged across 4 models (MiniLM-L6 up to mxbai-large), 3 datasets and several batch sizes. For the shortest texts (STSB, about 39 characters on average), speed-ups over PyTorch fp32 were ONNX 1.39x, OpenVINO 1.29x and **ONNX INT8 (dynamic, avx512_vnni) 3.08x**. "For longer texts, ONNX and OpenVINO can even perform slightly worse than PyTorch". — [sentence-transformers efficiency docs v3.2.0](https://github.com/UKPLab/sentence-transformers/blob/v3.2.0/docs/sentence_transformer/usage/efficiency.rst)
  - Current docs (2026): OpenVINO INT8 is best on the i7-13700K, but "llama.cpp leads" on an HF Jobs cpu-upgrade cloud instance. CPU tests picked the best of 8 or 20 threads, set ORT intra-op threads explicitly with inter-op = 1, and timed after warm-up as the median of 5 passes. Quality was checked as a ratio to fp32 (STS Spearman, NanoBEIR NDCG@10). Whiskers show variation across combinations, not CIs. — [sentence-transformers efficiency docs (master)](https://github.com/UKPLab/sentence-transformers/blob/master/docs/sentence_transformer/usage/efficiency.rst)
- **Roblox (May 2020, company engineering blog).** Served over 1B requests per day, more than 25,000 inferences/s at under 20 ms latency on CPUs. "DistilBert is roughly twice as fast as Bert, yet its … F1 score on our text classification was within 1% of Bert". Distillation plus dynamic quantisation plus other levers gave a reported "over a factor of 30" latency and throughput gain (as summarised by the O'Reilly NLP with Transformers book). After optimisation they report 6x more throughput per dollar on CPU than GPU, and over 3,000 inferences/s on a 36-core Xeon vs 500 on a V100 (search snippet from a localised version of the post, not verified). — [Roblox blog](https://about.roblox.com/newsroom/2020/05/scaled-bert-serve-1-billion-daily-requests-cpus); [O'Reilly ch. 8](https://www.oreilly.com/library/view/natural-language-processing/9781098136789/ch08.html)
- Intel Neural Compressor article (vendor; search snippet, hardware not visible): a distilled and quantised BERT-Mini ran at 1.04 ms vs 17.13 ms for PyTorch BERT-base on SST-2 (16.47x), and vs 9.12 ms for quantised BERT-base on ONNX Runtime. — [Intel developer article](https://intel.com/content/www/us/en/developer/articles/technical/quicken-text-classification-16-47x-with-compressor.html)
- Apache TVM post (about 2020; search snippet): DistilBERT at sequence length 128 ran in 9.5 ms on CPU (EC2 c5.9xlarge) after TVM optimisation, vs ONNX Runtime's 9 ms for a 3-layer BERT. — [Medium: Speed up your BERT inference by 3x on CPUs using Apache TVM](https://medium.com/apache-mxnet/speed-up-your-bert-inference-by-3x-on-cpus-using-apache-tvm-9cf7776cd7f8)
- HF Optimum tutorial (2022, m5.xlarge = 4 vCPU Cascade Lake): dynamic INT8 quantisation with ORTQuantizer (avx512_vnni) shrank RoBERTa-base-SQuAD2 from 473 MB to 291 MB. Latency numbers were not extracted. — [HF blog: Accelerated Inference with Optimum and Transformers Pipelines](https://huggingface.co/blog/optimum-inference)
- **ModernBERT (Dec 2024; RTX 4090 only).** Throughput in thousands of tokens/s, fixed 512-token inputs then variable-length inputs (mean 256): BERT-base 180.4 / 90.2; RoBERTa-base 179.9 / 89.9; DeBERTa-v3-base 70.2 / 35.1; ModernBERT-base 148.1 / 147.3. Large models: DeBERTa-v3-large 24.6 / 12.3; ModernBERT-large 52.3 / 52.9. Max batch size: ModernBERT-base 1,604, BERT 1,096, DeBERTa-v3 236. ModernBERT is "designed for inference on common GPUs" (RTX 3090/4090, A10, T4, L4). — [Warner et al. 2024, arXiv:2412.13663](https://arxiv.org/abs/2412.13663); [HF blog: ModernBERT](https://huggingface.co/blog/modernbert)
- mmBERT (Sept 2025) inherits ModernBERT's FlashAttention-2 and unpadding and is "significantly faster than any previous multilingual encoder". This was benchmarked on GPU; the figure is not extracted. — [Marone et al. 2025, arXiv:2509.06888](https://arxiv.org/abs/2509.06888)
- Model sizes: Multilingual MiniLM-L12-H384 has 21M Transformer parameters plus 96M embedding parameters (XLM-R vocabulary). DeBERTa-v3-base has an 86M backbone plus 98M embedding parameters (128K vocabulary). ModernBERT-base and large are 149M and 395M. DistilBERT is 40% smaller than BERT. — [Multilingual-MiniLM card](https://huggingface.co/microsoft/Multilingual-MiniLM-L12-H384); [DeBERTa-v3-base card](https://huggingface.co/microsoft/deberta-v3-base); [ModernBERT-base card](https://huggingface.co/answerdotai/ModernBERT-base); [Fast DistilBERT paper](https://arxiv.org/abs/2211.07715)
- ModernBERT vs DeBERTa-v3 under matched pre-training data (French, IJCNLP 2025): DeBERTa-v3 "remains superior in sample efficiency and overall benchmark performance". ModernBERT's advantage is "faster training and inference speed": 1,300 vs about 2,700 H100 GPU-hours per 1T tokens. — [Antoun et al. 2025, arXiv:2504.08716](https://arxiv.org/abs/2504.08716)

### Methodology cards
**HF Infinity case study (Jan 2022)**
- (a) Design: 192 configurations (1, 2, 4 or 8 physical cores; sequence length 8-512; batch 1-32) on DistilBERT sequence classification. Synthetic inputs.
- (b) Measurement: throughput in req/s and latency (min, max, avg, p90, p95, p99). Batch 1 for the table above. It is unclear whether the endpoint numbers include network time; the table appears to be model-side.
- (c) Relevance: **High** for speed. 2 cores at 8-32 tokens is very close to the target (4-core CPU, short messages).
- (d) Limitations: vendor marketing for a now-discontinued proprietary runtime. The "vanilla" baseline is untuned PyTorch.

**Fast DistilBERT on CPUs (arXiv:2211.07715)**
- (a) Design: SQuAD v1.1 QA, block-sparse DistilBERT with KD and INT8 PTQ, compared against ORT and Neural Magic.
- (b) Measurement: "average over several measurements after several warm-up iterations". Max throughput and min latency at sequence length 32 on c6i.12xlarge (24 physical cores).
- (c) Relevance: **Medium**. Very short sequences, but server-class hardware and a QA task.
- (d) Limitations: Intel-authored, Intel-optimised runtime. Requires sparse pre-training. Uses many more cores than 4.

**sentence-transformers backend benchmark**
- (a) Design: MiniLM-L6, BGE-base and mxbai-large (and BGE-M3 on GPU) on STSB (short), NQ answers and IMDB×4 (long). 1,000 samples per CPU test.
- (b) Measurement: throughput speed-up ratios at each backend's best batch size, after warm-up, median of 5 passes. Quality ratio vs fp32. Tokenisation and pooling are included. No HTTP.
- (c) Relevance: **High** for choosing a CPU backend for short texts.
- (d) Limitations: maintainer-run. Desktop i7-13700K (16+ cores, AVX2/VNNI), not 4 cores. Averages hide per-model variation, as the authors note.

**ModernBERT (arXiv:2412.13663)**
- (a) Design: 8,192 synthetic documents per set, fixed (512 or 8,192 tokens) or variable length (normal distribution centred at 256 or 4,096).
- (b) Measurement: tokens/s averaged over 10 runs on one RTX 4090, best configuration per model (FA2 and xformers where supported).
- (c) Relevance: **Low** for CPU deployment. No CPU numbers, and short chat messages (~10-40 tokens) gain little from long-context optimisations.
- (d) Limitations: authored by the ModernBERT team. GPU-specific kernels (FA2) and English plus code pre-training only ("performance may be lower for other languages" per the model card).

### Inferences
- Rough 4-core CPU budget per message of about 20-40 tokens at batch 1 (extrapolated from the Infinity 2-core, Fast DistilBERT and ST-docs data):
  - DistilBERT or MiniLM-class in vanilla PyTorch: about 10-25 ms
  - The same with ONNX Runtime INT8: about 3-8 ms
  - BERT-base or XLM-R-base: about 2x DistilBERT
  - GLiNER (base-size, span enumeration): likely about 50-200 ms, judging by GLiNER2's 130 ms classification figure
  - NLI zero-shot with a large model and 6 labels: about 1-2 s

  These are estimates for planning, not published measurements. They should be verified with a local benchmark that uses fixed thread counts, warm-up and p50/p95 latency.
- Throughput at batch 16-64 on 4 cores should be in the hundreds of short messages per second for DistilBERT or MiniLM INT8. That far exceeds plausible courier-chat volumes, so CPU speed is unlikely to be the binding constraint for an encoder pipeline.
- Without FlashAttention on CPU, ModernBERT's alternating local/global attention and unpadding are unlikely to help 20-token inputs. DeBERTa-v3 is about 2.5x slower than BERT-base on GPU at fixed length, and its disentangled attention is known to be slow on CPU as well. That last point is inferred and I found no CPU number for it.

### Gaps
- I found no published CPU latency for ModernBERT, mmBERT, DeBERTa-v3 or XLM-R on stated hardware.
- I found no benchmark on a 4-core consumer CPU specifically. Most CPU results use 2 cores (Infinity) or 24-48+ cores (Intel and HF series).
- The CPU numbers in the HF/Intel BERT scaling and Sapphire Rapids posts are in figures that I could not extract as text.

---

## Q6. XLM-R / mBERT / mDeBERTa on code-switched benchmarks (LinCE, GLUECoS), and any English-Malay, English-Chinese or Singlish evidence

### Takeaway
Fine-tuned XLM-R is the most consistent code-switched baseline. In Zhang et al. (EMNLP 2023), XLM-R-large scored about 68-80 F1 on Malayalam-, Spanish- and Tamil-English sentiment, against 63-76 for zero-shot GPT-3.5. mDeBERTa was erratic: 88.2 on Spanish-English but about 45 on romanised Dravidian-English. LinCE and GLUECoS cover only Spanish-, Hindi-, Nepali-English and MSA-Egyptian Arabic, with no Malay or Chinese-English. Singapore-specific evidence is sparse:
- **LionGuard (2024):** frozen BGE-large embeddings plus a ridge classifier, trained on 138k LLM-labelled Singlish forum posts, reached PR-AUC 0.819 vs 0.675 for OpenAI Moderation, 0.588 for Perspective and 0.459 for LlamaGuard.
- **SingBERT:** a Singlish/Manglish BERT, which performed poorly as a frozen feature extractor in LionGuard.
- **NUS ABC corpus (2025/2026):** shows Singapore chat is dominated by English-Chinese mixing.

### Cited Findings
- **Zhang et al. (EMNLP 2023), "Multilingual LLMs Are Not (Yet) Code-Switchers".** Sentiment-analysis F1 on Malayalam-Eng / Spanish-Eng / Tamil-Eng, fine-tuned on all training data:
  - XLM-R-base (278M): 77.08 / 77.14 / 68.12
  - XLM-R-large (560M): 79.94 / 78.81 / 68.28
  - mBERT (178M): 78.21 / 70.02 / 65.19
  - mDeBERTa-v3 (278M): 44.56 / 88.17 / 45.56

  Zero-shot prompting: GPT-3.5-turbo 65.92 / 75.64 / 63.15; BLOOMZ-7B 64.21 / 74.61 / 59.43; mT0-13B 49.97 / 65.26 / 50.76. — [Zhang et al. 2023, arXiv:2305.14235](https://arxiv.org/abs/2305.14235); [ACL Anthology 2023.emnlp-main.774](https://aclanthology.org/2023.emnlp-main.774)
  - Word-level language ID F1 (Hindi-Eng / MSA-EA): XLM-R-large fine-tuned 86.65 / 79.79; GPT-3.5 1-shot 80.19 / 71.41; BLOOMZ-7B 5-shot 19.58 / 9.26. Zero-shot LID was "all 0" for the open LLMs. — [arXiv:2305.14235](https://arxiv.org/abs/2305.14235)
  - Hinglish→English MT: fine-tuned models scored 25-32 BLEU and the best prompted open LLM ≤20. — [arXiv:2305.14235](https://arxiv.org/abs/2305.14235)
  - Stated limitation: languages are limited to Hindi-, Spanish-, Tamil-, Malayalam-English and MSA-EA "due to the lack of available code-switched text datasets". — [arXiv:2305.14235](https://arxiv.org/abs/2305.14235)
- **LinCE (2020):** 10 corpora, 4 language pairs (Spanish-English, Nepali-English, Hindi-English, MSA-Egyptian Arabic) and 4 tasks (LID, NER, POS, sentiment). It shipped baselines for LSTM, ELMo and mBERT. — [Aguilar et al. 2020, arXiv:2005.04322](https://arxiv.org/abs/2005.04322)
- **GLUECoS (ACL 2020):** English-Hindi and English-Spanish across 6 tasks (LID, POS, NER, sentiment, QA, NLI). mBERT beat cross-lingual embedding methods on all tasks, and mBERT further trained on synthetic code-switched data plus a little real data did best on most datasets (search snippet). — [Khanuja et al. 2020, arXiv:2004.12376](https://arxiv.org/abs/2004.12376); [Microsoft Research page](https://www.microsoft.com/en-us/research/publication/gluecos-an-evaluation-benchmark-for-code-switched-nlp-2/)
- Follow-up on GLUECoS sentiment (2021; search snippet, not verified): ES-EN weighted F1 about 66.6 for mBERT and about 69.0 for XLM-R with single-task training. — [Prasad et al. 2021, arXiv:2107.09931](https://arxiv.org/abs/2107.09931)
- XNLI cross-lingual accuracy (formal text, fine-tuned on English) for small multilingual encoders: mBERT 66.3; XLM-R-base 74.5; Multilingual-MiniLM-L12-H384 (21M Transformer parameters) 71.1, with zh 70.0. — [Multilingual-MiniLM card](https://huggingface.co/microsoft/Multilingual-MiniLM-L12-H384)
- mmBERT (JHU, Sept 2025; 3T tokens): XNLI 77.1 vs XLM-R 74.6, TyDiQA 74.5 vs 70.5 F1, XTREME average 72.8 vs 70.4. mmBERT-small reached 73.6 XNLI vs 71.2 for Multilingual-MiniLM. NER is only tied and POS lags behind XLM-R, which the authors attribute to the lack of a prefix-whitespace token in the Gemma-2 tokenizer. "mmBERT is an improved drop-in replacement for XLM-R". — [arXiv:2509.06888](https://arxiv.org/abs/2509.06888)
- **LionGuard (GovTech Singapore; arXiv July 2024).** 138,000 Singlish texts from HardwareZone and Singapore subreddits, auto-labelled by GPT-3.5, Claude 2 and PaLM 2 using consensus voting. The best classifier was frozen BGE-large plus ridge: binary PR-AUC 0.819 vs 0.675 for OpenAI Moderation API, 0.588 for Perspective and 0.459 for LlamaGuard. SingBERT plus ridge scored only 0.194 and HateBERT plus ridge 0.083, both frozen embeddings. — [Foo & Khoo 2024, arXiv:2407.10995](https://arxiv.org/abs/2407.10995)
  - Label noise: crowdsourced Singlish-literate annotators had full agreement on the binary safe/unsafe label only 52.9% of the time. Where humans all agreed, human-LLM consensus was 94.1%. — [arXiv:2407.10995](https://arxiv.org/abs/2407.10995)
- **SingBERT:** BERT-base-uncased further pre-trained on Singlish and Manglish text from r/singapore, r/malaysia and HardwareZone. A large variant exists. — [zanelim/singbert model card](https://huggingface.co/zanelim/singbert)
- **NUS ABC Codemixed Corpus (arXiv May 2025; ACL Findings 2026):** 355,641 Singapore chat messages. 51.8% of participants used English plus Chinese, Malay was used by 19.88% and Tamil by 2.4%, and only 9% used English exclusively. Frequent tokens include discourse particles and informal words (search snippet). — [Churina et al., arXiv:2506.00332](https://arxiv.org/abs/2506.00332); [ACL Anthology 2026.findings-acl.80](https://aclanthology.org/2026.findings-acl.80/)
- **SGHateCheck (WOAH 2024):** functional tests for hate speech in Singapore's languages (28 Singlish, 26 Mandarin, 21 Malay, 21 Tamil functionalities), used later to benchmark LLMs in SGToxicGuard (EMNLP 2025) (search snippet). — [ACL Anthology 2024.woah-1.24](https://aclanthology.org/2024.woah-1.24.pdf); [arXiv:2509.15260](https://arxiv.org/html/2509.15260)
- Other Singlish and Malay-English leads (search snippets, not verified against full text):
  - Haber et al. (ACL 2023) found that domain adaptation of multilingual encoders improved toxic-comment F1 on Singlish, Malay and Indonesian Reddit. — [ACL Anthology 2023.acl-long.711](https://aclanthology.org/2023.acl-long.711.pdf)
  - A PACLIC 2025 paper found Singlish-pretrained SingBERT gave the best gains on Singlish discourse-particle disambiguation, while GPT-4.1 "varied widely across prompting strategies". — [ACL Anthology 2025.paclic-1.2](https://aclanthology.org/2025.paclic-1.2.pdf)
  - A Bahasa Rojak (Malaysian English-Malay-Chinese) corpus paper pre-trained a code-mixed "Mixed XLM". — [ACL Anthology 2022.coling-1.389](https://aclanthology.org/2022.coling-1.389.pdf)
  - An unreviewed MSc project on Malay-English code-switched sentiment reports macro-F1 0.659 for XLM-R, 0.684 for XLM-R with focal loss, 0.641 for SVM and 0.600 for Claude Sonnet few-shot. — [GitHub JoshuaJThomas/code-switching-nlp](https://github.com/JoshuaJThomas/code-switching-nlp)

### Methodology cards
**Zhang et al. 2023 (arXiv:2305.14235, EMNLP 2023)**
- (a) Design: public, real social-media code-switched datasets: Sentimix Spa-Eng, MixSentiment Malayalam and Tamil (filtered to positive/negative), MixMT 2022 Hinglish (8,060 / 942 / 960 pairs), Gupshup summarisation and LinCE LID. Encoders were fine-tuned on all training data. LLMs got 0-shot (SA, MT, SUM) or 5-shot (LID) prompts, with GPT-3.5 at 1-shot for LID on budget grounds.
- (b) Measurement: F1 for SA and LID, BLEU, ROUGE-L. Scaling regressions were fitted. No CIs or seeds reported in Table 2. No speed measurements.
- (c) Relevance: **Medium-High**. Real code-switched social text with an encoder-vs-LLM comparison, but no Malay, Chinese or Singlish.
- (d) Limitations: the LLMs are 2023-era. mDeBERTa's roughly 45 F1 on 2 datasets suggests a training failure rather than a capability limit, which the paper does not discuss. Romanised Dravidian scripts differ from Singlish.

**LionGuard (arXiv:2407.10995)**
- (a) Design: real Singlish forum text, labelled by LLM consensus (training and evaluation labels are both LLM-derived). Expert labels on 200 texts were used for prompt selection, and 11,997 texts were crowd-validated. 7 custom safety categories, multi-label.
- (b) Measurement: PR-AUC, plus precision and recall at a 0.5 threshold (LionGuard precision 0.63 / recall 0.81 vs Moderation API 0.74 / 0.56). No CIs and no latency figures, though the authors call it "faster and cheaper" than LLM guardrails.
- (c) Relevance: **High**. It is the only quantified Singlish classifier study found: custom labels, informal Singapore text, encoder plus light head vs LLM-based systems.
- (d) Limitations: authored by a government team building its own product. LLM-generated labels mean the benchmark rewards agreement with GPT-3.5, Claude 2 and PaLM 2. Embeddings were frozen (no end-to-end fine-tuning of SingBERT), so SingBERT's poor showing reflects unsupervised CLS features rather than its fine-tuning potential.

### Inferences
- For Singlish courier chat (mostly English with Malay and Hokkien loanwords and some Chinese characters), XLM-R-base, mmBERT-base, or Multilingual-MiniLM/mmBERT-small for speed, are the natural fine-tuning backbones. English-only ModernBERT and DeBERTa-v3 may still work, because Singlish is mostly Latin-script English, but Chinese characters will tokenise poorly. This is inferred and untested for Singlish.
- The roughly 53% human agreement in LionGuard is a warning that Singlish label ambiguity can cap measurable accuracy. Annotation guidelines for "event happened vs requested" will matter as much as model choice.

### Gaps
- I found no code-switched benchmark for English-Malay or English-Chinese classification with XLM-R, mBERT or mDeBERTa numbers, and no Singlish benchmark for intent or event classification, NER, or addresses.
- I found no direct comparison of SingBERT fine-tuned end-to-end vs XLM-R vs an LLM on any Singlish task with human gold labels. The PACLIC 2025 paper might be one, but I could not read it.
- The original GLUECoS and LinCE per-model results tables were not retrieved (arXiv and ACL Anthology blocked).

---

## Q7. Encoder robustness to typos, misspellings and abbreviations

### Takeaway
Fine-tuned BERT-family classifiers are fragile to character-level noise. A single adversarially chosen character edit cut a BERT sentiment model from 90.3% to 45.8% accuracy. Random simulated typos cause "significant" drops on IMDB, SST-2 and STS-B, which the authors trace to WordPiece mishandling out-of-vocabulary tokens. Random, natural-looking noise does less damage than adversarial noise, and one study found classification fairly tolerant even at 40% noisy words. The practical mitigation reported across papers is training on in-domain noisy data. I found no published study on chat-style abbreviations like PO/DO/RTS.

### Cited Findings
- Pruthi et al. ("Combating Adversarial Misspellings with Robust Word Recognition", ACL 2019): one adversarially chosen character attack lowers a fine-tuned BERT sentiment model "from 90.3% to 45.8%". A word-recognition front end recovers much of the loss (search snippet). — [arXiv:1905.11268](https://arxiv.org/abs/1905.11268)
- Kumar et al. (W-NUT 2020): with simulated spelling errors and typos on randomly chosen words, BERT-base's "performance on fundamental NLP tasks like sentiment analysis and textual similarity drops significantly" (IMDB, SST-2, STS-B). The authors attribute this to BERT failing "to properly handle OOV words due to noise" (search snippet). A 2021 extension found the same degradation for RoBERTa, ALBERT, XLNet, BART and T5. — [arXiv:2003.12932](https://arxiv.org/abs/2003.12932); [ACL Anthology 2020.wnut-1.3](https://aclanthology.org/2020.wnut-1.3); [arXiv:2110.03353](https://arxiv.org/abs/2110.03353)
- Sun et al. 2020 (Adv-BERT): BERT shows "unbalanced attention to the typos". Some misspelt words matter a lot and others barely. BERT QA on SQuAD is "more brittle than the BERT-based sentiment recognizer" (search snippet). — [arXiv:2003.04985](https://arxiv.org/abs/2003.04985)
- Moradi & Samwald (EMNLP 2021): BERT, RoBERTa, XLNet and ELMo are all fragile to character- and word-level perturbations. The authors argue perturbed-input evaluation should complement standard benchmarks (search snippet; per-perturbation numbers not retrieved). — [ACL Anthology 2021.emnlp-main.117](https://aclanthology.org/2021.emnlp-main.117)
- 2025 survey on misspellings: reports a study finding that noise affecting up to 40% of words "did not hurt classification accuracy as much as expected", and another finding misspellings more harmful to BERT than word-level noise (search snippet). — [Misspellings in NLP: A survey, arXiv:2501.16836](https://arxiv.org/abs/2501.16836)
- The SetFit blog asserts that SetFit is "significantly more … robust to noise than standard fine-tuning", but no noise experiment appears in the paper's tables (vendor claim). — [HF blog](https://huggingface.co/blog/setfit)
- GLiNER's own paper reports weaker zero-shot results on tweets (TweetNER7 41.4, HarveyNER 22.7) and names noisy, colloquial text as a weakness. — [arXiv:2311.08526](https://arxiv.org/abs/2311.08526)

### Methodology cards
**Pruthi et al. 2019 / Kumar et al. 2020 / Moradi & Samwald 2021 (typo-robustness studies)**
- (a) Design: standard English benchmarks (SST-2, IMDB, STS-B and others). Synthetic noise was either adversarially chosen character edits (Pruthi), random keyboard or spelling typos at set rates (Kumar), or multiple character- and word-level perturbation types (Moradi). Models were fine-tuned on clean data and tested on perturbed data.
- (b) Measurement: accuracy, F1 or Pearson/Spearman vs noise level. No CIs in the snippets I saw. No speed measurement.
- (c) Relevance: **Medium**. They establish the direction and rough size of typo sensitivity. Synthetic typos differ from real Singlish spelling variation ("lor", "liao", "alr", "DP" for DO), which is systematic and learnable from in-domain data.
- (d) Limitations: synthetic noise and clean-trained models overstate the harm compared with training on noisy in-domain data. Mostly 2019-2021 BERT-era models. English-only.

### Inferences
- Because courier messages are consistently noisy, a model fine-tuned on real, noisy labelled messages, including typo variants like DP for DO, should be far more robust than the clean-train/noisy-test setups in these papers. Noise augmentation (random character edits, acronym and slang substitution) during fine-tuning is a cheap hedge. This is inferred, not demonstrated for this domain.
- Zero-shot methods (NLI, GLiNER) cannot learn domain acronyms. PO, DO and RTS must be spelled out in label descriptions or normalised in pre-processing.

### Gaps
- I found no robustness study on real (non-synthetic) chat noise, on domain acronyms or abbreviations, or on Singlish particles and loanwords for encoder classifiers.
- Exact per-noise-level numbers for Kumar et al. and Moradi & Samwald were not retrieved.

---

## How the field measures this

**Common practices**
- **Accuracy metrics.** Classification papers report accuracy plus macro-F1, the latter increasingly as primary for imbalanced data (Bucher & Martini, BTZSC, Laurer). Laurer uses balanced accuracy. Moderation work uses PR-AUC (LionGuard). NER papers use entity-level span F1 (GLiNER, GLiNER2). Calibration (ECE), recall at a fixed false-positive rate, and AUROC for "none" detection are almost never reported for these encoder methods. BTZSC uses AUROC only to measure NLI ability.
- **Uncertainty.** Typically SD over 3-10 seeds or random splits (Bucher & Martini 3 seeds; SetFit 10 splits). Formal significance tests and CIs are rare; BTZSC shows 95% CIs in figures. Test sets can be tiny (N=200 in Bucher & Martini).
- **Data provenance.** Mostly public academic benchmarks with standard labels: GLUE, SST, AG News, CrossNER, MIT, XNLI, MultiCoNER, LinCE, GLUECoS. A growing share of training data and even evaluation labels are LLM-generated: Pile-NER (ChatGPT), GLiNER2 (GPT-4o), Laurer v2.0 (Mixtral), LionGuard (GPT-3.5, Claude 2, PaLM 2 consensus). Contamination is acknowledged ad hoc (T-Few on AG News and SST-5; Flan-T5 on IMDB and AG News).
- **Baselines.** LLM baselines are often copied from other papers (GLiNER's ChatGPT and UniNER numbers) or limited to older models (GPT-3.5, GPT-4, early GPT-4o). Prompting is usually zero-shot with simple templates and little optimisation.
- **Speed.** GPU throughput dominates (ModernBERT on RTX 4090, mDeBERTa on A100), and SetFit's "123x" is FLOPs-based. CPU numbers mostly come from vendors (Intel, HF) on many-core Xeons (24-96 threads) or 2-core slices. Practices vary on warm-up (usually stated), batch size (batch 1 and "best batch"), thread pinning and tokenisation (included in ST docs, unclear elsewhere). Network latency is included only for API LLM baselines (GLiNER2's GPT-4o column), so the speed comparisons are asymmetric.

**Gaps relative to this use case (custom multi-label events plus location spans in Singlish courier chat, on a 4-core CPU)**
1. **No benchmark combines classification and span extraction with multiple events per message.** GLiNER2's hierarchical extraction is explicitly unevaluated. Event-level metrics (exact match of the {type, location} tuple set per message, partial location-span overlap) are not standard in this literature and would have to be defined.
2. **No factuality or modality evaluation** (reported event vs request or plan) for encoders. The nearest proxy is AmazonCF counterfactual detection in SetFit (N=8: SetFit 40.3 vs 9.2 for RoBERTa fine-tuning).
3. **No Singlish or code-switched evaluation for zero-shot NLI or GLiNER.** Code-switched benchmarks (LinCE, GLUECoS, Zhang et al.) cover Hindi-, Spanish-, Nepali- and Dravidian-English only. Singlish evidence (LionGuard, SGHateCheck) is limited to safety and toxicity, with LLM-generated or functional-test labels.
4. **Few hardware-matched CPU numbers.** Almost nothing has been measured on a 4-core commodity CPU, and nothing on ModernBERT, mmBERT, DeBERTa-v3, XLM-R or GLiNER on CPU with stated hardware. Results needed: p50/p95 latency at batch 1, throughput at batch 16-64, thread count, ONNX/INT8 variants, and tokenisation included.
5. **Calibration and abstention** ("none" class, low-confidence routing to an LLM or a human) are unmeasured for these methods, yet they matter for a cascade design where an encoder handles easy messages and escalates hard ones.
6. **Label quality.** LionGuard's 52.9% full human agreement on Singlish safety labels shows the ceiling problem. Published comparisons rarely report inter-annotator agreement on the evaluation set, so a custom benchmark should report IAA (e.g. Cohen's or Krippendorff's alpha) alongside model F1.
7. **Learning-curve reporting** at 8, 16, 32, 64, 200 and 500 labelled examples per class (as in SetFit and Bucher & Martini) is the right design for the user's question of how much labelling is needed. Few studies run it on multi-label or extraction tasks.
