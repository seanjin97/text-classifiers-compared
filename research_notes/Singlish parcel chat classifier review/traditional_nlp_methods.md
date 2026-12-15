# Traditional (pre-transformer) text analysis methods for short, noisy text: accuracy, speed and cost

Scope: rules, regex, lexicons, spaCy rule matchers and pipelines, CRF and BiLSTM-CRF taggers, TF-IDF with LR/SVM, and fastText, compared with fine-tuned BERT-family models and zero/few-shot LLMs. The target use case is custom multi-label event tagging (PICKED_UP, DROPPED_OFF, NOT_PICKED_UP_NO_SHOW, MISSING_NOT_FOUND, RETURNED_CANCELLED, none) plus extraction of location spans from short Singlish/code-switched courier chat. Only reports of events that happened count, not requests or plans.

Access note (relevant to how much weight the numbers can bear): this session's network blocked direct fetches of arxiv.org, spacy.io and huggingface.co. The figures below come from (i) README/docs files fetched from raw.githubusercontent.com (TweetEval, libpostal, FlashText, NLP-progress, spaCy docs source) and (ii) web-search result extracts of the papers. Figures marked "(search extract)" were not read in the full paper and should be checked before they go into a final report. Dates are given for every source. Results from before 2020 are flagged **[pre-2020]**.

---

## Q1. Head-to-head studies (2022–2026): TF-IDF+LR/SVM and fastText vs fine-tuned BERT-family vs zero/few-shot LLMs on short text. How big is the gap, and how does it change with training-set size?

### Takeaway
On short, noisy text with standard labels, fine-tuned transformers beat TF-IDF/SVM and fastText by about 5–15 macro points. TweetEval shows this: fastText 58.1 and SVM 53.5 vs RoBERTa-base 61.3 and BERTweet 67.9. Zero-shot LLMs usually lose to fine-tuned small encoders once a few hundred labelled examples exist. The exceptions are sentiment and irony, and settings where the label schema changes per deployment. On multi-corpus averages, linear models trail fine-tuned transformers by only about 0.5–3 macro-F1 points on single-label tasks, at a tiny fraction of the compute. The gap widens (about 4–7 points) on multi-label, many-class problems, and our multi-event messages are that kind of problem.

### Cited Findings

**Noisy short text: tweets (TweetEval, standard benchmark labels)**
- TweetEval test-set leaderboard (overall "ALL" score): BERTweet 67.9, TimeLMs-2021 66.2, RoBERTa-Retrained 65.2, RoBERTa-Twitter 61.4, RoBERTa-Base 61.3, **FastText 58.1**, LSTM 56.5, **SVM 53.5** — [TweetEval GitHub README](https://github.com/cardiffnlp/tweeteval)
- Per task, FastText / SVM vs RoBERTa-Base vs BERTweet: Emotion 65.2 / 64.7 vs 76.1 vs 79.3; Hate 50.6 / 36.7 vs 46.6 vs 56.4; Irony 63.1 / 61.7 vs 59.7 vs 82.1; Offensive 73.4 / 52.3 vs 79.5 vs 79.5; Sentiment 62.9 / 62.9 vs 71.3 vs 73.4; Stance 65.4 / 67.3 vs 68.0 vs 71.2; Emoji 25.8 / 29.3 vs 30.9 vs 33.4. FastText beats RoBERTa-Base on Hate and Irony, and SVM roughly ties it on Stance — [TweetEval GitHub README](https://github.com/cardiffnlp/tweeteval)
- Zero-shot ChatGPT across 25 mostly subjective tasks, including TweetEval sentiment and stance: average 56.51 vs state of the art (SOTA) 73.71, an absolute gap of 17.21 points (26.29% relative loss, SD 25.50). The loss is larger on pragmatic and emotional tasks: GoEmotions 25.55 vs 52.75 macro-F1 — [Kocoń et al., Information Fusion 2023 / arXiv 2302.10724](https://arxiv.org/abs/2302.10724) (search extract)
- In a 2023–24 computational-social-science (CSS) study, zero-shot LLMs (GPT, LLaMA-OA) beat a TF-IDF logistic regression, but fine-tuned BERT-large still beat both LLMs on 4 of 6 tasks — [Mu et al., LREC-COLING 2024](https://aclanthology.org/2024.lrec-main.1055.pdf) (search extract)
- Zero-shot results from 13 LLMs on 24–25 CSS tasks "rarely exceed" carefully tuned supervised RoBERTa-large baselines — [Ziems et al., Computational Linguistics 50(1), 2024](https://aclanthology.org/2024.cl-1.8/) (search extract)
- Across 16 classification datasets (binary, multiclass, multilabel), fine-tuned smaller masked LMs (RoBERTa) beat zero/few-shot in-context learning with larger LLMs. The one exception was irony, where zero-shot GPT-3.5-Turbo beat fine-tuning. The authors say fine-tuned masked LMs suit tasks with more labels, multiclass and multilabel — [Edwards & Camacho-Collados, LREC-COLING 2024 / arXiv 2403.17661](https://arxiv.org/abs/2403.17661); [co-author blog](https://josecamachocollados.medium.com/are-llms-and-in-context-learning-enough-for-nlp-b05221144bd8) (search extract)
- Fine-tuned RoBERTa/DeBERTa/ELECTRA/XLNet "consistently and significantly" beat zero-shot GPT-3.5, GPT-4 (gpt-4-1106-preview), Claude 3 Opus and BART — [Bucher & Martini, arXiv 2406.08660, June 2024](https://arxiv.org/abs/2406.08660). Examples: NYT economy sentiment macro-F1 RoBERTa-Large 0.90, RoBERTa-Base 0.86, GPT-4 0.84 — [project README](https://github.com/mnbucher/text-cls-llms). Kavanaugh-nomination tweets: DeBERTa accuracy 0.94 vs GPT-4 0.58 and Claude Opus 0.61. This last figure is reported second-hand by a blog cited in search results and was not verified in the paper.
- Crisis tweets: on CrisisBench, transformer models beat CNN and fastText (weighted F1), with best weighted F1 of 0.883 (informativeness) and 0.872 (humanitarian) — [Alam et al., CrisisBench, arXiv 2004.06774](https://arxiv.org/abs/2004.06774) (search extract). Zero-shot instruction-tuned LLMs on CrisisBench scored "broadly low" F1, which the authors partly blame on label inconsistencies in CrisisBench — [arXiv 2410.00182, Sep 2024](https://arxiv.org/abs/2410.00182) (search extract)

**Multi-corpus comparisons of linear models vs transformers (mostly longer texts)**
- 3,725 training runs of 8 classifiers on 8 corpora. Fine-tuned transformers had the highest peak macro-F1 on all 8, but led the best linear configuration (LR / linear SVM / naive Bayes) by a mean of only **3.2 macro-F1** and the best static-embedding network by 6.7. On the 4 single-label corpora, a linear model within **0.5–2.7 points** of the best transformer needed **<0.5%** of its classifier-fitting time. On the 4 multi-label, many-class corpora, the transformer lead was **3.7–7.0 points** with no linear substitute. A typical transformer run trained **75×** longer than a linear run. Larger decoder models (Llama-3.2-1B, DeepSeek-R1-Distill-Qwen-1.5B) cost about 5× more to fine-tune than base encoders for no consistent gain. Only fitting cost was measured, not deployment cost — [Worth, "The Cost of Accuracy in Text Classification", Int. J. Intelligence Science 2026 (SCIRP)](https://globalresearchspace.com/space?star=W7240073194); [code repo](https://github.com/pworth1971/layer-cake); [summary blog](https://athenasecuritygroup.ai/the-cost-of-accuracy-text-classification/) (search extract). Note: a SCIRP reference listing attaches this abstract to the Bucher & Martini entry ([SCIRP](https://www.scirp.org/reference/referencespapers?referenceid=4382595)). The 3,725-run study belongs to Worth, not to Bucher & Martini.
- A bag-of-words WideMLP beats graph models (TextGCN, HeteGCN) and is 10–20× faster than BERT in training and inference. Fine-tuned BERT/DistilBERT still beat it: 20NG 87.21% (BERT) vs 83.31% (WideMLP), with the largest BERT margin on the short-text MR sentiment set — [Galke & Scherp, ACL 2022](https://aclanthology.org/2022.acl-long.279/); [summary](https://lacuna.tiptreesystems.com/work/bag-of-words-vs-graph-vs-sequence-in-text-classification-questioning-the/wrk_9051093b116190875fea664af826752d) (search extract)
- Opinion paper: a one-vs-rest linear SVM on TF-IDF is competitive with BERT-based models on many datasets, beats them on LexGLUE SCOTUS, and is far more efficient and smaller — [Lin et al., ACL 2023 short](https://aclanthology.org/2023.acl-short.160/) (search extract)
- 32 datasets across 8 languages. Zero-shot prompting works well for sentiment but lags elsewhere. Plain logistic regression gave the best average sentiment performance across languages on real data. Few-shot fine-tuning gave >5% gains over zero-shot GPT-4 on TAXI1500 and SCENARIO, with similar results on INTENT — [Vajjala & Shimangaud, arXiv 2502.11830, Feb 2025](https://arxiv.org/abs/2502.11830); [OpenReview version](https://openreview.net/pdf?id=B0GffTzr1y) (search extract)

**Intents / customer messages (custom label sets)**
- Banking77 (77 intents, real customer queries): GPT-4 1-shot 80.4 micro-F1 ($620 API cost) and 3-shot 83.1 ($740). GPT-4 with retrieval of 20 similar examples (RAG) reached 87.7 ($270). SetFit (MPNet-v2) scored 57.4 at 1-shot and **91.2 at 20-shot**. The authors' fine-tuned approach beat GPT-4 by 1.5 points at about $700 less on a test set of roughly 3k examples. GPT-4 with representative examples scored 83.1 vs 74.2 with random ones — [Loukas et al., ACM ICAIF 2023 / arXiv 2311.06102](https://arxiv.org/abs/2311.06102); [ACM HTML](https://dl.acm.org/doi/fullHtml/10.1145/3604237.3626891) (search extract; figures differ slightly between versions)
- Intent detection with TF-IDF+LR, sentence-embedding kNN, fine-tuned RoBERTa and zero-shot Claude Haiku: on ATIS (893 test items) fine-tuned 95.9% vs zero-shot LLM 84.1% (p<0.001). On CLINC150 (5,500 test items) they are statistically tied (89.1 vs …; second figure truncated). The fine-tuned model is about 10^3× cheaper and faster. A classifier trained on one app's intents scores 0% on a new app's intents, while a schema-prompted LLM serves both at ~94% with no retraining. The LLM earns its place when the intent space is dynamic or label-scarce, when out-of-scope detection is critical, or when ASR noise is heavy — [arXiv 2608.20371, 2026](https://arxiv.org/abs/2608.20371) (search extract; TF-IDF+LR row not retrieved)
- Industry (Amazon) study of 7 LLMs with adaptive in-context learning and chain-of-thought vs SetFit. A hybrid that routes to the LLM only when SetFit is uncertain (Monte-Carlo-style uncertainty) gets within 2% of native LLM accuracy with 50% less latency. LLM out-of-scope detection depends strongly on the scope of the intent labels — [Arora, Jain & Merugu, EMNLP 2024 Industry](https://aclanthology.org/2024.emnlp-industry.114/) (search extract)
- Churn intent in chatbot messages (English, public corpus): the 6 best "typed decision models" reach F1 0.93–0.95, matching the best prompted LLM with similar calibration. They decide 96–100% of messages automatically at 95% accuracy, in 0.26–0.60 s per decision, at ≤1/14 of the best LLM's cost. Two classifiers trained on labelled messages were also compared; their numbers were not retrieved — [Weisser & Lukassen, arXiv 2611.35810, Nov 2026, preprint](https://arxiv.org/abs/2611.35810) (search extract)
- Intent benchmark across commercial services and pretrained LMs (2020): on CLINC150, Rasa scored 68.3, BERT-base 87.6 and BERT-large 89.5. Training times were 13.93 min for Rasa DIET, 71.08 min for BERT-base and 270 min for BERT-large (GPU) — [Qi et al., arXiv 2012.03929, Dec 2020](https://arxiv.org/abs/2012.03929) (search extract; Rasa's low score may reflect the paper's limited-data "practice-driven" setup). Rasa's docs describe its LogisticRegressionClassifier as a fast-training lightweight benchmark that DIET usually beats — [Rasa docs](https://legacy-docs-oss.rasa.com/docs/rasa/next/components/)

**Training-set size effects**
- RoBERTa-Large trained on 50/100/200/500/1,000 examples (fixed test set N=200): performance rises quickly and then plateaus. It beats zero-shot BART on all datasets once N>200 — [Bucher & Martini, arXiv 2406.08660 v2](https://arxiv.org/html/2406.08660v2) (search extract)
- Banking77: GPT-4 few-shot (83.1 at 3-shot) beats SetFit at 1-shot (57.4), but SetFit at 20-shot (91.2) beats GPT-4. The crossover is roughly in the tens of examples per class — [Loukas et al., 2023](https://arxiv.org/abs/2311.06102) (search extract)
- Penalised (ridge) logistic regression on 4,096-d embeddings from a quantised Llama-2-7B often matches or beats GPT-4 on 17 sentence-classification tasks with only dozens of labelled examples ("tens-of-shot") — [Buckmann & Hill, Bank of England Staff WP 1127, 2025](https://www.bankofengland.co.uk/-/media/boe/files/working-paper/2025/improving-text-classification-logistic-regression-llms-tens-of-shot-classifiers.pdf); [arXiv 2408.03414](https://arxiv.org/abs/2408.03414) (search extract)
- Email spam (4 public datasets, full and few-shot training sizes): fine-tuned Flan-T5 ("Spam-T5") beat classical baselines (naive Bayes, LightGBM and others) in most scenarios, especially with few training samples — [Labonne & Moran, arXiv 2304.01238, 2023](https://arxiv.org/abs/2304.01238) (search extract; per-model numbers not retrieved)
- Practitioner anecdote: TF-IDF+LR came within a couple of points of BERT on news-topic classification and ran in milliseconds — [Barking Iguana blog](https://barkingiguana.com/writing/the-boring-baseline-that-wins/) (informal; anecdotal)

### Methodology cards

**TweetEval leaderboard (Barbieri et al., Findings of EMNLP 2020; leaderboard README updated later)**
- (a) Design: real tweets from 7 SemEval-derived tasks (emoji, emotion, hate, irony, offensive, sentiment, stance), with standard benchmark labels and fixed train/val/test splits. Stance has 5 topic subsets. Baselines (SVM, FastText, LSTM) are trained per task, and transformers are fine-tuned per task. Split sizes are not stated in the README.
- (b) Measurement: the README does not name per-task metrics and points to the paper. Single test-set scores, with no CIs in the README. No speed reported.
- (c) Relevance: **Medium-High.** The text is short and noisy and the comparison is like-for-like, but it is English, uses standard labels, and is single-label document classification with no span extraction.
- (d) Limitations: the authors maintain the leaderboard. Baseline tuning effort is unknown. Twitter pretraining (BERTweet, TimeLMs) gives the transformers an in-domain advantage that has no Singlish counterpart.
- Source: [TweetEval GitHub](https://github.com/cardiffnlp/tweeteval)

**Kocoń et al. "ChatGPT: Jack of all trades, master of none" (Information Fusion 99, June 2023)**
- (a) Design: 25 public tasks, mostly subjective (sentiment, emotion, offensiveness, stance, WSD, etc.), standard labels, zero-shot and few-shot ChatGPT prompting. The comparison is against reported SOTA, mostly fine-tuned models, and some SOTA values come from the authors' own models. 38k+ responses (48k+ prompts in a later version).
- (b) Measurement: per-task metric (often macro-F1), with absolute and relative loss and the SD across tasks. No significance tests were retrieved.
- (c) Relevance: **Medium.** It includes noisy tweet tasks, but early ChatGPT (2023) is now outdated.
- (d) Limitations: an early ChatGPT version, possible contamination, SOTA values drawn from heterogeneous sources, and figures that differ between versions.
- Source: [arXiv 2302.10724](https://arxiv.org/abs/2302.10724)

**Bucher & Martini, "Fine-tuned 'small' LLMs (still) significantly outperform zero-shot generative AI models" (arXiv, June 2024)**
- (a) Design: several task-specific corpora (sentiment, e.g. NYT economy; stance, e.g. Kavanaugh tweets; emotion; and others), with custom/task-specific labels. Fine-tuned RoBERTa-Base/Large, DeBERTa-v3, ELECTRA-Large and XLNet are compared with zero-shot GPT-3.5, GPT-4 (1106-preview), Claude 3 Opus and BART. The training-size ablation uses 50–1,000 training examples against a fixed test set of N=200.
- (b) Measurement: accuracy, precision, recall and macro-F1 (unweighted mean over classes). The title claims "significant" differences, but whether significance tests were run was not verified. No speed or cost measured.
- (c) Relevance: **Medium-High.** It uses custom labels and includes some tweets, and the learning curve is directly useful. However, it tests zero-shot only, not few-shot or RAG, and has no extraction task.
- (d) Limitations: small test sets (N=200 in the ablation), the LLMs got no few-shot examples, and the prompts may be suboptimal.
- Sources: [arXiv](https://arxiv.org/abs/2406.08660); [UZH PDF](https://www.ipz.uzh.ch/whp/wordpress/wp-content/uploads/2024/08/BucherMartini_2024_LLMs.pdf); [code](https://github.com/mnbucher/text-cls-llms)

**Worth, "The Cost of Accuracy in Text Classification" (IJIS 2026; reanalysis of the "Layer Cake" benchmark, 2025)**
- (a) Design: 3,725 runs, 8 classifiers in 3 families (linear: LR, linear SVM, NB; static-embedding CNN/LSTM/attention; 7 fine-tuned transformers from DistilBERT to Llama-3.2-1B) on 8 single- and multi-label corpora (topic-style). Standard labels.
- (b) Measurement: peak macro-F1 and classifier-fitting wall time. Deployment and inference cost were not measured. Whether CIs were reported was not verified.
- (c) Relevance: **Medium.** It is the best quantification of the linear-vs-transformer gap with a multi-label breakdown, but the corpora are not short noisy chat.
- (d) Limitations: single author, a lower-tier venue (SCIRP), publication status unclear (the repo says "in preparation"), and only training cost was measured.
- Sources: [GlobalResearchSpace listing](https://globalresearchspace.com/space?star=W7240073194); [repo](https://github.com/pworth1971/layer-cake)

**Loukas et al., "Making LLMs worth every penny" (ACM ICAIF 2023)**
- (a) Design: Banking77, with real customer queries, 77 fine-grained intents (custom, domain-specific) and a test set of about 3k. Few-shot regimes of 1–20 examples per class. Compares SetFit (contrastive sentence-transformer fine-tuning), GPT-3.5/GPT-4 in-context learning with random vs representative examples, and retrieval-augmented prompting.
- (b) Measurement: micro-F1 (and macro-F1 for some rows), plus total API dollar cost for the test set at 2023 prices. No significance tests were retrieved. No latency.
- (c) Relevance: **High.** It covers short customer messages, a custom fine-grained label set, few-shot regimes and explicit cost.
- (d) Limitations: the authors come from a conversational-AI vendor (Helvia.ai), the 2023 GPT-4 prices are obsolete, the task is single-label, and the text is clean English.
- Sources: [arXiv](https://arxiv.org/abs/2311.06102); [vendor page](https://helvia.ai/labs/making-llms-worth-every-penny-resource-limited-text-classification-in-banking/)

**"When do LLMs replace fine-tuned NLU?" (arXiv 2608.20371, 2026)**
- (a) Design: ATIS (893 test) and CLINC150 (5,500 test), standard intent labels, plus a cross-application dynamic-schema test. Systems: TF-IDF+LR, sentence-embedding kNN, fine-tuned RoBERTa, and zero-shot schema-prompted Claude Haiku.
- (b) Measurement: accuracy with bootstrap 95% CIs and paired significance tests, latency and cost. The hardware and the p50/p95 latency figures were not retrieved reliably: one extract gives an LLM median of ~981 ms and p95 of ~1,787 ms against a 500 ms target, but a second extract could not find these.
- (c) Relevance: **High.** It is one of the few studies that pairs CIs with latency and cost, and it directly addresses the stable-vs-dynamic schema trade-off.
- (d) Limitations: a preprint, a single LLM family, clean benchmark utterances (not code-switched), and the arXiv ID and submission date do not match.
- Source: [arXiv 2608.20371](https://arxiv.org/abs/2608.20371)

**Edwards & Camacho-Collados (LREC-COLING 2024)**
- (a) Design: 16 public classification datasets (binary, multiclass, multilabel), standard labels. Fine-tuned RoBERTa/T5 vs zero-shot and few-shot ICL with LLMs (GPT-3.5 and others).
- (b) Measurement: per-dataset F1/accuracy. CIs not verified.
- (c) Relevance: **Medium.** It includes a multilabel breakdown, but not chat-like text.
- (d) Limitations: 2023-era LLMs and ICL with a limited number of examples.
- Source: [arXiv 2403.17661](https://arxiv.org/abs/2403.17661)

**Vajjala & Shimangaud (arXiv, Feb 2025)**
- (a) Design: 32 datasets in 8 languages (sentiment, topic, intent/scenario, TAXI1500). Compares zero-shot LLMs (including GPT-4), few-shot fine-tuning, synthetic-data training and logistic regression.
- (b) Measurement: F1/accuracy per dataset. Metric details were not retrieved.
- (c) Relevance: **Medium.** Its multilingual scope is the closest to code-switching among the large comparisons, but none of the datasets is Singlish.
- (d) Limitations: draft and arXiv versions differ, and the numbers were retrieved only via search.
- Source: [arXiv 2502.11830](https://arxiv.org/abs/2502.11830)

**Buckmann & Hill, Bank of England SWP 1127 (2025)**
- (a) Design: 17 sentence-classification tasks. Ridge-penalised LR on final-layer embeddings of a quantised Llama-2-7B, trained on dozens of examples, compared with GPT-4.
- (b) Measurement: accuracy/F1 by task. They check robustness to model size and quantisation.
- (c) Relevance: **Medium-High.** It shows a "classical head on LLM features" hybrid in the low-label regime that we will likely be in.
- (d) Limitations: a working paper, not peer reviewed, and a small model on clean text.
- Source: [BoE PDF](https://www.bankofengland.co.uk/-/media/boe/files/working-paper/2025/improving-text-classification-logistic-regression-llms-tens-of-shot-classifiers.pdf)

### Inferences
- On standard-label noisy short text, expect TF-IDF/fastText to sit **about 3–10 macro-F1 points below a fine-tuned encoder** (TweetEval: fastText 58.1 vs RoBERTa-base 61.3, and vs domain-pretrained BERTweet 67.9). Our task has custom labels, several events per message and span extraction, which sits in Worth's "multi-label" regime, so a larger gap (≥4–7 points) is plausible for the event-tagging part.
- Learning curves suggest a three-zone picture. Below about 10–20 labelled examples per class, few-shot LLMs win. From a few hundred to about 1–2k labelled messages, fine-tuned encoders (SetFit, RoBERTa) overtake zero/few-shot LLMs (Bucher & Martini N>200; Banking77 at 20 per class). Classical linear models close to within a few points only when data is plentiful and the classes are lexically separable. Courier event types are driven by acronyms (PO/DO/RTS), so lexical separability may be unusually high. That favours lexicon or TF-IDF features for event type, but not for the report-vs-request distinction (see Q4).
- The schema-stability result (0% for a classifier on a new app's intents vs ~94% for a prompted LLM) matters if the event taxonomy is expected to change. With the fixed six-label taxonomy given here, it favours trained models.

### Gaps
- I found no published head-to-head of TF-IDF/fastText vs BERT vs LLMs on **Singlish or Southeast-Asian code-switched chat** for custom event labels. The closest resources are a translated Singlish SMS dataset intended for language identification and translation ([MDPI Data, 2025/26](https://www.mdpi.com/2306-5729/11/9/235)) and general code-switching benchmarks for Hindi–English and Spanish–English, which report code-switched NLP as "far from solved" ([GLUECoS, ACL 2020](https://aclanthology.org/2020.acl-main.329.pdf); [LinCE, 2020](https://arxiv.org/abs/2005.04322)).
- Exact per-dataset tables for Bucher & Martini, Edwards & Camacho-Collados, Ziems et al. and 2608.20371 could not be read because arxiv.org was blocked. The numbers above are from search extracts.
- No study found measured multi-event-per-message tagging combined with span extraction as a joint metric.

---

## Q2. Published CPU throughput and latency figures for fastText, linear models, spaCy pipelines, CRF taggers and regex engines (with hardware)

### Takeaway
The figures span orders of magnitude. Regex and automaton engines handle hundreds of MB/s to GB/s. fastText and linear models handle thousands to tens of thousands of short texts per second per CPU thread. spaCy's non-transformer pipelines process about 10k words/s on CPU, and its transformer pipeline about 0.7k words/s on CPU (3.8k on GPU). Transformer encoders at batch size 1 on CPU run in tens of milliseconds per item. Hosted LLM calls take about 1 s median per request. Many published figures omit hardware, batch size or concurrency, so treat them as order-of-magnitude evidence.

### Cited Findings
- **fastText [pre-2020]:** "train fastText on more than one billion words in less than ten minutes using a standard multicore CPU, and classify half a million sentences among 312K classes in less than a minute." Training used 20 threads; test time was single-thread. On YFCC100M tag prediction (312K tags), the h=200 bigram model took 13m38s to train and 1m37s to test, with P@1 of 45.1 (v1) or 46.1 (later version). The "<10 min" claim refers to the text corpus, not YFCC100M — [Joulin et al., EACL 2017 / arXiv 1607.01759](https://aclanthology.org/E17-2068.pdf) (search extract)
- **fastText accuracy [pre-2020]:** h=10 scores AG News 91.5, Yelp polarity 93.8 and Yelp full 60.4. With bigrams it scores 92.5, 95.7 and 63.9. An independent replication found all 16 results within 0.4 points — [Joulin et al.](https://aclanthology.org/E17-2068.pdf); [replication repo](https://github.com/Calvin-Kong-7160/COMP8240_FastText_Replication) (search extract)
- **spaCy (official docs; hardware, batch size and version not stated; the docs note the benchmarks are due for an update):** end-to-end processing of 10,000 Reddit comments, in words per second, CPU / GPU: en_core_web_lg 10,014 / 14,954; en_core_web_trf 684 / 3,768; Stanza (en_ewt) 878 / 2,180; Flair (pos-fast + ner-fast) 323 / 1,184; UDPipe 1,101 / n/a — [spaCy Facts & Figures](https://spacy.io/usage/facts-figures) (read from [docs source on GitHub](https://github.com/explosion/spaCy/blob/master/website/docs/usage/facts-figures.mdx))
- **Transformer encoders on CPU [pre-2020]:** a full pass of GLUE STS-B on CPU at batch size 1 took 895 s for ELMo (180M params), 668 s for BERT-base (110M) and 410 s for DistilBERT (66M), so DistilBERT is about 1.6× faster than BERT-base — [Sanh et al., DistilBERT, arXiv 1910.01108](https://arxiv.org/abs/1910.01108) (search extract; the CPU model was not retrieved)
- **Bag-of-words MLP vs BERT:** WideMLP variants are 10–20× faster than BERT in training and inference (hardware not retrieved) — [Galke & Scherp, ACL 2022](https://aclanthology.org/2022.acl-long.279/) (search extract)
- **LLM API latency:** in one 2026 intent-detection study, the LLM's median latency was ~981 ms and p95 ~1,787 ms, above a 500 ms conversational target, while on-device classifiers respond in milliseconds at near-zero marginal cost — [arXiv 2608.20371](https://arxiv.org/abs/2608.20371) (search extract; see the caveat in the methodology card). A clinical-text cost model assumed ~850 ms per LLM call vs 12 ms for BERT, and its logistic-regression deferral layer added <1 ms per sample — [L2D-Clinical, arXiv 2604.13285](https://arxiv.org/abs/2604.13285) (search extract). Churn-intent "typed decision models" took 0.26–0.60 s per decision — [arXiv 2611.35810](https://arxiv.org/abs/2611.35810) (search extract)
- **Bulk throughput, fastText vs LLM classifier:** fastText filtering of 15T tokens took about 1,000 CPU-hours, against roughly 6,000 H100 GPU-hours for an LLM classifier — [Ultra-FineWeb, arXiv 2505.05427](https://arxiv.org/abs/2505.05427) (search extract)
- **CRF taggers [pre-2020, self-reported]:** CRFsuite 0.12 L-BFGS trained about 1.6× faster than Wapiti 1.1.3 and about 11.4× faster than CRF++ 0.54. Iteration counting differs between tools — [CRFsuite benchmark page](https://www.chokkan.org/software/crfsuite/benchmark.html) (search extract). In GROBID's production models, Wapiti decoded about 2× faster than CRF++ with similar accuracy — [GROBID docs](https://grobid.readthedocs.io/en/latest/Recompiling-and-integrating-CRF-libraries/). An independent comparison for character information extraction found CRFsuite fastest to train, ahead of Wapiti, CRF++ and MALLET, and most accurate (~95.9%) — [Atlantis Press paper](https://www.atlantis-press.com/article/25864426.pdf) (search extract)
- **libpostal (CRF address parser; vendor/maintainer README):** 10–30k addresses per second on a single thread/process (a general library claim, not parser-specific) and >1M tokens/s for tokenisation. The default model is ~1.8 GB on disk (Senzing model ~2.2 GB) — [libpostal README](https://github.com/openvenues/libpostal)
- **Regex engines (peer-reviewed, rebar benchmark suite, AMD Threadripper, Ubuntu 22.04 Docker):** geometric-mean slowdown relative to the fastest engine is about 2.76× for Hyperscan and about 12.3× for RE2. Hyperscan throughput falls from **5.4 GB/s to 104.6 MB/s** as match density grows. Python's `regex` module shows a slowdown of ~66× on one benchmark set (indicative only, since the table was hard to parse) — [RE#, Proc. ACM PL 2025 / arXiv 2407.20479](https://dl.acm.org/doi/10.1145/3704837) (search extract)
- **Regex in Go:** RE2 and Hyperscan bindings were about 30–40× faster than Go's standard regexp, with RE2 1.12–1.4× faster than Hyperscan depending on file size — [go-regex-benchmark](https://github.com/RadhiFadlillah/go-regex-benchmark) (community benchmark)
- **Keyword lexicons [pre-2020, author claim]:** FlashText uses an Aho-Corasick/trie algorithm. The author's blog headline says a regex keyword-replacement job took 5 days and FlashText did it in 15 minutes. The README gives no hardware or keyword counts — [FlashText README](https://github.com/vi3k6i5/flashtext); paper arXiv 1711.00046
- **Fuzzy matching / spelling correction (maintainer claims):** SymSpell takes 0.033 ms per word at edit distance 2 and 0.180 ms per word at edit distance 3, single core on a 2012 MacBook Pro with a 29,157-word dictionary. The maintainer claims it is 1,870× faster than a BK-tree and about 1 million× faster than Norvig's corrector — [SymSpell README](https://github.com/wolfgarbe/SymSpell). RapidFuzz publishes ops/s charts only as images (numbers not retrievable) — [RapidFuzz](https://github.com/rapidfuzz/RapidFuzz)
- **Training cost:** a typical fine-tuned transformer run trains 75× longer than a typical linear run — [Worth 2026](https://globalresearchspace.com/space?star=W7240073194) (search extract). On GPU, Rasa DIET trained in 13.93 min vs 71.08 min for BERT-base and 270 min for BERT-large (CLINC150) — [Qi et al. 2020](https://arxiv.org/abs/2012.03929) (search extract)

### Methodology cards

**spaCy Facts & Figures speed table (Explosion, vendor docs; date not stated, flagged by the docs themselves as needing an update)**
- (a) Design: 10,000 raw Reddit comments, run through each library's full pipeline (tagging, parsing, NER where present).
- (b) Measurement: words per second on CPU and GPU. Hardware, batch size, thread count and warm-up are not stated.
- (c) Relevance: **Medium.** The input is noisy UGT text, but the measure is full-pipeline WPS, not a lean text classifier.
- (d) Limitations: vendor-authored, hardware unstated, possibly stale model versions.
- Source: [spaCy docs](https://spacy.io/usage/facts-figures)

**fastText "Bag of Tricks" (Joulin et al., EACL 2017) [pre-2020]**
- (a) Design: 8 standard sentiment/topic datasets (AG, Yelp, etc.) plus YFCC100M tag prediction with 312K tags.
- (b) Measurement: accuracy and P@1. Wall-clock training on 20 threads and single-thread test time. CPU model not retrieved.
- (c) Relevance: **Medium.** It shows the speed ceiling for linear models with n-gram features, but the documents are longer and cleaner than chat.
- (d) Limitations: written by the tool's authors (Facebook) and old hardware. Accuracy differs between arXiv versions.
- Source: [ACL Anthology](https://aclanthology.org/E17-2068.pdf)

**RE# / rebar regex benchmark (Proc. ACM PL, 2025)**
- (a) Design: a standard regex benchmark suite (rebar) run across engines.
- (b) Measurement: throughput and geometric-mean slowdown on an AMD Threadripper under Docker.
- (c) Relevance: **Low-Medium.** Regex will never be the bottleneck for chat messages under 200 characters. The result matters only for bulk backfills.
- (d) Limitations: the authors present a competing engine (RE#), and results depend on match density.
- Source: [ACM DL](https://dl.acm.org/doi/10.1145/3704837)

### Inferences
- Unit conversion, assuming a typical courier message of about 10–15 tokens: spaCy lg's ~10k WPS means about 700–1,000 messages/s per process on CPU (full pipeline). spaCy trf's ~684 WPS on CPU means about 45–70 messages/s. fastText's ">500k sentences in <1 min, single thread" means at least 8k sentences/s per thread even with a 312K-label output layer, so far more with 6 labels. A hosted LLM at ~1 s median is about 1 message/s per concurrent request. These are back-of-envelope conversions, not measured figures.
- For our volume, which is presumably thousands to low millions of messages per day, every classical option fits on one commodity CPU core. Latency, not throughput, separates them from LLM APIs (sub-millisecond to a few ms, vs ~1 s with a ~1.8 s p95).

### Gaps
- No peer-reviewed, recent (2023–2026) benchmark gives per-message CPU latency at batch size 1 for TF-IDF+LR, fastText, spaCy sm/md/lg/trf and a small encoder (e.g. DistilBERT/MiniLM) on the **same hardware**. Published numbers mix hardware, batch sizes and units (WPS, wall-clock per dataset, ms/word). This is a strong candidate for the user's own benchmark.
- en_core_web_sm/md CPU speeds and PhraseMatcher/Matcher throughput were not found in retrievable docs. spacy.io was blocked, and the GitHub docs page only lists lg and trf.
- No independent tagging-speed (tokens/s) figure for CRFsuite or sklearn-crfsuite on modern CPUs was found.

---

## Q3. Rule- and lexicon-based approaches on noisy user-generated text: lexical normalisation (W-NUT), robustness to typos and abbreviations, fuzzy matching

### Takeaway
Lexical normalisation of tweets reached about 84–86 F1 with feature-engineered candidate generation and ranking: random forest at W-NUT 2015 and the MoNoise system in 2017. Multilingual normalisation is now dominated by byte-level seq2seq (ByT5), which reduces errors by 67% vs leaving tokens as-is, 13 points ahead of the next system. A simple most-frequent-replacement lookup is a strong baseline. Pretrained transformers also degrade sharply under misspellings (>30% drops reported) and fail simple negation tests. Neither family is robust to noise without targeted data or normalisation.

### Cited Findings
- **W-NUT 2015 shared task [pre-2020]:** Twitter lexical normalisation (10 participants) and NER (8 participants). LexNorm2015 allows 1-to-N and N-to-1 replacements and is evaluated with precision, recall and F1 — [Baldwin et al., W-NUT 2015](https://aclanthology.org/W15-4319/); [NLP-progress](https://github.com/sebastianruder/NLP-progress/blob/master/english/lexical_normalization.md)
- **LexNorm2015 F1 [pre-2020]:** MoNoise (2017) F1 86.39 (P 93.53, R 80.26). Random forest with a novel similarity metric (NCSU-SAS-Ning, the W-NUT 2015 entry) F1 84.21 (P 90.61, R 78.65). NLP-progress notes the metric penalises a correctly detected word with a wrong replacement twice — [NLP-progress lexical normalisation](https://github.com/sebastianruder/NLP-progress/blob/master/english/lexical_normalization.md). Another 2015 entry (USZEGED) reported F1 0.8156 / 0.8052 and second place among unconstrained systems — [W15-4318](https://aclanthology.org/W15-4318.pdf) (search extract)
- **LexNorm (Han & Baldwin 2011) accuracy on non-standard words, given oracle detection [pre-2020]:** MoNoise 87.63, Li & Liu joint POS+normalisation 87.58 (slightly different data), syllable-based 86.08, unLOL (unsupervised log-linear) 82.06 — [NLP-progress](https://github.com/sebastianruder/NLP-progress/blob/master/english/lexical_normalization.md)
- **MultiLexNorm (W-NUT 2021):** 12 datasets in 11 languages, 9 teams and 18 submissions, scored by error reduction rate (ERR) over the leave-as-is (LAI) baseline. ÚFAL's fine-tuned ByT5 scored **67.3% ERR** (ensemble; 66.2% single model) vs 53.6% for the second team (HEL-LJU). Nearly all systems beat LAI, and the most-frequent-replacement (MFR) lookup baseline "turned out to be a strong baseline". ÚFAL also had the best extrinsic (dependency parsing) macro-average, winning 4 of 7 treebanks — [van der Goot et al., W-NUT 2021](https://aclanthology.org/2021.wnut-1.55/); [ÚFAL paper, arXiv 2110.15248](https://arxiv.org/abs/2110.15248) (search extract)
- A 2026 follow-up benchmark extends lexical normalisation to Asian languages (MultiLexNorm++) — [arXiv 2601.16623](https://arxiv.org/abs/2601.16623) (title only; contents not retrieved)
- **Transformer robustness to typos:** BERT's performance drops by more than 30% on misspelling test sets (CharBERT's own evaluation) — [CharBERT, COLING 2020 / arXiv 2011.01513](https://arxiv.org/abs/2011.01513) (search extract). Adversarial misspellings also degrade models on MRPC — [Pruthi et al., ACL 2019, via survey](https://arxiv.org/pdf/2108.12237) (search extract; numbers not retrieved) [pre-2020]
- **Fuzzy matching tools:** SymSpell gives sub-millisecond edit-distance-2/3 lookup — [SymSpell](https://github.com/wolfgarbe/SymSpell). The libpostal address parser is trained on data augmented with abbreviations, randomly dropped components and normalisations to mimic messy geocoder input. It handles missing commas, varied casing, partial addresses and venue/building names (the "house" label) — [libpostal README](https://github.com/openvenues/libpostal)
- **Code-switching:** GLUECoS (English–Hindi, English–Spanish) found code-switched NLP "far from solved", with sentiment and NLI especially weak — [GLUECoS, ACL 2020](https://aclanthology.org/2020.acl-main.329.pdf). LinCE lists 10 code-switching tasks, including one sentiment dataset — [LinCE](https://arxiv.org/abs/2005.04322). Singlish is a code-mixed creole of English and several Asian languages and dialects, and a translated Singlish SMS dataset is available for language identification and translation — [MDPI Data](https://www.mdpi.com/2306-5729/11/9/235)

### Methodology cards

**W-NUT 2015 normalisation shared task (Baldwin et al., 2015) [pre-2020]**
- (a) Design: English tweets with gold token-level normalisations (LexNorm2015), constrained and unconstrained tracks, standard annotation.
- (b) Measurement: token-level precision, recall and F1 that penalise wrong replacements twice. No CIs.
- (c) Relevance: **Medium.** It is the canonical evidence for rule- and lexicon-based normalisation of SMS/tweet abbreviations, but it covers English only, with no Singlish particles or Malay/Hokkien loanwords.
- (d) Limitations: old data, a small test set, and the double-penalty metric.
- Source: [ACL Anthology W15-4319](https://aclanthology.org/W15-4319/)

**MultiLexNorm (W-NUT 2021)**
- (a) Design: 12 datasets in 11 languages (which of them are code-switched was not verified in this pass). Intrinsic and extrinsic (parsing) evaluation.
- (b) Measurement: ERR vs LAI, macro-averaged over datasets. Parsing LAS for the extrinsic part.
- (c) Relevance: **Medium.** It is the closest benchmark to code-switched normalisation, and it shows that a simple MFR lookup is strong. That supports a curated Singlish/courier abbreviation lexicon as a first layer.
- (d) Limitations: the organisers' own baseline system (MoNoise, van der Goot) is a comparator, and the overview does not report speed.
- Source: [ACL Anthology 2021.wnut-1.55](https://aclanthology.org/2021.wnut-1.55/)

### Inferences
- The MFR result suggests that a hand-curated mapping lexicon (PO→picked up, DO/DP→dropped off, RTS→return to sender, "liao"/"oredi"/"alr"→already, "tmr"→tomorrow, "pls"→please) will capture much of the normalisation value cheaply. These are plausibly the most frequent, most predictive tokens in courier chat. This is an inference, not measured on courier data.
- Typos on 2-letter acronyms (DP for DO) are a single edit at distance 1 in a 2-character string. Generic fuzzy matching at edit distance 1 would map DP to many 2-letter tokens, and char-n-gram TF-IDF or fastText subwords give little signal for 2-character tokens. Explicit lexicon entries or context features are needed. This is an inference.
- Normalisation before classification helps classical models more than transformers in principle. W-NUT's extrinsic evaluations measured parsing, not classification, so the benefit for event tagging is unmeasured.

### Gaps
- No published normalisation lexicon or benchmark for **Singlish** (e.g. "lah/leh/lor" particles, Hokkien/Malay loanwords, Chinese characters mixed with Latin script) was found.
- No study quantified how fuzzy lexicon matching (SymSpell/RapidFuzz) affects downstream classification F1 on SMS/chat.
- The exact per-team W-NUT 2015 constrained vs unconstrained table was not retrieved (ACL Anthology content was not accessible).

---

## Q4. Rule-based negation and modality detection (NegEx/ConText, event factuality): how well do they separate actual events from hypothetical, planned or requested ones?

### Takeaway
Trigger-lexicon rule systems are strong at negation: ConText reaches 97% precision and 97% recall on clinical ED reports. They are weaker but still high-precision at hypothetical/future status (94% precision, 83% recall). Historical and temporal status is weaker (74% precision, 67% recall). Speech-act classifiers that separate requests, questions and assertions in tweets reach only about 0.64–0.70 weighted F1 with SVM/LR. Bag-of-words and even transformer classifiers fail simple negation tests at high rates (CheckList: up to 76.4%). Report-vs-request is the hardest and least-benchmarked part of our task.

### Cited Findings
- **ConText (Harkema et al., J Biomed Inform 2009) [pre-2020]** on emergency-department reports: negation recall 97% / precision 97%. Hypothetical (temporality) recall 83% / precision 94%. Historical recall 67% / precision 74%. Experiencer recall 50% / precision 100% (very few cases) — [Harkema et al., PMC2757457](https://pmc.ncbi.nlm.nih.gov/articles/PMC2757457/) (search extract)
- **NegEx (Chapman et al., 2001) [pre-2020]**, figures from secondary reviews: PPV 84.5%, sensitivity 77.8%, specificity 94.5% on discharge summaries. Other reviews report P 84.5 / R 82.4 and P 77 / R 83 depending on the evaluation — [UEHR overview review](https://www.eecis.udel.edu/~shatkay/Course/papers/UEHROverview2008.pdf); [negation tagger evaluation](https://www.researchgate.net/publication/8353231_Implementation_an_evaluation_of_a_negation_tagger_in_a_pipeline-based_system_for_information_extract_from_pathology_reports) (search extract; sources disagree)
- **ContextD (Dutch adaptation, 2014) [pre-2020]:** average precision 94% and recall 92% across six types of medical report, with experiencer F 99–100%. Porting trigger lexicons to a new language works, given local tuning — [Afzal et al., BMC Bioinformatics 2014](https://bmcbioinformatics.biomedcentral.com/articles/10.1186/s12859-014-0373-3) (search extract)
- **Event factuality:** FactBank annotates TimeBank events with source-relative factuality values (certain, probable, possible, underspecified; positive or negative) — [FactBank documentation, LDC 2009](https://catalog.ldc.upenn.edu/docs/LDC2009T23/readme.pdf). Saurí & Pustejovsky's rule-based DeFacto assigns each event a factuality value, the source(s) of that value and a time. Its exact F1 was not retrieved — [Saurí & Pustejovsky, Computational Linguistics 2012](https://www.semanticscholar.org/paper/Are-You-Sure-That-This-Happened-Assessing-the-of-in-Saur%C3%AD-Pustejovsky/fec2e117185dbc0e69008872934d84ed5c0209a7). On the corrected FactBank, RoBERTa-large beats BERT-large, so results on the original and corrected versions are not comparable — [COLING 2022](https://aclanthology.org/2022.coling-1.66.pdf) (search extract)
- **Speech acts in tweets [pre-2020]:** Zhang et al. (2011) used 5 classes (statement, question, comment, suggestion, misc), 8,613 manually annotated tweets, and a linear SVM with word and character features: about 70% average F1 — [Zhang, Gao & Li 2011](https://www.researchgate.net/publication/221604030_What_Are_Tweeters_Doing_Recognizing_Speech_Acts_in_Twitter). Vosoughi & Roy (ICWSM 2016) used 6 classes (assertion, recommendation, expression, question, **request**, misc) with logistic regression on semantic and syntactic features: weighted average F1 0.70 vs 0.64 for a Zhang-style classifier (the label sets differ). Syntactic features worked best for questions and expressions — [Vosoughi & Roy, arXiv 1605.05156](https://arxiv.org/abs/1605.05156) (search extract; per-class request F1 not retrieved)
- **Negation failures of statistical models:** in CheckList's sentiment tests, a simple negation template had failure rates as high as **76.4%**, and the RoBERTa model tested "fails simple negation" minimum functionality tests (MFTs). Commercial APIs were also tested — [Ribeiro et al., ACL 2020](https://ucinlp.github.io/files/papers/checklist-acl20.pdf) (search extract; which model the 76.4% figure belongs to was not confirmed)

### Methodology cards

**ConText (Harkema et al., JBI 2009) [pre-2020]**
- (a) Design: clinical reports (ED and others), real, expert-annotated. Rule triggers with scope windows for negation, hypothetical/historical status and experiencer. Clinical condition labels are task-specific.
- (b) Measurement: per-property precision and recall, per condition mention. Some properties have very few instances. No CIs retrieved. No speed reported.
- (c) Relevance: **Medium-High.** It is the best evidence that a trigger lexicon plus scope rules can separate "did happen" from "might, will or was requested to happen". A courier analogue would use triggers such as pls, can, will, later, tmr, ?, "can help", "need to" and "going to". It has not been tested on chat.
- (d) Limitations: clinical prose is far more regular than chat, the system authors evaluated their own system, and the low-frequency categories make the estimates unstable.
- Source: [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC2757457/)

**Vosoughi & Roy "Tweet Acts" (ICWSM 2016) [pre-2020]**
- (a) Design: English tweets with a 6-class speech-act taxonomy including "request", labels by the authors' annotators, LR with semantic and syntactic features.
- (b) Measurement: weighted average F1. Per-class table in the paper. No CIs retrieved.
- (c) Relevance: **Medium.** It is the closest published classical model for request vs assertion on short social text.
- (d) Limitations: English only, old data, and comparison with Zhang et al. is approximate because the label sets differ.
- Source: [arXiv 1605.05156](https://arxiv.org/abs/1605.05156)

**CheckList (Ribeiro et al., ACL 2020)**
- (a) Design: template-generated behavioural tests (negation, typos, named-entity swaps) applied to commercial sentiment APIs and fine-tuned BERT/RoBERTa.
- (b) Measurement: failure rate per test type.
- (c) Relevance: **Medium.** It shows that even fine-tuned transformers do not learn negation from standard data. For us, the "pls PO at 3pm" vs "PO done" distinction needs targeted training examples or rules.
- (d) Limitations: synthetic templates, English sentiment only, and 2020 models.
- Source: [paper PDF](https://ucinlp.github.io/files/papers/checklist-acl20.pdf)

### Inferences
- ConText's high precision on hypothetical status (94%) and lower recall (83%) suggests a hybrid design. Rule triggers can veto event extraction when a request or plan cue is present (high precision), while a learned classifier handles cue-less cases. Courier modality cues are probably a small closed set (pls/please, can/could, will/gonna, later/tmr/at 3pm with no completion marker, "?"), which suits a lexicon. Completion markers ("done", "liao", "alr/oredi", "already", past-tense verbs) work in the opposite direction. This is an inference to validate on real data.
- The roughly 0.70 F1 of classical speech-act classifiers on tweets warns that a pure bag-of-words classifier is likely to confuse "PO at 3pm" (a plan) with "PO 3pm" (possibly a report with a timestamp). This is exactly the case where word order and context matter and where transformers or LLMs may earn their cost.

### Gaps
- No benchmark was found for distinguishing **reports from requests or plans in logistics or operations chat**, and none for Singlish modality markers ("can or not", "later then do", "liao", "oredi").
- DeFacto's FactBank F1 and recent rule-vs-neural factuality comparisons were not retrieved.
- No evaluation of NegEx/ConText-style rules on chat or SMS text was found.

---

## Q5. CRF and BiLSTM-CRF for NER and slot filling on noisy text (W-NUT 2016/2017, location extraction from tweets, address parsing)

### Takeaway
Open-domain NER on noisy social text is hard for classical and early-neural taggers. The W-NUT 2016 winner (BiLSTM) scored 52.41 F1. W-NUT 2017 top systems (multitask neural networks feeding a CRF, or CRF stacks) scored about 38–42 entity F1. Pretrained transformers raised WNUT-17 to about 50–60+ F1 (RoBERTa-base 60.53). Narrow-domain location extraction does much better. Crisis-tweet location mentions reach about 72–75 F1 with (BERT-)BiLSTM-CRF, and Arabic location NER reaches 77–88 F1. libpostal's CRF parses formal addresses with 99.45% full-parse accuracy. Courier location spans (blk/unit/landmark/"guardhouse"/"lobby") sit between these regimes.

### Cited Findings
- **W-NUT 2016 NER [pre-2020]:** 10 teams, a test set of 3,856 tweets. The winner CambridgeLTL scored P 60.77, R 46.07, **F1 52.41** with a bidirectional LSTM that induces orthographic features. Several teams, including the winner, used BiLSTMs. A BiLSTM-CNN entry (DeepNNNER) reported second place at 63.22% F1, which appears to be on a different evaluation subset or metric. I could not reconcile the two figures — [Strauss et al., W-NUT 2016](https://aclanthology.org/W16-3919.pdf); [overview PDF](https://noisy-text.github.io/2016/pdf/WNUT19.pdf) (search extract)
- **W-NUT 2017 emerging and rare entities [pre-2020]:** 7 systems. Data comes from Reddit, Twitter, YouTube and StackExchange, with 6 classes (person, location, group, creative work, product, corporation). Splits in posts / tokens / NE tokens: train 3,395 / 62,729 / 3,160; dev 1,009 / 15,733 / 1,250; test 1,287 / 23,394 / 1,589. Results are scored on entity instances and on unique surface forms, to penalise memorisation — [NLP-progress NER](https://github.com/sebastianruder/NLP-progress/blob/master/english/named_entity_recognition.md); [task page](https://noisy-text.github.io/2017/emerging-rare-entities.html)
- W-NUT 2017 results as entity F1 / surface F1: UH-RiTUAL (multitask network feeding a CRF) **41.86 / 40.24**; SJTU-Adapt 40.42 / 37.62; Arcada (BiLSTM-CRF) 39.98 / 37.77 (41.81 / 40.57 after submission); SpinningBytes 40.78 / 39.33. Sikdar & Gambäck stacked CRF+SVM+LSTM outputs into a final CRF: P 47.92, R 31.97, **F1 38.55** (surface 36.31) — [Derczynski et al., W-NUT 2017](https://aclanthology.org/W17-4418/); [W-NUT 2017 proceedings](https://aclweb.org/anthology/events/wnut-2017); [NLP-progress](https://github.com/sebastianruder/NLP-progress/blob/master/english/named_entity_recognition.md) (search extract)
- Later WNUT-17 results: Aguilar et al. (2018) 45.55; Flair embeddings 49.59; CrossWeigh+Flair 50.03; InferNER (2021) 50.52 — [NLP-progress](https://github.com/sebastianruder/NLP-progress/blob/master/english/named_entity_recognition.md). Fine-tuned BERT-base 53.04, RoBERTa-base 60.53, DeBERTa-v3-base 58.90 — [Global Context Mechanism for Sequence Labeling, arXiv 2305.19928](https://arxiv.org/abs/2305.19928) (search extract). A community BERTweet-base checkpoint reports 0.6430 F1 on wnut_17 — [HF model card](https://huggingface.co/socialmediaie/bertweet-base_wnut17_ner) (community, unverified). The BERTweet paper reports about 14 points absolute gain over the previous best on WNUT-17, while RoBERTa-large and XLM-R-large still score higher on NER — [Nguyen et al., EMNLP 2020 demos](https://arxiv.org/abs/2005.10200) (search extract)
- **Location mentions in tweets:** on English crisis tweets with fine-grained location mentions, CNN-GloVe-BiLSTM-CRF scores 71.95 F1 and BERT-BiLSTM-CRF 74.52 F1 (multitask variants about 67 and 75) — [arXiv 2111.06334, 2021](https://arxiv.org/abs/2111.06334) (search extract). On Arabic tweets, a gazetteer-feature CRF (2014) scored 76.70 location F1, a CNN-char BiLSTM-CRF (2019) 72.00 and MARBERT-BiLSTM-CRF (2022) 77.90 on the same benchmark. MARBERT-BiLSTM-CRF reached 88.00 on IDRISI-RA — [review table, Information 16(1) 2025](https://www.mdpi.com/2078-2489/16/1/65) (secondary; unverified against originals). IDRISI-RA has about 4.6k gold Arabic disaster tweets and a 1.2M-tweet silver set — [ACL 2023](https://aclanthology.org/2023.acl-long.901.pdf). IDRISI-RE is the largest English tweet location-mention dataset — [IPM 2023](https://dl.acm.org/doi/10.1016/j.ipm.2023.103340)
- **Address parsing (libpostal, CRF; maintainer-reported):** 99.45% full-parse accuracy on held-out data, where every token must be correct. Training used >1 billion addresses and address-like strings covering every inhabited country. An alternative Senzing model is reported 4.3% better on a 12,950-address test set across 89 countries and targets the **US, UK and Singapore** — [libpostal README](https://github.com/openvenues/libpostal)

### Methodology cards

**W-NUT 2017 shared task (Derczynski et al., 2017) [pre-2020]**
- (a) Design: real multi-platform UGT, with test entities chosen to be novel/emerging, 6 standard classes, and the split sizes above.
- (b) Measurement: entity-level and surface-form P/R/F1 (exact match), single test set, no CIs.
- (c) Relevance: **Medium.** It is the canonical noisy-text NER benchmark, but it tests generalisation to unseen entities. Courier locations (blocks, condos, malls, MRT names) are mostly a recurring, gazetteer-able set, which makes our task easier than W-NUT.
- (d) Limitations: a small test set, the 2017 systems predate pretrained LMs, and exact-match scoring penalises boundary differences.
- Source: [ACL Anthology W17-4418](https://aclanthology.org/W17-4418/)

**libpostal README (maintainer, open source; ongoing)**
- (a) Design: CRF trained on >1B OpenStreetMap/OpenAddresses-style addresses with augmentation (abbreviations, dropped components). Held-out evaluation.
- (b) Measurement: full-parse sequence accuracy. Speed is stated as 10–30k addresses/s single-thread with no hardware given.
- (c) Relevance: **Medium.** It covers Singapore addresses, but formal address strings differ from chat location mentions ("at lobby B", "guardhouse", "blk 123 #05-12", "beside 7-11").
- (d) Limitations: self-reported, a held-out set from the same distribution as training, and large model memory (~1.8–2.2 GB).
- Source: [GitHub](https://github.com/openvenues/libpostal)

**Fine-grained location mentions in crisis tweets (arXiv 2111.06334, 2021)**
- (a) Design: English crisis tweets with location-mention annotation (the authors' datasets), compared across BiLSTM-CRF variants.
- (b) Measurement: span F1. CIs not retrieved.
- (c) Relevance: **Medium-High.** It covers location span extraction from short noisy text.
- (d) Limitations: the datasets are the authors' own, and the results do not carry over to other crisis or other domains.
- Source: [arXiv](https://arxiv.org/abs/2111.06334)

### Inferences
- For courier location spans, a three-layer stack is plausible: (1) regex for Singapore-specific formats such as 6-digit postal codes, "blk/block N", "#NN-NN" units and "level/L3"; (2) gazetteer/PhraseMatcher lists of estates, condos, malls and MRT stations; (3) a CRF or spaCy NER/SpanCat for free-form landmarks. Precision should be high for layers 1–2. Recall on free-form landmarks will be the weak point (W-NUT-like 40–60 F1 for unseen entities, 70–75 F1 for in-domain location mentions). This is an inference.
- With several events per message, location fields must be attached to the right event, which is a relation-extraction step. None of the cited classical benchmarks measures this. Rules based on proximity or clause segmentation are the classical approach.

### Gaps
- No published NER or slot-filling results on **Singlish chat** or **logistics/delivery chat** were found.
- No published slot-filling (ATIS/SNIPS-style) CRF vs BERT comparison on noisy chat was retrieved in this pass.
- No evaluation of libpostal on informal or partial Singapore location mentions was found.

---

## Q6. Practitioner evidence: when classical methods remain preferable in production (latency SLAs, cost, interpretability, drift)

### Takeaway
Practitioner and industry evidence (2023–2026) consistently favours a cascade. LLMs (or humans) label data or handle uncertain or novel cases, and a fast supervised model (fastText, linear, SetFit or a small encoder) serves the high-volume, latency-sensitive path. The reported savings are large: 50% latency reduction with routing, a 148–167× labelling-cost reduction, and fine-tuned models about 10^3× cheaper and faster than an LLM. Most of this evidence is vendor-authored or preprint.

### Cited Findings
- **Apollo.io (engineering blog, vendor):** for email reply classification they evaluated fine-tuned LLMs, BERT-style transformers and FastText. LLMs had good accuracy with fewer labels, but "the associated costs and latency at our required scale posed a significant hindrance". They chose FastText for the best speed-accuracy balance, using a fine-tuned LLM as a teacher to label training data — [Apollo tech blog](https://www.apollo.io/tech-blog/email-reply-classification-done-right) (search extract; no latency or cost numbers retrieved)
- **Explosion (spaCy vendor), "Against LLM maximalism" (18 May 2023):** argues for modular pipelines over end-to-end LLMs. Once past prototyping, supervised learning "will often give you better efficiency, accuracy and reliability" — [Explosion blog](https://explosion.ai/blog/against-llm-maximalism); [Explosion LLM topic page](https://explosion.ai/_/topic/llms). Their human-in-the-loop distillation case study beat a 74% few-shot LLM baseline with a task-specific component, giving a small model artifact and a **20× inference speed-up** — [Explosion blog](https://explosion.ai/blog/human-in-the-loop-distillation) (search extract; vendor)
- **Amazon (EMNLP 2024 Industry):** a SetFit-first, LLM-on-uncertainty router comes within 2% of LLM accuracy with 50% less latency — [Arora et al.](https://aclanthology.org/2024.emnlp-industry.114/) (search extract)
- **2026 intent-detection decision framework:** with abundant labels and a stable schema, "fine-tuned encoders win decisively on accuracy, latency, and cost". LLMs are preferred for dynamic schemas, label scarcity, critical out-of-scope detection and heavy ASR noise — [arXiv 2608.20371](https://arxiv.org/abs/2608.20371) (search extract)
- **Teacher-student labelling cost:** the Argo enterprise-email labelling approach reports near-LLM labelling accuracy at 148–167× lower inference cost — [arXiv 2605.21604](https://arxiv.org/html/2605.21604) (search extract)
- **Routing economics (clinical):** an LLM-only setup costs about 50× the baseline, against 4.4× with learned deferral using 7% LLM calls on one task. The assumptions were ~850 ms per LLM call vs 12 ms for BERT, and an LR deferral layer at <1 ms — [L2D-Clinical, arXiv 2604.13285](https://arxiv.org/abs/2604.13285) (search extract)
- **Chatbot routing (practitioner Medium post, ~2024):** an LLM classifier cost about $0.002–0.003 per query ($20–30 per 10k queries), while a traditional ML classifier ran on existing servers — [Innova Technology on Medium](https://medium.com/innova-technology/a-new-approach-for-text-classification-in-chatbots-ai-ml-35dfbae5e755) (blog; prices are time-sensitive)
- **Bulk compute:** fastText filtering at web scale needed about 1,000 CPU-hours vs about 6,000 H100-hours for an LLM classifier on 15T tokens — [Ultra-FineWeb, arXiv 2505.05427](https://arxiv.org/abs/2505.05427) (search extract)
- **Interpretability:** LR on LLM embeddings is promoted as "explainable" because coefficients and examples can be inspected — [BoE SWP 1127](https://www.bankofengland.co.uk/-/media/boe/files/working-paper/2025/improving-text-classification-logistic-regression-llms-tens-of-shot-classifiers.pdf). Linear TF-IDF models are described as "competitive, efficient, and robust" with smaller model size — [Lin et al., ACL 2023](https://aclanthology.org/2023.acl-short.160/) (search extract)
- **Counter-evidence and drift:** a classifier trained on one app's intent schema scored 0% on a new app's intents, while a schema-prompted LLM handled both at ~94% — [arXiv 2608.20371](https://arxiv.org/abs/2608.20371) (search extract). Practitioner opinion is split. Some argue narrow models win on narrow, repetitive tasks ([Sacra summary](https://sacra.com/chat/h/c42ee830-0f2d-4d34-8b0c-475ae8087994/)), others favour general SOTA models over custom ones ([Miessler, 2026](https://danielmiessler.com/blog/sota-models-over-custom-ones)). Both are opinion pieces.

### Methodology cards

**Apollo.io reply-classification blog (vendor engineering blog; date not retrieved)**
- (a) Design: production email replies with custom business labels. FastText student trained on LLM-teacher labels.
- (b) Measurement: no numbers retrieved.
- (c) Relevance: **High** for the architectural pattern (short business messages, custom labels, LLM-as-labeller), **Low** as quantitative evidence.
- (d) Limitations: vendor blog, no metrics or CIs, and the labels are LLM-generated, so the student inherits teacher errors.
- Source: [Apollo](https://www.apollo.io/tech-blog/email-reply-classification-done-right)

**Arora et al. (Amazon, EMNLP 2024 Industry)**
- (a) Design: intent benchmarks with in-scope and out-of-scope intents. 7 LLMs with adaptive ICL and CoT vs SetFit, with negative data augmentation.
- (b) Measurement: accuracy and latency (hardware not retrieved).
- (c) Relevance: **High.** It shows a cascade design on short customer utterances.
- (d) Limitations: industry authors and possibly internal data, with exact tables not retrieved.
- Source: [ACL Anthology](https://aclanthology.org/2024.emnlp-industry.114/)

**Explosion human-in-the-loop distillation case (vendor blog, ~2024)**
- (a) Design: an LLM few-shot baseline, then human-corrected annotations used to train a small spaCy component.
- (b) Measurement: accuracy vs the 74% few-shot baseline and inference-speed ratio (20×). Hardware not retrieved.
- (c) Relevance: **Medium-High** for the workflow.
- (d) Limitations: the vendor promotes its own tools (spaCy/Prodigy), and it is a single case study.
- Source: [Explosion](https://explosion.ai/blog/human-in-the-loop-distillation)

### Inferences
- For a courier-chat pipeline with a fixed six-label schema, the evidence supports this design. Use rules and lexicons for acronyms, Singapore address formats and modality triggers. Put a fast supervised classifier (fastText/TF-IDF-LR or a small encoder) on the main path. Escalate low-confidence or rule-conflicting messages to an LLM. Use the LLM offline to bootstrap labels, with human review because of the risk of inheriting teacher errors.
- Drift (new slang, new depot names, new acronyms) is the main operational risk for lexicons and classical models. Explicit lexicons are cheap to patch, but someone must monitor them. No study measured how fast classical models degrade on drifting chat slang.

### Gaps
- No public case study from a Singapore or Southeast Asian logistics operator about its chat or message classifier stack was found.
- Few production write-ups report p50/p95 latency, cost per 1k messages and accuracy together for both classical and LLM options.

---

## How the field measures this

**Common practice**
- **Fixed public benchmarks with standard labels.** Most comparisons (TweetEval, CrisisBench, Banking77, CLINC150, ATIS, W-NUT, LexNorm) use fixed train/test splits and pre-defined label sets — [TweetEval](https://github.com/cardiffnlp/tweeteval); [Loukas et al.](https://arxiv.org/abs/2311.06102); [arXiv 2608.20371](https://arxiv.org/abs/2608.20371). Custom label taxonomies appear mainly in CSS studies with small test sets (e.g. N=200 in Bucher & Martini's ablation) — [Bucher & Martini](https://arxiv.org/html/2406.08660v2).
- **Metrics.** Classification uses accuracy, micro-F1 or macro-F1. Sequence tagging uses exact-match entity-level F1, sometimes plus surface-form F1 (W-NUT 2017) — [W-NUT 2017](https://aclanthology.org/W17-4418/). Normalisation uses token P/R/F1 or error-reduction rate vs leave-as-is (MultiLexNorm) — [MultiLexNorm](https://aclanthology.org/2021.wnut-1.55/). Rule-based context detectors use per-property precision and recall — [ConText](https://pmc.ncbi.nlm.nih.gov/articles/PMC2757457/).
- **Uncertainty.** CIs and significance tests are the exception. Among the studies above, only the 2026 intent-detection paper clearly reports bootstrap 95% CIs and paired tests ([arXiv 2608.20371](https://arxiv.org/abs/2608.20371)), and only the churn paper clearly reports calibration ([arXiv 2611.35810](https://arxiv.org/abs/2611.35810)). Shared tasks report single test-set scores.
- **Speed.** Units are inconsistent: words/s with unstated hardware ([spaCy](https://spacy.io/usage/facts-figures)), wall-clock per dataset at batch size 1 ([DistilBERT](https://arxiv.org/abs/1910.01108)), training time rather than inference ([Worth](https://globalresearchspace.com/space?star=W7240073194); [Qi et al.](https://arxiv.org/abs/2012.03929)), ms/word on a 2012 laptop ([SymSpell](https://github.com/wolfgarbe/SymSpell)), or slowdown ratios ([RE#](https://dl.acm.org/doi/10.1145/3704837)). LLM latency is usually an API round trip including the network, reported as median or p95 at best. Warm-up, concurrency and batching are rarely specified.
- **Cost.** It is reported as API dollars at the prices of the day (Loukas et al. 2023), as relative ratios (≤1/14, 10^3×, 148–167×), or as compute hours. Human labelling cost is rarely priced in.
- **LLM evaluation regime.** It is mostly zero-shot or few-shot on public benchmarks, which risks training-data contamination. Prompt engineering effort varies widely: random vs representative examples moved GPT-4 from 74.2 to 83.1 on Banking77 ([Loukas et al.](https://arxiv.org/abs/2311.06102)).

**Gaps relative to our use case**
- **Label type:** almost no benchmark uses custom operational event labels, and none uses multi-label event tagging where one message carries several events, each with its own location slot.
- **Language:** no Singlish or Southeast-Asian code-switched benchmark exists for classification or extraction. The code-switching benchmarks (GLUECoS, LinCE) cover Hindi–English and Spanish–English. Lexical normalisation benchmarks are English-centric or the 11-language MultiLexNorm set, which has no Singlish.
- **Factuality:** reports vs requests/plans is measured only in clinical text (ConText) or in tweet speech-act taxonomies at about 0.70 F1. No logistics-chat factuality benchmark exists.
- **Joint metrics:** published work scores classification and span extraction separately. No standard metric covers "correct event type + correct location + correctly attached to that event" per message, and per-message exact-match JSON accuracy is not reported.
- **Robustness and drift:** few studies test typos, abbreviation variants or temporal drift systematically. CheckList-style tests exist for negation and typos in English sentiment only.
- **Speed comparability:** no study measures classical, encoder and LLM systems on the same CPU at batch size 1 and with production concurrency, using short chat messages. A custom benchmark should fix the hardware, batch size, thread count, warm-up and network inclusion, and report p50/p95/p99 latency, messages/s and cost per 1k messages. It should also report accuracy with bootstrap CIs, per-class and macro-F1, and calibration (ECE) for routing thresholds.
