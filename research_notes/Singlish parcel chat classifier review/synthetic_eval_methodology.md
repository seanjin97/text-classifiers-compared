# Evaluating text classifiers and extractors with synthetic data: validity, biases, behavioural testing, event factuality, and measurement practice

> Access note (15 Dec 2026): in this session, WebFetch could not reach arxiv.org or aclanthology.org (DNS blocked by the session's network allowlist). Every figure below comes from search-engine snippets and summaries of the primary pages (the URLs cited), not from reading the full PDFs. Figures marked **[unverified]** came only from a secondary summary, or had garbled or conflicting snippets. Check them against the PDF before quoting them in a final report. A few canonical references that I did not re-retrieve in this session are marked **[canonical, not re-fetched]**. Preprints are flagged. Dates are first-posting or venue dates.
>
> Use-case reminder for the relevance ratings: CUSTOM labels on short, noisy, unstructured Singlish/code-switched driver chat. The task has two parts: multi-label event tagging (PICKED_UP, DROPPED_OFF, NOT_PICKED_UP_NO_SHOW, MISSING_NOT_FOUND, RETURNED_CANCELLED, none), and location-span extraction per event. Only actual (realis) events count.

---

## 1. How well do results on synthetic / LLM-generated evaluation data correlate with results on real data?

### Takeaway
Synthetic test data tends to preserve the *relative ranking* of systems moderately to very well (Kendall tau ~0.73–0.92 in IR, Spearman 0.97 in one LM-benchmark study). It is much less reliable for *absolute* scores, which are often inflated and biased toward LLM-like systems. Correlation can also collapse when generated items are too easy (Pearson ~0.28 in one failure case). No published dataset or study matches our domain (custom courier labels, Singlish chat). So published evidence can supply priors but cannot answer the question. A custom benchmark is needed, and ideally a small real or human-written anchor set to check that synthetic-to-real ranking agreement holds.

### Cited Findings
- Li et al. (EMNLP 2023) train classifiers on LLM-generated data across 10 classification tasks. They find that task-level and instance-level *subjectivity* is negatively associated with the performance of synthetic-trained models. On low-subjectivity tasks (AG News, SMS spam), synthetic-trained models come close to real-data models. Guiding generation with a few real examples (few-shot) improves effectiveness. — [ACL Anthology](https://aclanthology.org/2023.emnlp-main.647/); [arXiv 2310.07849](https://arxiv.org/abs/2310.07849)
- Li et al. measure subjectivity with annotator agreement (Krippendorff's alpha). Synthetic data is less diverse than real data, especially on high-subjectivity tasks, and few-shot synthetic data is more diverse than zero-shot. One summary reports that few-shot synthetic data beat real data on tweet irony detection. The exact zero-shot vs few-shot gap could not be retrieved. **[unverified magnitudes]** — [arXiv 2310.07849](https://arxiv.org/pdf/2310.07849); [ar5iv HTML](https://ar5iv.labs.arxiv.org/html/2310.07849)
- Rahmani et al. (preprint, Jun 2025) on TREC DL 2023 synthetic test collections: bias in synthetic evaluation "could be significant" for absolute system scores but matters less for relative rankings. A linear mixed-effects model shows that LLM-based systems score higher when judged with synthetic (LLM) judgments. A Bland-Altman analysis of LLM vs human judgments shows a mean bias of 0.28. — [arXiv 2506.10301](https://arxiv.org/abs/2506.10301); [HTML v1](https://arxiv.org/html/2506.10301v1)
- Kendall tau between synthetic and human evaluation is reported as 0.73–0.92 in one summary of Rahmani et al. 2025. Another summary attributes a single tau of 0.8151 to the predecessor SIGIR 2024 paper (NDCG@10 rankings of TREC DL 2023 runs on real vs synthetic queries). **[conflicting summaries]** — [arXiv 2506.10301](https://arxiv.org/pdf/2506.10301); [Synthetic Test Collections for Retrieval Evaluation, arXiv 2405.07767](https://arxiv.org/html/2405.07767v1)
- In the same work, synthetic queries differ in surface form from real ones. Real queries are shorter. "what" is the most frequent word in real queries (7.14%), while "the" is the most frequent in synthetic queries (5.62%). This illustrates the register mismatch that synthetic data introduces. — [arXiv 2506.10301](https://arxiv.org/html/2506.10301v1)
- "Grounding Synthetic Data Evaluations of LMs in Unsupervised Document Corpora" (preprint, May 2025): one synthetic-benchmark approach reaches Spearman 0.97 (model ranking) and Pearson 0.75 (accuracy) against human-written benchmarks. In a failure case where the generator produced questions that were too easy, Pearson fell to ~0.28. — [arXiv 2505.08905](https://arxiv.org/html/2505.08905v2)
- RoSE (EACL 2026; arXiv Oct 2025) addresses choosing an LLM *data generator* without a human test set. It trains a small classifier on each generator's synthetic data and scores it on the *other* generators' synthetic test sets (round robin). The authors report it is the only proxy they tested that consistently correlates positively with performance on human-labelled test sets. — [arXiv 2510.06143](https://arxiv.org/abs/2510.06143); [EACL 2026 PDF](https://aclanthology.org/2026.eacl-long.258.pdf)
- SynDL (preprint, Aug 2024), a fully synthetic passage-retrieval collection, is validated by system-ranking correlation against human judgments. That has become the standard validity check for synthetic test collections. — [arXiv 2408.16312](https://arxiv.org/pdf/2408.16312)
- Clean synthetic "oracle" data for building-function classification from tweets produced models that generalised poorly to noisy real tweets. The authors say the synthetic set is not meant to replace real data. This is directly relevant to the clean-vs-noisy register gap in chat. — [arXiv 2503.22856](https://arxiv.org/pdf/2503.22856); [CEUR-WS](https://ceur-ws.org/Vol-3969/paper4.pdf)

### Methodology cards
**Li et al. 2023, "Synthetic Data Generation with LLMs for Text Classification: Potential and Limitations" (EMNLP 2023, peer-reviewed)**
- (a) Design: 10 English classification tasks (incl. AG News, SMS spam, tweet irony). Training data is LLM-generated, zero-shot and few-shot, compared with real human-labelled training data. Testing is on *real human-labelled* test sets. The generator model(s) and dataset sizes could not be verified.
- (b) Measurement: classifier performance (exact metric not verified), task subjectivity via Krippendorff's alpha, and a diversity analysis. Whether CIs or significance tests were used could not be verified. Speed not measured.
- (c) Relevance: **Medium**. Custom-label classification and short texts (tweets/SMS) match our case, but the evidence is about *training* on synthetic data, not *evaluating* on it. English only, not code-switched, no span extraction.
- (d) Threats: possible single generator family; subjectivity is a correlational explanation; tasks are standard public datasets that may be in generator pretraining data.

**Rahmani et al. 2025, "Towards Understanding Bias in Synthetic Data for Evaluation" (arXiv preprint, Jun 2025) + predecessor SIGIR 2024**
- (a) Design: TREC DL 2023 passage ranking. Synthetic queries and/or GPT-4 relevance labels vs real queries with human (NIST) labels.
- (b) Measurement: Kendall tau of system rankings, linear mixed-effects model for system-type bias, Bland-Altman agreement with 95% limits. Speed not relevant.
- (c) Relevance: **Medium-Low**. IR rather than classification. But it is the cleanest quantified evidence that LLM-generated evaluation data favours LLM-based systems while keeping rankings roughly intact, which is the exact risk when comparing LLMs vs fine-tuned vs classical models.
- (d) Threats: one task and one generator/judge (GPT-4); tau figures conflict between summaries; ranking agreement can hide large swaps among close systems.

**"Grounding Synthetic Data Evaluations of LMs in Unsupervised Document Corpora" (arXiv 2505.08905, preprint, May 2025)**
- (a) Design: LLM-generated QA benchmarks built from document corpora, compared with human-written benchmarks over a set of LMs.
- (b) Measurement: Spearman ranking correlation and Pearson accuracy correlation; no CIs seen in the snippets.
- (c) Relevance: **Low**. QA for general LMs, not custom classification. Its useful lesson is that item difficulty calibration determines whether a synthetic set discriminates between systems.
- (d) Threats: preprint; the generator families vs the evaluated families are not verified.

**RoSE (EACL 2026; arXiv 2510.06143)**
- (a) Design: several LLM generators produce synthetic labelled data for classification tasks. Small classifiers are trained on each generator's data and tested on the other generators' synthetic data, then compared against human-labelled test performance.
- (b) Measurement: correlation between proxy scores and real-test performance; significance details not verified.
- (c) Relevance: **High**. It is effectively a recipe for the "multiple generator families, cross-evaluate" design we are considering, on custom classification tasks.
- (d) Threats: the tasks are presumably English public datasets (not verified); selecting a generator is not the same as benchmarking systems.

### Inferences
- For our study, synthetic results should be read as *rankings and behavioural diagnostics*, not as deployment accuracy. Report absolute numbers with an explicit caveat.
- The register gap (synthetic text is longer and more grammatical, real chat is short and noisy; see the Rahmani query-length finding and the building-function tweets result) is likely the dominant threat for Singlish driver chat. Programmatic noise injection (Q4) is needed to close it, not optional.
- Published evidence is insufficient to pick a winner for this task. No source found covers courier-event labels, Singlish, or realis-filtered multi-event extraction. A custom benchmark is justified. Even 100–300 human-written or real messages would let us compute the synthetic-vs-real ranking correlation that every validated synthetic test collection above relies on.

### Gaps
- No study found that measures synthetic-vs-real correlation for *classification or extraction evaluation* (as opposed to training) on noisy chat or code-switched text.
- I could not retrieve exact performance gaps from Li et al. 2023 (full text blocked).
- No published Singlish logistics or courier chat dataset turned up in these searches (not exhaustively searched; outside this note's scope).

---

## 2. Self-preference / same-family bias when LLMs generate the test data LLMs are evaluated on

### Takeaway
The bias is real and can be large when an LLM *both* generates and judges. Xu et al. (EMNLP 2026) find that every model ranks itself first on translation benchmarks it generates and scores. When generation is the only channel and ground truth is fixed, measured effects are small or not significant (DevBench rho = 0.91 cross-family ranking consistency; BenchBench "measurable but modest"; ATAD bias index near zero). Mitigations with evidence behind them: remove the LLM-as-evaluator channel (programmatic labels), use several generator families and report per-generator breakdowns, raise source diversity (only a partial fix), and keep a template-only subset.

### Cited Findings
- Xu, Agrawal, Zouhar, Freitag, Deutsch (arXiv Sep 2025, "Deconstructing Self-Bias in LLM-generated Translation Benchmarks"; EMNLP 2026 as "When LLMs Benchmark Themselves") report that self-bias is strong enough for each model to rank itself first, overriding the peer-consensus ordering. — [arXiv 2509.26600](https://arxiv.org/abs/2509.26600); [ACL Anthology EMNLP 2026](https://aclanthology.org/2026.emnlp-main.629/)
- The bias has two compounding sources, LLM-as-testset and LLM-as-evaluator, and combining them amplifies it. — [arXiv 2509.26600](https://arxiv.org/pdf/2509.26600)
- Self-bias is significantly larger for into-English (XX to En) directions and for low-resource source languages; high-resource languages reduce it. It is shaped by the model's generation ability in the source language. — [arXiv 2509.26600 v1](https://arxiv.org/html/2509.26600v1); [ResearchGate version](https://www.researchgate.net/publication/396048674_Deconstructing_Self-Bias_in_LLM-generated_Translation_Benchmarks)
- Raising source-text diversity (filtering with a proposed diversity metric) only partially mitigates self-bias, with effectiveness varying across models. Implicit stylistic tendencies produce homogeneous, model-specific outputs that inflate the generator's own score. — [arXiv 2509.26600 v3](https://arxiv.org/html/2509.26600v3); [ACL Anthology](https://aclanthology.org/2026.emnlp-main.629/)
- When the quality gap between the generator and the evaluated models is large, self-bias does not change the rankings. — [arXiv 2509.26600](https://arxiv.org/pdf/2509.26600)
- The effect extends beyond MT to open-ended generation (Chatbot Arena task). — [arXiv 2509.26600 v1](https://arxiv.org/html/2509.26600v1)
- A secondary summary names Gemini 2.5 Pro, GPT-4.1 and Claude Opus 4 as each ranking first on their own tests. **[unverified]** — [AGI Hunt summary](https://agihunt.info/en/papers/2509.26600)
- A separate paper (SILENCER, arXiv 2505.20738) proposes neutralising self-bias by ensembling multiple generators. **[unverified details]** — [arXiv 2505.20738](https://www.arxiv.org/pdf/2505.20738)
- Panickssery, Bowman, Feng (NeurIPS 2024 oral; arXiv Apr 2024): GPT-3.5 Turbo, GPT-4 and Llama 2 favour their own summaries over other LLMs' and humans', even when human annotators rate the summaries equal. Out of the box, GPT-4 recognises its own outputs at ~73.5% accuracy against two other LLMs and humans. Fine-tuning on 500 examples pushes GPT-3.5 and Llama 2 above 90%. Self-recognition strength is linearly related to self-preference strength. — [arXiv 2404.13076](https://arxiv.org/abs/2404.13076); [NeurIPS 2024 proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/file/7f1f0218e45f5414c79c0679633e47bc-Paper-Conference.pdf)
- DevBench (arXiv Jan 2026, preprint; code generation): 1,800 instances synthesised by three provider families (GPT-4o, Claude 3.5 Sonnet, DeepSeek-V3; 684 candidates each). It reports ρ = 0.91 cross-family ranking consistency. One summary says the same-family coefficient was small and not significant, with a minimum Spearman of 0.91 across generator subsets. A second search could not confirm the coefficient. **[partially unverified]** — [arXiv 2601.11895 v2](https://arxiv.org/html/2601.11895v2); [alphaxiv](https://www.alphaxiv.org/abs/2601.11895)
- BenchBench (arXiv Mar 2026, preprint) audits same-family effects in a designer x answerer matrix. Family effects are measurable but typically modest in aggregate, with deviations specific to particular variants and families. — [arXiv 2603.20807](https://arxiv.org/pdf/2603.20807)
- ATAD (agent-centric text anomaly detection, arXiv Feb 2026, preprint) computes a same-family "Bias Index" across four generator families and finds values near zero. — [arXiv 2602.23729](https://arxiv.org/pdf/2602.23729)
- Judge-side bias is more consistent. In rubric-based evaluation (preprint, Apr 2026), judges are up to 50% more likely to wrongly mark a rubric item as satisfied when the output came from themselves or their family. — [arXiv 2604.06996](https://arxiv.org/pdf/2604.06996v1). Multimodal LLM judges also typically favour their own generations — [arXiv 2604.11589](https://arxiv.org/html/2604.11589v1)
- In IR, GPT-4-generated judgments favour systems resembling GPT-4 outputs, and the authors recommend human oversight. — [arXiv 2506.10301](https://arxiv.org/pdf/2506.10301)

### Methodology cards
**Xu et al., "When LLMs Benchmark Themselves" (arXiv Sep 2025; EMNLP 2026, peer-reviewed)**
- (a) Design: several frontier LLMs each generate MT source texts (test sets). Models translate them, and LLMs (incl. the generator) or metrics evaluate. Labels are model-generated (no fixed ground truth); references are from LLMs or metrics.
- (b) Measurement: system rankings vs peer consensus, across language directions and with diversity filtering. CI/significance details not verified. Speed N/A.
- (c) Relevance: **Medium**. It quantifies the generator-favours-itself risk on low-resource / non-English source text, which is close to the Singlish situation. Our design removes the evaluator channel (labels are programmatic), and the paper shows that channel is the amplifier.
- (d) Threats: MT outputs are open-ended, while our labels are closed-set; results may not transfer to classification with fixed labels.

**Panickssery et al. 2024 (NeurIPS 2024)**
- (a) Design: two summarisation datasets; summaries from several LLMs and humans; human quality ratings as control.
- (b) Measurement: self-recognition accuracy, self-preference rates, fine-tuning interventions to change self-recognition (causal test), confound controls.
- (c) Relevance: **Low-Medium**. Matters only if an LLM is used to *verify or filter* paraphrase labels or to adjudicate errors. Then an LLM verifier should not share a family with any system under test.
- (d) Threats: summarisation only; 2023-era models.

**DevBench (arXiv 2601.11895, preprint, Jan 2026)**
- (a) Design: 1,800 synthetic code-completion instances from 3 provider families, validated with developer input. Tests are executable, giving fixed ground truth.
- (b) Measurement: ranking consistency across generator subsets (Spearman ρ = 0.91), same-family regression coefficient (per one summary).
- (c) Relevance: **Medium**. Closest analogue to "generation-only channel with programmatic ground truth". Code, not language.
- (d) Threats: preprint; three generators is a small sample for a family effect; the coefficient could not be verified.

**BenchBench (arXiv 2603.20807, preprint, Mar 2026)**
- (a) Design: multiple LLMs design benchmark items and multiple LLMs answer them (designer x answerer matrix).
- (b) Measurement: family-effect estimates in the matrix.
- (c) Relevance: **Medium**. The matrix design is the right way to *test* our generator-family bias: cross every paraphraser family with every system family.
- (d) Threats: preprint; aggregate "modest" can hide large specific pairs.

### Inferences
- In our candidate design, labels come from templates and LLMs only paraphrase. That removes the stronger channel (LLM-as-evaluator) identified by Xu et al. The residual risk is *stylistic*: paraphrases written in a GPT-like or Claude-like register may be easier for LLMs of that family to parse. Testing for this needs a per-paraphraser-family x system-family breakdown (BenchBench-style matrix), plus a template-only subset as an unbiased control.
- Xu et al.'s low-resource finding suggests the risk *rises* for Singlish/Hokkien/Malay code-mixing, because generators differ most in ability there. Paraphrases should be checked for naturalness by Singlish speakers, and models from the system-under-test families should be excluded from paraphrasing, as planned.
- Excluding families under test helps but is not sufficient. If all paraphrasers are frontier LLMs, the paraphrase subset may still favour LLMs *as a class* over classical/fine-tuned models (the IR finding that LLM judgments favour LLM-based systems). So also report a template-only subset and a human-written subset.

### Gaps
- No study found that quantifies generator-family bias for *closed-label text classification or extraction* with programmatic ground truth.
- No study found on generator-family bias for code-switched or Singlish text specifically.
- I could not verify the DevBench same-family coefficient or the SILENCER results.

---

## 3. Training classical/small models on template- or LLM-generated data and testing on different distributions (template leakage, compositional splits, held-out templates)

### Takeaway
Models trained on grammar- or template-generated data can score near-perfectly in-distribution and collapse on held-out structures. On COGS, in-distribution accuracy is 96–99% but compositional generalisation accuracy is 16–35%, and highly seed-sensitive. Random splits of template-generated data therefore measure template memorisation, not generalisation. Held-out templates, held-out slot values (locations) and held-out combinations are needed, and overlap should be checked at the *syntactic-template* level, not just by exact string match. Synthetic training data is also noisier, less diverse and differently distributed than real data.

### Cited Findings
- COGS (Kim & Linzen, EMNLP 2020): Transformers and LSTMs reach near-perfect in-distribution accuracy (96–99%) but much lower generalisation accuracy (16–35%), with high sensitivity to random seed. — [COGS, ar5iv 2010.05465](https://ar5iv.labs.arxiv.org/html/2010.05465)
- SCAN (Lake & Baroni): on the add-jump split (a primitive seen in isolation must be composed at test time), standard seq2seq models generalise poorly. One summary cites a GRU with attention as the best reported at ~12.5%; another source says the best LSTM stayed below 39% even with extra examples. **[conflicting figures; both far below random-split accuracy]** — [Russin et al., arXiv 1904.09708](https://arxiv.org/pdf/1904.09708); [arXiv 2007.08970](https://arxiv.org/pdf/2007.08970.pdf)
- Shaib et al. (EMNLP 2024; arXiv Jul 2024), "Detection and Measurement of Syntactic Templates in Generated Text": models memorise training-data templates and then generate them. A syntactic (POS-sequence) memorisation measure finds 6.4% memorised vs 5.3% by exact text match, so surface-form checks undercount structural memorisation. — [arXiv 2407.00211](https://arxiv.org/pdf/2407.00211)
- A multimodal instruction-template study (preprint, Dec 2024) evaluates on templates written by hand *outside* the generator's template space, as a held-out set, to separate generalisation from memorisation. The v1 and v3 versions word the conclusions differently. — [arXiv 2412.08307 v3](https://arxiv.org/html/2412.08307v3); [v1](https://arxiv.org/html/2412.08307v1)
- ICLR 2025 ("The Pitfalls of Memorization"): when a model has near-perfect training accuracy, only held-out data reveals whether it learned generalisable patterns or spurious correlations and memorisation. — [ICLR 2025 paper](https://proceedings.iclr.cc/paper_files/paper/2025/file/d5ae1c5167be330b90f4c0a1eed7f8f0-Paper-Conference.pdf)
- "Data Generation Using LLMs for Text Classification: An Empirical Case Study" (preprint, Jul 2024): LLM-generated data is usually noisy and differently distributed from raw data, which hampers training. Diversity usually helps, but its effect diminishes when synthetic data is mixed with raw data. — [arXiv 2407.12813](https://arxiv.org/html/2407.12813v1)
- "Not All LLM-Generated Data Are Equal" (preprint, Oct 2024) simulates imperfect LLM data with random label swaps and duplicates and proposes loss reweighting. It treats label noise as an expected property of LLM-generated data. — [arXiv 2410.21526](https://arxiv.org/html/2410.21526)
- Li et al. 2023: real data is consistently more diverse than synthetic data, and the diversity gap tracks task subjectivity. — [arXiv 2310.07849](https://arxiv.org/pdf/2310.07849)
- Hupkes et al. (Nature Machine Intelligence 2023) propose a taxonomy of generalisation research in NLP covering motivation, generalisation type, shift type, shift source and shift locus. It can be used to state explicitly which shift a held-out split tests. **[canonical, not re-fetched]** — [Nature Machine Intelligence](https://www.nature.com/articles/s42256-023-00729-y)

### Methodology cards
**COGS (Kim & Linzen, EMNLP 2020, peer-reviewed)**
- (a) Design: synthetic English sentences from a grammar with programmatic logical-form labels (fully synthetic ground truth). The generalisation set holds out specific lexical and structural combinations.
- (b) Measurement: exact-match accuracy in-distribution vs on the generalisation set, across random seeds (variance reported).
- (c) Relevance: **Medium**. Not classification, but it is the canonical demonstration of what our candidate design is meant to guard against: grammar/template data plus random split gives inflated scores, and held-out combinations reveal the gap.
- (d) Threats: synthetic language is simpler than chat; models are pre-2021 seq2seq (pretrained models do better).

**Shaib et al. 2024 (EMNLP 2024)**
- (a) Design: model-generated text analysed for repeated POS-sequence "syntactic templates" and traced to training data.
- (b) Measurement: template rates and memorisation rates (syntactic vs exact match).
- (c) Relevance: **Medium**. Gives a concrete tool for (i) measuring how repetitive LLM paraphrases are and (ii) checking structural train/test template overlap beyond n-gram dedup.
- (d) Threats: English, general-domain; POS tagging of Singlish is itself unreliable.

**Building-function tweets synthetic oracle (arXiv 2503.22856 / CEUR-WS Vol-3969, 2025)**
- (a) Design: clean synthetic "oracle" tweets with known labels, used to isolate the effect of noise. Models trained on them are tested on real noisy tweets.
- (b) Measurement: classification performance on synthetic vs real (metric not verified).
- (c) Relevance: **High**. Short, noisy social-media text with custom labels: clean-synthetic-trained models generalised poorly to real noisy text.
- (d) Threats: workshop venue; single domain; small scale (not verified).

### Inferences
- Splits for our benchmark should hold out, at minimum: (i) whole templates (sentence frames), (ii) location values *and* location formats (block/street/postal-code/mall names), (iii) event-type combinations and counts within a message (e.g., multi-event messages pairing types never paired in training), and (iv) realis cue forms (new request or plan phrasings). This mirrors COGS-style held-out combinations.
- Overlap between train and test should be measured structurally (POS or abstracted template IDs, Shaib et al.), not just by string dedup, because paraphrases of a training template can leak its structure into the test set.
- Fine-tuned and classical models trained on the generator's train split will benefit from template familiarity, and zero-shot LLMs will not. Comparisons on an in-template test split therefore favour trained models. Report in-template and held-out-template results separately; the gap is itself a key result.
- Run multiple seeds for trained models (COGS shows high seed variance under compositional shift).

### Gaps
- No study found on held-out-template evaluation specifically for intent/event classification on chat, with numbers.
- No quantified label-noise rate for LLM paraphrases of templated sentences was found. It has to be measured with a human audit in our own pipeline.

---

## 4. Behavioural testing best practices (CheckList, contrast sets, noise injection) and how to apply them to code-switched chat

### Takeaway
CheckList provides the test taxonomy: Minimum Functionality Tests (MFT), Invariance tests (INV) and Directional expectation tests (DIR), organised by capability (vocabulary, taxonomy, robustness/typos, NER, temporal, negation, etc.). Contrast sets show that minimally edited, label-flipping items reveal drops of up to 25% that i.i.d. tests hide. SGHateCheck shows this approach already works for Singlish: 28 Singlish functional tests, templates translated by LLM and then refined by humans, and explicit spelling-variation tests. Typo and character-noise studies show drops ranging from ~2 points for top models to ~15 points (66.7% to 51.0%) for small models with 5% of words typo'd, so noise must be tested per model.

### Cited Findings
- CheckList (Ribeiro et al., ACL 2020) is task-agnostic behavioural testing inspired by software engineering. Its negation test template is "I {NEGATION} {POS_VERB} the {THING}", with one reported failure rate of 76.4%. A secondary summary reports commercial sentiment models failing 76–100% of negation tests. **[range unverified]** — [ACL Anthology](https://aclanthology.org/2020.acl-main.442/); [author PDF](https://homes.cs.washington.edu/~marcotcr/acl20_checklist.pdf)
- CheckList found models highly sensitive to irrelevant additions (URLs, Twitter handles), minor typos, and name changes. — [CheckList PDF](https://aclanthology.org/2020.acl-main.442.pdf); [GitHub tooling](https://github.com/marcotcr/checklist)
- From the CheckList abstract: in a user study, NLP practitioners using CheckList created about twice as many tests and found almost three times as many bugs as users without it. A team behind a commercial sentiment model found new, actionable bugs in an extensively tested model. **[canonical abstract claim; the search snippets did not show it]** — [ACL Anthology](https://aclanthology.org/2020.acl-main.442/)
- Contrast sets (Gardner et al., Findings of EMNLP 2020): dataset authors manually perturb test instances in small but meaningful ways that usually flip the gold label. Across 10 NLP datasets, model performance is significantly lower on contrast sets than on original test sets, by up to 25%. The drop is largest on the *consistency* metric (whether all items in a contrast set are right). Contrast sets should be built *without a model in the loop* so they are not biased toward a particular model's quirks. — [ACL Anthology](https://aclanthology.org/2020.findings-emnlp.117); [arXiv 2004.02709](https://arxiv.org/abs/2004.02709v2)
- SGHateCheck (Ng et al., WOAH 2024) has 28 functional tests for Singlish, 26 for Mandarin and 21 each for Malay and Tamil, totalling 21,152 cases (15,052 hateful, 6,100 non-hateful). It extends HateCheck/Multilingual HateCheck. Templates were translated into Singlish, Malay and Tamil with LLMs (e.g., ChatGPT) or Google Translate, then refined by human annotators. The Singlish suite includes spelling-variation tests (omissions, leet speak; F23–F34) and contrastive tests separating hateful profanity from colloquial non-hateful profanity. — [ACL Anthology](https://aclanthology.org/2024.woah-1.24); [arXiv 2405.01842](https://arxiv.org/abs/2405.01842v1); [GitHub](https://github.com/Social-AI-Studio/SGHateCheck)
- SEAHateCheck (arXiv Mar 2026, preprint) extends this functional-testing approach to six Southeast Asian countries and refines SGHateCheck's methods. — [arXiv 2603.16070](https://arxiv.org/abs/2603.16070)
- Zhang, Cahyawijaya, Cruz, Winata, Aji (EMNLP 2023) benchmark multilingual LLMs on code-switched sentiment analysis, MT, summarisation and word-level language ID. Fine-tuned smaller models substantially outperform the largest prompted multilingual LLMs. Closed models such as ChatGPT reach scores comparable to fine-tuned models, but the authors call those results uninterpretable because the models are closed. Multilingualism does not imply code-switching proficiency. — [ACL Anthology](https://aclanthology.org/2023.emnlp-main.774); [arXiv 2305.14235](https://arxiv.org/abs/2305.14235v2)
- Brittlebench (preprint, Mar 2026): word-level edits such as typos and spacing cut accuracy by several points even for the largest models. Claude 4.5 Opus drops ~2% on MMLU with simple character-level typos. — [arXiv 2603.13285](https://arxiv.org/html/2603.13285v1)
- Character-level perturbation study (preprint, Oct 2025): Llama 3.1-70B drops from 93.6% to 88.3% under heavy noise, while Qwen3-30B stays near its clean score. — [arXiv 2510.14365](https://arxiv.org/html/2510.14365)
- A typo benchmark reports that typos in 5% of words reduce Llama 3.1 8B mean MMLU accuracy from 66.7% to 51.01%. **[arXiv ID uncertain: the search summary gave 2609.06396 but linked 2606.26396]** — [arXiv 2606.26396](https://arxiv.org/pdf/2606.26396)
- Character perturbations hurt multi-step reasoning most: accuracy below 0.40 at high severity vs 0.74 clean (preprint, Aug 2026). — [arXiv 2608.22140](https://arxiv.org/html/2608.22140v1)
- LANTERN (preprint, Sep 2026): drops depend on model and dataset. Phi-3.5-mini loses ~10.6% on one structured task, and some models gain slightly on others. — [arXiv 2609.07309](https://arxiv.org/pdf/2609.07309)
- A keyboard-derived Korean jamo-typo benchmark finds that parameter scaling alone does not fix script-specific typo brittleness. This argues for writing-system-specific noise models, which would include Chinese characters mixed into Singlish. — [arXiv 2608.30229](https://arxiv.org/pdf/2608.30229)

### Methodology cards
**CheckList (Ribeiro et al., ACL 2020 best paper)**
- (a) Design: template-generated test cases with programmatic labels (MFT) and perturbation tests (INV/DIR) on sentiment (commercial APIs plus BERT/RoBERTa), duplicate-question detection and reading comprehension; user studies with practitioners.
- (b) Measurement: failure rate per test (% of cases failing), not aggregate accuracy; no CIs or significance tests reported in the material seen; no speed.
- (c) Relevance: **High** (methodology). MFT/INV/DIR map directly onto our needs: MFTs for each event type and realis cue, INV for typos/particles/code-switching, DIR for adding a second event.
- (d) Threats: template tests have low lexical diversity, and failure rates depend on which templates the authors wrote. They are diagnostic, not estimates of real-world accuracy.

**Contrast sets (Gardner et al., Findings of EMNLP 2020)**
- (a) Design: expert-written minimal edits of real test items across 10 datasets; labels by humans (real labels).
- (b) Measurement: accuracy on original vs contrast sets, plus contrast consistency (all items in a set correct).
- (c) Relevance: **High**. Realis is a minimal-edit phenomenon ("PO liao" vs "pls PO" vs "PO tmr" vs "cannot PO"), so contrast sets plus a consistency metric suit our factuality dimension.
- (d) Threats: expensive to write; the edits reflect the authors' intuitions; and if contrast sets are built with a model in the loop, they become biased toward that model's quirks.

**SGHateCheck (Ng et al., WOAH 2024)**
- (a) Design: 21,152 functional test cases from templates for Singlish, Malay, Mandarin and Tamil. LLM/MT translation of templates, then human refinement; labels from templates and verified by humans.
- (b) Measurement: per-functionality accuracy of hate-speech classifiers and LLMs (details not verified); no speed.
- (c) Relevance: **High** on method and locale. It is the nearest published precedent for our design (templates, then an LLM converts to Singlish, then human refinement, then functional tests including spelling variation), but the domain is hate speech.
- (d) Threats: LLM-translated Singlish may sound unnatural; template artefacts; a hate-speech label set is not an event label set.

**Zhang et al. 2023, "Multilingual LLMs Are Not (Yet) Code-Switchers" (EMNLP 2023)**
- (a) Design: existing human-labelled code-switched benchmarks (real data) for 4 tasks; prompted LLMs vs fine-tuned smaller models.
- (b) Measurement: task metrics (e.g., F1 for sentiment); significance details not verified; no speed.
- (c) Relevance: **High**. It is a direct LLM vs fine-tuned comparison on real code-switched text. It does not cover Singlish courier chat, extraction, or 2025–26 models.
- (d) Threats: 2023-era LLMs; the closed models cannot be inspected.

**Typo-robustness studies (Brittlebench 2603.13285; 2510.14365; 2606.26396; LANTERN 2609.07309; all preprints 2025–2026)**
- (a) Design: synthetic character/word perturbations injected into existing benchmarks (mostly MMLU-style QA) with original labels kept.
- (b) Measurement: accuracy drop vs clean; perturbation severity levels; mostly no CIs in the snippets seen.
- (c) Relevance: **Medium**. They show that the drop varies by model, so noise has to be tested per system. But the perturbation recipes are generic (not Singlish-style abbreviations such as DP for DO).
- (d) Threats: different recipes make results non-comparable; QA tasks with long contexts are not short chat.

### Inferences
- Map CheckList to our task (illustrative test families):
  - MFT per event type with canonical Singlish forms: "PO liao at Blk 123", "DO done @ Tampines Hub", "cust no show", "parcel missing cannot find", "RTS liao".
  - MFT per realis cue as negative cases: requests ("pls PO at 3pm"), plans/future ("tmr then DO"), questions ("DO already ah?"), conditionals ("if cust not in then RTS"), habitual/generic statements.
  - INV for typos and acronym variants (DP/DO, P/U, "picked", "pickup liao"), for sentence-final particles (lah/leh/lor/liao/meh), for Malay/Hokkien insertions (sudah, habis, boleh, buay, jialat), for added Chinese characters (已, 送了), and for casing/emoji/punctuation.
  - DIR: adding a second event clause should add exactly one event; changing "pls PO" to "PO liao" should flip to PICKED_UP.
  - Taxonomy: synonyms of each event type and location-type variants.
- Treat realis as a contrast-set dimension. Each base message gets an ACTUAL version and OTHER versions (requested/planned/negated/question/conditional), and *contrast consistency* is reported. Following Gardner et al., these should be written by humans or templates, not by the systems under test.
- Negation needs care in the label design. "Cannot PO, cust no show" is an *actual* NOT_PICKED_UP_NO_SHOW event, while "don't PO first" is a non-event instruction. ERE would call the negated pickup OTHER, but our schema re-types it as a different actual event. These cases should be an explicit MFT family.
- Noise injection should be calibrated to a Singlish noise model (vowel dropping, phonetic spelling, keyboard-adjacent errors, acronym confusion) with severity levels, and reported as accuracy-vs-severity curves per model, since robustness differs widely between models.

### Gaps
- No published Singlish typo/abbreviation noise model or noise benchmark was found.
- No CheckList-style suite for logistics or courier messaging was found.
- No direct 2025–2026 study comparing fine-tuned small models vs frontier LLMs on Singlish *extraction* tasks was found.

---

## 5. How event factuality corpora define actual vs planned/requested/hypothetical events, model accuracy, and typical confusions

### Takeaway
Two traditions exist. (1) FactBank-style categorical factuality: certainty x polarity, e.g., CT+, CT-, PR+/-, PS+/-, Uu. Rudinger et al. 2018 and UW/MEANTIME/UDS-IH2 map these onto a [-3, +3] scale. (2) ERE/TAC KBP realis: ACTUAL vs GENERIC vs OTHER, where OTHER covers future, hypothetical, negated, uncertain, failed and conditional events. Our "only actual reports count" rule is essentially ERE ACTUAL vs OTHER (with GENERIC possible for habitual statements). Performance on the non-actual classes is poor even today: on MAVEN-FACT, GPT-4 reaches ~40–43% macro F1 and the best fine-tuned model ~47.6%. The dataset is 93.7% factual, and GPT-4 scored 0.0 F1 on the tail classes in one analysis. TAC KBP realis F1 for top systems was ~42–49 (joint with nugget detection).

### Cited Findings
- Rich ERE assigns each event mention a realis value of ACTUAL, GENERIC or OTHER. ACTUAL means asserted events that occurred. GENERIC means habitual or non-specific events (not a specific event with a known or unknown time/place). OTHER is the catch-all, including failed events, future events, conditional statements, and all other non-generic variations; the LDC overview lists future, hypothetical, negated and uncertain mentions. Example: "will travel [OTHER] to Europe next week" vs "is on a 5-day trip [ACTUAL]". Relations use ASSERTED/OTHER, and future/hypothetical/conditional (but not negated) relations are annotated. — [Rich ERE v4.2 summary (NIST TAC)](https://tac.nist.gov//2016/KBP/guidelines/summary_rich_ere_v4.2.pdf); [From Light to Rich ERE, EVENTS 2015](https://aclanthology.org/W15-0812.pdf); [TAC KBP 2015 event task description (LDC)](https://catalog.ldc.upenn.edu/docs/LDC2020T13/Event_Mention_Detection_and_Coreference-2015-v1.1.pdf); [TAC 2017 overview](https://hunterhector.github.io/files/papers/Mitamura,_Liu,_Hovy_-_2018_-_TAC_2017.pdf)
- TAC KBP 2015 event nugget realis results: the TU Darmstadt system had an official realis F1 of 49.16, ranked 1st of 14 submissions. UTD reported 45.21 and UMBC 18.09. — [TU Darmstadt 2015](https://download.hrz.tu-darmstadt.de/media/FB20/Dekanat/Publikationen/UKP/2015_TAC_Event_Nugget_Detection.pdf); [UTD 2015](https://tac.nist.gov/publications/2015/participant.papers/TAC2015.UTD.proceedings.pdf); [UMBC 2015](https://tac.nist.gov/publications/2015/participant.papers/TAC2015.UMBC.proceedings.pdf)
- TAC KBP 2016: UMBC realis F1 ~24 (23.82/24.04). The best mention-type detection system scored 46.99. — [UMBC 2016](https://tac.nist.gov/publications/2016/participant.papers/TAC2016.UMBC.proceedings.pdf); [2016 Event Nugget overview](https://tac.nist.gov/publications/2016/additional.papers/TAC2016.KBP_Event_Nugget_overview.proceedings.pdf)
- TAC KBP 2017: TAMU realis F1 42.47, "marginally below" the best 2016 realis score. — [TAMU 2017](https://tac.nist.gov/publications/2017/participant.papers/TAC2017.TAMUNLP.proceedings.pdf)
- FactBank (Saurí & Pustejovsky 2009) annotates event factuality *relative to a source* using certainty (CT, PR, PS, U) x polarity (+, -, u). **[canonical, not re-fetched]** — [Language Resources and Evaluation, DOI](https://doi.org/10.1007/s10579-009-9089-9). UW (Lee et al. 2015) uses crowdsourced continuous ratings, **[canonical, not re-fetched]** — [ACL Anthology D15-1189](https://aclanthology.org/D15-1189/). MEANTIME is a multilingual news corpus with factuality attributes, **[canonical, not re-fetched]** — [ACL Anthology L16-1699](https://aclanthology.org/L16-1699/)
- Rudinger, White, Van Durme (NAACL 2018), "Neural models of factuality": they unify FactBank, UW, MEANTIME and the new UDS-IH2 on a [-3, 3] scale and report state-of-the-art results except UW MAE. Best rows (MultiSimp, trained with UDS-IH2), MAE/Pearson r: L-biLSTM(2) gets FactBank 0.377/0.828, UW 0.508/0.722, MEANTIME 0.367/0.469, UDS-IH2 0.965/0.771; H-biLSTM(2) gets FactBank 0.393/0.820, UW 0.481/0.749, MEANTIME 0.374/0.495, UDS-IH2 0.969/0.760. MEANTIME correlations are much lower (~0.47–0.50). UDS-IH2 annotators were told to mark *future events as not having happened*. **[snippet tables partly garbled]** — [ACL Anthology N18-1067](https://aclanthology.org/N18-1067/); [arXiv 1804.02472](https://arxiv.org/html/1804.02472v1)
- Adding BERT representations (2019 follow-up) lowers MAE on most datasets, e.g., L-biLSTM(2)-MultiSimp w/UDS-IH2+BERT: FactBank 0.343/0.855. — [arXiv 1907.03227](https://arxiv.org/pdf/1907.03227)
- Jiang & de Marneffe (TACL 2021), "He Thinks He Knows Better than the Doctors: BERT for Event Factuality Fails on Pragmatics": BERT-based factuality models fail on pragmatic phenomena (details not retrieved). — [TACL / MIT Press](https://direct.mit.edu/tacl/article/doi/10.1162/tacl_a_00414/107616/He-Thinks-He-Knows-Better-than-the-Doctors-BERT); [arXiv 2107.00807](https://arxiv.org/html/2107.00807)
- MAVEN-FACT (Li et al., Findings of EMNLP 2024; arXiv Jul 2024) annotates factuality for 112,276 events, the largest event factuality detection dataset. It uses 5 classes (CT+, CT-, PS+, PS-, Uu) and annotates supporting words for PS+, PS- and CT-. GPT-3.5 pre-annotated the data and humans then annotated it carefully; inter-annotator agreement (accuracy) is 96.1%. LLMs significantly underperform fine-tuned models, especially on non-CT+ classes, and even GPT-4 achieves only 42.8% macro F1. Event arguments and relations help fine-tuned models but not LLMs. CoT prompting helps LLMs. — [arXiv 2407.15352](https://arxiv.org/html/2407.15352v1); [Findings EMNLP 2024 PDF](https://aclanthology.org/2024.findings-emnlp.651.pdf)
- Reported GPT-4 macro F1 differs by setting (40.2, 42.5 and 42.8 in different tables). A secondary summary says the best fine-tuned model (DMBERT) reaches 47.6% macro F1. Models do worse at predicting the supporting words than the labels. **[unverified secondary]** — [Lacuna summary](https://lacuna.tiptreesystems.com/work/maven-fact-a-large-scale-event-factuality-detection-dataset/wrk_62770c0962d79fa39f60dd0a299a2d9f); [Moonlight review](https://www.themoonlight.io/review/maven-fact-a-large-scale-event-factuality-detection-dataset)
- An ACL 2026 short paper notes that MAVEN-FACT is 93.7% factual, 4.2% uncertain and 2.1% counterfactual. GPT-4 scores 94.4 head-class F1 but 0.0 tail-class F1, so aggregate scores hide the failures on rare classes. — [ACL 2026 short paper](https://aclanthology.org/2026.acl-short.7.pdf)

### Methodology cards
**Rich ERE / TAC KBP Event Nugget (LDC/NIST, 2015–2017)**
- (a) Design: real English (and Chinese/Spanish) newswire and discussion-forum text; expert LDC annotation of event nuggets with type, subtype and realis (ACTUAL/GENERIC/OTHER).
- (b) Measurement: official scorer F1 for span, type, realis and type+realis over matched nuggets; no CIs in the participant papers seen; no speed.
- (c) Relevance: **High** for label definitions; **Medium** for numbers. ACTUAL vs OTHER is our "happened vs requested/planned" distinction, and discussion-forum text is informal, though not chat.
- (d) Threats: realis F1 is joint with nugget detection, so it understates realis classification accuracy given correct triggers; scorer versions changed across years; the systems are pre-transformer.

**Rudinger et al. 2018 (NAACL 2018)**
- (a) Design: four real-text corpora (FactBank, UW, MEANTIME, UDS-IH2), all with human labels on, or mapped to, a [-3, 3] scale. UDS-IH2 was crowdsourced and is twice the size of the next largest.
- (b) Measurement: MAE and Pearson r per corpus; multi-task variants; significance markers (dagger) in tables.
- (c) Relevance: **Medium**. It shows that factuality is graded and that corpora disagree on conventions (e.g., UDS-IH2 treats future events as not happened, which matches our rule).
- (d) Threats: regression framing vs our categorical need; news/web text.

**MAVEN-FACT (Findings of EMNLP 2024)**
- (a) Design: 112,276 events in English Wikipedia-style documents (MAVEN base); LLM pre-annotation, then human annotation with 96.1% agreement (labels are human-verified, real text).
- (b) Measurement: macro F1 (plus per-class) for fine-tuned models (e.g., DMBERT) and LLMs (GPT-3.5/GPT-4, with and without CoT); supporting-word prediction; no CIs seen.
- (c) Relevance: **High** for the comparison design (fine-tuned vs LLM on factuality) and the imbalance warning; **Low** for text register (encyclopedic, not chat).
- (d) Threats: LLM pre-annotation may bias labels toward LLM judgments; extreme imbalance makes macro F1 unstable; GPT-4 numbers vary by setting.

### Inferences
- Use ERE's definition explicitly in our annotation guide. ACTUAL = asserted to have happened. OTHER = requested, planned/future, conditional, question, negated-without-replacement, uncertain ("think DO already?"), failed attempts unless mapped to a NOT_PICKED_UP type. GENERIC = habitual ("usually I DO at guardhouse"). Only ACTUAL produces events. UDS-IH2's "future = not happened" convention supports this choice.
- Expect the main confusions to be OTHER items predicted as ACTUAL. Bare acronyms with time expressions ("PO 3pm") are ambiguous between a report and a plan, and particles and aspect markers ("liao", "already", "done", "sudah") carry the realis signal. *This is an inference from the MAVEN-FACT finding that non-CT+ classes are hardest, plus ERE definitions; I found no confusion matrix for chat.*
- Design the test set so non-actual items are not rare. MAVEN-FACT's 93.7% factual skew let GPT-4 reach 0.0 tail F1 unnoticed. Report realis-specific precision/recall (e.g., false-event rate on OTHER items) alongside event F1.
- Short chat has no long context, so realis must come from local cues. That may make the task easier than news factuality (where source embedding, "X said Y might...", is the hard part), but harder when cues are missing, as in "PO Blk 123". Some genuinely ambiguous items should be labelled as such or excluded, with the policy documented.

### Gaps
- Exact FactBank, UW and MEANTIME label inventories and inter-annotator agreement were not re-retrieved (canonical references only).
- No published confusion matrices for realis (ACTUAL vs OTHER vs GENERIC) were found in the accessible snippets.
- No factuality or realis dataset for chat, SMS or code-switched text was found.
- No 2025–2026 frontier-LLM results on ERE realis were found.

---

## 6. Evaluation and statistics practice for multi-label + span extraction, and fair latency/throughput measurement

### Takeaway
Event-extraction scores are often non-comparable because of preprocessing differences, output-space differences, and scoring with gold triggers (Peng et al. 2023). Strict span matching under-credits LLMs, which paraphrase spans (Han et al. 2023). So report strict *and* lenient matching under one shared scorer. Use paired tests (McNemar for paired binary outcomes, paired bootstrap for F1), following Dror et al. 2018, who found significance testing often ignored or misused in ACL/TACL 2017 papers. For speed, follow MLPerf's separation of scenarios: SingleStream (batch=1, p90 latency), Server (Poisson arrivals, throughput under a tail-latency bound), and Offline (throughput). Add warm-up, separate network time for APIs (Artificial Analysis notes that TTFT includes network latency), and repeat measurements over time.

### Cited Findings
**Accuracy and statistics**
- Peng et al. (Findings of ACL 2023), "The Devil is in the Details: On the Pitfalls of Event Extraction Evaluation", identify three pitfalls. (1) Data preprocessing differences make results on the same dataset non-comparable. (2) Output-space differences between paradigms (classification vs generation) make results non-comparable. (3) Missing pipeline evaluation: argument extraction is sometimes scored with gold triggers. They release a consistent framework, OmniEvent. — [ACL Anthology](https://aclanthology.org/2023.findings-acl.586); [arXiv 2306.06918](https://arxiv.org/html/2306.06918v2). The follow-up TextEE standardises EE reevaluation — [arXiv 2311.09562](https://arxiv.org/html/2311.09562v3)
- Han et al. (arXiv May 2023; v2 retitled "An Empirical Study on IE using LLMs", adds GPT-4) evaluate ChatGPT on 17 datasets / 14 IE sub-tasks (incl. event extraction) zero-shot, few-shot and with CoT. They find a "huge" gap to SOTA that grows with task difficulty. Few-shot ICL helps but still lags SOTA, and CoT does not guarantee further gains. Hard span matching is unsuitable for LLMs that produce human-like responses, so they propose soft matching. — [arXiv 2305.14450](https://arxiv.org/abs/2305.14450); [v2](https://arxiv.org/html/2305.14450v2)
- Dror, Baumer, Shlomov, Reichart (ACL 2018) survey ACL and TACL 2017 empirical papers and conclude that significance testing is often ignored or misused. They propose a protocol for choosing tests: McNemar's exact test on discordant pairs for paired binary outcomes, and bootstrap resampling that preserves the pairing. A task-to-test appendix and code are provided. — [ACL Anthology P18-1128](https://aclanthology.org/P18-1128/); [appendix arXiv 1809.01448](https://arxiv.org/pdf/1809.01448); [code](https://github.com/rtmdrr/testSignificanceNLP)
- Azer et al. (2019) argue that the statistical approach should match the type of claim being made. — [arXiv 1911.03850](https://arxiv.org/pdf/1911.03850)
- McNemar's test for comparing two classifiers on the same test set (Dietterich 1998, on approximate statistical tests for comparing supervised learners). **[canonical, not re-fetched]** — [Neural Computation DOI](https://doi.org/10.1162/089976698300017197). Paired bootstrap for NLP metrics (Berg-Kirkpatrick et al. 2012). **[canonical, not re-fetched]** — [ACL Anthology D12-1091](https://aclanthology.org/D12-1091/)
- Calibration: modern neural networks are miscalibrated, and temperature scaling fitted on a *validation* set is a simple, effective fix; ECE is the standard summary metric. **[canonical, not re-fetched]** — [Guo et al. 2017, arXiv 1706.04599](https://arxiv.org/abs/1706.04599)
- For RLHF LLMs, verbalised confidence (plus temperature scaling) is often better calibrated than raw token probabilities, which are consistently overconfident. ECE is reduced by over 50% on some tasks. — [Tian et al. 2023, arXiv 2305.14975](https://arxiv.org/pdf/2305.14975)
- 2026 work: calibration comparisons between verbalised confidence and token probabilities are sensitive to the measurement protocol. For classification, weighting verbalised confidence digits by their token probabilities ("verbalization logprobs") gives the best AUARC, comparable to the strongest sampling baseline (0.736 vs 0.734) at a fraction of the cost (1.7x vs 6.8x). **[the mapping of each claim to a specific paper among these is uncertain from the snippets]** — [ACL Findings 2026](https://aclanthology.org/2026.findings-acl.1671.pdf); [arXiv 2608.04899](https://arxiv.org/pdf/2608.04899); [arXiv 2605.27752](https://arxiv.org/html/2605.27752)

**Speed and throughput**
- MLPerf Inference (Reddi et al., arXiv 2019 / ISCA 2020) has these scenarios. SingleStream: one sample per query, next query issued after the previous completes, metric = 90th-percentile latency, 1,024 queries minimum in the original rules. Server: Poisson arrivals, metric = QPS within a latency bound at a tail percentile (99th; 262,742 queries in early rules, 270,336 in newer checker settings). Offline: all samples at once, metric = samples/s (≥24,576 samples in 2019; later rules use a 60-second minimum duration). The tail percentile can vary by task (e.g., 97th for MT). Rules have changed over versions, e.g., an Interactive scenario was added. — [MLPerf Inference paper, arXiv 1911.02549](https://arxiv.org/pdf/1911.02549); [LoadGen test_settings.h](https://github.com/mlcommons/inference/blob/master/loadgen/test_settings.h); [LoadGen explainer blog](https://blog.lo0.es/en/posts/mlperf-inference-reading-loadgen-comparability/)
- Artificial Analysis defines TTFT as the time from sending a request to receiving the first token. TTFT includes network latency and therefore depends on server location. Output speed is now measured over the full request duration (including TTFT). Benchmarks run every 6 hours (previously every 3), per the performance methodology page. A third-party blog says ~8 times/day with a 10k-token prompt from a US Google Cloud server **[conflicting/outdated]**. A newer announcement makes "Time per Task" the headline metric across ~1,000 serverless endpoints, with short, document-length and long-context prompts. — [AA performance methodology](https://artificialanalysis.ai/methodology/performance-benchmarking); [AA methodology index](https://artificialanalysis.ai/methodology); [AA announcement on X](https://x.com/ArtificialAnlys/status/2118034157909712992); [third-party blog](https://ai.blocksize.hr/blog/en/llm-speed-latency-tokens-per-second-2026)
- vLLM `bench serve`: `--request-rate` sets the target arrival rate (inf = max-throughput test), `--max-concurrency` caps in-flight requests (unlimited by default), burstiness defaults to 1 (Poisson), and warm-up requests default to 0. Flags differ across versions. — [vLLM benchmark CLI docs](https://docs.vllm.ai/en/latest/benchmarking/cli/); [vLLM serve module docs](https://docs.vllm.ai/en/v0.14.1/api/vllm/benchmarks/serve/)
- An unbounded request rate with no concurrency cap measures queueing, not capacity. — [Tensormesh vLLM guide](https://tensormesh.ai/learn/vllm-benchmark/)
- The first request to a freshly started vLLM server had 2x–5x higher TTFT, which supports discarding warm-up requests. — [py-kvcache, arXiv 2609.11744](https://arxiv.org/pdf/2609.11744)
- A "sequential isolation" protocol restarts the server for each configuration and discards a warm-up window. It notes that unlogged GPU clocks, power, scheduler events and prefix-cache stats remain sources of variance. — [arXiv 2610.09778](https://arxiv.org/pdf/2610.09778)

### Methodology cards
**Peng et al. 2023 (Findings of ACL 2023)**
- (a) Design: re-evaluation of published EE models on ACE/MAVEN-style real annotated corpora under unified preprocessing.
- (b) Measurement: trigger/argument F1 under consistent pipelines; no speed.
- (c) Relevance: **High**. Our comparison mixes classifiers, fine-tuned extractors and generative LLMs, which is exactly the output-space mismatch they warn about.
- (d) Threats: news-domain corpora; seed variance handling not verified.

**Han et al. 2023 (arXiv preprint; v2 adds GPT-4)**
- (a) Design: 17 real human-labelled IE datasets, 14 sub-tasks; ChatGPT/GPT-4 prompting vs reported SOTA fine-tuned results.
- (b) Measurement: F1 under hard vs soft matching; robustness and error analysis; CI use not verified; no speed.
- (c) Relevance: **Medium-High**. LLM vs fine-tuned extraction, plus the span-matching issue. But standard English corpora and older LLMs.
- (d) Threats: SOTA numbers are copied from papers (different preprocessing, the Peng et al. pitfall); prompt sensitivity.

**Dror et al. 2018 (ACL 2018)**
- (a) Design: methodological paper plus a survey of ACL/TACL 2017 empirical papers.
- (b) Measurement: categorises how significance is tested; recommends tests per metric type.
- (c) Relevance: **High** (methodology).
- (d) Threats: the survey is of 2017 practice; it predates the LLM era and does not address clustered/non-i.i.d. synthetic items.

**MLPerf Inference (Reddi et al. 2019/2020; MLCommons rules)**
- (a) Design: standardised workloads (models and datasets fixed) on varied hardware with a LoadGen harness.
- (b) Measurement: scenario-specific metrics (p90/p99 latency, QPS under bound, samples/s), minimum query counts and durations, accuracy targets that must be met.
- (c) Relevance: **High** for protocol (local models); **Low** for numbers.
- (d) Threats: it does not cover remote APIs with network variability; the rules change between versions.

**Artificial Analysis API benchmarking (methodology pages, 2024–2026)**
- (a) Design: repeated live API calls to many providers from a fixed cloud location with standard prompts.
- (b) Measurement: TTFT (incl. network), output tokens/s, end-to-end and now time-per-task, measured several times a day.
- (c) Relevance: **Medium-High** for API-side measurement in our comparison. Its prompts are far longer than chat messages, and it measures from a US location, while our deployment would be in Singapore.
- (d) Threats: commercial methodology that changes over time; location-specific network effects.

### Inferences
- Primary accuracy metric: event-level F1, where a predicted event matches a gold event if the type matches *and* the location matches, under (i) strict exact-span and (ii) lenient (token-overlap or normalised-string) matching. Bipartite matching (e.g., Hungarian on type-and-span agreement) prevents double-counting in multi-event messages. Also report message-level exact match (all events correct), a type-only multi-label F1 (micro *and* macro over the 5 types), and a realis-specific false-event rate on OTHER-only messages. The "none" class should be scored as "no events predicted", not as a sixth label, so micro-F1 is not inflated by easy negatives.
- LLM outputs must be passed through the same JSON-schema validator and normaliser as everyone else (Peng et al.'s output-space pitfall). Invalid JSON counts as a miss and is reported separately.
- Items generated from the same template are not independent. A plain item-level bootstrap will produce CIs that are too narrow. *This is my inference from the i.i.d. assumption behind the bootstrap; I found no source on clustered bootstrap for template-generated test sets.* Use a cluster (template-level) bootstrap for CIs and paired cluster resampling for system comparisons. Use McNemar on message-level exact match for pairwise tests, with Holm/Bonferroni correction across the many system pairs.
- Thresholds and calibration (temperature scaling, decision thresholds for multi-label heads, LLM confidence cut-offs) must be tuned on a dev split that uses *different templates from both train and test* (Guo et al. fit on validation data). Otherwise the held-out-template test is contaminated.
- For speed, measure each system in at least two regimes. (1) Interactive: batch=1 sequential (MLPerf SingleStream style), report p50/p90/p99 end-to-end latency per message. (2) Bulk: Offline throughput (messages/s) at each system's best batch size, plus optionally a Server-style Poisson load at a target QPS with a p99 bound. For APIs, record TTFT and total time, measure network RTT separately (e.g., a minimal request), run from a Singapore-region client at several times of day, and report the distribution. Discard warm-up requests for local servers (the 2–5x first-request TTFT effect).

### Gaps
- No study found that defines a standard evaluation for *multi-event per message plus location span* in chat. The metric definitions above are adapted from EE/IE practice.
- No source found on clustered bootstrap for template-generated test sets (inference only).
- No published head-to-head ECE comparison of fine-tuned classifiers vs LLM verbalised/logprob confidence on the same short-text classification task was found.
- The current Artificial Analysis cadence and prompt-length set conflict across sources.

---

## Evaluation checklist for our benchmark

Each item gives the recommended practice for a rigorous accuracy-and-speed comparison of classical models, fine-tuned models and LLMs on Singlish courier-chat event extraction, then which published studies follow (F) or miss (M) the practice, based on the material accessible here. "Not verified" means the full text could not be checked.

**A. Test-set construction and validity**
1. **Programmatic ground truth for every item. No LLM assigns labels.** LLMs only rewrite surface form, and every rewrite is checked for label preservation.
   - F: CheckList (template labels); SGHateCheck (template labels, human-refined); COGS (grammar labels); DevBench (executable tests).
   - M: Xu et al. MT setup (LLM as testset and evaluator, shown to amplify self-bias); MAVEN-FACT (GPT-3.5 pre-annotation, mitigated by human annotation with 96.1% IAA).
2. **Paraphrase generators from ≥2–3 families, none shared with any system under test. Report results per generator family and as a family x system matrix.**
   - F: DevBench (3 families); RoSE (round-robin across generators); BenchBench (designer x answerer matrix).
   - M: Rahmani et al. (single GPT-4 generator/judge); Xu et al. (each generator evaluated on its own data by design).
3. **Keep a template-only subset and, if at all possible, a human-written subset (Singlish speakers writing realistic driver messages) as unbiased controls. Report synthetic-vs-human ranking correlation (Spearman/Kendall).**
   - F: Rahmani et al. (Kendall tau vs human); 2505.08905 (Spearman/Pearson vs human benchmarks); RoSE (vs human test sets); SynDL.
   - M: most typo-robustness preprints (no real-noise anchor); SGHateCheck (functional tests only, no natural-data anchor; not verified).
4. **Human audit of paraphrase label preservation and naturalness.** Report the audited label-error rate with a CI, and repair or drop bad items. LLMs used for any automatic verification must not share a family with the systems under test.
   - F: SGHateCheck (human refinement of LLM/MT translations); MAVEN-FACT (human annotation after LLM pre-annotation; IAA reported).
   - M: Li et al. 2023 and other synthetic-training studies treat LLM labels as given (not verified); Panickssery et al. show why an LLM verifier from a system-under-test family is unsafe.
5. **Diversity measurement of generated data:** lexical diversity plus syntactic-template repetition (POS-template rates), compared against any real/human anchor.
   - F: Li et al. 2023 (diversity vs real); Shaib et al. 2024 (syntactic templates); Rahmani et al. (query length and word distributions).
   - M: DevBench and typo studies report no diversity diagnostics (not verified).
6. **Class and realis balance by design.** Enough non-actual (requested, planned, negated, conditional, question, habitual) and multi-event items for stable per-class estimates. Report per-class results.
   - F: CheckList and SGHateCheck (balanced per functionality).
   - M: MAVEN-FACT (93.7% factual; GPT-4 tail F1 0.0 hidden in aggregate, per the ACL 2026 analysis).

**B. Splits and leakage**

7. **Held-out templates, held-out location values and formats, held-out event-type combinations and realis cue forms in test (and in a separate dev split). Report in-template vs held-out-template results separately.**
   - F: COGS and SCAN (held-out compositions); multimodal template study 2412.08307 (manually written out-of-space templates).
   - M: random splits over generated data, the default in many synthetic-data studies. COGS shows the cost: 96–99% in-distribution vs 16–35% held-out.
8. **Structural leakage check:** template-ID and POS-sequence overlap between train and test, not just string dedup.
   - F: Shaib et al. 2024 (syntactic memorisation measured beyond exact match).
   - M: most synthetic-classification work (not verified).
9. **Keep the test set private and unpublished until all systems are evaluated** (limits contamination of API models). This is my inference; I found no study that measures it for this setting.

**C. Behavioural suites**

10. **CheckList-style MFT/INV/DIR suites per capability:** each event type; realis cues; negation-as-event (no-show) vs negated instruction; Singlish particles; Malay/Hokkien loanwords; Chinese characters; acronym variants and typos (DP/DO); multiple events; location formats.
    - F: CheckList; SGHateCheck (Singlish spelling-variation tests F23–F34).
    - M: Zhang et al. 2023 and Han et al. 2023 report aggregate scores only.
11. **Realis contrast sets with a contrast-consistency metric,** built without the systems in the loop.
    - F: Gardner et al. 2020 (up to 25% drops; consistency metric).
    - M: TAC KBP and MAVEN-FACT report aggregate realis/factuality F1 without minimal-pair consistency.
12. **Noise-severity curves** with a Singlish-specific noise model, reported per model.
    - F: Brittlebench, 2510.14365 and LANTERN (severity levels, per-model drops).
    - M: all of them use generic perturbations rather than locale- or script-specific noise (except the Korean jamo study, which supports script-specific noise).

**D. Scoring and statistics**

13. **One shared scorer and normaliser for all systems.** JSON-schema validation; invalid outputs counted as errors and reported separately.
    - F: Peng et al. 2023 (OmniEvent); TextEE.
    - M: Han et al. 2023 compare against SOTA numbers reported under other pipelines (the Peng pitfall).
14. **Event-level F1 with strict and lenient location matching,** bipartite matching for multi-event messages, plus message-level exact match, micro *and* macro type-F1, and a realis false-event rate.
    - F: TAC KBP (joint span+realis scoring); Han et al. (soft vs hard matching).
    - M: MAVEN-FACT (label-only macro F1); CheckList (failure rates only).
15. **Paired significance tests and 95% CIs:** McNemar on message-level correctness, and paired *cluster* (template-level) bootstrap for F1 differences, with multiple-comparison correction.
    - F: Dror et al. 2018 (protocol); Rudinger et al. 2018 (significance markers).
    - M: TAC KBP participant reports, MAVEN-FACT and the typo-robustness preprints show no CIs in the material seen. Dror et al. found significance testing often ignored or misused in ACL/TACL 2017 papers. No study found uses cluster-aware resampling for template-generated items.
16. **Seed and run variance:** ≥3–5 seeds for trained models; repeated runs (and fixed temperature) for LLMs.
    - F: COGS (reports high seed sensitivity).
    - M: most LLM-vs-fine-tuned comparisons (Zhang et al., Han et al.; not verified).
17. **Calibration and thresholds tuned only on a dev split of held-out templates.** Report ECE and reliability diagrams for probabilistic models. For LLMs, state whether confidence is verbalised or logprob-based, because results depend on the protocol.
    - F: Guo et al. 2017 (validation-set temperature scaling); Tian et al. 2023; the 2026 calibration-protocol work.
    - M: most of the accuracy studies above report no calibration.

**E. Speed and cost**

18. **Interactive latency: batch=1 sequential, ≥1,000 queries, report p50/p90/p99 end-to-end per message** (MLPerf SingleStream uses p90 and 1,024 queries).
    - F: MLPerf.
    - M: Li et al., Zhang et al., Han et al., MAVEN-FACT and TAC KBP report no speed at all.
19. **Throughput: Offline (messages/s at the best batch size) and Server-style Poisson load at a target QPS with a p99 latency bound and a concurrency cap.**
    - F: MLPerf Server/Offline; vLLM `bench serve` (request rate, concurrency, burstiness).
    - M: an unbounded rate with no concurrency cap measures a queue (Tensormesh guide).
20. **Warm-up and isolation:** discard warm-up requests, restart or isolate per configuration, and log hardware, quantisation, batch size, GPU clocks and cache state.
    - F: the sequential-isolation protocol (2610.09778); the py-kvcache finding of 2–5x first-request TTFT.
    - M: vLLM's default of 0 warm-up requests; the isolation study itself notes unlogged clocks and cache stats.
21. **APIs: measure from the deployment region (Singapore), at several times of day and over several days. Record TTFT, total latency, a separate network RTT, token counts and cost per 1k messages.** Report distributions, not single numbers.
    - F: Artificial Analysis (repeated daily measurement; TTFT incl. network; time per task).
    - M: AA measures from a US location with long prompts, unlike short Singapore-origin chat. No accuracy study above pairs accuracy with latency on the same items.
22. **Report accuracy and speed on the *same* test items and hardware tiers,** and present a Pareto view (accuracy vs p90 latency vs cost) rather than one ranking.
    - This is my inference; none of the cited accuracy studies do it, and MLPerf requires an accuracy target alongside performance.
