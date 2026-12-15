# Generative LLMs (hosted and open-weight) for text classification and structured JSON event extraction

Scope: prompted LLMs used as classifiers or extractors that output JSON. Covers fast/cheap hosted models (Claude Haiku/Sonnet, Gemini Flash, GPT mini-class) and open-weight models served by API (Qwen, Llama, Gemma, Mistral, DeepSeek, gpt-oss). Current as of 15 Dec 2026.

**Retrieval caveat (read first):** in this session, full-text fetches of arxiv.org and aclanthology.org failed (DNS blocked by the session's network allowlist). Every finding below comes from web-search result summaries and snippets of the cited pages, plus, where marked "[not re-verified this session]", well-known paper abstracts I recalled and attached to their canonical URLs. Treat exact numbers as "reported by the cited page, per search summary", and check the PDFs before quoting them in a final report. To re-verify, arxiv.org and aclanthology.org must be allowed in the session's network settings. Several late-2026 model names (Claude Haiku 5.5, Gemini 3.6/3.8 Flash, GPT-5.4 mini/nano, GPT-5.5 Mini, Qwen3.6/3.8, DeepSeek V4.1, GPT-6 Luna) appear only in search results and post-date my training data. They are reported as found, not independently confirmed.

**Model-generation flag:** most peer-reviewed accuracy evidence (2023 to 2025) uses GPT-3.5, GPT-4, GPT-4o, Claude 3, Llama 2/3 and Gemini 1.5. Late-2026 models are stronger, so absolute numbers in older studies are probably pessimistic. The *direction* of findings (fine-tuning beats zero-shot on specialised labels; factuality and modality are hard; dialect text degrades IE) has held in the 2025 to 2026 work found.

---

## Q1. Zero/few-shot LLMs vs fine-tuned BERT-family models on text classification and IE/event extraction: where do LLMs win and lose?

### Takeaway
Across 2023 to 2026, fine-tuned models (RoBERTa/DeBERTa, and especially LoRA-tuned open LLMs) still beat zero-shot prompted LLMs on specialised or convention-heavy labels. The gap is smallest on generic labels such as sentiment. It narrows a lot with a few hundred labels used for prompt optimisation and calibration, rather than training. On IE and event extraction, zero-shot LLMs trail supervised state of the art (SOTA) by a wide margin under strict span matching. Part of that gap is an artefact of how outputs are scored: LLMs extract plausible spans that the gold annotation omits.

### Cited Findings

**Classification: prompted vs fine-tuned**
- The newest and most directly relevant study is Šuppa & Kopčan, "Do We Still Need Fine-Tuned Classifiers? Swapping Typed Decision Models into 24 ACL-Venue Papers" (arXiv preprint 2611.20191, submitted 15 Nov 2026). It takes 24 papers from ACL, EMNLP, NAACL and EACL (2024 to 2026) and replaces each paper's fine-tuned predictor with a training-free "Typed Decision Model" (TypeSafe's Jev). Each paper's splits, label definitions and metrics are kept. The same requests are run through three other vendors' models, reported as Cloudflare Clef, Microsoft-Decision-1 and OpenAI "GPT-6 Luna Decisions". Prompts are tuned with a GEPA-style search to match the original papers' effort — [arXiv abs](https://arxiv.org/abs/2611.20191); [TDM-Gauntlet repo](https://github.com/NaiveNeuron/TDM-Gauntlet)
  - Reported result: fine-tuned encoders (RoBERTa/DeBERTa) closed about 59% of the gap on the same labels, and LoRA fine-tuning of an open LLM (Qwen3.8-27B) closed about 97%. With 500 labels and a validation split, calibration and optimised questions closed most of the gap without training, roughly matching a fine-tuned encoder. Fine-tuning remains the most accurate option, but a zero-shot prompt is often enough for plain labels — [deeplearn.org summary](https://deeplearn.org/arxiv/871472/do-we-still-need-fine-tuned-classifiers); [Global Research Space summary](https://globalresearchspace.com/space?star=https%3A%2F%2Farxiv.org%2Fabs%2F2611.20191). (The exact definition of "the gap", meaning which baseline counts as 0% and which as 100%, could not be confirmed from the snippets.)
  - Where the decision model lost, the most common cause was an annotation convention that the label name does not state — [deeplearn.org summary](https://deeplearn.org/arxiv/871472/do-we-still-need-fine-tuned-classifiers)
  - Related preprints from the same ecosystem: "Typed Decision Models under Prevalence Shift: Decision Training, Calibration, and Implicit Priors" (2610.26325) and "To Jev or Not to Jev: When Can System-1 Decision Models Replace LLM Judges?" (2611.00505) — [arXivSignals 2610.26325](https://arxivsignals.io/papers/2610.26325); [arXivSignals 2611.00505](https://arxivsignals.io/papers/2611.00505)
- Bucher & Martini (2024): "Fine-Tuned 'Small' LLMs (Still) Significantly Outperform Zero-Shot Generative AI Models in Text Classification". Smaller fine-tuned models (RoBERTa, DeBERTa, Electra, XLNet) consistently and significantly outperform zero-shot GPT-3.5, GPT-4, Claude Opus and BART. The gap is largest on specialised, non-standard tasks — [arXiv 2406.08660](https://arxiv.org/abs/2406.08660)
- Vajjala & Shimangaud (2025), "Text Classification in the LLM Era: Where do we stand?": zero-shot GPT-4 beats few-shot fine-tuning on sentiment. On other tasks, few-shot fine-tuning (SetFit, FastFit) does better, with gains of up to about 10%. Synthetic-data classifiers are a reasonable substitute for labelled data. Large cross-language gaps appear in every setting — [arXiv 2502.11830](https://arxiv.org/abs/2502.11830v1); [alphaXiv overview](https://www.alphaxiv.org/overview/2502.11830)
- "Open, Closed, or Small Language Models for Text Classification?" (2023; GPT-3.5, GPT-4, Llama 2 vs RoBERTa): smaller supervised models can often match or beat far costlier generative LLMs — [arXiv 2308.10092](https://arxiv.org/pdf/2308.10092)
- Bucher & Martini also note that some earlier work had found ChatGPT matching or surpassing fine-tuned models, so the literature is not unanimous. The outcome depends on the task — [arXiv 2406.08660](https://arxiv.org/abs/2406.08660)

**IE / event extraction: prompted vs supervised**
- Han et al. (2023), "Is Information Extraction Solved by ChatGPT?", evaluate ChatGPT on 17 datasets across 14 IE subtasks (zero-shot, few-shot and chain-of-thought) and find a large gap to SOTA. They propose soft matching because strict matching understates ChatGPT. The most common error type was "unannotated spans": plausible extractions missing from the gold labels. Irrelevant context and long-tail types hurt performance strongly. ChatGPT rarely produced invalid outputs — [arXiv 2305.14450](https://arxiv.org/abs/2305.14450v1). A follow-up version repeats the study with GPT-4 on 16 datasets and 14 subtasks and adds three prompt-based fixes — [arXiv 2409.00369](https://arxiv.org/pdf/2409.00369)
- Gao et al. (2023), "Exploring the Feasibility of ChatGPT for Event Extraction": ChatGPT is not robust enough for event extraction, and prompt optimisations did not close the gap — [arXiv 2303.03836](https://arxiv.org/pdf/2303.03836). The abstract reports that ChatGPT reaches on average only about 51.04% of a task-specific model's (EEQA) performance in long-tail and complex scenarios — [arXiv 2303.03836](https://arxiv.org/pdf/2303.03836) [not re-verified this session]
- Li et al. (2023), "Evaluating ChatGPT's Information Extraction Capabilities", cover 7 IE tasks and measure performance, explainability, calibration and faithfulness — [arXiv 2304.11633](https://arxiv.org/pdf/2304.11633.pdf). Per the abstract, Standard-IE performance is poor, OpenIE performance is good, explanations are high quality, but ChatGPT is overconfident (low calibration) — [arXiv 2304.11633](https://arxiv.org/pdf/2304.11633.pdf) [not re-verified this session]
- "GPT Struct Me" (2023, narrative entity extraction): GPT models cannot beat the baselines on event extraction — [arXiv 2311.14583](https://arxiv.org/pdf/2311.14583)

#### Methodology cards (Q1)

**Šuppa & Kopčan 2026 (arXiv 2611.20191): "Do We Still Need Fine-Tuned Classifiers?"**
- (a) Design: 24 published ACL-venue papers (2024 to 2026), packaged as 46 English test sets (TDM-Gauntlet). Labels are each paper's own task-specific labels with the original splits. The prompted system is a training-free Typed Decision Model (Jev) plus three other vendors' models, with GEPA-style prompt optimisation. A 500-label plus validation-split condition is used for calibration and question optimisation. Comparators are fine-tuned RoBERTa/DeBERTa and LoRA-tuned Qwen3.8-27B. Per-test-set train/test sizes were not available in the snippets — [arXiv](https://arxiv.org/abs/2611.20191); [repo](https://github.com/NaiveNeuron/TDM-Gauntlet)
- (b) Measurement: each paper's original metric (a mix of accuracy and F1 variants), reported as "% of gap closed". No confidence intervals or significance tests were visible in the search results. No speed or latency methodology was found.
- (c) Relevance: **High** for the design question (custom labels, prompted vs fine-tuned, a realistic 500-label budget). **Low** for data fit: English, mostly formal, published-benchmark text, not noisy code-switched chat. Span extraction is apparently not covered.
- (d) Limitations: unrefereed preprint. A system from a company (TypeSafe/Jev) is the main subject, and whether the authors are affiliated with it could not be checked. Unverified model names. The definition of "gap" is unclear from the snippets. Published test sets risk contamination.

**Bucher & Martini 2024 (arXiv 2406.08660)**
- (a) Design: four social-science case studies: sentiment in NYT coverage of the US economy, tweet stance on the Kavanaugh nomination, emotion in German political texts, and multi-class stance of nationalist parties on European integration — [arXiv](https://arxiv.org/abs/2406.08660). Labels are custom or task-specific. LLMs were zero-shot (GPT-3.5, GPT-4, Claude Opus, BART NLI); encoders were fine-tuned. Split sizes were not in the snippets.
- (b) Measurement: classification metrics (accuracy and F1 family). The title claims "significantly", which implies some significance testing, but the test used was not confirmed.
- (c) Relevance: **Medium**. Custom labels and specialised tasks resemble ours, but the texts are long and formal, it is single-label, and the models are 2024-era.
- (d) Limitations: zero-shot only (no few-shot or optimised prompts), so it is a lower bound for LLMs. Older models.

**Vajjala & Shimangaud 2025 (arXiv 2502.11830)**
- (a) Design: 32 datasets in 8 languages (4 per language). Compares zero-shot LLMs (Qwen2.5-7B, Aya-Expanse-8B, GPT-4), few-shot fine-tuning (SetFit, FastFit), synthetic-data classifiers and full-data supervised classifiers — [arXiv](https://arxiv.org/abs/2502.11830v1); [alphaXiv](https://www.alphaxiv.org/overview/2502.11830)
- (b) Measurement: classification F1 or accuracy (exact metric not confirmed). Reviews note strong prompt-wording sensitivity — [Moonlight review](https://themoonlight.io/review/text-classification-in-the-llm-era-where-do-we-stand)
- (c) Relevance: **Medium**. It is multilingual and tests few-shot and synthetic data, but uses standard benchmark labels and no code-switched text.
- (d) Limitations: preprint. Small open models plus GPT-4 only. Standard datasets risk contamination.

**Han et al. 2023/2024 (arXiv 2305.14450, 2409.00369)**
- (a) Design: 17 standard IE datasets and 14 subtasks (NER, RE, EE, etc.) with standard benchmark labels. ChatGPT (gpt-3.5) is tested zero-shot, few-shot and with chain-of-thought; GPT-4 in the follow-up — [arXiv](https://arxiv.org/abs/2305.14450v1)
- (b) Measurement: micro-F1 under strict and soft span matching, plus an error taxonomy. CIs not reported in the snippets.
- (c) Relevance: **Medium**. It covers extraction to structured output and the over-extraction error type, but on formal news and Wikipedia text with older models.
- (d) Limitations: old models; strict-match scoring penalises valid paraphrases; contamination of ACE/CoNLL is possible.

**Gao et al. 2023 (arXiv 2303.03836)**
- (a) Design: ACE-style event extraction with ChatGPT and several prompt variants, compared with the supervised EEQA model — [arXiv](https://arxiv.org/pdf/2303.03836)
- (b) Measurement: trigger and argument F1, relative to EEQA.
- (c) Relevance: **Low to Medium**. Early-model evidence on event extraction specifically.
- (d) Limitations: a single early model; prompt engineering limited by 2023 standards.

### Inferences
- For our task, the labels (PICKED_UP vs a request to pick up, DP meaning DO, RTS) are exactly the kind of "annotation convention the label name does not state" that 2611.20191 identifies as the main failure cause. A zero-shot prompt that just lists event names will under-perform. Explicit definitions, contrastive few-shot examples (an actual event vs a plan or request) and a few hundred labelled messages for prompt optimisation and calibration are the minimum.
- A LoRA-tuned open LLM (Qwen-class, 7B to 30B) is likely the accuracy ceiling (about 97% of the gap closed in 2611.20191). A fine-tuned encoder sits in the middle. An optimised and calibrated prompted model with 500 labels is roughly at encoder level. This suggests a three-way bake-off.
- Strict-match F1 on the location span will understate LLMs if gold locations are inconsistently delimited ("Blk 123 AMK" vs "123 Ang Mo Kio Ave 3"). Report both strict and normalised or soft match, following Han et al.

### Gaps
- Exact per-task numbers and the "gap" definition in 2611.20191 could not be retrieved (arxiv.org blocked). Whether its 24 papers include any sequence-labelling or extraction tasks (as opposed to classification only) is unknown.
- No 2025 to 2026 head-to-head was found pitting late-2026 fast models (Haiku 5.x, Gemini 3.x Flash, GPT-5.x mini) against fine-tuned DeBERTa on short chat or social-media messages with custom multi-label schemes.
- No study found reports LLM vs fine-tuned results on *multi-label* event tagging combined with span extraction in a single JSON output.

---

## Q2. How accurate is LLM-based event and argument/slot extraction, including structured-output, JSON-mode and constrained-decoding results?

### Takeaway
Prompted LLM event extraction on ACE05/MAVEN-style benchmarks is consistently well below supervised SOTA, especially for argument roles, long-tail types and complex sentences. Few-shot examples help more than elaborate prompting strategies. Forcing JSON output has task-dependent effects. It can hurt reasoning-heavy tasks, mainly through key ordering and format pressure, but helps or is neutral on classification-style tasks. When the schema puts a reasoning field before the answer, constrained decoding improves downstream accuracy slightly (up to about 4% in JSONSchemaBench).

### Cited Findings
- The Xu et al. survey "Large Language Models for Generative Information Extraction" (Frontiers of Computer Science 2024) splits event extraction into event detection (trigger and type) and event argument extraction (role filling). It lists the main obstacles as misalignment between natural-language output and structured form, hallucination, contextual dependence and compute cost — [arXiv 2312.17617](https://arxiv.org/abs/2312.17617v3)
- A 2025 study of instruction-tuned open models (Llama 3, Qwen 2.5, Gemma, DeepSeek) on ACE/MAVEN-style data found inconsistent zero-shot results, clear gains from few-shot examples, and continued drops on rare or ambiguous event types. The source looks thesis-like, so weight it lightly — [ProQuest 3281642416](https://www.proquest.com/docview/3281642416)
- MAVEN event types are long-tailed: a few types are frequent and most are rare. This is the regime where LLMs degrade — [Continual Event Extraction, arXiv 2310.15470](https://arxiv.org/pdf/2310.15470)
- In a domain-specific study, zeolite-synthesis event extraction (ZSEE, Dec 2025), advanced prompting strategies gave minimal improvement over zero-shot — [arXiv 2512.15312](https://arxiv.org/html/2512.15312)
- DiCoRe (2025), a training-free zero-shot event detection method using LLM reasoning, reports gains over transfer-learning baselines that were fine-tuned on 15 to 30k data points — [arXiv 2506.05128](https://arxiv.org/html/2506.05128v1)
- An OpenIE reasoning-environment method raised ChatGPT's ACE05 event-extraction F1 by 7.4 points (the absolute F1 was not in the snippet) — [arXiv 2310.10590](https://arxiv.org/pdf/2310.10590)
- Zero-shot ED/EE comparisons are hard because papers use different splits and settings, and the MAVEN test set is not public, so many papers report dev-set numbers — [DEGREE / Efficient Zero-shot EE papers, e.g., arXiv 2211.05156](https://arxiv.org/pdf/2211.05156)
- Tam et al. (EMNLP 2024 Industry), "Let Me Speak Freely?", compare three methods: JSON mode (constrained decoding), format-restricting instructions, and a two-step NL-to-format approach. Format restrictions significantly degrade *reasoning*, and stricter constraints degrade it more. In one case, 100% of GPT-3.5-Turbo JSON-mode responses put the "answer" key before the "reason" key, which turned chain-of-thought into direct answering and hurt Last Letter accuracy. On *classification* datasets, however, JSON mode held up and sometimes beat the alternatives, plausibly because constraining the answer space reduces selection and parsing errors — [arXiv 2408.02442](https://arxiv.org/abs/2408.02442); [ACL Anthology](https://aclanthology.org/2024.emnlp-industry.91)
- Counterpoint (vendor): dottxt, the maker of Outlines, published a rebuttal arguing that the degradation came from prompt and parser mismatches, and that structured generation matches or beats unstructured output when prompts are aligned — [dottxt blog "Say What You Mean"](https://blog.dottxt.co/say-what-you-mean.html) [not re-verified this session; vendor-authored]
- JSONSchemaBench (Geng et al., 2025) reports that constrained decoding improves downstream task performance by up to 4%, even on tasks with minimal structure such as GSM8K — [arXiv 2501.10868](https://arxiv.org/abs/2501.10868)

#### Methodology cards (Q2)

**Tam et al. 2024, "Let Me Speak Freely?" (arXiv 2408.02442)**
- (a) Design: reasoning tasks (GSM8K, Last Letter, Shuffled Objects) and classification tasks, all public benchmarks with standard labels. Models include GPT-3.5-Turbo, Gemini 1.5 Flash and Claude 3 Haiku, plus open-weight models. Compares JSON mode, format instructions and two-step NL-to-format — [arXiv](https://arxiv.org/abs/2408.02442). The exact classification datasets were not confirmed in this session.
- (b) Measurement: task accuracy per format. CIs and significance not confirmed. No latency measurement.
- (c) Relevance: **Medium**. It directly tests JSON forcing on classification and shows the key-order pitfall, but uses 2024 models and no extraction spans.
- (d) Limitations: the vendor rebuttal (dottxt) disputes the prompt design. Older models. Parser choices affect the results.

**JSONSchemaBench (Geng et al. 2025, arXiv 2501.10868)**: see the card under Q3.

### Inferences
- For our schema, a field order of `{"evidence"/"rationale" (optional), "events":[{"type","location","is_actual"}]}` should place any reasoning or evidence field *before* the label fields. Otherwise constrained decoding commits to a label first, as in the Tam et al. key-ordering failure.
- Our task is closer to "classification plus short span copy" than to ACE-style multi-role argument extraction. The hard ACE/MAVEN numbers (low argument F1) are probably pessimistic for us. The long-tail finding still applies to rare event types such as MISSING_NOT_FOUND and to rare phrasings.
- Few-shot examples are the most reliable lever according to the sources. Elaborate multi-step prompting adds little (ZSEE).

### Gaps
- Absolute zero-shot and few-shot F1 for late-2026 models on ACE05 or MAVEN triggers and arguments were not found. Most numbers retrieved are relative or 2023-era.
- No benchmark was found for "JSON-mode event extraction from chat messages" or for any multi-event-per-message JSON extraction task with location slots.
- I found no study that measures how accuracy changes with provider-native structured outputs (OpenAI strict, Anthropic structured outputs, Gemini responseSchema) on an IE task specifically.

---

## Q3. How reliable is LLM JSON and schema output, and what do structured outputs and grammar-constrained decoding do to accuracy and speed?

### Takeaway
With modern provider structured-output modes (OpenAI strict json_schema, Anthropic structured outputs, now GA, and Gemini responseSchema) or open-source grammar engines (XGrammar, llguidance/Guidance, Outlines, llama.cpp GBNF), schema-valid output is effectively guaranteed for *supported* schemas. The residual risks are unsupported schema features, first-request compile latency, truncation at max_tokens, and semantically wrong but valid content. Without constraints, older models produced schema-compliant output much less reliably: under 40% for gpt-4-0613 on OpenAI's complex-schema eval. Constrained decoding can also *speed up* generation (up to about 50% in JSONSchemaBench).

### Cited Findings
- OpenAI (Aug 2024): on its internal complex JSON-schema-following eval, gpt-4o-2024-08-06 with Structured Outputs scores 100%, while gpt-4-0613 scores under 40% — [OpenAI blog](https://openai.com/index/introducing-structured-outputs-in-the-api/). JSON mode guarantees valid JSON but not schema adherence; only Structured Outputs (strict) guarantees adherence — [OpenAI docs](https://developers.openai.com/api/docs/guides/structured-outputs)
- Caveats: OpenAI supports only a subset of JSON Schema for speed — [Simon Willison](https://simonwillison.net/2024/Aug/6/openai-structured-outputs). Forum users reported about 97 to 98% adherence with gpt-4o-mini in some setups — [OpenAI forum](https://community.openai.com/t/structured-outputs-not-reliable-with-gpt-4o-mini-and-gpt-4o/918735) — and strict mode failing to enforce the schema in Jan 2025 — [OpenAI forum](https://community.openai.com/t/strict-mode-does-not-enforce-the-json-schema/1104630). These are anecdotes.
- First-request latency: the first request with a new schema incurs schema-processing latency, and later requests use the cached artefact. Forum paraphrases of OpenAI's figure conflict (about 10 to 60 s vs 10 s to 10 min). Users report repeat requests still slower than plain JSON mode, and possibly stale caching — [OpenAI forum: caching and latency](https://community.openai.com/t/structured-output-caching-and-latency/904483); [OpenAI forum: tokens and latency](https://community.openai.com/t/structured-outputs-tokens-and-latency/900927). Red Hat's vLLM write-up notes that compiled-grammar caching helps when schemas repeat; its benchmarks used unique schemas to defeat the cache — [Red Hat Developers](https://developers.redhat.com/articles/2025/06/03/structured-outputs-vllm-guiding-ai-responses)
- Anthropic: structured outputs "guarantee schema-compliant responses through constrained decoding". The public beta used header `structured-outputs-2025-11-13` (Sonnet 4.5, Opus 4.1), and the docs now list the feature as GA, configured via `output_config.format`. A separate "strict tool use" mode guarantees tool-input schema validity. Limitations include requiring `additionalProperties: false`, and on Vertex numeric and string-length constraints are unsupported — [Claude docs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs); [AWS Bedrock blog](https://aws.amazon.com/blogs/machine-learning/structured-outputs-for-anthropic-claude-models-on-amazon-bedrock/); [Vertex AI docs](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/partner-models/claude/structured_outputs)
- JSONSchemaBench (Geng et al., Microsoft and EPFL; ICML 2025 workshop): about 10K real-world JSON schemas in 10 datasets. It evaluates Guidance, Outlines, llama.cpp, XGrammar, OpenAI and Gemini on efficiency, coverage (declared and empirical) and compliance, and uses the official JSON Schema Test Suite for feature coverage. Constrained decoding sped up generation by up to 50% vs unconstrained. The best framework supports twice as many schemas as the worst. Downstream accuracy improved by up to 4% — [arXiv 2501.10868](https://arxiv.org/abs/2501.10868); [ICML page](https://icml.cc/virtual/2025/51849); [code](https://github.com/guidance-ai/jsonschemabench)
  - Secondary reports of its Table 4 on GlaiveAI (moderate schemas): Guidance 96% empirical coverage and 98% compliance; llama.cpp 95%/97%; Outlines 95%/96%; XGrammar 93%/93%; OpenAI 89% coverage and 100% compliance; OpenAI and Gemini native reach 100% compliance on supported schemas but cover fewer schema types — [awesomeagents leaderboard](https://awesomeagents.ai/leaderboards/structured-output-json-leaderboard/)
  - On GitHub-Hard (deep nesting, recursion, complex patterns), coverage reportedly falls to 41% for Guidance, 39% for llama.cpp, 28% for XGrammar and 3% for Outlines. Feature-category coverage is reported as Guidance 13 categories, llama.cpp and XGrammar 1 each, Outlines 0 — [beancount.io research log](https://beancount.io/es/bean-labs/research-logs/2026/07/08/jsonschemabench-structured-outputs-language-models). The secondary sources disagree on the base model (Llama-3.1-8B-Instruct vs Llama-3.2-1B for open frameworks).
- Han et al. found that ChatGPT rarely produced invalid outputs on IE prompts even without constraints in 2023 — [arXiv 2305.14450](https://arxiv.org/abs/2305.14450v1)

#### Methodology cards (Q3)

**OpenAI Structured Outputs announcement (Aug 2024)**
- (a) Design: internal "complex JSON schema following" eval. Its composition and size are not disclosed — [OpenAI](https://openai.com/index/introducing-structured-outputs-in-the-api/)
- (b) Measurement: % schema-adherent outputs. No CIs. No latency methodology.
- (c) Relevance: **Medium**. It shows provider-side guarantees, but our schema is simple (an array of {type enum, location string}), so the "complex schema" regime matters less.
- (d) Limitations: vendor-authored and undisclosed. "100%" means syntactic and schema validity, not correctness.

**JSONSchemaBench (arXiv 2501.10868)**
- (a) Design: about 10K real-world schemas in 10 datasets of varying difficulty (GlaiveAI function-calling and GitHub difficulty tiers confirmed in sources; other subsets such as Kubernetes and JSONSchemaStore are recalled, not re-verified this session), plus the JSON Schema Test Suite, across 6 frameworks. Open frameworks ran on Llama-family models; the exact model is disputed in secondary sources (8B vs 1B) — [arXiv](https://arxiv.org/abs/2501.10868); [beancount log](https://beancount.io/es/bean-labs/research-logs/2026/07/08/jsonschemabench-structured-outputs-language-models)
- (b) Measurement: declared coverage, empirical coverage and compliance rate; efficiency as grammar compile time and time per output token. A secondary source mentions A100 speed numbers for Llama-3.1-8B. Batch size and concurrency were not confirmed. No CIs seen.
- (c) Relevance: **Medium**. Directly about validity and speed, but our schema is shallow, so "hard schema" coverage failures are unlikely to bite.
- (d) Limitations: authors include Guidance (Microsoft) developers, so there is a potential framework bias. Frameworks evolve quickly (XGrammar and Outlines versions from 2025 are dated). Speed depends on hardware.

### Inferences
- For a flat schema such as `{"events":[{"type": enum[6], "location": string|null}]}`, every mainstream provider mode and open-source engine supports the schema. Expect about 100% parse validity with constraints. The quality question then shifts entirely to semantic errors (wrong type, hallucinated location, over-extraction).
- Keep the schema stable and identical across requests so compiled grammars are cached and first-request latency is paid once. Avoid per-request dynamic enums.
- Grammar-constrained decoding can reduce output tokens and latency by forcing boilerplate keys. With vLLM/SGLang plus XGrammar on self-hosted open models, it is roughly free or positive for speed.
- Without constraints, small models on short prompts usually emit valid JSON, but rare failures at scale (0.1 to 3%) need a retry path. This range is an inference from the forum anecdotes and older evals, not a measured rate.

### Gaps
- No independent 2026 measurement was found of invalid-JSON rates *without* constraints for current fast models (Haiku 5.x, Gemini 3.x Flash, GPT-5.x mini) on simple schemas.
- Gemini's responseSchema and Anthropic's structured-output first-request latency or grammar-cache behaviour were not documented in the sources found.
- No study isolated the accuracy effect of constrained decoding on an extraction task with optional or null slots.

---

## Q4. Latency, throughput, rate limits and cost for fast hosted and open-weight models via API (late 2026)

### Takeaway
Non-reasoning fast hosted models have a time to first token (TTFT) of about 0.6 to 0.9 s and generate about 80 to 190 output tokens/s (Artificial Analysis). Turning on "reasoning" or "thinking" raises time to first answer token to about 12 to 22 s, so it is unsuitable for per-message classification at chat speed. Specialised inference hardware (Cerebras, Groq) serves open-weight models (gpt-oss-120B, Llama 3.3 70B, Qwen3 32B) at about 300 to 2,000+ tokens/s, so a short JSON answer is dominated by TTFT and network time. Late-2026 list prices for capable cheap models span about $0.03 to $1.50 per million input tokens. That is roughly $0.10 to $1.50 per 1,000 short messages, depending on model and prompt length.

### Cited Findings

**Latency and speed (Artificial Analysis comparison pages; version and mode matter)**
- Claude 4.5 Haiku (non-reasoning): TTFT 0.58 s, about 81.5 output tokens/s. Gemini 3 Flash Preview (non-reasoning): TTFT 0.90 s, about 187 tokens/s — [AA: Gemini 3 Flash vs Claude 4.5 Haiku](https://artificialanalysis.ai/models/comparisons/gemini-3-flash-vs-claude-4-5-haiku)
- Gemini 3.5 Flash (minimal reasoning): TTFT 0.80 s, about 176 tokens/s. Claude 4.5 Haiku (reasoning): TTFT 21.60 s, about 90 tokens/s — [AA: Gemini 3.5 Flash Minimal vs Claude 4.5 Haiku Reasoning](https://artificialanalysis.ai/models/comparisons/gemini-3-5-flash-minimal-vs-claude-4-5-haiku-reasoning)
- Gemini 3.6 Flash (High): time to first answer token 12.32 s vs Claude 4.5 Haiku (reasoning) 15.88 s — [AA: Gemini 3.6 Flash vs Claude 4.5 Haiku](https://artificialanalysis.ai/models/comparisons/gemini-3-6-flash-vs-claude-4-5-haiku-reasoning)
- AA also has a "Claude Haiku 5.5 (High) vs Gemini 3.8 Flash (High)" comparison page, which shows these are the newest fast tiers tracked as of late 2026. Figures were not retrieved — [AA: Haiku 5.5 vs Gemini 3.8 Flash](https://artificialanalysis.ai/models/comparisons/claude-haiku-5-5-high-vs-gemini-3-8-flash)

**Open-weight on fast hardware (mostly vendor or aggregator figures)**
- gpt-oss-120B: Groq about 482 tokens/s as measured by AA (#5 of 19 providers); Cerebras leads at about 1,925 tokens/s (AA). Cerebras's own claim is about 3,000 tokens/s — [markaicode Groq gpt-oss-120B benchmark](https://markaicode.com/benchmarks/groq-mistral-large-h100-throughput-benchmark/); [Cerebras blog](https://www.cerebras.ai/blog/cerebras-cs-3-vs-groq-lpu)
- Llama 3.3 70B: Groq 293.6 tokens/s on AA's standardised benchmark vs 403 to 750 tokens/s on Cerebras's comparison page — [Cerebras CS-3 vs Groq LPU](https://www.cerebras.ai/blog/cerebras-cs-3-vs-groq-lpu); [Spheron comparison](https://www.spheron.network/blog/groq-lpu-vs-cerebras-wse-cheapest-inference-2026/)
- Qwen3 32B on Cerebras: about 2,100 tokens/s (aggregator) — [dev.to Groq vs Cerebras 2026](https://dev.to/gowtham21/groq-vs-cerebras-which-is-fastest-llm-inference-in-2026-29hj)
- gpt-oss-120B pricing: Groq $0.15 in / $0.60 out per million tokens vs Cerebras about $0.35/$0.75 — [Spheron](https://www.spheron.network/blog/groq-lpu-vs-cerebras-wse-cheapest-inference-2026/); [markaicode](https://markaicode.com/benchmarks/groq-llama-33-m4-max-cold-start-benchmark/)
- Groq reportedly marked llama-3.1-8b-instant and llama-3.3-70b-versatile for deprecation and recommends openai/gpt-oss-20b, openai/gpt-oss-120b or qwen/qwen3.6-27b instead — [dev.to](https://dev.to/gowtham21/groq-vs-cerebras-which-is-fastest-llm-inference-in-2026-29hj); [Spheron](https://www.spheron.network/blog/groq-lpu-vs-cerebras-wse-cheapest-inference-2026/). Which page carries this was not confirmed.

**Pricing (per million tokens; third-party snapshots, Nov to Dec 2026; verify on vendor pages)**
- Claude Haiku 5.5: $0.10 in / $0.50 out for prompts up to 100K tokens, and $0.50/$2.50 above that. Claude Haiku 4.5: $1/$5 — [tech-insider comparison](https://tech-insider.org/claude-haiku-vs-gemini-flash-vs-gpt-5-4-mini-2026/); [hireagentic Nov 2026](https://hireagentic.dev/blog/llm-api-pricing-comparison). The Haiku 4.5 price matches Anthropic's launch pricing as I recall it. The Haiku 5.5 price is unverified and unusually low, so treat it with caution.
- Gemini 3.8 Flash and 3.6 Flash: $0.75/$3.75 through 31 Dec 2026, then $1.50/$7.50 from 1 Jan 2027. Another source lists Gemini 3.5 Flash at $1.50/$9.00 (≤200K) — [tech-insider](https://tech-insider.org/claude-haiku-vs-gemini-flash-vs-gpt-5-4-mini-2026/); [aimagicx 2026](https://www.aimagicx.com/blog/llm-api-pricing-comparison-2026)
- GPT-5.4 mini: $0.75/$4.50. GPT-5 mini: $0.25/$2.00 — [tech-insider](https://tech-insider.org/claude-haiku-vs-gemini-flash-vs-gpt-5-4-mini-2026/); [hireagentic](https://hireagentic.dev/blog/llm-api-pricing-comparison)
- OpenRouter (Dec 2026 snapshot): GPT-5.4 Nano (batch) $0.10/$0.63; Gemini 3.1 Flash Lite (batch) $0.13/$0.75; Qwen3.8 Flash $0.15/$0.47 (cache $0.016, 1M context); lowest output price Mistral Nemo at $0.03 — [benchlm OpenRouter, Dec 2026](https://benchlm.ai/hosts/openrouter). DeepSeek V4.1 Flash $0.14/$0.28 — [teamday cheapest OpenRouter models, Nov 2026](https://www.teamday.ai/blog/cheapest-openrouter-models-2026). Xiaomi MiMo-V2-Flash $0.09/$0.29; Nex-N2.5-Mini $0.026/$0.11; GLM-5.2 about $0.007 input — [teamday](https://www.teamday.ai/blog/cheapest-openrouter-models-2026); [pricepertoken](https://pricepertoken.com/endpoints/openrouter)
- OpenRouter's list price does not always show the cheapest underlying provider, and batch rates are listed separately — [teamday](https://www.teamday.ai/blog/cheapest-openrouter-models-2026)

#### Methodology cards (Q4)

**Artificial Analysis performance benchmarking**
- (a) Design: synthetic prompt workloads of about 1k, 10k and 100k input tokens (100-token workloads are no longer supported), plus a vision workload. Headline figures weight workloads equally — [AA methodology](https://artificialanalysis.ai/methodology/performance-benchmarking); [AA methodology (DE)](https://artificialanalysis.ai/de/methodology/performance-benchmarking)
- (b) Measurement: TTFT measured from request send to first token, *including network latency*, so it depends on AA's server location. For reasoning models, the first reasoning token counts; a separate "time to first answer token" metric exists. Output speed counts output tokens, including reasoning tokens, over the request duration. The headline value is a 5-day average (previously the 72-hour median of the 10k workload). The system load test reports medians per concurrency phase. A 2024 description used 14-day medians and percentiles with 1- and 10-parallel-query tests — [AA methodology](https://artificialanalysis.ai/methodology/performance-benchmarking); [AA system/hardware](https://artificialanalysis.ai/methodology/system-and-hardware-benchmarking); [HF blog 2024](https://huggingface.co/blog/leaderboard-artificial-analysis). No CIs appear on the headline numbers.
- (c) Relevance: **Medium**. It is the best independent public source. However, our prompts (about 300 to 1,000 tokens) are below AA's smallest workload, our outputs are short (about 50 to 150 tokens), and Singapore-to-provider network round-trip time differs from AA's location.
- (d) Limitations: snapshots shift by date. Provider-side routing varies. Burst rate limits are not captured.

**Vendor or aggregator speed and price pages (Cerebras, Groq, markaicode, Spheron, benchlm, teamday, tech-insider)**
- (a) and (b) Mostly vendor claims or scraped list prices. Measurement conditions (batch, concurrency, region) are usually unstated.
- (c) Relevance: **Medium** for cost and order-of-magnitude speed.
- (d) Limitations: vendor authorship (Cerebras pages), unverified model names, and conflicting figures for the same model (for example Cerebras gpt-oss-120B at 1,925 vs 3,000 tokens/s).

### Inferences
- **Per-message latency estimate** (non-reasoning mode, about 80 output tokens): hosted fast models take about 0.6 to 0.9 s TTFT plus about 0.4 to 1.0 s generation, so roughly 1 to 2 s end to end, before Singapore network round trips. On Cerebras or Groq at 500 to 2,000 tokens/s, generation is 0.04 to 0.16 s, so the total is dominated by TTFT and network (sub-second is plausible). Reasoning or thinking modes add 12 to 22 s and should be disabled or set to minimal.
- **Cost per 1,000 messages** (assuming about 600 input tokens for the system prompt, few-shot examples and message, plus about 80 output tokens; no caching or batch discounts unless stated):
  - Claude Haiku 4.5 ($1/$5): about $1.00
  - Gemini 3.x Flash at promo prices ($0.75/$3.75): about $0.75; from Jan 2027 ($1.50/$7.50): about $1.50
  - GPT-5.4 mini ($0.75/$4.50): about $0.81
  - GPT-5 mini ($0.25/$2): about $0.31
  - Claude Haiku 5.5 at the unverified $0.10/$0.50: about $0.10
  - GPT-5.4 Nano batch ($0.10/$0.63): about $0.11
  - DeepSeek V4.1 Flash ($0.14/$0.28): about $0.11
  - Qwen3.8 Flash ($0.15/$0.47): about $0.13
  - Gemini 3.1 Flash Lite batch ($0.13/$0.75): about $0.14
  - gpt-oss-120B on Groq ($0.15/$0.60): about $0.14
  - Prompt caching of the static system prompt and few-shot block can cut the input share substantially where supported. Reasoning tokens can multiply output cost by 10 times or more.
- Because few-shot examples dominate input tokens, cost scales mostly with prompt length. A fine-tuned or LoRA model with a short prompt shifts the cost curve, a trade-off the report writer should weigh against accuracy.

### Gaps
- Exact late-2026 AA figures for Claude Haiku 5.5, Gemini 3.8 Flash and GPT-5.x mini/nano (TTFT and tokens/s) were not retrieved. Only page titles were seen.
- No authoritative rate-limit data (RPM/TPM tiers) for Anthropic, Google, OpenAI, OpenRouter, Groq or Cerebras was retrieved.
- OpenRouter's own per-model latency and throughput stats pages were not retrieved (fetch blocked policy applied after the arXiv/ACL failures).
- Official vendor pricing pages were not retrieved. All prices come from third-party snapshots that disagree with each other.
- A GPT-5.5 Mini figure (about 168 tokens/s) surfaced in a blog summary without a clear source page, so it is omitted.

---

## Q5. Event factuality and modality: can LLMs tell actual events from planned, requested, hypothetical or negated ones?

### Takeaway
This is a known weak spot. On MAVEN-Fact (112K events labelled certain, possible or impossible, with polarity), GPT-4 with in-context learning reaches only about 40 to 43% macro-F1, below fine-tuned models, and non-factual classes are hardest. Negation detection by GPT-family models is described as "modest". Stronger models can over-predict the majority "factual" class. For our task, "pls PO at 3pm" (request or plan) vs "PO liao" (done) is exactly this distinction, so it needs explicit modelling and separate evaluation.

### Cited Findings
- MAVEN-Fact (Li et al., Findings of EMNLP 2024) annotates factuality for 112,276 events (fact, possibility, impossibility; with polarity) and tests GPT-4, GPT-3.5, Mistral-7B and Llama 3. The task is hard for LLMs. Adding event arguments and relations helps fine-tuned models but not LLMs with in-context learning — [arXiv 2407.15352](https://arxiv.org/abs/2407.15352); [ACL Anthology PDF](https://aclanthology.org/2024.findings-emnlp.651.pdf)
  - Reported numbers (secondary summaries that conflict): GPT-4 reaches 42.8% macro-F1 — [liner review](https://liner.com/review/mavenfact-largescale-event-factuality-detection-dataset). Another summary says 40.2% macro-F1 for GPT-4, rising to 42.8% with chain-of-thought, vs fine-tuned GenEFD at 45.1% — [papers.lunadong.com](https://papers.lunadong.com/paper/5812). The paper states that the best model reaches only 47.6% macro-F1, with even lower F1 for non-factual events — [arXiv 2407.15352](https://arxiv.org/abs/2407.15352)
  - Predicting supporting evidence (the cue words) is harder still: the best reported was Llama 3 with chain-of-thought at 27.0% F1 — [Moonlight review](https://themoonlight.io/review/maven-fact-a-large-scale-event-factuality-detection-dataset)
- "Zero-Shot Belief: A Hard Problem for LLMs" (2025) prompts GPT-4o, o1 and open models to assign belief or factuality labels to events, including nested sources, on FactBank, with transfer testing on the Italian ModaFact. It compares them against fine-tuned baselines and finds the task hard zero-shot — [arXiv 2502.08777](https://arxiv.org/html/2502.08777v1)
- An ACL 2026 short paper reports that stronger models such as GPT-4 can show *larger* drops on rare factuality classes, consistent with over-reliance on majority-class priors — [ACL 2026 short 7](https://aclanthology.org/2026.acl-short.7.pdf) (snippet-level evidence only)
- xNot360 (2023) pairs negated and non-negated sentences. GPT-4 is the best of GPT-2/3/3.5/4 zero-shot, but overall negation detection remains "fairly modest" — [arXiv 2306.16638](https://arxiv.org/html/2306.16638v1)
- Calibration: LLMs' verbalised confidence tends to be overconfident — [Xiong et al., arXiv 2306.13063](https://arxiv.org/abs/2306.13063) [not re-verified this session]. ChatGPT was overconfident on IE tasks — [Li et al., arXiv 2304.11633](https://arxiv.org/pdf/2304.11633.pdf) [not re-verified this session]. Calibration with about 500 labels was a major lever in closing the prompted vs fine-tuned gap — [deeplearn.org summary of 2611.20191](https://deeplearn.org/arxiv/871472/do-we-still-need-fine-tuned-classifiers)

#### Methodology cards (Q5)

**MAVEN-Fact (arXiv 2407.15352; Findings of EMNLP 2024)**
- (a) Design: built on the MAVEN event dataset (English Wikipedia), with 112,276 events human-annotated for factuality (certain or possible × positive or negative, plus underspecified), giving about 5 classes, plus supporting-evidence spans. Fine-tuned models are trained on the train split; LLMs use in-context learning with and without chain-of-thought — [arXiv](https://arxiv.org/abs/2407.15352)
- (b) Measurement: macro-F1 over factuality classes, plus F1 on evidence spans. CIs not reported in the snippets.
- (c) Relevance: **High** for the actual-vs-planned dimension, the clearest quantitative evidence that LLMs mislabel non-factual events. **Low** for text type (encyclopaedic, not chat).
- (d) Limitations: 2024 models. Conflicting secondary numbers (40.2% vs 42.8%). A Wikipedia base risks contamination of the event text, though not of the factuality labels.

**Zero-Shot Belief (arXiv 2502.08777)**
- (a) FactBank (news) and ModaFact (Italian). Zero-shot GPT-4o, o1 and open models vs fine-tuned baselines.
- (b) Metric not confirmed in snippets.
- (c) **Medium**: it covers nested-source belief, a more complex version of our "reported vs requested" distinction.
- (d) Preprint; news text.

**xNot360 (arXiv 2306.16638)**
- (a) 360 negated vs non-negated sentence pairs (per the dataset name), zero-shot GPT-2 to GPT-4.
- (b) Accuracy, precision, recall and F1 on a binary decision.
- (c) **Low to Medium**: negation in isolation.
- (d) Small, synthetic-ish set; old models.

### Inferences
- Our label space should model factuality explicitly. Options include (i) a per-event `status` field (`occurred` / `requested` / `planned` / `negated`), where only `occurred` maps to the output events, or (ii) a strict instruction plus contrastive few-shot pairs: "pls PO at 3pm" → no event; "PO at 3pm liao" → PICKED_UP; "cannot find parcel" → MISSING_NOT_FOUND (a negated pickup that is itself a positive event); "never come out" → NOT_PICKED_UP_NO_SHOW.
- Expect the main error mode to be *over-extraction*: predicting an event for requests or plans, because actual-event phrasing dominates and models fall back on majority priors (ACL 2026 short paper). Measure the false-positive rate on a dedicated "requests/plans/negations" slice.
- Singlish aspect and tense markers ("liao", "already", "oredi", "nvm", "still haven't") carry factuality, so few-shot examples should include them.

### Gaps
- No benchmark was found that separates requested, planned, hypothetical and negated events with late-2026 model results.
- No study found measures factuality in chat or messaging text (as opposed to news or Wikipedia).
- Calibration (ECE) of current fast hosted models on classification was not retrieved.

---

## Q6. Low-resource dialects, creoles and code-switched text (Singlish, Manglish, SEA): how do LLMs perform, and do SEA-specific LLMs help?

### Takeaway
No public benchmark of LLM *classification or IE on Singlish chat text* was found. The closest evidence points one way: ChatGPT's NER on Malaysian English news peaked at 0.497 F1, blamed on morphosyntactic adaptation. Multilingual LLMs underperform much smaller fine-tuned models on code-switched tasks. A Singlish domain-pretrained BERT (SingBERT) beat general English models on Singlish discourse particles. SEA-specific LLMs (SEA-LION v4/v4.5, Sailor2) rank near the top of SEA-HELM for their size but gain only marginally over their base models (Gemma 3, Qwen). SEA-HELM does not cover Singlish. Whether SEA-LION helps on Singlish parcel chat is an open empirical question for this study.

### Cited Findings
- SEA-HELM (formerly BHASA; Findings of ACL 2025) has five pillars (NLP Classics, LLM-specifics, SEA Linguistics, SEA Culture, Safety) and covers Filipino, Indonesian, Tamil, Thai and Vietnamese. Khmer, Lao and Burmese were planned. It has a public leaderboard. No Singlish task appears — [arXiv 2502.14301](https://arxiv.org/abs/2502.14301v2); [ACL Anthology](https://aclanthology.org/2025.findings-acl.636). A SEA-LION v4.8 technical report (Sept 2026) describes an updated suite with broader language coverage and stronger statistical methodology — [arXiv 2609.18310](https://arxiv.org/pdf/2609.18310)
- SEA-LION v4 (Aug 2025; Gemma 3 27B base) ranks #4 or #5 of 55 models on SEA-HELM (sources differ) and first among models under 200B parameters. Per-language margins over its own base model are tiny: Filipino 74.53 vs Gemma 3-27B 74.09, Malay 71.31 vs 71.20, Tamil 68.47 vs 68.45. On Burmese it scores 57.18, just behind Gemma 3 at 57.78 — [MarkTechPost](https://www.marktechpost.com/2025/08/25/sea-lion-v4-multimodal-language-modeling-for-southeast-asia/); [Google DeepMind Gemmaverse](https://deepmind.google/models/gemma/gemmaverse/sea-lion-v4/). Qwen-based variants (v4.5, a 32B instruct model) exist — [HF collection](https://huggingface.co/collections/aisingapore/sea-lion-v4)
- The SEA-LION paper claims SOTA among LLMs supporting SEA languages, but says performance is "less than ideal" for Thai and Tamil. Sailor2 appears only as a comparison model in the v3 paper — [arXiv 2504.05747](https://arxiv.org/abs/2504.05747)
- On Singlish discourse particles (PACLIC 2025), three BERT variants including the Singlish domain-specific SingBERT were compared with GPT-4.1 under zero-shot, definition-prompted and few-shot conditions. Domain-specific pretraining gave consistent gains over general English models — [PACLIC 2025](https://aclanthology.org/2025.paclic-1.2.pdf)
- On Malaysian English (Chanthran et al., GEM at EMNLP 2023), ChatGPT's best entity-extraction F1 on Malaysian English news (MEN dataset) across 18 prompt settings was 0.497. The authors attribute this to morphosyntactic adaptation, which did *not* hurt relation extraction — [ACL Anthology 2023.gem-1.30](https://aclanthology.org/2023.gem-1.30); [arXiv 2311.11583](https://arxiv.org/abs/2311.11583v2)
- "Multilingual Large Language Models Are Not (Yet) Code-Switchers" (EMNLP 2023) found multilingual LLMs weak on code-switching. Per its abstract, they underperform fine-tuned models of much smaller scale on code-switched tasks — [arXiv 2305.14235](https://arxiv.org/pdf/2305.14235) [the "smaller fine-tuned" detail is not re-verified this session]. A 2025 study across 18 languages evaluates LLMs on code-mixed knowledge, math and truthfulness — [arXiv 2507.18791](https://www.arxiv.org/pdf/2507.18791)
- Singlish and Singapore resources that exist: SGToxicGuard (red-teaming across Singlish, Malay, Tamil and Chinese, with code-switching) — [arXiv 2509.15260](https://arxiv.org/pdf/2509.15260v1); SGHateCheck (parallel toxic content; cited within SGToxicGuard) — [arXiv 2509.15260](https://arxiv.org/pdf/2509.15260v1); MNSC spoken-Singlish corpus and SingAudioLLM — [arXiv 2501.01034](https://arxiv.org/html/2501.01034v2); Singlish text-message language detection and translation — [arXiv 2411.05253](https://arxiv.org/pdf/2411.05253v1); code-switching red-teaming — [arXiv 2406.15481](https://arxiv.org/pdf/2406.15481)

#### Methodology cards (Q6)

**SEA-HELM (arXiv 2502.14301; Findings ACL 2025)**
- (a) Curated and translated SEA-language tasks across 5 pillars, in 5 languages (no Singlish or Malay-English code-mixing listed) — [arXiv](https://arxiv.org/abs/2502.14301v2)
- (b) Normalised task scores aggregated per language. The v4.8 report says statistical methodology was strengthened — [arXiv 2609.18310](https://arxiv.org/pdf/2609.18310)
- (c) Relevance: **Low to Medium**. It ranks SEA capability, but not Singlish chat IE.
- (d) Run by AI Singapore, which also builds SEA-LION, so it evaluates its own models. Public tasks risk contamination.

**PACLIC 2025 Singlish discourse particles**
- (a) Singlish text with discourse-particle labels (task-specific). Fine-tuned BERT, RoBERTa and SingBERT vs GPT-4.1 under zero-shot, definition and few-shot prompting — [PACLIC](https://aclanthology.org/2025.paclic-1.2.pdf)
- (b) Metric not confirmed (likely F1).
- (c) **High**: it is real Singlish, with custom labels, prompted vs fine-tuned.
- (d) Narrow task (particles, not events); size unknown.

**Chanthran et al. 2023 (Malaysian English NER/RE)**
- (a) MEN dataset (Malaysian English news, human-annotated) with custom entity and relation labels. ChatGPT under 18 prompt settings — [ACL Anthology](https://aclanthology.org/2023.gem-1.30)
- (b) Entity F1 and RE F1.
- (c) **Medium to High**: the closest dialect-IE evidence, though on news rather than chat.
- (d) GPT-3.5-era; news register.

**Zhang et al. 2023 (Code-switchers)**
- (a) Code-switched benchmarks (sentiment, MT, LID, etc.). Prompted multilingual LLMs vs fine-tuned smaller models — [arXiv](https://arxiv.org/pdf/2305.14235)
- (b) Task-standard metrics.
- (c) **Medium**.
- (d) 2023 models.

### Inferences
- Singlish parcel chat combines dialectal syntax ("can PO liao?", "lobang"), Malay and Hokkien loanwords, domain acronyms (PO, DO, RTS) and typos (DP). The Malaysian English NER result (≤0.50 F1) suggests that *span* extraction (location) may degrade more than *classification* on such text. Location spans also mix Singapore toponyms (AMK, Blk 123, Jurong W), so few-shot examples or a gazetteer hint in the prompt could help.
- SEA-LION's small margins over base Gemma or Qwen on SEA-HELM suggest that a general frontier fast model (Gemini Flash, Haiku, GPT mini) or a large Qwen will be competitive. SEA-LION is still worth including as a candidate (it is open-weight and Singapore-built) but should not be assumed better without testing on the in-house set.
- SingBERT's gains imply that a Singlish-pretrained encoder fine-tuned on our labels is a strong non-generative baseline to compare against.

### Gaps
- No benchmark or paper was found evaluating hosted LLMs on Singlish *classification or event extraction from chat* (WhatsApp/Telegram-style).
- No Manglish-specific LLM benchmark was found. Only the Malaysian English news NER/RE work turned up.
- SEA-LION v4.5/v4.8 and Sailor2 results vs GPT, Gemini and Qwen on SEA-HELM were not retrieved (leaderboard at leaderboard.sea-lion.ai, not fetched).
- No data was found on how Chinese characters mixed into English chat affect extraction accuracy.

---

## Q7. LLM-as-annotator: how well do LLM labels train small models, and what are the accuracy limits?

### Takeaway
LLM labelling is a viable way to bootstrap a small classifier. In 14 social-science tasks, classifiers trained on GPT-4 labels were within a median 0.039 F1 of those trained on human labels, and performed about the same as GPT-4 few-shot itself. LLMs beat lightly quality-controlled crowd work, but carefully designed crowd pipelines come close, and combining LLM and crowd labels does best. Known limits are task-dependent accuracy, a precision/recall skew (LLM-trained students have higher recall and lower precision), and the requirement for a human-labelled validation set.

### Cited Findings
- Pangakis & Wolken (NLP+CSS 2024), "Knowledge Distillation in Automated Annotation": 14 classification tasks replicated from recent high-impact computational social science articles (English). GPT-4 is the labeller; BERT, RoBERTa, DistilBERT, XLNet and Mistral-7B are fine-tuned on varying amounts of GPT-4 labels vs human labels. The median F1 gap between GPT-label-trained and human-label-trained models is 0.039. GPT-label-trained students are within a median 0.006 F1 of GPT few-shot. GPT-4 few-shot and its students score significantly better on recall but noticeably worse on precision. Validation is always necessary because performance varies by task — [ACL Anthology](https://aclanthology.org/2024.nlpcss-1.9/); [arXiv 2406.17633](https://arxiv.org/abs/2406.17633)
- Gilardi, Alizadeh & Kubli (PNAS 2023): ChatGPT zero-shot accuracy exceeds MTurk crowd workers by about 25 percentage points on average — [PNAS via PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10372638/). Per the abstract: four samples of tweets and news articles (n = 6,183); ChatGPT intercoder agreement exceeds both crowd workers and trained annotators; per-annotation cost below $0.003, about 30 times cheaper than MTurk — [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10372638/) [not re-verified this session]
- Penn State re-test (2024, "If in a Crowdsourced Data Annotation Pipeline, a GPT-4"): the best MTurk pipeline reached 81.5% accuracy vs GPT-4 at 83.6%. Aggregating GPT-4 with crowd labels pushed two of eight algorithms to 87.5% and 87.0% — [arXiv 2402.16795](https://arxiv.org/html/2402.16795v2)
- Label-aggregation comparison (GPT-3.5, Vicuna vs crowd): the best individual crowd worker beats a good LLM worker in most cases, and Vicuna is worse than the mean and median crowd worker — [arXiv 2401.09760](https://arxiv.org/pdf/2401.09760)
- "The Parrot Dilemma" (Møller et al.): zero-shot GPT-4 often falls short of specialised classifiers trained on moderately sized training sets. The paper compares classifiers trained on crowd vs LLM-generated data — [ar5iv 2304.13861](https://ar5iv.labs.arxiv.org/html/2304.13861)
- Han et al. found that ChatGPT's dominant IE "error" was spans the gold data had not annotated, and suggested ChatGPT could help annotate — [arXiv 2305.14450](https://arxiv.org/abs/2305.14450v1)
- Cost example: labelling 6.2 million tweets on four dimensions with GPT-4 alone would have cost nearly $9,000 (at 2024 prices) — [arXiv 2406.17633](https://arxiv.org/abs/2406.17633)
- Synthetic-data classifiers are a reasonable substitute for labelled data in 8 languages — [arXiv 2502.11830](https://arxiv.org/abs/2502.11830v1)

#### Methodology cards (Q7)

**Pangakis & Wolken 2024 (arXiv 2406.17633)**
- (a) 14 English CSS classification tasks with custom, paper-specific labels, from real data. GPT-4 few-shot labels are used to train students; the human-label comparison uses varying training sizes. Test: a held-out set of 1,000 human-labelled samples per task. Few-shot validation used n = 250 human-labelled samples per task — [arXiv](https://arxiv.org/abs/2406.17633)
- (b) F1, precision and recall. "Significantly" is used for the recall difference (test not confirmed).
- (c) Relevance: **High**. It models our likely pipeline: an LLM labels chat, then a small model is fine-tuned, with custom labels.
- (d) GPT-4-era. English formal or social-media text. Binary or simple labels, not multi-label plus span.

**Gilardi et al. 2023 (PNAS)**
- (a) 6,183 tweets and news articles, tasks such as relevance, stance, topic and frames, compared against MTurk and trained annotators — [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10372638/)
- (b) Accuracy against trained-annotator gold; intercoder agreement.
- (c) **Medium**.
- (d) The MTurk baseline was weakly quality-controlled, as the Penn State re-test showed. The model was ChatGPT (gpt-3.5).

**Penn State 2024 (arXiv 2402.16795)**
- (a) Re-runs annotation with better crowd pipelines (8 aggregation algorithms) vs GPT-4.
- (b) Accuracy.
- (c) **Medium**.
- (d) Preprint; one dataset family.

### Inferences
- A practical path: label several thousand Singlish messages with a strong model (for example Sonnet-class or Gemini Pro-class, few-shot, with structured output). Have humans adjudicate a 500 to 1,000 message gold set, especially the request/plan, negation and multi-event slices. Then fine-tune a small encoder or LoRA model for cheap, fast inference.
- Expect the LLM-label precision/recall skew to appear as over-extraction (labelling requests or plans as events). Human review should oversample predicted-positive messages and messages containing modal cues ("pls", "can", "will", "tmr", "later").

### Gaps
- No LLM-as-annotator study was found on multi-label event extraction with spans, or on dialectal or code-switched chat.
- The quality of current late-2026 models as annotators relative to GPT-4 was not quantified in the sources found.

---

## How the field measures this

### Takeaway
Evaluation practice in this literature is built for formal, single-label, English (or standard-language) benchmarks scored by accuracy or micro/macro-F1. It usually lacks confidence intervals, prompt-variance ranges or latency conditions. Speed is measured separately by third parties (Artificial Analysis), using workloads that do not match short-message classification. None of the studies found evaluates our combination: custom multi-label events, factuality filtering, location-span extraction, and Singlish code-switched chat.

### Cited Findings
- **Metrics in use**: classification studies report accuracy or F1 (Bucher & Martini; Vajjala & Shimangaud; 2611.20191 reuses each paper's original metric) — [arXiv 2406.08660](https://arxiv.org/abs/2406.08660); [arXiv 2502.11830](https://arxiv.org/abs/2502.11830v1); [arXiv 2611.20191](https://arxiv.org/abs/2611.20191). IE studies use span-level micro-F1 under strict matching, and Han et al. argue that strict matching understates LLMs and propose soft matching — [arXiv 2305.14450](https://arxiv.org/abs/2305.14450v1). Factuality uses macro-F1 over classes (MAVEN-Fact) — [arXiv 2407.15352](https://arxiv.org/abs/2407.15352). Structured output uses schema coverage and compliance rates (JSONSchemaBench) — [arXiv 2501.10868](https://arxiv.org/abs/2501.10868). Annotation studies use F1 or accuracy against held-out human gold (1,000 samples in Pangakis & Wolken) — [arXiv 2406.17633](https://arxiv.org/abs/2406.17633)
- **Prompt variance is rarely reported**: few-shot accuracy differs by up to 76 points (LLaMA-2-13B) across plausible formats, about 10 points on average across 50+ tasks. For GPT-3.5 the spread is up to 56 points (median 6.4) across 320 formats and 53 tasks. More shots, larger models and instruction tuning do not remove it, and format effects correlate only weakly across models. The authors recommend reporting a range across formats (FormatSpread) — [Sclar et al., ICLR 2024, arXiv 2310.11324](https://arxiv.org/abs/2310.11324)
- **Calibration** is reported only occasionally (Li et al. on ChatGPT IE; Xiong et al. on verbalised confidence). Most classification comparisons report no ECE — [arXiv 2304.11633](https://arxiv.org/pdf/2304.11633.pdf); [arXiv 2306.13063](https://arxiv.org/abs/2306.13063) [not re-verified this session]
- **Speed is measured by third parties under their own conditions**: TTFT includes network latency from AA's servers; workloads are 1k, 10k and 100k input tokens with 100-token workloads dropped; results are 5-day averages; concurrency is tested separately — [AA methodology](https://artificialanalysis.ai/methodology/performance-benchmarking); [AA system benchmarking](https://artificialanalysis.ai/methodology/system-and-hardware-benchmarking). Vendor speed claims (Cerebras about 3,000 tokens/s vs AA about 1,925 tokens/s for gpt-oss-120B) diverge — [Cerebras](https://www.cerebras.ai/blog/cerebras-cs-3-vs-groq-lpu); [markaicode](https://markaicode.com/benchmarks/groq-mistral-large-h100-throughput-benchmark/). Structured-output benchmarks report compile time and time per output token on specific GPUs, and some deliberately defeat grammar caching — [Red Hat vLLM](https://developers.redhat.com/articles/2025/06/03/structured-outputs-vllm-guiding-ai-responses)
- **Splits and contamination**: zero-shot EE papers use inconsistent splits, and the MAVEN test set is not public, so dev-set reporting is common — [arXiv 2211.05156](https://arxiv.org/pdf/2211.05156). Many classification and IE benchmarks are public and pre-date current models, so contamination is a standing risk. None of the retrieved papers quantified it.
- **Vendor-authored evaluation**: the OpenAI structured-output "100%" figure comes from an undisclosed internal eval — [OpenAI](https://openai.com/index/introducing-structured-outputs-in-the-api/). SEA-HELM is run by the SEA-LION developers — [arXiv 2502.14301](https://arxiv.org/abs/2502.14301v2). The main subject of 2611.20191 is a commercial system (Jev) — [arXiv 2611.20191](https://arxiv.org/abs/2611.20191). JSONSchemaBench co-authors develop Guidance — [arXiv 2501.10868](https://arxiv.org/abs/2501.10868)

#### Methodology card: Sclar et al. 2024 (arXiv 2310.11324)
- (a) 50+ public classification and NLI-style tasks, few-shot prompting, many open models (LLaMA-2 etc.) and GPT-3.5 via API, with formats sampled from a grammar of plausible formats (320 formats, 53 tasks for GPT-3.5) — [arXiv](https://arxiv.org/abs/2310.11324)
- (b) Accuracy spread (max minus min) across formats, using Bayesian-optimisation search under a compute budget.
- (c) Relevance: **Medium to High**. Any prompted classifier we test is subject to this variance.
- (d) Mostly 2023 open models. Variance for 2026 instruction-tuned or reasoning models is likely smaller but unmeasured in the sources found.

### Inferences
Practices the study should adopt to close the gaps with our use case:
- **Custom labels**: report per-label precision, recall and F1, plus macro-F1 over the 6 classes (including "none"), and *exact-set match* per message for multi-event messages. Single-label accuracy hides multi-event errors.
- **Factuality slice**: report the false-positive rate on requests, plans and negations as a separate headline metric. The literature shows this is where LLMs fail (MAVEN-Fact) and where LLM-trained students lose precision (Pangakis & Wolken).
- **Span scoring**: report both strict and normalised or soft location match, following Han et al.
- **Uncertainty**: bootstrap 95% CIs over messages, and paired tests (for example McNemar) between systems. Almost none of the retrieved studies did this.
- **Prompt variance**: test 3 to 5 prompt or format variants per LLM and report the range, following Sclar et al.
- **Calibration**: report ECE where token log-probabilities or calibrated scores are available. 2611.20191 indicates calibration matters as much as model choice.
- **Speed under our conditions**: measure TTFT and end-to-end latency from a Singapore-region client with short prompts (about 300 to 1,000 tokens), stated concurrency (1 and N), warm-up excluded, schema cache warmed, and reasoning disabled. Report p50, p95 and throughput at the provider rate limit, not AA headline numbers.
- **Contamination and LLM labels**: keep a human-adjudicated test set that was never seen by any labelling LLM. If LLM labels are used for training, do not use the same LLM's labels as the test gold.

### Gaps
- The retrieved sources contain no published evaluation protocol for "LLM event extraction from short noisy chat in a creole or dialect".
- No study reported in the sources measures speed and accuracy jointly under the same conditions for both prompted LLMs and fine-tuned encoders.
- Whether 2611.20191 or JSONSchemaBench report confidence intervals could not be confirmed (full text blocked).
