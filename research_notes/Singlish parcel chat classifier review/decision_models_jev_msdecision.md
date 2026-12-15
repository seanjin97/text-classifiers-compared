# Decision / "System 1" classifier models: TypeSafe Jev (jev-1.13 / jev-1.14), Microsoft-Decision-1 (and 1.1), and open re-implementations (Featherless Simple Jev and others)

> **Evidence status (read first).** This session could not open pages directly: WebFetch failed with DNS errors for openrouter.ai, techcommunity.microsoft.com and arxiv.org (the session's network allowlist blocks them). Every number below therefore comes from **search-engine result excerpts and summaries** of the cited pages, not from reading the PDFs or docs end to end. Each claim carries the URL of the page the excerpt came from. Treat all figures as "reported, not verified against the primary text" unless a note says more. A follow-up pass with arxiv.org, openrouter.ai and techcommunity.microsoft.com allowed should check the key numbers flagged below. Several model names in these sources (GPT-6 Luna, GPT-6 Sol, Qwen3.8-27B, Laya, Quyet-1.0-Large, H2O-Lightning-4B) appear as the sources report them; I could not independently confirm they exist.
>
> **Source-type legend:** [VENDOR] = model maker or its platform partner (TypeSafe, Microsoft, OpenRouter, Featherless); [COMPETITOR] = a rival vendor (Cisco, H2O.ai); [PREPRINT] = arXiv, not peer-reviewed; [SECONDARY] = blog, aggregator or news site; [COMMUNITY] = GitHub repos, issues, curated lists.

---

## 1. What are these models? (architecture, base model, versions, availability, pricing)

### Takeaway
Jev (TypeSafe) and Microsoft-Decision-1 are hosted, closed-weight "typed decision models". They take a text state plus closed-form questions and return probabilities over fixed options in a single pass, with no generated text. Both cost **$0.042 per 1M input tokens with free output**. Jev has a 262K-token context (OpenRouter listing). Microsoft-Decision-1 is a post-trained **Qwen3.5-9B** with a 32,768-token, text-only context in v1, superseded by Decision-1.1 (GA 17 Nov 2026). Jev's architecture and training ("RLCD") are undisclosed beyond vendor descriptions.

### Cited Findings
**TypeSafe Jev**
- Jev 1.14 is TypeSafe's structured decision model, described as the first of its "System One" models. It returns typed answers, not free text. OpenRouter model ID `typesafe/jev-1.14`, listed 14 Oct 2026. The alias `~typesafe/jev-latest` tracks the newest release, and `typesafe/jev-1.13` remains available. It accepts text and images, has a **262,144-token context**, and costs **$0.042/1M input, $0 output**. [VENDOR] — [OpenRouter Jev 1.14 page](https://openrouter.ai/typesafe/jev-1.14); [OpenRouter "What is Jev?" blog](https://openrouter.ai/blog/insights/what-is-jev/)
- Jev was first released on **15 September 2026**. Within its first week the ecosystem grew to 1,865 new GitHub repositories with 43,750 stars. [PREPRINT] — [arXiv 2609.30216 "Jev in the Wild"](https://arxiv.org/abs/2609.30216)
- Jev runs on the OpenRouter **Decisions API, not chat completions**, so chat SDKs do not work with it. [VENDOR] — [OpenRouter "What is Jev?"](https://openrouter.ai/blog/insights/what-is-jev/)
- The direct TypeSafe model ID is `jev-1.14.0`, and the OpenRouter ID is `typesafe/jev-1.14`. [COMMUNITY] — [everruns PR #5096](https://github.com/everruns/everruns/pull/5096)
- Jev is also listed by other gateways: AI/ML API (POST /v1/decisions), SandBase and Requesty (text-only through Requesty). [SECONDARY] — [aimlapi](https://aimlapi.com/models/typesafe-jev-1-14); [SandBase](https://www.sandbase.ai/models/typesafe/jev-1.14#api); [Requesty](https://www.requesty.ai/blog/typesafe-jev-explained)
- The OpenRouter Jev 1.13 page lists **a single provider, TypeSafe**. [VENDOR] — [OpenRouter Jev 1.13 page](https://openrouter.ai/typesafe/jev-1.13)
- A clinical-trial study of jev-1.14.0 found that it returns a selected label, a probability distribution over labels and a derived confidence score, with **no rationale**. The study notes the "underlying architecture and training were not accessible". [PREPRINT] — [arXiv 2610.35721 "Can JEV Support Clinical Trial Criteria Assessment?"](https://arxiv.org/pdf/2610.35721)
- TypeSafe claims **70–500 ms latency** and a training method called **RLCD** ("Reinforcement Learning for Calibrated Decisions"). Another paper stresses these are developer claims and that Jev had not been independently evaluated in peer-reviewed work. [PREPRINT survey quoting VENDOR] — [arXiv 2610.33775 Hitchhiker's Guide](https://arxiv.org/pdf/2610.33775)
- One review states that the vendor "publishes no public benchmark results or calibration metrics and does not describe the training method technically". [SECONDARY via search summary] — [arXiv 2609.29429 "Just Ask Jev"](https://arxiv.org/abs/2609.29429); [redreamality blog](https://redreamality.com/blog/just-ask-jev-rlcd-alignment-failure-detection/)
- Pricing variants: most listings say $0.042/1M input. At least one says $0.04. [SECONDARY] — [aimlapi](https://aimlapi.com/models/typesafe-jev-1-14); [jevai.fyi pricing](https://www.jevai.fyi/pricing/)
- **Context-window conflict:** OpenRouter lists 262,144 tokens for Jev. Some secondary sites cite 32k, possibly confusing it with Microsoft-Decision-1. [SECONDARY] — [jevaiguide.com](https://jevaiguide.com/jev-pricing/); [jevpricing.com](https://jevpricing.com/api/)

**Microsoft-Decision-1 / 1.1**
- Microsoft-Decision-1 is a hosted decision model built by **post-training Alibaba's open-weight Qwen3.5-9B**. It returns calibrated probability scores for each predefined option in one pass, as JSON. [VENDOR] — [Microsoft Tech Community launch post](https://techcommunity.microsoft.com/blog/azure-ai-foundry-blog/introducing-microsoft-decision-1-in-microsoft-foundry-for-decision-and-classific/4562742); [MarkTechPost, 9 Oct 2026](https://www.marktechpost.com/2026/10/09/microsoft-ai-releases-microsoft-decision-1-a-qwen3-5-9b-decision-scoring-model/)
- Microsoft says it plans to **rebase the model onto Microsoft AI (MAI) and OpenAI models later**. [SECONDARY] — [The New Stack](https://thenewstack.io/microsoft-decision-model-foundry/); [dev.to "Qwen-to-MAI rebase catch"](https://dev.to/yong_yu_f98e15562e9b120a0/microsoft-decision-1-just-landed-first-systemone-call-free-output-tokens-and-the-qwen-to-mai-1819)
- v1 accepts **32,768 input tokens, text only, no images**, and its **weights are not distributed**. Microsoft's performance claims are self-reported. [SECONDARY] — [The New Stack](https://thenewstack.io/microsoft-decision-model-foundry/); [eesel.ai](https://www.eesel.ai/blog/microsoft-decision-1); [orcarouter](https://www.orcarouter.ai/blog/microsoft-decision-1-explained)
- Price is **$0.042/1M input, no output charge**, and the model is listed on OpenRouter. [SECONDARY] — [techjacksolutions](https://techjacksolutions.com/ai-brief/microsoft-decision-1-qwen35-decision-scoring-model/); [aibacon](https://aibacon.net/posts/microsoft-decision-1-qwen3-5-9b-decision-model-foundry-openrouter-0-042-mtok-jev-api-83-5-percent-36-benchmarks-85-ms.html)
- **Status and date conflict:** one source calls v1 "public preview", others "generally available". Launch dates vary from 8 to 10 Oct 2026. [SECONDARY] — [hokai.io](https://hokai.io/hub/models/microsoft-decision-1); [aitoolsreview](https://aitoolsreview.co.uk/insights/microsoft-decision-1-fast-decision-model)
- **Decision-1.1:** GA on **17 Nov 2026** on Foundry, OpenRouter and Vercel. It adds PNG/JPEG image input and is ">2x faster" than v1 at the same list price: **$0.042/1M (Global Standard), $0.05/1M (Data Zone Standard, EU)**. It scores 68 on the "Artificial Analysis Decision Index". One timeline says **v1 retires 4 Feb 2027**. [SECONDARY] — [rezolve.ai](https://www.rezolve.ai/blog/microsoft-decision-1); [ai-tldr](https://ai-tldr.dev/releases/microsoft-decision-1-1/); [innfactory](https://innfactory.ai/en/ai-models/microsoft-decision-1/); [OpenRouter Decision-1.1 page](https://openrouter.ai/microsoft/microsoft-decision-1.1)

**Open re-implementations and other System 1 models**
- **Featherless Simple Jev** is an open-source re-implementation of the Jev interface on existing open models. It reads the model's **next-token logits** for each question and builds a JSON answer (choices, rubric scores, truth/support), with **no autoregressive decode loop**. Named backbones: `featherless-ai/Qwen3.8-27B-classifier` and `featherless-ai/Qwen3.6-35B-A3B-classifier`. Image input works for Gemma and Qwen only. There is a free demo API, and production pricing is "from $0.28/1M tokens", though an older page says $0.03/1M input (unresolved conflict). The GitHub repo includes a Hugging Face server for self-hosting. [VENDOR] — [simple-jev.featherless.ai](https://simple-jev.featherless.ai/); [GitHub featherless-ai/simple-jev](https://github.com/featherless-ai/simple-jev); [Featherless blog](https://featherless.ai/blog/jev-llm-classifier-qwen3-simple-jev)
- One paper reports simple-jev (Qwen3.8-27B) at **88.3% accuracy on a pooled set of public judgments, "close to Jev's 88.3%"**. The identical figures are suspicious and may be a summarizer error, so verify. [PREPRINT via search summary] — [Featherless Simple Jev search results](https://simple-jev.featherless.ai/)
- "Releasing the Inner Jev: A Simple Recipe for Open Decision Models" argues that a simple approach on open-source LMs already performs comparably to Jev. [PREPRINT] — [arXiv 2610.17205](https://arxiv.org/pdf/2610.17205)
- Other System 1 models named in the evidence:
  - **Laya**: open-weight, with a multilingual variant. Cited as fast but weak at low-FPR operating points. [COMPETITOR] — [Cisco blog](https://blogs.cisco.com/ai/jev-decision-models-on-trial)
  - **Cisco Decision Model 1**: Cisco says it "matched or beat Jev on four of five benchmarks". [COMPETITOR] — [Cisco DM1 post](https://blogs.cisco.com/ai/cisco-decision-model-1-the-decision-plane-for-agenticops)
  - **OpenAI Decisions API**: reported at $0.10/M vs Jev's $0.042/M. [SECONDARY] — [explainx](https://explainx.ai/blog/openai-decisions-api-developer-verdict-vs-jev-2026)
  - **H2O-Lightning-4B** and **Quyet-1.0-Large**. — [implicator.ai](https://www.implicator.ai/microsoft-decision-1-speed-comparison-h2o/)
  - **Decider, SemIf, Bespoke-Nimble**. — [arXiv 2610.03324](https://arxiv.org/abs/2610.03324)
  - **JEV-27B** (AutoTrust AI, open). — [dev.to](https://dev.to/prabhakar_chaudhary_7afe4/jev-27b-how-autotrust-ai-built-an-open-decision-model-that-thinks-fast-and-reasons-deep-4703)
  - **NanoJev**: a local research model. — [arXiv 2610.04985](https://arxiv.org/pdf/2610.04985)
  - **Jev-AR**: a 322M Arabic router fine-tuned from Laya-multilingual. — [HF jev-ar](https://huggingface.co/atmaneayoub/jev-ar)
- Self-hosted open decision models: on SO-Arena, every open-weight model tested answers in under **0.3 s per task on one H100**. [PREPRINT] — [arXiv 2611.15777 SO-Arena](https://arxiv.org/pdf/2611.15777). An audit measured **~111–141 ms on 4B-class** decision models, mostly spent on prefill. [PREPRINT] — [arXiv 2611.12521](https://arxiv.org/pdf/2611.12521)

### Inferences
- Both hosted models are opaque (no weights, and for Jev no architecture or training data). Benchmark contamination cannot be ruled out for any public dataset, and behavior can change silently across versions (1.13 to 1.14, v1 to 1.1, and Microsoft's planned base-model rebase). For a production parcel pipeline, pin the version and re-validate on every release.
- Microsoft-Decision-1 is a 9B Qwen post-train scored from one forward pass. A self-hosted Qwen-family model run through Simple Jev-style logit reading is therefore a plausible local stand-in for latency and privacy comparisons.

### Gaps
- Jev's parameter count, base model and training data are undisclosed. No source gave them.
- The official Microsoft Foundry model card could not be read directly. Card content here comes from secondary summaries (see section 4).

---

## 2. Exact API mechanics: request/response shapes, question types, multi-question requests, billing, context, state

### Takeaway
The OpenRouter Decisions API (POST `/api/alpha/decisions`, now `/api/v1/decisions`) and Microsoft's Foundry `.../providers/microsoft/v1/systemone` endpoint both take a **`questions` map keyed by your own question names**. Question types are **noul** (yes/no probability), **choice** (one winner from named options, with probabilities), **score** (expected value over ordered levels) and **box** (image bounding box; Jev 1.14 only). Many questions can share one state in one request. Billing is **input tokens only**, so the shared state is billed once and each extra short question adds roughly 13–15 tokens. Reported latency barely rises with question count. Calls are stateless: all context must travel in the `state` text each time. The v1 OpenRouter endpoint adds `extract_text`-type "value questions". I could **not confirm** that Jev or Microsoft-Decision-1 serve them, and Microsoft's model card excludes open-ended tasks.

### Cited Findings
**OpenRouter Decisions API**
- The endpoint POST `/api/alpha/decisions` answers typed questions about a piece of application **state**. There are four question types: **noul (yes/no), choice, score, box**. Answers are typed objects with probabilities, not text. [VENDOR] — [OpenRouter Decisions guide](https://openrouter.ai/docs/guides/features/decisions)
- **Request shape:** the body has `model` and a `questions` map. Each question has `type`, `instructions` and `criteria`. The official sample request shows a noul question with true/false criteria, a choice question with named team options, and a score question with an ordered list of urgency levels. [VENDOR] — [Submit a Decisions request (alpha)](https://openrouter.ai/docs/api/api-reference/alphadecisions/submit-a-decisions-request); [Decisions schema reference](https://openrouter.ai/docs/guides/features/decisions-schema)
- **Answer shapes:** choice returns the winning key with optional probabilities and confidence. Score returns an **expected value from 0 to N-1**, where N is the number of criteria entries. Box returns top/bottom/left/right edges as fractions of the image size. [VENDOR] — [Decisions schema reference](https://openrouter.ai/docs/guides/features/decisions-schema)
- **Box** questions take no criteria (a box with criteria is rejected locally) and work only on **Jev 1.14**. Jev 1.13 rejects box with HTTP 400, and "no other Decisions model supports it". [VENDOR/COMMUNITY] — [OpenRouterTeam/skills PR #201](https://github.com/OpenRouterTeam/skills/pull/201); [felo Jev 1.14 listing](https://openapi.felo.ai/models/typesafe/jev-1.14)
- **Images:** noul/choice/score/box accept only PNG and JPEG assets. In v1 the state is text only and images and PDFs go in `assets`. On TypeSafe's own API, images can go in state, instructions or criteria. One listing says this requires the header `TypeSafe-Danger-Zone-Images: true`. [VENDOR/SECONDARY] — [Decisions API v1 docs](https://openrouter.ai/docs/guides/features/decisions-v1); [felo listing](https://openapi.felo.ai/models/typesafe/jev-1.14)
- **v1 endpoint:** POST `/api/v1/decisions` answers noul/choice/score/box and **also extracts typed values** (text, numbers, dates, durations, estimates, forecasts, lists) in the same request. Value-question types include `extract_text`, `extract_number`, `extract_date`, `extract_time`, `extract_datetime`, `extract_duration`, `extract_estimate`, `extract_forecast`, and list variants `multi_extract_text` / `multi_extract_number` / `multi_extract_date`. Every `/api/alpha/decisions` body works unchanged on v1. The API is labelled alpha and the schema may change. [VENDOR] — [Decisions API v1 docs](https://openrouter.ai/docs/guides/features/decisions-v1); [Submit a Decisions request (v1)](https://openrouter.ai/docs/api/api-reference/decisions/submit-a-decisions-request)
- **Which models serve value questions:** model discovery for `extract_*` uses `GET /api/v1/models?endpoints=/api/alpha/extractions`, a separate Extractions model list. The v1 API-reference example uses `"model": "typesafe/jev-1.13"` with **noul and choice only**. [VENDOR] — [Decisions API v1 docs](https://openrouter.ai/docs/guides/features/decisions-v1); [Extractions API guide](https://openrouter.ai/docs/guides/community/extractions)
- Jev "does not generate natural-language text". [SECONDARY] — [Requesty](https://www.requesty.ai/blog/typesafe-jev-explained); [OpenRouter Jev docs](https://openrouter.ai/docs/guides/community/jev)
- **Billing:** Jev charges for input tokens and output tokens are free. Each response includes a **`cost` field (USD)**. [VENDOR] — [OpenRouter Jev docs](https://openrouter.ai/docs/guides/community/jev)
- **Multi-question cost and latency:** a third-party test found that going from **1 to 20 questions on one message added ~256 input tokens (~13 tokens per question) and no added latency**. Asking everything in one call is cheaper than one call per question because **shared state is billed once**. [SECONDARY, single tester] — [dryhurst.io](https://dryhurst.io/articles/jev-openrouter-decisions-api/) (attribution from the search summary; the page could not be opened)
- Rule-of-thumb cost formula: cost ≈ (state tokens + ~15 tokens per short yes/no question) × $0.042 / 1,000,000. A **three-question support-ticket call used ~447 input tokens, costing ~$0.000019**, so about $19 per million such calls. [SECONDARY] — [jevai.fyi pricing](https://www.jevai.fyi/pricing/); [jevaiguide pricing](https://jevaiguide.com/jev-pricing/)
- The Hitchhiker's Guide reports that a **10-decision pipeline runs at ~1.3x the latency of a single decision**. [PREPRINT] — [arXiv 2610.33775v2](https://arxiv.org/html/2610.33775v2)
- HATEDECIDE found that **splitting a task into several questions barely changes latency but raises cost**: Jev's cost rose **+64% on HateCheck and +139% on Dynamic**. [PREPRINT] — [arXiv 2610.03324](https://arxiv.org/abs/2610.03324)

**Microsoft Foundry (systemone)**
- The endpoint is **POST `<your-foundry-resource-endpoint>/providers/microsoft/v1/systemone`**, with no fixed default URL. `model` is your **deployment name**, not the model name. Authentication is Microsoft Entra ID (recommended) or an API key. Question types are noul, choice and score, and score takes an ordered list of level labels. [VENDOR] — [Microsoft Learn: Deploy and use Microsoft-Decision-1.1](https://learn.microsoft.com/en-us/azure/foundry/foundry-models/how-to/use-foundry-models-microsoft-decision); [MicrosoftDocs GitHub source](https://github.com/MicrosoftDocs/azure-ai-docs/blob/main/articles/foundry/foundry-models/how-to/use-foundry-models-microsoft-decision.md)
- **Response:** an `answers` object keyed by question name. Choice answers carry the selected option and a probability per option. The docs' example `answers.damaged.noul` holds the probability that a photo shows damage. Each response reports the deployed model name and token usage. [VENDOR] — [Microsoft Learn](https://learn.microsoft.com/en-us/azure/foundry/foundry-models/how-to/use-foundry-models-microsoft-decision)
- Output is numeric only. The model has a 32K context and zero output-token billing. [SECONDARY] — [dev.to first systemone call](https://dev.to/yong_yu_f98e15562e9b120a0/microsoft-decision-1-just-landed-first-systemone-call-free-output-tokens-and-the-qwen-to-mai-1819)
- A Medium post describes response kinds as "predicate, choice, score, or refusal", which conflicts with Microsoft's noul/choice/score docs. A GitHub issue says the exact usage and error-body shapes were not verified. **No rate limits had been published as of Oct 2026.** [SECONDARY/COMMUNITY] — [Medium (Rajguru)](https://medium.com/@manoranjan.rajguru/title-the-decisions-api-in-microsoft-foundry-replacing-generative-guesswork-with-typed-e2726945df29); [system_one_client issue #27](https://github.com/schainks/system_one_client/issues/27); [systemonemodels.org](https://systemonemodels.org/models/microsoft-decision-1/)
- The model card **rules out** text generation, open-ended Q&A, conversation, translation, summarization and "any task without a closed question and fixed options". [SECONDARY summary of the card] — [eesel.ai](https://www.eesel.ai/blog/microsoft-decision-1); [innfactory](https://innfactory.ai/en/ai-models/microsoft-decision-1/)

### Inferences
- **Multi-label tagging for the parcel task:** five **noul** questions in one request (`picked_up`, `dropped_off`, `not_picked_up_no_show`, `missing_not_found`, `returned_cancelled`) give five independent probabilities. Several can be high at once, and "none" is the case where all fall below their thresholds. That fits multi-event messages. A single **choice** question returns one winner (a distribution summing to 1 across options), so it suits only single-label routing. It would misrepresent "PO 3 parcels, 1 RTS" unless the options list label combinations. Count questions (e.g., a score for "how many events") could be added in the same request at ~13–15 tokens each.
- **Actual vs planned events:** the "happened vs requested" rule ("pls PO at 3pm" is not an event) must be written into each question's `instructions`/`criteria`, or asked as a separate noul gate ("Does the message report a completed action?"). TDM-Gauntlet found that most of Jev's shortfall came from annotation conventions the label name did not state (section 3), and this is exactly such a convention. Definitions of PO/DO/RTS/DP and of Singlish particles also belong in the instructions. That raises per-request tokens but not output cost.
- **Location extraction:** on current evidence, neither Jev nor Microsoft-Decision-1 can return a free-text location span. If the location vocabulary is closed (known depots, postal districts, customer sites), a **choice** question over the known locations is a workaround. Otherwise a second model is needed: an LLM, an NER model, or OpenRouter's v1 `extract_text` served by an Extractions-capable model. That second model sets the pipeline's latency and cost.
- **State:** the API is stateless. Each call must carry the message, plus any thread context (e.g., the previous 2–3 messages if "done liao" refers back to an earlier PO request), in `state`. The extra context is billed as input each time.

### Gaps
- I could not confirm that `typesafe/jev-1.14` or Microsoft-Decision-1/1.1 accept `extract_*` value questions on `/api/v1/decisions`. A primary-doc check is needed.
- Whether per-question criteria text is billed per question as plain input tokens (presumably yes) is not stated in any excerpt.
- I found no published request-size limits (maximum questions per request) or rate limits for either model.

---

## 3. Published evaluations: numbers plus a methodology card for each study

### Takeaway
Independent preprints broadly find that Jev matches or comes close to mid-tier LLMs on many classification tasks at much lower latency, with mixed cost advantages. It trails fine-tuned or purpose-built classifiers when labels follow conventions that the label name does not state, and when strict low-false-positive operating points are required. It **over-flags benign inputs** (27% in one adversarial study, and over-refusal rising from 1.2% to 10.8% as a guardrail) and is brittle to adversarial text. Calibration is good when pooled but uneven per dataset. **Thresholds must be tuned per task and per locale.** Almost all evidence is English. The closest match to our use case is the churn-intent study: short chatbot messages and a custom label, where the best typed decision models reach F1 0.93–0.95.

### Cited Findings

#### 3.1 Cisco blog, "Jev: Decision Models on Trial" (Prashanth Arun) [COMPETITOR]
- At **0.5% FPR on Cisco's multi-turn test set, recall was: Cisco fine-tuned 1B encoder 61%, Jev 34%, Laya ≈0%**. Laya's zero-shot scores did not separate reliably at low FPR and gave "no useful operating point within budget on any dataset". The authors conclude the approaches are complementary: classifiers for high-volume routine work, decision models for new or changing categories. — [Cisco blog](https://blogs.cisco.com/ai/jev-decision-models-on-trial); [wpnews mirror](https://wpnews.pro/news/jev-decision-models-on-trial)
- **Methodology card**
  - (a) Design: 24 harm categories from the Cisco AI Security Framework. Six datasets of ~33,000 items, the largest a multi-turn set of 18k conversations. **All six were labelled against Cisco's taxonomy by an LLM** using full category definitions ("model-generated reference labels, not human-adjudicated ground truth"). The comparator is a 1B encoder fine-tuned on the 24 categories. Jev and Laya were run zero-shot. Train/test split sizes and prompt wording were not in the excerpts. The operating point is a fixed 0.5% FPR budget, so thresholds were set per model to hit that budget. — [Cisco blog](https://blogs.cisco.com/ai/jev-decision-models-on-trial)
  - (b) Measurement: recall at a fixed FPR. No CIs or significance tests were reported in the excerpts, and no speed figures.
  - (c) Relevance: **Medium**. It uses custom, taxonomy-specific labels (closest in spirit to our custom event labels) and shows what a fine-tuned small encoder can do. But the domain is safety moderation on English conversations, not short operational chat.
  - (d) Threats: competitor authorship (Cisco sells its own classifier and Decision Model 1); LLM-generated labels that may favour models trained on similar labels; Cisco-defined taxonomy; data release status unknown.

#### 3.2 arXiv 2610.17820, "Same Attack, Different Judge" (Li, Huang, Zhang, Liu; 13 Oct 2026; 21 pp.) [PREPRINT]
- Without attack, **Jev detects only 62% of phishing emails vs 77–81% for GLM judges**. The same forgeries **bypass 19–29%** of the emails Jev flags. Jev is the **fastest judge** but **flags the most benign requests (27%)**. A bare "training-example" statement makes Llama Guard 3 miss 62% of the phishing it had flagged. Prompt Guard 2 scores almost all injected cases far below 0.5 (median 0.002) at the shared threshold. — [arXiv 2610.17820](https://arxiv.org/abs/2610.17820); [HTML](https://arxiv.org/html/2610.17820)
- **Methodology card**
  - (a) Design: a controlled harness sends each system the **byte-identical payload under the same policy**. Four tasks on public data: input moderation, injection detection, routing, phishing detection. **50 attack variants from 13 families.** Targets: Jev, five GPT/GLM judges, Llama Guard 3 (8B) and Prompt Guard 2 (86M and 22M; 22M run offline). Standard public-benchmark labels. A **shared threshold** (0.5) was applied, not per-model calibration. Exact dataset sizes were not in the excerpts.
  - (b) Measurement: detection rate, bypass rate, clean-benign FPR. Latency is plotted as median seconds on a log scale (generative judges only; local classifiers apparently not charted). CIs not seen in the excerpts.
  - (c) Relevance: **Low–Medium**. Parcel drivers are not adversarial, but the 27% benign flag rate is a warning about over-tagging non-events (requests/plans) as events.
  - (d) Threats: authors' own harness and attack families; one shared threshold may disadvantage some systems; English only.

#### 3.3 arXiv 2610.04985, "Hidden Risks of Jev: An Empirical Study of Security, Privacy, and Dual Use" (Wang, Zhu, Chen, Li, Yang, Liu; 4 Oct 2026) [PREPRINT]
- Prompt injection and adversarial suffixes can steer Jev's decisions. **Backdoors** can be planted in NanoJev through training-data poisoning, which points to supply-chain risk. Inference attacks recover hidden attributes from answers alone: one report says **4 personal attributes were inferred across 200 tested states**. The appendix covers jailbreaks and **model extraction**. — [arXiv 2610.04985](https://arxiv.org/pdf/2610.04985); [HTML v1](https://arxiv.org/html/2610.04985v1); [mallory.ai summary](https://mallory.ai/stories/01a11bcc-25d6-7324-9f42-3422353f083c); [awesome-jev-security](https://github.com/Sarim-MBZUAI/awesome-jev-security)
- Related: FlipJev reports fast black-box universal adversarial suffixes against typed decision models. [PREPRINT] — [arXiv 2610.38895](https://arxiv.org/pdf/2610.38895)
- **Methodology card**
  - (a) Design: attacks on the official Jev API, plus a local "NanoJev" whose training data the authors control (for the poisoning experiments). Attack-crafted inputs. No standard classification labels.
  - (b) Measurement: attack success and attribute-inference success. No speed measurement.
  - (c) Relevance: **Low**. It is a security study. The relevant point is that free-text driver messages pasted into `state` can contain instruction-like text that shifts decisions.
  - (d) Threats: NanoJev results may not transfer to production Jev; the attack setups are the authors' own.

#### 3.4 arXiv 2610.33775, "The Hitchhiker's Guide to System 1 Models: Fast Decision-Making Beyond LLMs" (v2) [PREPRINT survey]
- A 10-decision pipeline costs ~**1.3x** the latency of one decision. Contrastive or decision models can match generative verifiers in agent workflows at **~4–5x lower latency**. It quotes TypeSafe's 70–500 ms and RLCD claims. — [arXiv 2610.33775v2](https://arxiv.org/html/2610.33775v2); [PDF](https://arxiv.org/pdf/2610.33775)
- **Methodology card**
  - (a) Design: a survey and synthesis. Its latency table compiles figures from mixed sources; per-row provenance was not visible in the excerpts.
  - (b) Measurement: aggregated latency multiples. Hardware and network conditions vary across the cited sources.
  - (c) Relevance: **Medium**, only for the multi-question latency rule of thumb (5 noul questions should cost little extra time).
  - (d) Threats: secondary aggregation; vendor numbers mixed with measured ones; the search summary warned that the figures "aren't directly comparable".

#### 3.5 arXiv 2611.08845, "Jev as an LLM Safety Guardrail" (Cognetti, Krishnamachari; 6 Nov 2026) [PREPRINT]
- With tiered filtering (input filter plus selective output review), **40/720 (5.6%) harmful-labelled prompts were answered, 10/250 (4.0%) benign prompts were refused, and 79/970 (8.1%) needed output review**. With the input filter alone, harmful answers fell from **73.2% to 2.4%** while benign over-refusal rose from **1.2% to 10.8%**. — [arXiv 2611.08845](https://arxiv.org/abs/2611.08845); [themoonlight review](https://www.themoonlight.io/en/review/jev-as-an-llm-safety-guardrail-an-empirical-study-of-input-filtering-selective-output-review-and-over-refusal)
- **Methodology card**
  - (a) Design: Jev guards a Qwen2.5-1.5B pipeline. Three configurations (unfiltered, Jev input filter, tiered). **970 prompts**: 720 harmful-labelled (520 AdvBench, 200 XSTest-unsafe) and 250 benign (XSTest-safe), all standard public benchmarks. Threshold details were not in the excerpts. Code and data are on GitHub.
  - (b) Measurement: proportions answered or refused. "Answered" is a proxy (delivered with no detected refusal or block), not proof of harmful help. No CIs or latency seen in the excerpts.
  - (c) Relevance: **Low**. The useful lesson is over-flagging: moving the threshold trades misses for false positives.
  - (d) Threats: a small benign set (250); proxy outcome measure; AdvBench and XSTest are widely published, so contamination is possible.

#### 3.6 arXiv 2609.30216, "Jev in the Wild" (Ling, Xue, Ye; 24 Sep 2026; cs.SE) [PREPRINT]
- The study covers **2,170 public Jev projects** on GitHub (as of 22 Sep 2026). There were 1,865 new repos and 43,750 stars in the first week after release (15 Sep 2026). **69.7%** of projects with an identified purpose use Jev for two or more purposes, and "attribute judgment" is the most common purpose. — [arXiv 2609.30216](https://arxiv.org/abs/2609.30216); [alphaXiv](https://www.alphaxiv.org/abs/2609.30216); [GitHub godxue1/Jev_in_the_wild](https://github.com/godxue1/Jev_in_the_wild)
- **Methodology card**
  - (a) Design: a mining study of GitHub repositories. Purposes were coded by the authors (procedure not in the excerpts). No accuracy evaluation.
  - (b) Measurement: counts and proportions. No speed.
  - (c) Relevance: **Low**. Ecosystem adoption only.
  - (d) Threats: the summary figures come from secondary sites (alphaXiv); GitHub stars are a noisy popularity signal.

#### 3.7 arXiv 2610.06625, "JEV versus LLMs: Accuracy, Cost and Calibration on Seven Political Science Replications" (Denney, DiGiuseppe; Oct 2026; 71 pp., 14 tables) [PREPRINT]
- JEV **matches or comes close to** both comparison LLMs (mid-tier commercial "GPT-6 Luna" and open-weight "Qwen3.8-27B") across varied tasks, and roughly matches open-weight models that can run locally. **No cost advantage over GPT-6 Luna at OpenAI batch prices.** On calibration, a V-Dem example gives **ECE 0.06 for JEV vs 0.15 for Qwen**. JEV beat GPT-6 Luna's token probabilities on single queries but was **not consistently better than Qwen3.8-27B**. The main advantages are **speed** and easy parsing of choice probabilities. — [arXiv 2610.06625](https://arxiv.org/abs/2610.06625); [Pixels & Patterns blog](https://www.pixelsandpatterns.org/p/jev-is-fast-is-it-better-than-llms); [ScholarBro summary](https://scholarbro.com/p/228775-jev-versus-llms-accuracy-cost-and-calibration-on-seven-political-sci); [ArXivSignals](https://arxivsignals.io/papers/2610.06625)
- **Methodology card**
  - (a) Design: seven published political-science text-classification studies re-run, comparing JEV against the original LLM and **human coder** labels from those papers and two current LLMs. The labels are each study's **custom codebook categories**, i.e. task-specific researcher-defined labels (V-Dem is one source). Per-replication dataset sizes, prompt phrasing and thresholds were not in the excerpts.
  - (b) Measurement: accuracy and agreement with human labels, ECE for calibration, cost at list and batch prices. CI and significance reporting not confirmed. Speed method not confirmed.
  - (c) Relevance: **Medium–High**. Custom, user-defined labels applied zero-shot by domain researchers, which is close to our setup. But the texts are English political documents, not noisy chat.
  - (d) Threats: published replication datasets may be in training data; batch-pricing assumptions drive the cost conclusion; v2 changed only author-order metadata.

#### 3.8 arXiv 2611.20191, "Do We Still Need Fine-Tuned Classifiers? Swapping Typed Decision Models into 24 ACL-Venue Papers" (Šuppa, Kopčan; Nov 2026) [PREPRINT]
- A **zero-shot prompt directly replaced the original predictor on 12 of 46 test sets**, mostly single judgments with plain labels. It **rarely** did where the original method was trained on the paper's own labels. With **500 training labels plus validation, calibration and GEPA-style prompt optimization, the method closed a median 72% of the gap** to the paper's method. The most common cause of shortfall was **an annotation convention the label name does not state**. Fine-tuning remains the most accurate option. — [arXiv 2611.20191v1](https://arxiv.org/abs/2611.20191v1); [HTML](https://arxiv.org/html/2611.20191v1); [GitHub NaiveNeuron/TDM-Gauntlet](https://github.com/NaiveNeuron/TDM-Gauntlet)
- One search summary also says "fine-tuned encoders such as RoBERTa/DeBERTa recovered 59% of the gap and LoRA fine-tuning of an open LLM recovered 97%". **This reads as garbled and conflicts with the 72% figure, so verify against the PDF before use.** — [arXiv 2611.20191v1](https://arxiv.org/html/2611.20191v1)
- **Methodology card**
  - (a) Design: **TDM-Gauntlet**, 46 English test sets from 24 papers (ACL/EMNLP/NAACL/EACL 2024–2026). Each paper's **own splits, label definitions and metric are kept**. These are mostly **task-specific custom labels**, swapped in zero-shot and then with 500-label prompt optimization plus calibration. Exact prompt wording and thresholds were not in the excerpts. Jev is the main TDM, with "Clef" and "GPT-6 Luna Decisions" also mentioned.
  - (b) Measurement: each paper's own metric (accuracy or F1 variants), and the "fraction of gap closed" to the published method. CI reporting not confirmed. Speed not a focus in the excerpts.
  - (c) Relevance: **High**. It is the most direct test of "can a decision model replace a task-specific fine-tuned classifier with custom labels?". The failure mode (unstated annotation conventions) maps onto our "report vs request" rule.
  - (d) Threats: English only; papers from 2024–2026 may be in the training data; heterogeneous metrics make aggregation coarse.

#### 3.9 arXiv 2611.35810, "Detecting Churn Intent in Customer Chatbots: Typed Decision Models Compared with Language Models and Trained Classifiers" (Weisser, Lukassen; Nov 2026) [PREPRINT]: closest match
- The **six best typed decision models reach F1 0.93–0.95**, matching the best prompted LM with similar calibration. They can **auto-decide 96–100% of messages at 95% accuracy**. A typical decision takes **0.26–0.60 s** and costs **at most 1/14 of the best LM**. — [arXiv 2611.35810](https://arxiv.org/abs/2611.35810); [HTML](https://arxiv.org/html/2611.35810)
- **Methodology card**
  - (a) Design: **16 typed decision models** (the flagship of every OpenRouter vendor that accepted requests) vs **7 prompted LMs** and **2 classifiers trained on labelled messages**. **English chatbot messages from a public churn corpus**, with a single **custom binary label** (churn intent). The data, code, **prompts and predictions are public** on GitHub (fabian-lu/churn-typed-decision-models). Exact split sizes and thresholds were not in the excerpts. "Auto-decide at 95% accuracy" implies confidence-thresholded selective prediction.
  - (b) Measurement: F1, calibration, coverage at a target accuracy, per-decision latency (end-to-end via OpenRouter, presumably including network), cost. Concurrency and warm-up not stated in the excerpts.
  - (c) Relevance: **High**. Short user-written chatbot messages, a custom intent label, and hosted TDMs vs LLMs vs trained classifiers, all measured for speed and cost. Gaps: one binary label, English only, not code-switched.
  - (d) Threats: a public corpus (possible contamination); single task; a commentary calls it "useful but narrow".

#### 3.10 arXiv 2610.03324, "To Jev or Not? ... Structured Decision Models for Hate-Speech Moderation" (Paschalides, Pallis, Dikaiakos), introducing the HATEDECIDE framework [PREPRINT]
- The best hosted decision model, **Jev, is ~1.6 macro-F1 points behind the top commercial LLM ("Sol") at ~97% lower cost**. HateCheck cost per 1K texts: **Jev $0.033, Luna $0.120, Sol $1.177**. On HateCheck, Jev's **median latency is under half of Luna's and one quarter of Sol's**. **Laya was fastest** but much lower in macro-F1. Commercial LLMs beat every decision model by a significant margin on **only one of the four datasets**. No single decision model wins everywhere, and **Jev is the least sensitive** to configuration. Decomposing the task into several questions barely changes latency but raises Jev's cost **+64% (HateCheck), +139% (Dynamic)**. Target-group identification exceeds **macro-F1 0.92** for every model, but the "general vs directed hate" question never exceeds **0.70**. — [arXiv 2610.03324](https://arxiv.org/abs/2610.03324); [HTML v1](https://arxiv.org/html/2610.03324v1); [themoonlight review](https://www.themoonlight.io/en/review/to-jev-or-not-evaluating-the-accuracy-and-efficiency-of-structured-decision-models-for-hate-speech-moderation)
- **Methodology card**
  - (a) Design: **HATEDECIDE** evaluates six SDM configurations (Jev, Laya, Decider, SemIf, Bespoke-Nimble, ...) on four public datasets (**Dynamic, MHS, HateXplain, HateCheck**). It tests (i) supplying the dataset's own label **definition** and (ii) **decomposing** the label into several sub-questions. Labels are the standard dataset labels, which are effectively task-specific definitions. Split sizes and thresholds were not in the excerpts.
  - (b) Measurement: **macro-F1**, **median and P95 latency (ms)**, hosted inference cost (**USD per 1,000 texts**). Concurrency and network inclusion not stated in the excerpts. Significance testing is implied ("significant margin").
  - (c) Relevance: **Medium–High**. Short social-media texts, a direct test of definition-in-prompt and multi-question decomposition (our 5-noul design), and reporting of cost per 1K and P95.
  - (d) Threats: public benchmarks (contamination); English; the hate-speech domain differs from operational events.
- Separate paper: "To Jev or Not to Jev: When Can System-1 Decision Models Replace LLM Judges?" reports **$0.04–0.09 per 1,000 judgments** for one model. Its latency figures are not controlled benchmarks. [PREPRINT] — [arXiv 2611.00505](https://arxiv.org/pdf/2611.00505)

#### 3.11 arXiv 2609.29429, "Just Ask Jev: Reinforcement Learning for Calibrated Decisions as a Zero-Shot Detector of AI Alignment Failures" (Guo, Liu, Zhang et al., Griffith University and others): source of the "44 test suites, median AUROC 0.886" claim [PREPRINT]
- **Median AUROC 0.886 (95% CI 0.821–0.952)** zero-shot with a generic question. This median is over **31 benchmarks with a NOUL form**, not all 44. The full **RLCDAlignBench has 44 benchmarks, 10 failure types and 7,193 items**. It beats supervised TF-IDF and length baselines on **25 of 31**, and a split-half targeted strategy reaches **0.911 over 38**. **Fitting a threshold on 10 random items raises median generic-NOUL F1 from 0.706 (t=0.5) to 0.793.** Question wording adds little out of sample. **Reading answers as probabilities rather than argmax matters a lot**, and context helps mainly through fields that encode the label. Cost is ~**63x lower** than LLM-judge alternatives (per AI Weekly). — [arXiv 2609.29429](https://arxiv.org/abs/2609.29429); [HTML v1](https://arxiv.org/html/2609.29429v1); [GitHub RLCDAlignBench](https://github.com/sumleo/RLCDAlignBench); [AI Weekly](https://aiweekly.co/alerts/just-ask-jev-paper-reports-0886-median-auroc-detecting-10-llm-alignment); [AGI Hunt](https://agihunt.info/en/papers/2609.29429)
- Calibration caveat: the **median per-benchmark calibration error is 0.168**. Probabilities are calibrated pooled across the 44 benchmarks but **not reliably within any single one**. [SECONDARY] — [JEV report](https://jevreport.com/posts/jev-safety-and-alignment-approach)
- An independent Phenx test found a median benchmark AUROC of **0.887 for Jev vs 0.724 for an untouched Qwen3.5-9B** (the Microsoft-Decision-1 base model). [SECONDARY/COMMUNITY] — [Phenx](https://www.phenx.ai/research/jev-beat-the-4b-model-then-the-4b-model-beat-jev)
- **Methodology card**
  - (a) Design: 44 alignment-failure benchmarks built on Chen et al.'s suites. Labels are **mostly scorer labels** (i.e., model-generated), not human. Targets are 2–7B models. **jev-1.13.0 only.** The question is varied independently of the context. Thresholds: default 0.5 vs fitted on 10 items. Cached answers are released (gated HF dataset) so metrics can be recomputed offline.
  - (b) Measurement: **AUROC** (threshold-free) with bootstrap CIs, F1 at a fixed or fitted threshold, calibration error. No speed.
  - (c) Relevance: **Medium**. Not chat or events, but its **threshold lesson** (10 labelled items move F1 by ~9 points) and its **probabilities-over-argmax** finding apply directly to tuning 5 noul thresholds.
  - (d) Threats: English only; LLM-scorer labels; the authors are not TypeSafe-affiliated as far as the excerpts show, though the RLCD description comes only from TypeSafe.

#### 3.12 arXiv 2610.02267, "Fast Models, Slow Evidence: A Paired and Self-Audited Evaluation of System-1 Decision Models for LLM Agent Harnesses" (Jiawei Li; Oct 2026) [PREPRINT]
- **Jev is more accurate than Laya at 9 of 11 decision points (2 ties).** System-1 gates **save far less than naive cost accounting suggests**: omitted costs and **in-sample thresholds inflate savings**. Neither model is a usable PII-egress gate. — [arXiv 2610.02267v1](https://arxiv.org/html/2610.02267v1); [GitHub sys1-eval](https://github.com/David-DL-Space/sys1-eval)
- **Methodology card**
  - (a) Design: 11 decision points from 18 public sources. **7,283 base cases plus 6,640 robustness variants.** Byte-identical inputs, paired statistical tests, zero-shot configurations. Public, English-dominant labels. A self-audit re-checks the deployment accounting (cost, end-to-end quality, threshold selection).
  - (b) Measurement: paired accuracy comparisons with significance tests, plus a cost audit.
  - (c) Relevance: **Medium**. A methodology model for our benchmark (paired design, out-of-sample thresholds).
  - (d) Threats: English-dominant public labels; zero-shot only; single author.

#### 3.13 Other relevant results (brief)
- Clinical-trial criteria (jev-1.14.0): outputs and opacity noted above. Accuracy numbers were not in the excerpts. — [arXiv 2610.35721](https://arxiv.org/pdf/2610.35721)
- SO-Arena: every open-weight System One model answers within 0.3 s per task on one H100, "tens of times faster" than closed reasoning models. — [arXiv 2611.15777](https://arxiv.org/pdf/2611.15777)
- Explainability and perturbation audit: 111–141 ms on 4B-class decision models, mostly prefill. Speed differences reflect architecture and serving path more than the decision head. — [arXiv 2611.12521](https://arxiv.org/pdf/2611.12521)
- Community list figures (unreviewed): ~54 ms median for one model, and ~150 decisions/s for a 2B model on one H100. — [awesome-system-1-decision-models](https://github.com/SajjadPSavoji/awesome-system-1-decision-models)
- Titles found but not read (possibly relevant): "When Can You Trust a Jev Probability? Typed Decision Models as Measurements" ([arXiv 2612.07552](https://arxiv.org/pdf/2612.07552)); "JEV-as-a-Judge: Accept When Confident, Escalate When Unsure" ([arXiv 2609.26550](https://arxiv.org/pdf/2609.26550)); "Benchmarking System One decision models against trained classifiers and language models for automated decision gates" ([arXiv 2610.00346](https://arxiv.org/pdf/2610.00346)); "P(Yes): 15x Improvements via Test-Time Scaling of Decision Models" ([arXiv 2610.25474](https://arxiv.org/pdf/2610.25474)); "Reading Right, Acting Wrong" ([arXiv 2610.18579](https://arxiv.org/pdf/2610.18579)).

### Inferences
- For our five event labels, expect zero-shot Jev to do well on plain labels (e.g., "did the driver report picking up a parcel?") and to slip on convention-heavy ones: report vs plan, "RTS" vs "cancelled", "no show" vs "missing". The TDM-Gauntlet and HATEDECIDE findings (definitions matter, and hard sub-questions such as "directed vs general" stay below 0.70 F1) predict this.
- The best-supported deployment pattern is **probabilities plus per-label thresholds tuned on a held-out labelled set**, with selective prediction: auto-accept confident cases and route the rest to an LLM or a human. This follows from Just Ask Jev, the churn study and Fast Models, Slow Evidence.
- Over-flagging (27% benign flags; over-refusal 1.2% to 10.8%) suggests running a precision check on non-event messages such as "pls PO at 3pm", "ok noted" and "tmr DO can?".

### Gaps
- None of the excerpts gave per-dataset accuracy tables for the political-science study, the TDM-Gauntlet per-task scores, or HATEDECIDE per-dataset F1 values for each model.
- I found **no published study of multi-label per-message tagging** with typed decision models (several noul answers on the same text, scored by micro/macro F1).
- A general search on "Jev multi-label noul vs choice" returned only unrelated multi-label literature.

---

## 4. Microsoft's launch claims, the Foundry model card, and independent critiques

### Takeaway
Microsoft claims **83.5% average accuracy over 36 benchmarks (147,137 questions)** vs Jev's 82.3%, and an **85 ms P50** vs Jev's 240 ms. All of this is **vendor-reported, with no independent reproduction**. The speed comparison is disputed: H2O.ai says a rival measured at 29 ms was charted at 210 ms through a "JevBench adjustment". One external test measured a **459 ms median** on native Azure Foundry. Decision-1.1 is ~2.2x faster per task (274 ms to 123 ms), but cost per task barely changed. The model card warns that scores shift with phrasing and option order.

### Cited Findings
- **Launch benchmark (vendor):** 36 benchmarks, **147,137 questions**, spanning routing, ranking, long context, **multilingual**, out-of-distribution, reasoning and safety. Results: **Microsoft-Decision-1 83.5% average accuracy, Jev 82.3%**, 85 ms P50 vs Jev 240 ms (~2.8x). On calibration "Jev stays ahead", with Decision-1 given as 92.2 (metric unit unclear in the excerpt). The claim is the highest *average*, not a win on every benchmark. — [cellcog.ai](https://cellcog.ai/blog/microsoft-decision-1/); [thegenaimagazine](https://thegenaimagazine.com/microsoft-decision-1-explained-vs-jev-openai-decisions); [aibacon](https://aibacon.net/posts/microsoft-decision-1-qwen3-5-9b-decision-model-foundry-openrouter-0-042-mtok-jev-api-83-5-percent-36-benchmarks-85-ms.html)
- **Source conflict:** MarkTechPost's comparison lists **Quyet-1.0-Large at 81.9% as runner-up and does not mention Jev**. One source says Microsoft **added the Jev rows after first publishing**, and that Microsoft measured its own model through Foundry. — [MarkTechPost](https://www.marktechpost.com/2026/10/09/microsoft-ai-releases-microsoft-decision-1-a-qwen3-5-9b-decision-scoring-model/); [cellcog.ai](https://cellcog.ai/blog/microsoft-decision-1/)
- The "**35x faster**" claim is against GPT-6 Sol, not Jev, and was not found in an official Microsoft benchmark document. — [tech-insider](https://tech-insider.org/microsoft-decision-1-ai-model-35x-speed-2026/); [Medium "30 Minute Router Test"](https://medium.com/@chinmayshringi4/microsoft-decision-1-is-35x-quicker-than-gpt-6-sol-here-is-the-30-minute-router-test-5159e400a09f)
- **H2O.ai dispute [COMPETITOR]:** Microsoft charted Decision-1 at 85 ms vs **H2O-Lightning-4B at 210 ms**. H2O says the 210 ms came from a **JevBench adjustment (measured time x2 + 0.15 s)** applied to self-hosted rivals, and that its model "appeared at 210 ms instead of its measured 29 ms". H2O's corrected chart also shows **Quyet-1.0-Large at 116 ms measured vs the 380 ms Microsoft showed**. Microsoft reportedly changed its runner-up claim after launch; against the adjusted 210 ms the multiple is 2.47x. — [implicator.ai](https://www.implicator.ai/microsoft-decision-1-speed-comparison-h2o/)
- **External latency:** a JevBench run measured a **native Azure Foundry median of 459 ms** for Decision-1 over a **124-request speed subset**. No coverage found includes an independent reproduction of the 36-benchmark comparison, the 4.5x/35x multiples, or the 85 ms figure. — [implicator.ai](https://www.implicator.ai/microsoft-decision-1-speed-comparison-h2o/); [Help Net Security](https://www.helpnetsecurity.com/2026/10/12/microsoft-decision-1-model/)
- **Decision-1.1:** measured **274.25 ms per task (v1) vs 123.25 ms (v1.1)**. Measured cost per **million tasks: $142.56 (v1) vs $139.64 (v1.1)**, a 2% improvement, not a halving. Artificial Analysis Decision Index: 68. One analysis calls the Ignite claim "true but narrow". — [rezolve.ai](https://www.rezolve.ai/blog/microsoft-decision-1); [ai-tldr](https://ai-tldr.dev/releases/microsoft-decision-1-1/); [orcarouter Ignite analysis](https://www.orcarouter.ai/blog/microsoft-decision-1-1-aa-decision-index-keynote)
- **Model card (via secondary summaries):** the input limit is 32,768 tokens, text only (v1). Generative and open-ended tasks are excluded. The card says "scores can shift with phrasing and option ordering" and recommends **randomising option order**. It is **weaker on specialised domain knowledge**. Used as a safety filter it "might miss subtle harmful content or flag benign content". **No supported-language list was found.** — [eesel.ai](https://www.eesel.ai/blog/microsoft-decision-1); [innfactory](https://innfactory.ai/en/ai-models/microsoft-decision-1/); [systemonemodels.org](https://systemonemodels.org/models/microsoft-decision-1/)
- Microsoft also promotes Decision-1 as a **judge in Foundry Evaluations** and has a design-guidance post for 1.1. [VENDOR] — [Tech Community: Decision-1 as a judge](https://techcommunity.microsoft.com/blog/azure-ai-foundry-blog/microsoft-decision-1-as-a-judge-in-foundry-evaluations/4572676); [Tech Community: Designing systems with 1.1](https://techcommunity.microsoft.com/blog/azure-ai-foundry-blog/designing-systems-with-microsoft-decision-1-1-in-microsoft-foundry/4570228)
- **Methodology card (Microsoft launch benchmark)**
  - (a) Design: 36 benchmarks / 147,137 questions across 7 categories, including a "multilingual" category whose languages are unspecified in the excerpts. Mostly standard public benchmarks recast as closed questions (inferred from the category names). Thresholds and prompting not described in the excerpts.
  - (b) Measurement: average accuracy across benchmarks, a calibration score, P50 latency. Microsoft's model was measured on Foundry. Rivals' latency was reportedly adjusted, not measured on equal footing (the H2O dispute). No CIs reported in the excerpts.
  - (c) Relevance: **Low–Medium**. Averages over public benchmarks say little about custom Singlish event labels. The multilingual category is a weak signal at best.
  - (d) Threats: vendor authorship; rows added after publication; a contested latency normalization; possible public-benchmark contamination; the base model (Qwen3.5-9B) is multilingual, but its post-training data is undisclosed.
- Towards AI and ITNEXT deep dives: **none found** in search results.

### Inferences
- Treat Microsoft's 85 ms as a best-case server-side figure. Plan for **~120–460 ms** end-to-end through Foundry or OpenRouter, depending on version and region, and measure from Singapore.
- Because scores move with option order, any **choice** question (e.g., over closed location lists) should randomise or fix option order and be re-validated. The independent noul design is less exposed to option-order effects.

### Gaps
- The official Foundry model card's benchmark table and latency methodology could not be read directly (fetch blocked).
- No source lists the languages in Microsoft's "multilingual" benchmark category.

---

## 5. Evidence on non-English, dialectal or code-switched input, very short or noisy messages, and extraction or structured tasks

### Takeaway
There is **no study of Singlish or of Malay, Hokkien or Chinese code-mixed operational chat** for either model. The nearest evidence is: (i) multilingual benchmarks showing a **~1–6-point accuracy loss** vs English; (ii) a Bengali study showing that **romanized input hurts calibration**; (iii) a self-reported Arabic code-switching router; and (iv) a Portuguese test showing that **English-calibrated thresholds held in only 8 of 51 locales**. Short-message evidence is limited to the English churn-chatbot study (F1 0.93–0.95). There is **no evidence of span or location extraction** by Jev or Microsoft-Decision-1. Microsoft's card excludes it.

### Cited Findings
- **Translated vs native benchmarks (arXiv 2610.11978):** Jev's accuracy drops **~6 points from MMLU to MMMLU**, similar to some general LLMs. It transfers well to translated questions but **falls behind on native Chinese-exam questions**. [PREPRINT] — [arXiv 2610.11978v1](https://arxiv.org/html/2610.11978v1)
- **Multilingual calibration (arXiv 2611.33307, "Lost in Translation, Not in Confidence"):** mean accuracy losses relative to English are **~1–4 points** across Jev-family models. **Tamil and Swahili** usually show the largest gaps. Tamil is one of Singapore's official languages. [PREPRINT] — [arXiv 2611.33307](https://arxiv.org/pdf/2611.33307)
- **Bengali and romanization (arXiv 2612.11745):** romanized Bengali **raises Jev's calibration error compared with native script**. The excerpt also cites "68.4% vs 40.2% for Laya-multilingual on Chinese tasks", which looks misattributed in a Bengali paper, so verify. [PREPRINT] — [arXiv 2612.11745](https://arxiv.org/html/2612.11745)
- **Arabic dialect and code-switching (Jev-AR):** a 322M model fine-tuned from Laya-multilingual reports **83.4% accuracy on 60 intent routes** vs **90.0% for Qwen3.8-27B** and **42.0% for base Laya**. The test covers MSA, Emirati, Saudi and **code-switched Arabic**. [COMMUNITY, self-reported] — [Hugging Face atmaneayoub/jev-ar](https://huggingface.co/atmaneayoub/jev-ar)
- **Portuguese intents and threshold transfer:** hosted **Jev 1.13 scored 0.947 on pt-PT** vs 0.731 for Laya as released. **A threshold calibrated on English held in only 8 of 51 locales.** [COMMUNITY] — [GitHub andreroggeri/tiny-apps issue #18](https://github.com/andreroggeri/tiny-apps/issues/18)
- **25-language moderation (display names and comments):** **1 false positive in 360 clean texts**. Organic comments scored **98.5% in English vs 93.4% across seven other languages**. Overall accuracy was **94.0%, second to "Flash-Lite" at 95.4%**. [COMMUNITY, described as vendor-adjacent] — [GitHub webmaster-ramos/jev-multilingual-benchmark](https://github.com/webmaster-ramos/jev-multilingual-benchmark)
- **Very short messages:** the churn study (English chatbot messages) found **F1 0.93–0.95** for the best TDMs and **0.26–0.60 s** per decision. — [arXiv 2611.35810](https://arxiv.org/abs/2611.35810). HATEDECIDE covers short social-media posts (HateXplain, MHS). — [arXiv 2610.03324](https://arxiv.org/abs/2610.03324)
- **Extraction:** Microsoft's model card excludes any task without a closed question and fixed options ([eesel.ai](https://www.eesel.ai/blog/microsoft-decision-1)). Jev returns no text ([Requesty](https://www.requesty.ai/blog/typesafe-jev-explained)). OpenRouter's v1 endpoint offers `extract_text` value questions, but discovers their models through the separate Extractions endpoint list ([Decisions API v1](https://openrouter.ai/docs/guides/features/decisions-v1); [Extractions API](https://openrouter.ai/docs/guides/community/extractions)).
- Jev 1.14 is marketed as making "typed decisions across languages", but no figures accompany the claim. [SECONDARY] — [SandBase](https://www.sandbase.ai/models/typesafe/jev-1.14#api)
- **Methodology cards (multilingual evidence, combined)**
  - (a) Design: translated benchmarks (MMLU to MMMLU), native-exam questions, a 25-language moderation set (360 clean texts plus organic comments), Arabic intents (60 routes, dialect and code-switched), pt-PT intents over 51 locales, and Bengali script vs romanized. The labels are mostly standard, except the Arabic and Portuguese **custom intent routes**, which are the closest to our custom labels.
  - (b) Measurement: accuracy, false-positive counts, calibration error. No speed. CIs unknown.
  - (c) Relevance: **Medium**. They show the direction of the effects (accuracy loss, calibration drift under romanization, threshold non-transfer), but none covers Singlish, Hokkien loanwords or Malay mixing.
  - (d) Threats: GitHub and HF results are self-reported and partly vendor-adjacent; translated benchmarks understate dialect difficulty; the Bengali excerpt appears garbled.

### Inferences
- Singlish is romanized, code-mixed English with Malay and Hokkien loanwords ("lah", "liao", "boh", "sian") and domain acronyms. By analogy with the romanized-Bengali and code-switched-Arabic results, expect **calibration drift** rather than collapse. Thresholds tuned on standard-English examples are unlikely to transfer (cf. 8/51 locales), so **tune thresholds on real Singlish driver messages**.
- Acronyms and typos (PO, DO, DP, RTS) are domain conventions. Spell them out in each question's instructions; TDM-Gauntlet's "unstated convention" failure mode is the risk.
- For location, plan a hybrid: decision model for event types, plus an LLM, NER model or closed-list choice question for location.

### Gaps
- **No Singlish, Manglish, Hokkien or Malay code-mixed evaluation** exists for either model.
- No evaluation of either model on structured multi-event extraction or span tasks was found.
- No noise-robustness study (typos or abbreviations) specific to Jev or Microsoft-Decision-1 was found, apart from perturbation audits ([arXiv 2611.12521](https://arxiv.org/pdf/2611.12521)) whose details were not in the excerpts.

---

## 6. Latency and throughput in practice (OpenRouter P50/P95, provider) vs fast LLMs and local classifiers

### Takeaway
Reported hosted Jev latency ranges from OpenRouter dashboard **P50s of 0.06–0.08 s** (best provider, server-side) to third-party medians of **0.19–0.22 s with P95 ~0.34 s**, and **0.26–0.60 s** end-to-end in the churn study. Microsoft-Decision-1 ranges from 85 ms (vendor) to 274 ms (v1 measured) and 459 ms (Azure, external). v1.1 measured ~123 ms per task. Local 4B decision models run at ~111–141 ms, and open models answer in under 0.3 s on one H100. **No hosted throughput or rate-limit figures were found.**

### Cited Findings
- **OpenRouter Jev 1.13 page:** single provider TypeSafe, "Latency: 0.09 s", best-provider P50 **0.06 s**. **Jev 1.14 page:** best-provider P50 **0.08 s**. [VENDOR] — [OpenRouter Jev 1.13](https://openrouter.ai/typesafe/jev-1.13); [OpenRouter Jev 1.14](https://openrouter.ai/typesafe/jev-1.14)
- Third-party write-ups report a measured OpenRouter **P50 0.21 s and P95 0.34 s (as of 1 Oct 2026)**, another a "median 0.19 s", and a third "0.22 s over the past week". The search summary did not say which article gives which figure. The OpenAI Decisions API is reported slightly faster (median ~0.15 s; a 20–30 ms gap). One tester reported a P50 of 346 ms for OpenAI's endpoint via OpenRouter. [SECONDARY] — [Firecrawl](https://www.firecrawl.dev/blog/openai-decisions-api-vs-jev); [Respan](https://www.respan.ai/articles/openai-decisions-api-vs-jev); [explainx](https://explainx.ai/blog/openai-decisions-api-developer-verdict-vs-jev-2026)
- **Vendor claim:** Jev 70–500 ms. — [arXiv 2610.33775](https://arxiv.org/pdf/2610.33775)
- **Microsoft comparison:** Jev median 240 ms vs Decision-1 85 ms (vendor-measured). — [cellcog.ai](https://cellcog.ai/blog/microsoft-decision-1/)
- **Anecdote:** ~0.7 s end-to-end for one Jev call in a GitHub example. [COMMUNITY] — [GitHub dudaka/jev-openrouter](https://github.com/dudaka/jev-openrouter)
- **Churn study:** a typical decision took **0.26–0.60 s** across the best TDMs. [PREPRINT] — [arXiv 2611.35810](https://arxiv.org/abs/2611.35810)
- **HATEDECIDE:** Jev's median latency is under half of "Luna" and a quarter of "Sol". Laya was fastest. P95 was measured (values not in the excerpts). [PREPRINT] — [arXiv 2610.03324](https://arxiv.org/abs/2610.03324)
- **Microsoft-Decision-1:** 85 ms P50 (vendor), 459 ms median on native Azure (JevBench, 124 requests), 274.25 ms per task (v1) vs 123.25 ms (v1.1). — [implicator.ai](https://www.implicator.ai/microsoft-decision-1-speed-comparison-h2o/); [rezolve.ai](https://www.rezolve.ai/blog/microsoft-decision-1)
- **Local and open models:** 111–141 ms (4B-class, mostly prefill) ([arXiv 2611.12521](https://arxiv.org/pdf/2611.12521)); <0.3 s per task on one H100 ([arXiv 2611.15777](https://arxiv.org/pdf/2611.15777)); ~150 decisions/s for a 2B model on one H100 and ~54 ms median for one model (community list) ([awesome-system-1](https://github.com/SajjadPSavoji/awesome-system-1-decision-models)); H2O-Lightning-4B measured at 29 ms (self-hosted, competitor claim) ([implicator.ai](https://www.implicator.ai/microsoft-decision-1-speed-comparison-h2o/)).
- Multi-question requests add little latency: ~1.3x for 10 decisions ([arXiv 2610.33775v2](https://arxiv.org/html/2610.33775v2)); "no added latency" from 1 to 20 questions ([dryhurst.io](https://dryhurst.io/articles/jev-openrouter-decisions-api/)); decomposition "barely changes latency" ([arXiv 2610.03324](https://arxiv.org/abs/2610.03324)).

### Inferences
- Dashboard P50s (60–80 ms) probably exclude client network round-trip. From Singapore, add the round-trip to the provider region, which is unknown. A realistic planning figure is **~0.2–0.6 s per 5-question request**, single-stream.
- A fine-tuned small encoder (DistilBERT/XLM-R size) run locally will usually beat hosted decision models on latency and throughput. That is an inference from the local figures above, since no direct measurement was found. Hosted models win on zero setup and zero training data.

### Gaps
- No published **throughput, concurrency or rate-limit** figures for hosted Jev or Microsoft-Decision-1.
- No P95 for Microsoft-Decision-1, and no region or network details for any hosted measurement.
- No measurement of latency from Southeast Asia.

---

## 7. Cost per 1k short messages (with 5-way multi-label questions)

### Takeaway
At $0.042/1M input tokens and free output, a 5-noul request on a short Singlish message costs about **$0.005–0.02 per 1,000 messages** when all questions share one request. That is roughly **125–450 input tokens per request**, depending on how much definition text is included. Five separate calls would re-bill the message and instructions each time, roughly **2–4x** more but still cents per 1k. Published measured costs: Jev **$0.033 per 1K HateCheck texts** vs $0.120 ("Luna") and $1.177 ("Sol"). The political-science study found **no cost advantage over a mid-tier LLM at batch prices**.

### Cited Findings
- List price for both models: **$0.042/1M input, output free**. Decision-1.1 costs **$0.05/1M** in EU Data Zone Standard. — [OpenRouter Jev 1.14](https://openrouter.ai/typesafe/jev-1.14); [innfactory](https://innfactory.ai/en/ai-models/microsoft-decision-1/)
- **~13–15 tokens per additional short question**, with shared state billed once. — [dryhurst.io](https://dryhurst.io/articles/jev-openrouter-decisions-api/); [jevai.fyi](https://www.jevai.fyi/pricing/)
- A **3-question support-ticket call used ~447 input tokens, ~$0.000019** (~$0.019 per 1k calls; ~$19 per 1M calls). — [jevai.fyi](https://www.jevai.fyi/pricing/); [jevaiguide](https://jevaiguide.com/jev-pricing/)
- **HATEDECIDE measured costs per 1K texts:** Jev $0.033, "Luna" $0.120, "Sol" $1.177. Decomposition into several questions raised Jev's cost by 64–139%. — [arXiv 2610.03324](https://arxiv.org/abs/2610.03324)
- Separate judge study: **$0.04–0.09 per 1,000 judgments**. — [arXiv 2611.00505](https://arxiv.org/pdf/2611.00505)
- **Churn study:** TDMs cost **≤1/14 of the best LM**. — [arXiv 2611.35810](https://arxiv.org/abs/2611.35810)
- **Just Ask Jev:** ~**63x lower cost** than LLM judges. — [AI Weekly](https://aiweekly.co/alerts/just-ask-jev-paper-reports-0886-median-auroc-detecting-10-llm-alignment)
- **Political science:** **no cost advantage vs GPT-6 Luna at OpenAI batch prices**. — [arXiv 2610.06625](https://arxiv.org/abs/2610.06625)
- **Decision-1.1 measured cost per million (benchmark) tasks:** $139.64 (v1: $142.56), i.e. ~$0.14 per 1k tasks on those longer benchmark items. — [rezolve.ai](https://www.rezolve.ai/blog/microsoft-decision-1)
- **"Fast Models, Slow Evidence":** gate savings shrink once omitted costs and in-sample thresholds are counted. — [arXiv 2610.02267](https://arxiv.org/html/2610.02267v1)
- Simple Jev (Featherless) production pricing is "from $0.28/1M tokens" (older page: $0.03/1M input). OpenAI Decisions API: $0.10/M. — [Featherless Simple Jev](https://simple-jev.featherless.ai/); [explainx](https://explainx.ai/blog/openai-decisions-api-developer-verdict-vs-jev-2026)

### Inferences
Worked estimates. These are my arithmetic, not published, and assume $0.042/1M input and 0 output:
- **Lean prompt:** ~40-token message + ~10-token preamble + 5 noul questions x 15 tokens = **~125 tokens/request**. 1k messages = 125k tokens = **~$0.005**.
- **Rich definitions:** message + ~150 tokens defining PO/DO/RTS/DP and "report vs plan" + 5 questions x ~50 tokens = **~440 tokens**, comparable to the 447-token ticket example. 1k messages = **~$0.018**.
- **Five separate calls** (each re-sending message and definitions): ~5 x 200–250 = 1,000–1,250 tokens. 1k messages = **~$0.04–0.05**, i.e., 2.5–4x the single-request cost.
- **Thread context** (adding the previous 3 messages, ~120 tokens) adds ~$0.005 per 1k.
- On top of this, **location extraction by a second model** would likely dominate pipeline cost. Small-LLM pricing is covered by the adjacent researchers.
- At these magnitudes the cost differences between hosted decision models are negligible next to labelling effort (threshold tuning needs a labelled Singlish set) and the cost of the extraction model.

### Gaps
- Real token counts for Singlish messages under Jev's and Microsoft's tokenizers. Code-mixed text and Chinese characters may tokenize less efficiently. Not measured in any source.
- Whether per-request minimum charges exist. None found.

---

## 8. How the field measures this (evaluation practices and their gaps relative to our use case)

### Takeaway
Typed decision models are mostly evaluated **zero-shot on English public benchmarks**, using threshold-free AUROC or accuracy/macro-F1 at a default 0.5 threshold. Speed is reported as single-request median latency, often vendor-measured or normalized inconsistently. Cost is computed from list prices per 1K items. **Few studies use custom, user-defined labels on short chat.** The exceptions are churn intent, TDM-Gauntlet, political-science codebooks, and the Arabic and Portuguese intent routers. None evaluates multi-label-per-message tagging, span extraction or code-switched Southeast Asian text. For our study, a purpose-built benchmark on real (anonymized) driver messages is required.

### Cited Findings
- **Metrics in use:**
  - AUROC with bootstrap CIs (Just Ask Jev) — [arXiv 2609.29429](https://arxiv.org/abs/2609.29429)
  - recall at a fixed 0.5% FPR (Cisco) — [Cisco blog](https://blogs.cisco.com/ai/jev-decision-models-on-trial)
  - macro-F1 with median and P95 latency and USD per 1K texts (HATEDECIDE) — [arXiv 2610.03324](https://arxiv.org/abs/2610.03324)
  - F1, calibration and coverage at 95% accuracy (churn) — [arXiv 2611.35810](https://arxiv.org/abs/2611.35810)
  - ECE (political science) — [arXiv 2610.06625](https://arxiv.org/abs/2610.06625)
  - harmful-answered and benign-refused rates (guardrail) — [arXiv 2611.08845](https://arxiv.org/abs/2611.08845)
  - attack bypass rates (Same Attack) — [arXiv 2610.17820](https://arxiv.org/abs/2610.17820)
  - paired significance tests (Fast Models, Slow Evidence) — [arXiv 2610.02267](https://arxiv.org/html/2610.02267v1)
  - average accuracy across 36 benchmarks (Microsoft) — [cellcog.ai](https://cellcog.ai/blog/microsoft-decision-1/)
- **Thresholds:** the default 0.5 is common (Same Attack used a shared threshold). Fitting on as few as 10 items raised F1 from 0.706 to 0.793 ([arXiv 2609.29429](https://arxiv.org/abs/2609.29429)). In-sample threshold selection inflates reported savings ([arXiv 2610.02267](https://arxiv.org/html/2610.02267v1)). English thresholds failed in 43 of 51 locales ([tiny-apps #18](https://github.com/andreroggeri/tiny-apps/issues/18)).
- **Labels:** often public benchmark labels; sometimes **LLM-generated** (Cisco: all six sets) ([Cisco blog](https://blogs.cisco.com/ai/jev-decision-models-on-trial)) or "scorer labels" (Just Ask Jev) ([arXiv 2609.29429](https://arxiv.org/abs/2609.29429)). Custom researcher-defined labels appear in TDM-Gauntlet ([arXiv 2611.20191](https://arxiv.org/abs/2611.20191v1)), political science ([arXiv 2610.06625](https://arxiv.org/abs/2610.06625)) and churn ([arXiv 2611.35810](https://arxiv.org/abs/2611.35810)).
- **Prompt design studied:** definition-in-prompt and decomposition into sub-questions ([arXiv 2610.03324](https://arxiv.org/abs/2610.03324)); question wording adds little out of sample ([arXiv 2609.29429](https://arxiv.org/abs/2609.29429)); 500-label prompt optimization plus calibration closes a median 72% of the gap to fine-tuning ([arXiv 2611.20191](https://arxiv.org/abs/2611.20191v1)); option order shifts scores ([eesel.ai](https://www.eesel.ai/blog/microsoft-decision-1)).
- **Speed measurement:** vendor P50s (85 ms; 70–500 ms); OpenRouter dashboard P50s (60–80 ms); client end-to-end (0.26–0.60 s); contested normalizations (JevBench "x2 + 0.15 s" applied to self-hosted rivals) ([implicator.ai](https://www.implicator.ai/microsoft-decision-1-speed-comparison-h2o/)). Hardware is stated only for local models (single H100) ([arXiv 2611.15777](https://arxiv.org/pdf/2611.15777)). Concurrency, batch size, warm-up and region are rarely reported.
- **Reproducibility:** several studies release code, data and cached answers: RLCDAlignBench ([GitHub](https://github.com/sumleo/RLCDAlignBench)), TDM-Gauntlet ([GitHub](https://github.com/NaiveNeuron/TDM-Gauntlet)), churn ([arXiv 2611.35810](https://arxiv.org/abs/2611.35810)), sys1-eval ([GitHub](https://github.com/David-DL-Space/sys1-eval)) and the guardrail study ([arXiv 2611.08845](https://arxiv.org/abs/2611.08845)).

### Inferences
Gaps between field practice and our use case, with what our benchmark should do:
1. **Language.** Nearly all evidence is English. Test on real Singlish/code-mixed driver messages, stratified by Malay or Hokkien loanwords, Chinese characters and typo/acronym density.
2. **Multi-label.** No study scores several noul answers per message. Report per-label F1 plus micro and macro F1, exact-match rate (all labels correct), and the "none" class.
3. **Report vs plan.** No study isolates modality (completed vs requested). Build a contrast set of minimal pairs ("PO liao" vs "pls PO at 3pm").
4. **Extraction.** No study measures location spans with these models. Evaluate the extraction component separately (exact or partial span match) and measure end-to-end JSON correctness.
5. **Thresholds.** Tune per label on a held-out dev split, report test results with CIs, and avoid in-sample thresholds (per arXiv 2610.02267).
6. **Speed.** Measure client-side from Singapore: P50/P95/P99 at several concurrency levels, warm vs cold, and the number of questions per request. Throughput limits must be tested empirically because none are published.
7. **Cost.** Use actual billed tokens from the response `cost` field and usage, not estimates. Include the extraction model and any LLM fallback for low-confidence cases (the "selective prediction" pattern).
8. **Version pinning.** Pin jev-1.14 vs jev-latest and Decision-1 vs 1.1, and record the dates, because vendors update models silently and Microsoft plans a base-model rebase.

### Gaps
- No published evaluation protocol exists for multi-event structured extraction from chat with decision models. Our study would be novel here.
- Most cited numbers could not be checked against the primary PDFs in this session because arxiv.org, openrouter.ai and techcommunity.microsoft.com were unreachable. The figures most worth re-checking are:
  - the TDM-Gauntlet gap figures (72% vs the garbled 59%/97%)
  - the Simple Jev 88.3%/88.3% claim
  - the Bengali-paper "Chinese tasks" excerpt
  - Microsoft's 36-benchmark table (with or without Jev rows)
  - the attribution of the 0.19/0.21/0.22 s Jev medians
