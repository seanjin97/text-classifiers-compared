# Datasets and benchmarks for classifying short, noisy, code-switched (Singlish) logistics chat messages

Research date: 2026-12-15. Scope: public datasets relevant to turning Singapore courier-driver chat messages (Singlish, Malay/Hokkien loanwords, some Chinese characters, acronyms such as PO/DO/RTS, typos) into multi-label event JSON with a location span. "Relevance" ratings below are always against **our use case**: custom labels on short, noisy, unstructured chat; multi-label event tagging; location-span extraction; Singlish/code-switched text; only completed events count (reports, not requests or plans).

Method and access notes, which affect how far each claim was verified:
- The Hugging Face Hub API (huggingface.co) was reachable. Dataset cards, sizes, gating and licence tags below were read directly from the Hub on 2026-12-15.
- arxiv.org, aclanthology.org, imda.gov.sg, crisisnlp.qcri.org, fass.nus.edu.sg, ritual.uh.edu, api.semanticscholar.org and datasets-server.huggingface.co were **blocked by this session's network policy**. The GitHub REST API was also blocked. github.com pages could be fetched only through WebFetch. Claims about papers on those hosts come from search-engine snippets and summaries, or from the abstracts that Hugging Face Papers mirrors. Treat exact numbers from those papers (IAA, F1) as unverified unless stated otherwise.
- Many Hugging Face datasets tagged "Singlish" are actually **Sri Lankan romanised Sinhala** ("Singlish"), not Singapore English. Examples are [adithyasean/singlish_80m](https://huggingface.co/datasets/adithyasean/singlish_80m), [Programmer-RD-AI/sinhala-english-singlish-translation](https://huggingface.co/datasets/Programmer-RD-AI/sinhala-english-singlish-translation) and [mayurasandakalum/singlish-to-sinhala-dataset](https://huggingface.co/datasets/mayurasandakalum/singlish-to-sinhala-dataset). Any automated search for "Singlish" data has to filter these out. Source: Hub search at [huggingface.co/datasets?search=singlish](https://huggingface.co/datasets?search=singlish).

Each dataset entry uses the fields Name / URL / Size / Variety / Text type / Labels / Licence / Access, followed by (a) how it was built, (b) official metrics and protocol, (c) relevance (High/Medium/Low), and (d) limitations.

---

## 1. What Singlish / Singapore English text corpora exist (NUS SMS, CoSEM, NSC/MNSC, hate-speech and toxicity sets, translation sets, SEACrowd, treebank, POS, normalisation)?

### Takeaway
Plenty of real Singlish text exists: the NUS SMS Corpus (SMS), CoSEM (WhatsApp, CC0) and the NSC/MNSC speech transcripts. None of it carries labels anywhere near logistics events. The labelled Singlish datasets cover safety/toxicity (RabakBench, LionGuard, SGHateCheck), syntax (Singlish UD treebank, POS), or translation and normalisation. They are useful as sources of style, as realistic "none"/chit-chat negatives, and as methodological templates. None is a direct training or evaluation set for our task.

### Cited Findings

#### 1.1 NUS SMS Corpus (Chen & Kan)
- **URL / access:** Distribution point listed as GitHub [WING-NUS/nus-sms-corpus](https://gitstar-ranking.com/WING-NUS/nus-sms-corpus). WebFetch of `https://github.com/WING-NUS/nus-sms-corpus` **returned HTTP 404 on 2026-12-15**, so the repository may have moved or been removed. This needs re-checking by hand. The Hugging Face SEACrowd entry [SEACrowd/nus_sms_corpus](https://huggingface.co/datasets/SEACrowd/nus_sms_corpus) holds only `.gitattributes` and `requirements.txt`, with no loader script or data. That was checked via the Hub API on 2026-12-15.
- **Size:** 28,724 English and 29,100 Chinese messages as of October 2011 — [arXiv 1112.2468](https://arxiv.org/pdf/1112.2468). A later version of the paper reports more than 71,000 messages — [NUS-hosted paper](https://www.comp.nus.edu.sg/~kanmy/papers/smsCorpus.pdf). The GitHub snapshot reportedly has 67,093 messages taken on 9 March 2015 — [gitstar-ranking mirror of repo description](https://gitstar-ranking.com/WING-NUS/nus-sms-corpus). Later papers cite "about 55k" English SMS — [arXiv 2410.16156](https://arxiv.org/html/2410.16156v2). These figures differ by version.
- **Variety / text type:** Real SMS, written largely by Singaporeans and mostly NUS students; English (much of it Singlish) and Mandarin Chinese — [gitstar-ranking](https://gitstar-ranking.com/WING-NUS/nus-sms-corpus); [arXiv 1112.2468](https://arxiv.org/pdf/1112.2468).
- **(a) Construction:** A live, crowdsourced corpus. Collection channels included volunteers, Amazon Mechanical Turk and Zhubajie. It was released monthly as XML and SQL dumps with statistics — [arXiv 1112.2468](https://arxiv.org/pdf/1112.2468); [NUS-hosted paper](https://www.comp.nus.edu.sg/~kanmy/papers/smsCorpus.pdf). The messages are real; no task labels were added.
- **Labels:** None. It is a raw corpus with metadata.
- **Licence:** A 2004 announcement described a "modified Open Directory Project license". A 2011 corpora-list post by Tao Chen said it is "freely available for any use, including commercial and research purposes" and in the public domain — [Corpora-List 2011](https://listserv.linguistlist.org/pipermail/corpora/2011-September/018310.html); [Corpora-List 2004](https://listserv.linguistlist.org/pipermail/corpora/2004-May/005008.html). The current LICENSE file could not be read.
- **(b) Metrics / protocol:** None. It is not a benchmark.
- **(c) Relevance: Medium.** It is the best public source of real, short, noisy Singapore texting style, and a natural source of realistic "none"/chit-chat negatives. It has no event labels.
- **(d) Limitations:** Collected roughly 2004–2015, so the register is older SMS style. The writers are mostly university students, not drivers. There are no labels. Availability is currently uncertain (GitHub 404; SEACrowd loader empty).
- **Derived resources built on it:** the UCI SMS Spam Collection (3,375 NUS ham messages, §4.4); Singlish POS and translation corpora by Chan & Ng ([arXiv 2410.16156](https://arxiv.org/html/2410.16156v2)) and Ng & Chan ([arXiv 2411.05253](https://arxiv.org/abs/2411.05253v1)).

#### 1.2 CoSEM: Corpus of Singapore English Messages (Gonzales, Hiramoto, Leimgruber, Lim)
- **URL / access:** GitHub `wdwgonzales/CoSEM`, public-release zip `COSEM_v4_publicrelease_SEP172023.zip`. It has a SEACrowd loader at [SEACrowd/cosem](https://huggingface.co/datasets/SEACrowd/cosem), which downloads from `https://github.com/wdwgonzales/CoSEM/raw/main/Corpus/COSEM_v4_publicrelease_SEP172023.zip`. No registration is needed (loader inspected on the Hub, 2026-12-15).
- **Size:** "over 900,000 lines" — [SEACrowd/cosem card](https://huggingface.co/datasets/SEACrowd/cosem). v1 was 3.6M words (2016–2019); a 2023 table lists 6.9M words; NUS press quotes "nearly 10.6 million words" — [Deep Blue record](https://deepblue.lib.umich.edu/handle/2027.42/176865?show=full); [NUS News "Singlish goes digital"](https://news.nus.edu.sg/singlish-goes-digital/). Sizes differ by version.
- **Variety / text type:** Real WhatsApp chat messages in Singapore English and Singlish, 2016–2019 — [SEACrowd/cosem](https://huggingface.co/datasets/SEACrowd/cosem).
- **(a) Construction:** Students in an advanced NUS sociolinguistics class contributed anonymised personal WhatsApp chat logs. Each line has an ID carrying metadata (line number, year, sender age and nationality) — [SEACrowd/cosem](https://huggingface.co/datasets/SEACrowd/cosem); [NUS News](https://news.nus.edu.sg/singlish-goes-digital/). The text is real; there are no task labels.
- **Labels:** None. SEACrowd lists the task as "self-supervised pretraining".
- **Licence:** CC0 1.0 — [SEACrowd/cosem](https://huggingface.co/datasets/SEACrowd/cosem).
- **(b) Metrics:** None.
- **(c) Relevance: Medium.** It is the closest public match to our **register**: modern chat-app messages, short, Singlish, with emoji and particles. It is ideal for realistic "none"/chit-chat negatives and for style seeding of synthetic data, and the CC0 licence is permissive. It has no event labels.
- **(d) Limitations:** Contributors are university students, not logistics workers, and the topics are personal and social. It carries no logistics vocabulary (PO/DO/RTS). Anonymisation details beyond "anonymised" were not verified.

#### 1.3 IMDA National Speech Corpus (NSC) and derivatives
- **URL / access:** Official page [imda.gov.sg National Speech Corpus](https://www.imda.gov.sg/how-we-can-help/national-speech-corpus) (not reachable from this session). Ungated Hugging Face re-uploads: [recursal/reprocessed_singapore_national_speech_corpus](https://huggingface.co/datasets/recursal/reprocessed_singapore_national_speech_corpus) (licence tag "other", card states Singapore Open Data Licence, about 1.2 TB raw) and [knoveleng/nsc-singlish](https://huggingface.co/datasets/knoveleng/nsc-singlish) (100,000 train, 2,997 validation and 3,000 test audio+text rows). The SEACrowd loader [SEACrowd/national_speech_corpus_sg_imda](https://huggingface.co/datasets/SEACrowd/national_speech_corpus_sg_imda) is local-only: the user must obtain the data from IMDA separately.
- **Size / structure:** Originally three 1,000-hour parts: phonetically balanced read speech, read speech with Singapore-context words, and conversational speech — [Koh et al., Interspeech 2019](https://www.isca-archive.org/interspeech_2019/koh19_interspeech.html). Later about 10,600 hours in six parts, including about 900 h of conversation and about 900 h of code-switched speech mixing Singlish with Chinese, Malay or Tamil — [MERaLiON-AudioLLM paper, arXiv 2412.09818](https://arxiv.org/pdf/2412.09818). Search summaries give the part counts inconsistently (six versus nine parts).
- **Licence:** Singapore Open Data Licence — [IMDA NSC page](https://www.imda.gov.sg/About-IMDA/Emerging-Technologies-and-Research/Artificial-Intelligence/National-Speech-Corpus); [recursal card](https://huggingface.co/datasets/recursal/reprocessed_singapore_national_speech_corpus).
- **(a) Construction:** Recordings of about 1,000 Singaporeans with human transcripts. Read speech dominates; conversational and code-switched parts were added in later phases — [recursal card](https://huggingface.co/datasets/recursal/reprocessed_singapore_national_speech_corpus); [arXiv 2412.09818](https://arxiv.org/pdf/2412.09818).
- **(b) Metrics:** ASR-oriented. The official metric was not verified in this session.
- **(c) Relevance: Low.** These are speech transcripts following transcription conventions, not typed chat. The read-speech parts are formal. The conversational and code-switched parts give Singlish lexis but not chat orthography, acronyms or typos.
- **(d) Limitations:** Very large downloads. Transcripts lack typed-chat noise. There are no event labels.

#### 1.4 MNSC: Multitask National Speech Corpus (MERaLiON / A*STAR)
- **URL / access:** [MERaLiON/Multitask-National-Speech-Corpus-v1](https://huggingface.co/datasets/MERaLiON/Multitask-National-Speech-Corpus-v1). Ungated, 41,745 downloads (Hub, 2026-12-15).
- **(a) Construction:** Derived from IMDA NSC and further annotated for ASR, spoken QA (SQA), spoken dialogue summarisation (SDS) and paralinguistic QA (PQA). Standardised splits and a **human-verified test set** — [MNSC card](https://huggingface.co/datasets/MERaLiON/Multitask-National-Speech-Corpus-v1); [Wang et al., arXiv 2501.01034 abstract via HF Papers](https://huggingface.co/papers/2501.01034).
- **(b) Metrics:** Task-specific: ASR plus LLM-style QA and summarisation evaluation. The authors report their SingAudioLLM beats prior AudioLLMs and cascades "by 10-30%" — [arXiv 2501.01034](https://huggingface.co/papers/2501.01034). Exact metric definitions were not verified.
- **(c) Relevance: Low.** It is spoken-language understanding, not short typed chat. The SQA and SDS formats are unrelated to event tagging.
- **(d) Limitations:** Speech domain. The QA annotations are partly model-generated (details not verified). Licence inherited from NSC.

#### 1.5 RabakBench (GovTech Singapore)
- **URL / access:** [govtech/RabakBench](https://huggingface.co/datasets/govtech/RabakBench). Ungated. Only the **public set** (132 samples per language) is released; the full set is 5,364 texts (1,341 per language) — [RabakBench card](https://huggingface.co/datasets/govtech/RabakBench).
- **Variety / text type:** Short texts in Singlish, Simplified Chinese, Malay and Tamil — [card](https://huggingface.co/datasets/govtech/RabakBench).
- **Labels:** Multi-label across six harm categories (hateful, sexual, self-harm, insults, physical violence, other misconduct), with severity levels — [card](https://huggingface.co/datasets/govtech/RabakBench).
- **Licence:** "other", a custom govtech-singapore licence — [card](https://huggingface.co/datasets/govtech/RabakBench).
- **(a) Construction:** Three stages: (i) Generate — real Singlish web content augmented with LLM red-teaming; (ii) Label — semi-automated multi-label annotation by **majority-voted LLM labelers aligned with human judgments**; (iii) Translate — human-verified translation into the other languages — [arXiv 2507.05980 abstract via HF Papers](https://huggingface.co/papers/2507.05980). The data is real web content plus LLM-generated adversarial text, and it is LLM-labelled with human alignment.
- **(b) Metrics / protocol:** 11 open- and closed-source guardrail classifiers were evaluated and showed "significant performance degradation" — [arXiv 2507.05980](https://huggingface.co/papers/2507.05980). The exact metric (for example per-category F1) was not verified.
- **(c) Relevance: Low for data, Medium for methodology.** The domain is safety, not logistics. It is the closest published template for **building a localised Singlish multi-label benchmark with LLM labelers validated against humans**.
- **(d) Limitations:** Only a small public subset. Custom licence. Safety-only labels. LLM-assisted labels inherit LLM biases. Human agreement figures were not retrieved.

#### 1.6 LionGuard / LionGuard 2 data (GovTech Singapore)
- **URL / access:** [govtech/lionguard-2-synthetic-instruct](https://huggingface.co/datasets/govtech/lionguard-2-synthetic-instruct). Ungated, licence "other" (govtech-singapore).
- **Size:** 2,055 safe and 43 unsafe rows (about 2% unsafe); Singlish/English only — [card](https://huggingface.co/datasets/govtech/lionguard-2-synthetic-instruct).
- **(a) Construction:** LionGuard 1 gathered Singlish comments from HardwareZone's Eat-Drink-Man-Woman forum and Singapore subreddits, then **auto-labelled about 138k texts with safety-tuned LLMs**, checked against a manually labelled set of 200 texts — [arXiv 2407.10995](https://arxiv.org/html/2407.10995v2); [COLING 2025 Industry](https://aclanthology.org/2025.coling-industry.60). The released LionGuard 2 subset consists of forum comments **LLM-rewritten into chatbot style**, with semi-supervised moderation labels and precomputed embeddings — [card](https://huggingface.co/datasets/govtech/lionguard-2-synthetic-instruct); [LionGuard 2, arXiv 2507.15339 via HF Papers](https://huggingface.co/papers/2507.15339).
- **(b) Metrics:** LionGuard 1 outperformed moderation APIs on Singlish data by 14% (binary) and up to 51% (multi-label) — [arXiv 2407.10995 abstract via HF Papers](https://huggingface.co/papers/2407.10995). LionGuard 2 was evaluated across 17 benchmarks — [arXiv 2507.15339](https://huggingface.co/papers/2507.15339). The exact metric was not verified.
- **(c) Relevance: Low.** It is safety moderation, and the released text is chatbot-style rewrites rather than raw forum or chat text.
- **(d) Limitations:** The full 138k training set is not public (only the subset). LLM-rewritten, LLM-labelled text has a distribution shift from real chat. Heavy class imbalance.

#### 1.7 SGHateCheck (Social AI Studio, SUTD)
- **URL / access:** GitHub [Social-AI-Studio/SGHateCheck](https://github.com/Social-AI-Studio/SGHateCheck). The README is reportedly still marked "TBC" — [search summary of repo](https://github.com/Social-AI-Studio/SGHateCheck). No Hugging Face copy was found (Hub search "sghatecheck" returned 0 hits, 2026-12-15).
- **Size / labels:** 28 functional tests for Singlish, 26 for Mandarin, and 21 each for Malay and Tamil. Labels are hateful versus non-hateful per functional test, with targets drawn from Singapore's Maintenance of Religious Harmony Act and Penal Code s.298A — [Ng et al., WOAH 2024](https://aclanthology.org/2024.woah-1.24); [arXiv 2405.01842](https://www.arxiv.org/pdf/2405.01842).
- **(a) Construction:** HateCheck templates were adapted to Singlish, Malay and Tamil using ChatGPT and Google Translate, then reviewed and adjusted by bilingual translators. Mandarin came from MHC. Domain experts identified the target groups — [WOAH 2024 paper](https://aclanthology.org/2024.woah-1.24.pdf). A secondary review claims each case was verified by 2–3 native speakers ([themoonlight.io review](https://www.themoonlight.io/review/sghatecheck-functional-tests-for-detecting-hate-speech-in-low-resource-languages-of-singapore)). This is unverified against the paper. The cases are template-generated (synthetic) and human-validated.
- **(b) Metrics:** Functional-test evaluation (per-test performance); weaker models mostly misclassified cases as non-hateful — [arXiv 2405.01842](https://www.arxiv.org/pdf/2405.01842). The exact metric and IAA were not retrieved.
- **(c) Relevance: Low for data, Medium for methodology.** Its **functional-test (CheckList/HateCheck-style) design**, including Singlish spelling-variation tests, transfers directly to a custom test suite for our task. Example tests: request versus report, acronym variants (PO/DO/RTS/DP), multi-event messages, and Chinese-character insertions.
- **(d) Limitations:** Template text is not natural chat. Hate-speech labels only. Documentation is incomplete.

#### 1.8 Singlish Universal Dependencies treebank (Wang, Zhang, Chan & Yang, ACL 2017; STB-EXT, TALLIP 2019)
- **URL / access:** GitHub [wanghm92/Sing_Par](https://github.com/wanghm92/Sing_Par), with `ACL17_dataset/` (STB-ACL) and `TALLIP19_dataset/treebank` (STB-EXT). SEACrowd loader [SEACrowd/stb_ext](https://huggingface.co/datasets/SEACrowd/stb_ext) (MIT tag).
- **Size:** 1,200 sentences in STB-ACL — [ACL 2017, P17-1159](https://aclanthology.org/P17-1159/). STB-EXT has a training set "3-times larger" with the same dev and test sets, and both gold and automatic POS tags — [Sing_Par README via WebFetch](https://github.com/wanghm92/Sing_Par); [SEACrowd/stb_ext](https://huggingface.co/datasets/SEACrowd/stb_ext).
- **(a) Construction:** Manual UD annotation of Singlish sentences. The repo has a `raw_text_crawl/` folder, but the source of the sentences, the annotation process and IAA are not described on the repo page — [Sing_Par](https://github.com/wanghm92/Sing_Par).
- **(b) Metrics:** UAS/LAS with `bin/eval.pl`. The README warns that its punctuation handling differs from the standard; `compare.pl` is provided for significance tests — [Sing_Par](https://github.com/wanghm92/Sing_Par).
- **Licence:** MIT for the code (2017, Hongmin Wang); no separate data licence is stated on the repo — [Sing_Par](https://github.com/wanghm92/Sing_Par). SEACrowd tags the data MIT — [SEACrowd/stb_ext](https://huggingface.co/datasets/SEACrowd/stb_ext).
- **(c) Relevance: Low.** Syntax, not events. It offers only a small sample of Singlish text.
- **(d) Limitations:** Small. Sentence-level forum-style text (source unverified). Its labels are irrelevant to event extraction.

#### 1.9 Singlish POS and translation parallel corpus: "Limpeh ga li gong" (Chan & Ng, CMU, 2024)
- **URL:** [arXiv 2410.16156](https://arxiv.org/html/2410.16156v2).
- **(a) Construction:** A parallel Singlish–English corpus with POS tags, **drawn from the NUS SMS Corpus**. Translation and POS annotation were done by native Singlish speakers, and translations were cross-checked by two annotators with minimal edits — [arXiv 2410.16156](https://arxiv.org/html/2410.16156v2); [search summary](https://arxiv.org/abs/2410.16156v2).
- **(b) Metrics:** Tagger accuracy. Automatic taggers reportedly score about 0.80–0.82 on Singlish versus about 0.97–0.99 on standard English — [arXiv 2410.16156](https://arxiv.org/html/2410.16156v2) (via search summary; table not inspected directly).
- **(c) Relevance: Low.** It is POS-level. It does quantify how much off-the-shelf English tooling degrades on Singlish SMS, and discourse particles (lah, leh) and dropped grammatical elements are named as the main difficulties.
- **(d) Limitations:** Size and licence not verified. SMS-derived (older register).

#### 1.10 "What talking you?" Singlish SMS to English translation (Ng & Chan, 2024)
- **URL / access:** [arXiv 2411.05253](https://arxiv.org/abs/2411.05253v1). Dataset reportedly on GitHub at `luoqichan/singlish` — [search summary of arXiv 2411.05253](https://arxiv.org/html/2411.05253v1).
- **(a) Construction:** A subset of the NUS SMS Corpus, translated to standard English by annotators instructed to keep edits minimal — [arXiv 2411.05253](https://arxiv.org/html/2411.05253v1).
- **(b) Protocol:** Five LLMs tested with a multi-step prompting scheme for language detection plus translation; the authors report that LLMs "perform poorly" — [arXiv 2411.05253](https://arxiv.org/abs/2411.05253v1).
- **(c) Relevance: Low.** Translation, not classification. It could serve to test a "normalise first, then classify" pipeline.
- **(d) Limitations:** Size and licence not verified. Not domain-specific.

#### 1.11 Singlish Message Paraphrasing (Liu et al., COLING 2022)
- **URL:** [ACL Anthology 2022.coling-1.345](https://aclanthology.org/2022.coling-1.345).
- **(a) Construction:** Human-annotated Singlish-to-English message pairs, framed as joint creole translation and normalisation at lexical, syntactic and semantic levels — [2022.coling-1.345](https://aclanthology.org/2022.coling-1.345).
- **Access:** **Available on request** from the authors, not openly downloadable — [2022.coling-1.345](https://aclanthology.org/2022.coling-1.345).
- **(b) Metrics:** Not verified (presumably MT and paraphrase metrics).
- **(c) Relevance: Low.** It is message-level normalisation. Relevant to preprocessing only.
- **(d) Limitations:** Gated by email. No event labels.

#### 1.12 SEAT: Singlish–English Aligned Translation (Kumar et al., LREC 2026)
- **URL / access:** [LREC 2026 paper](https://aclanthology.org/2026.lrec-1.280/). Hugging Face copy [kumarsujit474/singlish-english-aligned-translation-seat](https://huggingface.co/datasets/kumarsujit474/singlish-english-aligned-translation-seat), MIT tag, 1K–10K rows.
- **(a) Construction:** The paper introduces a word-level language-detection dataset and a Singlish-to-English translation dataset — [LREC 2026](https://preview.aclanthology.org/ingest-lrec/2026.lrec-main.280/). The HF card says it "contains synthetic and/or real sentence pairs" and still shows a placeholder size ("X examples") — [HF card](https://huggingface.co/datasets/kumarsujit474/singlish-english-aligned-translation-seat).
- **(b) Metrics:** Not verified.
- **(c) Relevance: Low.** Translation and LID. The **word-level language-ID** annotations could help analyse code-switching in our synthetic data.
- **(d) Limitations:** The HF card is incomplete. The mix of real and synthetic data is unclear.

#### 1.13 gabrielchua/singlish-to-english-synthetic
- **URL / access:** [HF dataset](https://huggingface.co/datasets/gabrielchua/singlish-to-english-synthetic). Ungated, under 1K rows, **CC BY-NC-SA 4.0**. A copy exists at [mohdis/singlish-to-english-synthetic](https://huggingface.co/datasets/mohdis/singlish-to-english-synthetic).
- **(a) Construction:** **GPT-4-generated** Singlish sentences about everyday activities (cooking, commuting, texting, ...) with English translations. The generation code is in the card — [card](https://huggingface.co/datasets/gabrielchua/singlish-to-english-synthetic).
- **(b) Metrics:** None.
- **(c) Relevance: Low.** It is a tiny, LLM-written, stereotyped Singlish sample. It is mainly useful as a cautionary example of what LLM-generated Singlish looks like.
- **(d) Limitations:** Non-commercial licence. Synthetic. Contains no logistics content.

#### 1.14 Singlish sentiment resources
- No standard public, annotated Singlish sentiment corpus was found. The NTU concept-level Singlish sentiment knowledge base (Bajpai et al., 2017) built a lexicon and manually annotated target phrases from 425 Singlish posts as positive or negative — [arXiv 1707.04408](https://arxiv.org/pdf/1707.04408.pdf). A student project page reports a dataset of code-mixed utterances with κ=0.61 — [yihao001.github.io CE7455 project](https://yihao001.github.io/projects/ce7455_singlish). Its size claim (about 60,000) and its availability are unverified and possibly inconsistent.
- **Relevance: Low.** Sentiment labels are unrelated to our task.

#### 1.15 Other Singapore and Singlish items found on Hugging Face
- [cesinsingapore/mix-corpus-singlish](https://huggingface.co/datasets/cesinsingapore/mix-corpus-singlish): 95,978 train and 23,996 test text rows with TTS acoustic features (pitch, SNR, PESQ). No licence tag. The `cesinsingapore/*` family is TTS-oriented — [card](https://huggingface.co/datasets/cesinsingapore/mix-corpus-singlish). **Relevance: Low.** It is speech-derived, and its provenance is undocumented.
- [malaysia-ai/crawl-hardwarezone-sg](https://huggingface.co/datasets/malaysia-ai/crawl-hardwarezone-sg): raw HardwareZone forum crawl, no licence tag (Hub search, 2026-12-15). **Relevance: Low–Medium as unlabelled Singlish forum text.** Its legal status is unclear.
- SingBERT ([zanelim/singbert](https://huggingface.co/zanelim/singbert)) was trained on Singlish and Manglish text from r/singapore, r/malaysia and HardwareZone. The corpus itself does not appear to be released — [model card via search](https://huggingface.co/zanelim/singbert).
- [SpeechDataAI/singapore-english-conversational-speech](https://huggingface.co/datasets/SpeechDataAI/singapore-english-conversational-speech): a card only, for a **commercial** 2,000-hour conversational speech set priced at $60 per audio hour — [card](https://huggingface.co/datasets/SpeechDataAI/singapore-english-conversational-speech). **Relevance: Low.**
- [nvidia/Nemotron-Personas-Singapore](https://huggingface.co/datasets/nvidia/Nemotron-Personas-Singapore): CC BY 4.0 synthetic personas grounded in Singapore demographics, released January 2026 — [card](https://huggingface.co/datasets/nvidia/Nemotron-Personas-Singapore). **Relevance: Low as data, Medium as a tool**: it can diversify the driver personas used in synthetic data generation.
- No dedicated, released **text** Singlish instruction-tuning dataset or Singlish text LLM benchmark ("SingGPT") was found. MERaLiON built about 3M instruction pairs across Chinese, Indonesian, Malay and Singlish but evaluates on Cross-MMLU and Cross-LogiQA — [arXiv 2501.08335](https://arxiv.org/html/2501.08335v1). Whether those pairs are released was not verified.

#### 1.16 SEACrowd catalogue (Singapore and Malaysia entries)
- SEACrowd's Hugging Face organisation holds 434 dataset repos (Hub API, 2026-12-15) — [huggingface.co/SEACrowd](https://huggingface.co/SEACrowd). The Singapore-relevant entries are `nus_sms_corpus` (empty repo), `cosem`, `stb_ext`, `codeswitch_reddit` and `national_speech_corpus_sg_imda` (local-only). Malaysia entries include `malaysia_tweets`, `malaysia_ai_hansard`, `malaysia_ai_government`, `chatgpt_malaysian_open_qa` and `my_paraphrase`. The only intent-classification entry seen is `mtop_intent_classification` (Thai) — [SEACrowd/mtop_intent_classification](https://huggingface.co/datasets/SEACrowd/mtop_intent_classification). **No SEACrowd entry covers logistics, delivery or courier text.**

### Inferences
- Real Singlish chat text that can legally be reused does exist. CoSEM (CC0, WhatsApp) and the NUS SMS Corpus (public domain per 2011 statement, though availability is now uncertain) are the two best sources for realistic **"none"/chit-chat negatives** and for checking the realism of synthetic driver messages (vocabulary, particles, emoji, length).
- Every labelled Singlish dataset found is either safety/toxicity, syntax/POS, or translation. None has event, intent or slot labels, so labelled Singlish data cannot be transferred directly to our label set.
- The most reusable assets for us are **methodological**. RabakBench shows that LLM labelling with majority voting plus human alignment works for Singlish benchmarks. SGHateCheck shows functional tests for Singlish spelling variation. The Chan & Ng POS work shows that English tooling loses about 15–19 accuracy points on Singlish SMS, which justifies testing robustness to Singlish rather than assuming English models transfer.

### Gaps
- Could not confirm the current location or licence file of the NUS SMS Corpus (GitHub 404 via WebFetch; GitHub API blocked; SEACrowd loader empty).
- Could not read the IMDA NSC page (blocked), so the exact part list, hours and download terms rest on secondary sources.
- IAA figures and exact metrics for SGHateCheck, RabakBench and LionGuard could not be retrieved (arXiv and ACL Anthology blocked).
- Sizes and licences for the Chan & Ng POS corpus and the "What talking you?" dataset were not verified.

---

## 2. Do any datasets exist for logistics, courier or delivery-driver chat, or customer-service messages about shipments?

### Takeaway
**No public dataset of courier or delivery-driver operational chat messages was found, in any language, labelled or unlabelled.** The domain-adjacent public data is customer-side. The best of it is a 2026 J&T Express benchmark of about 30K real logistics customer-service queries with hierarchical intents. The rest is synthetic or e-commerce intent sets (Bitext, ABCD, JDDC, food-delivery tickets) and general intent benchmarks (CLINC150, Banking77). Industry write-ups (Uber, Grab) describe chat-message intent models but release no data. Nothing was found from Ninja Van, Lalamove, Shopee/SPX or DHL.

### Cited Findings

#### 2.1 J&T Express multilingual logistics customer-service intent benchmark ("From Synthetic to Native", arXiv 2603.23172, March 2026)
- **URL:** [arXiv 2603.23172](https://arxiv.org/html/2603.23172) (arXiv listing licence CC0).
- **Size / construction:** About 30K de-identified, stand-alone user queries curated from about 600K historical logistics customer-service records. Authors from J&T Express / J&T AI Group. Labels are hierarchical intents such as shipment tracking and delay — [arXiv 2603.23172](https://arxiv.org/pdf/2603.23172.pdf) (via search summary). The queries are **real**. The labelling process and IAA were not retrieved.
- **(b) Protocol:** Native test sets are paired with machine-translated versions. Multilingual encoders, embedding models and small language models are benchmarked under **flat and hierarchical** protocols. Key finding: machine-translated evaluation **overestimates** robustness relative to native queries — [arXiv 2603.23172](https://arxiv.org/html/2603.23172v1). Exact metrics were not retrieved.
- **Languages:** Inconsistent across sources. The arXiv text mentions Indonesian, Chinese and Thai for zero-shot evaluation, while a secondary summary lists English, Spanish and Arabic — [arXiv 2603.23172](https://arxiv.org/html/2603.23172); [newx.sg summary](https://newx.sg/paper/detail/6de0dee9-27f9-11f1-b84c-00163e10baa7). No Singlish was reported.
- **Access:** Where the dataset is hosted (HF/GitHub) and its download terms were **not verified**. The Hub searches "j&t", "jt-express" and "logistics intent" returned 0 hits on 2026-12-15.
- **(c) Relevance: Medium.** It is the only public **real logistics** text benchmark found, and its synthetic-versus-native finding bears directly on our plan to benchmark on synthetic data. It is customer-side, single-label intent with no location spans, no multi-event structure and no Singlish.
- **(d) Limitations:** Customer queries, not driver reports. Intent ≠ event. Unclear hosting. Unclear language list.

#### 2.2 Bitext customer-support LLM chatbot training dataset
- **URL / access:** [bitext/Bitext-customer-support-llm-chatbot-training-dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset). Ungated, **CDLA-Sharing-1.0**.
- **Size / labels:** 26,872 instruction/response pairs; 27 intents in 10 categories (including DELIVERY: `delivery_options`; ORDER: cancel, change and place order; SHIPPING_ADDRESS). The entity notes also reference `delivery_period` and `track_order`. 30 entity/slot types; 12 language-generation tags (for example colloquial and typo variants) — [card](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset).
- **(a) Construction:** "Hybrid synthetic": seeds extracted from natural texts, then expanded with NLG and curated — [card](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset).
- **(b) Metrics:** None official.
- **(c) Relevance: Low.** Generic e-commerce customer requests, the opposite of driver event reports.
- **(d) Limitations:** Synthetic, templated, standard US English, single intent per utterance.

#### 2.3 ABCD: Action-Based Conversations Dataset (ASAPP, NAACL 2021)
- **URL / access:** GitHub [asappresearch/abcd](https://github.com/asappresearch/abcd), MIT licence — [repo via WebFetch](https://github.com/asappresearch/abcd).
- **Size:** 10,042 human-to-human dialogues, 55 user intents (subflows) — [NAACL 2021](https://aclanthology.org/2021.naacl-main.239); [repo](https://github.com/asappresearch/abcd).
- **(a) Construction:** An "Expert Live Chat" set-up in which two unequal parties (agent and customer) talk in real time under company-policy constraints — [repo](https://github.com/asappresearch/abcd). The dialogues are role-played, not real customers (participant details not verified). Shipping-related intents and actions include status-shipping-question, status-delivery-time, shipping-status and update-order — [ar5iv 2104.00783](https://ar5iv.labs.arxiv.org/html/2104.00783).
- **(b) Metrics:** Action State Tracking (AST) and Cascading Dialogue Success (CDS); subtasks are intent classification, next-step selection, action prediction, value filling and utterance ranking — [repo](https://github.com/asappresearch/abcd).
- **(c) Relevance: Low.** Multi-turn customer-agent dialogue in standard English.
- **(d) Limitations:** Role-played. Customer-side. No location spans of the kind we need.

#### 2.4 JDDC: JD.com Chinese e-commerce customer-service dialogue corpus
- **URL:** [arXiv 1911.09969](https://arxiv.org/pdf/1911.09969).
- **Size / construction:** More than 1M real multi-turn dialogues, 20M utterances, 150M words, with extra intent information and three annotated challenge sets — [abstract via HF Papers](https://huggingface.co/papers/1911.09969). Delivery duration and order status are reportedly among the top intents — [search summary of arXiv 1911.09969](https://arxiv.org/pdf/1911.09969).
- **(b) Protocol:** Retrieval-based and generative response models were benchmarked — [HF Papers](https://huggingface.co/papers/1911.09969).
- **(c) Relevance: Low.** Customer-side Mandarin e-commerce service, not driver reports. It could provide Chinese logistics vocabulary.
- **(d) Limitations:** Licence and access terms were not verified. Dialogue-level.

#### 2.5 Customer Support on Twitter (TWCS, Thought Vector / Kaggle)
- **URL / access:** Kaggle (Thought Vector). HF mirrors include [TNE-AI/customer-support-on-twitter-conversation](https://huggingface.co/datasets/TNE-AI/customer-support-on-twitter-conversation) and [gorkemsevinc/Customer_Support_on_Twitter](https://huggingface.co/datasets/gorkemsevinc/Customer_Support_on_Twitter).
- **Size / construction:** About 2.8M rows (twcs.csv, 2,811,774 rows) of real customer tweets and brand replies covering 20 large companies, including Amazon, Apple, Uber, Delta and Spotify — [arXiv 1809.00303](https://arxiv.org/pdf/1809.00303); [TwitterAPI.io guide](https://twitterapi.io/blog/twitter-customer-support-dataset). Licence reportedly CC BY-NC-SA 4.0 (secondary source) — [TwitterAPI.io](https://twitterapi.io/blog/twitter-customer-support-dataset).
- **Labels / metrics:** None. Raw conversations.
- **(c) Relevance: Low.** Real, noisy, short customer complaints, some about deliveries. It is unlabelled and customer-side.
- **(d) Limitations:** Non-commercial. Whether courier brands (UPS, USPS and similar) are included was not verified.

#### 2.6 Synthetic food-delivery support tickets
- **URL / access:** [shaked08/food-delivery-support-tickets](https://huggingface.co/datasets/shaked08/food-delivery-support-tickets). MIT, ungated.
- **(a) Construction:** 10,153 English customer-support messages **generated locally by Qwen2.5-3B-Instruct (Q4 GGUF)** from sampled specifications. The card states that `category` is ground truth by construction, but `sentiment` and `urgency` are **not reliable** ("the model was asked to *express* them and largely did not"). Duplicates and label mismatches were removed — [card](https://huggingface.co/datasets/shaked08/food-delivery-support-tickets).
- **(c) Relevance: Low.** Customer-side and synthetic. It is useful as a **documented case of LLM-generated labels failing to carry the intended attribute**, a direct warning for our synthetic benchmark design.
- **(d) Limitations:** Small model. Synthetic. English only.

#### 2.7 General intent benchmarks with out-of-scope or delivery-like intents
- **CLINC150** — [clinc/clinc_oos](https://huggingface.co/datasets/clinc/clinc_oos), CC BY 3.0, ungated. Built to evaluate intent classification **in the presence of out-of-scope queries** — [card](https://huggingface.co/datasets/clinc/clinc_oos); [EMNLP 2019 D19-1131](https://www.aclweb.org/anthology/D19-1131). **Relevance: Low for data, Medium for protocol**, because its out-of-scope evaluation is a model for evaluating our "none" class. The label list was not inspected; the datasets-server host was blocked.
- **BANKING77** — [PolyAI/banking77](https://huggingface.co/datasets/PolyAI/banking77), CC BY 4.0. 13,083 online-banking queries, 77 fine-grained intents — [card](https://huggingface.co/datasets/PolyAI/banking77). **Relevance: Low.** Single-domain, single-label, standard English.
- [jonathansuru/customer_service_intent_detection](https://huggingface.co/datasets/jonathansuru/customer_service_intent_detection) contains delivery-options and delivery-period intents but is a small, loosely formatted prompt-style set (search summary). **Relevance: Low.**

#### 2.8 Industry case studies (no released data)
- **Uber One-Click Chat:** Intent detection on rider-to-driver messages using Doc2vec trained on "millions of anonymized UberChat messages", with language detection and length truncation in preprocessing, and suggested replies served to drivers — [Uber Engineering blog](https://www.uber.com/blog/one-click-chat/). No dataset was released.
- **Grab (GrabChat):** Engineering posts cover chat translation (an external service first, later an in-house system evaluated on a benchmark dataset) and chat analytics (saying "thank you" correlated with higher completion rates) — [Grab: GrabChat translations](https://www.grab.com/sg/inside-grab/stories/grabchat-translations-accurate-engineering/); [Grab Engineering: GrabChat much talk](https://engineering.grab.com/grabchat-much-talk-data-to-me). No message-classification dataset was released.
- **Shopify Inbox:** Message classification using a data-centric approach (taxonomy design, annotator training, pre-trained model) — [Shopify Engineering](https://shopify.engineering/blogs/engineering/shopify-inbox-message-classification-model). Merchant inbox, not logistics.
- **Delivery-issue text:** An arXiv paper classifies customer feedback about delivery problems, such as damaged or wrong items, combining text and images — [arXiv 2112.13372](https://www.arxiv.org/pdf/2112.13372). Text mining of user comments on crowdsourced last-mile couriers in Turkey — [TRID record](https://trid.trb.org/View/2686256). An intent-classification paper apparently on "where is my order/parcel" queries — [UCL Discovery, Konstantinidis](https://discovery-pp.ucl.ac.uk/10092817/1/Konstantinidis_Intent_Classification_IEEE.pdf). Data release was not observed for any of these.
- Searches found **no** engineering or NLP case studies from **Ninja Van, Lalamove, J&T (other than the arXiv benchmark), Shopee/SPX or DHL** on classifying driver messages — [search results](https://www.grab.com/inside-grab/stories/grabchat-translations-accurate-engineering/) (the Ninja Van/Lalamove query surfaced only Grab, Uber and Shopify).
- Hugging Face searches for "courier", "parcel", "shipment", "logistics" and "last mile" returned only robotics, telemetry, tabular or synthetic operations data, **no text-chat datasets** (Hub API, 2026-12-15) — [HF search: courier](https://huggingface.co/datasets?search=courier); [HF search: parcel](https://huggingface.co/datasets?search=parcel); [HF search: logistics](https://huggingface.co/datasets?search=logistics).

### Inferences
- The **driver-side** perspective has no public data anywhere: operational status reports such as "PO done 3 parcels at Blk 123", "RTS liao" or "customer no show". Companies hold this data (Uber explicitly trained on millions of chat messages) but do not release it.
- Every domain-adjacent set is **customer-side intent classification**: single label, mostly standard English, no location spans. Customer intents ("where is my parcel?") are mostly requests or questions, which our task must label as *not* events. That makes these sets more useful as **hard negatives** than as positives.
- The J&T finding that machine-translated test sets overestimate robustness is the most directly relevant published evidence on synthetic versus native evaluation in logistics. It argues for at least a small hand-written or native validation slice alongside any synthetic benchmark.

### Gaps
- The J&T dataset's hosting, licence, languages and label taxonomy could not be verified (arXiv blocked).
- Whether TWCS includes courier brands, and the CLINC150 and Banking77 label lists, were not checked (datasets-server blocked).
- Logistics company engineering blogs (Ninja Van tech blog, Lalamove, Shopee/SPX, DHL) were not fetched directly. The absence finding rests on web search.

---

## 3. What code-switching benchmarks exist (LinCE, GLUECoS, SEACrowd CS sets, Malay–English, Chinese–English), and are any in SMS/chat style?

### Takeaway
The flagship code-switching benchmarks (LinCE, GLUECoS) cover Spanish–English, Hindi–English, Nepali–English and MSA–Egyptian Arabic. They do **not** include Singlish, Malay–English or Mandarin–English text. The Singapore and Malaysia code-switching resources are mostly speech (SEAME, NSC code-switched part) or lightly labelled social media (CodeSwitch-Reddit with r/singapore, Malaysia tweets, a Manglish multi-task set). None is labelled for events or slots.

### Cited Findings

#### 3.1 LinCE (Aguilar, Kar, Solorio, LREC 2020)
- **URL / access:** [lince-benchmark/lince](https://huggingface.co/datasets/lince-benchmark/lince) (ungated, about 9 MB download); leaderboard at ritual.uh.edu/lince (blocked here) — [HF card](https://huggingface.co/datasets/lince-benchmark/lince).
- **Content:** Ten corpora, four language pairs (Spanish–English, Nepali–English, Hindi–English, MSA–Egyptian Arabic), four tasks (LID, NER, POS, sentiment). Baselines are LSTM, ELMo and mBERT — [arXiv 2005.04322 abstract via HF Papers](https://huggingface.co/papers/2005.04322).
- **(a) Construction:** Aggregates existing human-annotated corpora, largely social media (per-corpus details not verified).
- **(b) Protocol:** Centralised online leaderboard with hidden test labels — [HF Papers](https://huggingface.co/papers/2005.04322). Per-task metrics were not verified.
- **(c) Relevance: Low.** No SEA language pairs; token-level tasks.
- **(d) Limitations:** No Singlish, Malay or Chinese–English. The leaderboard host may be unreachable.

#### 3.2 GLUECoS (Khanuja et al., ACL 2020)
- **URL:** [Microsoft Research page](https://www.microsoft.com/en-us/research/publication/gluecos-an-evaluation-benchmark-for-code-switched-nlp/); [arXiv 2004.12376](https://arxiv.org/pdf/2004.12376). Partial HF copies exist, for example [HuggMachas/GLuecos_NER_EN_HI](https://huggingface.co/datasets/HuggMachas/GLuecos_NER_EN_HI).
- **Content:** English–Hindi and English–Spanish; tasks are LID, POS, NER, sentiment, QA and a new code-switched NLI task. mBERT fine-tuned on synthetic code-switched data performed best on most tasks, and QA and NLI accuracy was low — [Microsoft Research](https://www.microsoft.com/en-us/research/publication/gluecos-an-evaluation-benchmark-for-code-switched-nlp/).
- **(b) Metrics:** Not verified per task.
- **(c) Relevance: Low.** Wrong language pairs. The finding that **synthetic code-switched pre-training helps** is mildly relevant to our data strategy.
- **(d) Limitations:** No SEA languages; the official release requires running scripts to rebuild some data (not verified).

#### 3.3 SEAME: Mandarin–English code-switching in South-East Asia (NTU and USM)
- **URL / access:** [LDC2015S04](https://catalog.ldc.upenn.edu/LDC2015S04). **LDC licence (fee for non-members).**
- **Size / construction:** About 192 hours from 156 speakers, spontaneous conversation and interview speech, recorded in Singapore (NTU) and Malaysia (USM). Only selected segments were transcribed, and most contain code-switching — [LDC catalogue](https://catalog.ldc.upenn.edu/LDC2015S04). The original paper describes 63 h with about 82% intra-sentential code-switching — [Lyu et al., Interspeech 2010](https://www.isca-archive.org/interspeech_2010/lyu10_interspeech.html). Mandarin dominates, with a Mandarin-to-English token ratio of 1.54:1 — [arXiv 2612.10569](https://arxiv.org/pdf/2612.10569).
- **(b) Metrics:** ASR (mixed error rate). Not verified in this session.
- **(c) Relevance: Low.** Speech transcripts, paid access, and Mandarin-heavy where our texts are English-heavy.
- **(d) Limitations:** Cost, speech domain, no event labels.

#### 3.4 CodeSwitch-Reddit (Rabinovich et al., EMNLP 2019), including r/singapore
- **URL / access:** [SEACrowd/codeswitch_reddit](https://huggingface.co/datasets/SEACrowd/codeswitch_reddit) (loader); source [ellarabi/CodeSwitch-Reddit](https://github.com/ellarabi/CodeSwitch-Reddit). **Licence: unknown** — [SEACrowd card](https://huggingface.co/datasets/SEACrowd/codeswitch_reddit).
- **(a) Construction:** Posts from country-specific subreddits, including r/singapore, r/indonesia and r/philippines, **manually classified** as code-switched or not — [SEACrowd card](https://huggingface.co/datasets/SEACrowd/codeswitch_reddit).
- **(b) Protocol:** Code-switching identification (binary).
- **(c) Relevance: Low.** Forum posts with binary code-switching labels, though it is a source of r/singapore text.
- **(d) Limitations:** Unknown licence; longer forum posts rather than chat.

#### 3.5 Malaysian / Manglish resources
- **Malaysian Manglish NLP Dataset** — [ZafranYusof/manglish-nlp-dataset](https://huggingface.co/datasets/ZafranYusof/manglish-nlp-dataset), MIT. 28,263 train and 1,381 test rows with three labels per sample: sentiment (3), emotion (8) and intent (6: question, statement, **request**, complaint, greeting, opinion). (a) Built from "human-labeled" crowdsourced social media (Twitter/X, Reddit, forums), other HF datasets and web scraping, then **augmented from about 14k to 28k** (synonym swaps, shortform expansion, filler insertion such as la/lah/wei, emoji variation, BM↔EN code-switching, oversampling) — [card](https://huggingface.co/datasets/ZafranYusof/manglish-nlp-dataset). (b) No official metric. (c) **Relevance: Low.** Generic labels, though its request-versus-statement intent loosely mirrors our plan-versus-report distinction. (d) Heavy augmentation, unclear provenance (the card's usage snippet points to a different repo, `vexccz/manglish-nlp-dataset`), no IAA.
- **Malaysia tweets (COVID distancing)** — [SEACrowd/malaysia_tweets](https://huggingface.co/datasets/SEACrowd/malaysia_tweets). Tweets from 2020–2021 scraped with snscrape; sentiment labels assigned **automatically** with Polyglot and MALAYA; licence unknown — [card](https://huggingface.co/datasets/SEACrowd/malaysia_tweets). **Relevance: Low.**
- **mesolitica noisy-translation sets** — for example [mesolitica/chatgpt-noisy-translation-manglish](https://huggingface.co/datasets/mesolitica/chatgpt-noisy-translation-manglish). ChatGPT-3.5 translations of noisy Manglish/Twitter text, with no licence tag — [card](https://huggingface.co/datasets/mesolitica/chatgpt-noisy-translation-manglish). **Relevance: Low.**
- **Synth-Manglish** — [emhaihsan/Synth-Manglish](https://huggingface.co/datasets/emhaihsan/Synth-Manglish), CC BY 4.0, 2,457 synthesised TTS clips with text — [card](https://huggingface.co/datasets/emhaihsan/Synth-Manglish). **Relevance: Low.**

#### 3.6 Code-switched SMS or chat
- The only code-switched **chat/SMS-style** Singapore resources found are the NUS SMS Corpus (English and Mandarin, with Singlish in the English part), CoSEM (WhatsApp), and their derivatives (§1). None has code-switching or event labels. Within SEACrowd, `code_mixed_jv_id` (Javanese–Indonesian) is the only other code-mixed text entry seen — [huggingface.co/SEACrowd](https://huggingface.co/SEACrowd).

### Inferences
- No code-switching benchmark tests the Singlish phenomena we need: English matrix language with Malay/Hokkien lexical insertions, discourse particles and occasional Chinese characters. Existing code-switching benchmarks cannot stand in for evaluating our classifier.
- The useful lesson from GLUECoS and the Manglish set is that **synthetic code-switching augmentation** (inserting particles, swapping words) is a common, accepted technique. Equally, a dataset built that way says little about real-text performance unless it is validated on native text (compare J&T, §2.1).

### Gaps
- Per-task official metrics for LinCE and GLUECoS were not verified (arXiv and ritual.uh.edu blocked).
- No Malay–English or Mandarin–English **text** code-switching benchmark specific to Singapore or Malaysia was found. ASCEND and other Chinese–English sets were not investigated because they are Hong Kong or mainland speech.

---

## 4. Are there noisy SMS / short-message event-extraction datasets (W-NUT, crisis tweets, Twitter event extraction, SMS spam)?

### Takeaway
Yes, but only in English social media. The structurally closest public task is **W-NUT 2020 Shared Task 3 / Zong et al. COVID-19 event extraction**: event type plus slot spans, including a "where" slot, from short noisy tweets. **IDRISI-RE** is the best public resource for **location-mention spans** in noisy short text. **HumAID** shows crisis-tweet multi-class labelling at scale, including a "missing or found people" class. The **UCI SMS Spam Collection** contains 3,375 real Singapore SMS (ham) from the NUS SMS Corpus, an easy-to-get source of real "none" text.

### Cited Findings

#### 4.1 W-NUT 2020 Shared Task 3 / Zong et al. "Extracting COVID-19 events from Twitter"
- **URL / access:** GitHub [s4zong/extract_COVID19_events_from_Twitter](https://www.github.com/s4zong/extract_COVID19_events_from_Twitter), repo licence GPL-3.0. **Only tweet IDs are released.** Text has to be re-downloaded with one's own Twitter API keys via `download_data.py`, or requested by email from the author (note dated 2020-11-13) — [repo via WebFetch](https://github.com/s4zong/extract_COVID19_events_from_Twitter).
- **Size / labels:** About 7,500 tweets in the shared-task version: tested positive 2,500 (9 slots), tested negative 1,200 (8), cannot test 1,200 (5), death 1,300 (6), cure and prevention 1,300 (3). Example slots include **where**, when, who/name, age, gender, employer, close_contact, relation and recent_travel — [repo](https://github.com/s4zong/extract_COVID19_events_from_Twitter). A later version of the paper describes 10,000 tweets — [arXiv 2006.02567v4](https://arxiv.org/abs/2006.02567v4).
- **(a) Construction:** Two annotation steps, event identification and slot filling. Slot answers were selected by annotators from drop-down lists of candidate spans — [arXiv 2009.10047 (UCD-CS)](https://arxiv.org/pdf/2009.10047); [repo](https://github.com/s4zong/extract_COVID19_events_from_Twitter). The tweets are real and human-annotated (crowd platform and IAA not retrieved).
- **(b) Metrics / protocol:** Each slot is cast as binary classification over candidate chunks (baselines: logistic regression and BERT) — [repo](https://github.com/s4zong/extract_COVID19_events_from_Twitter). The shared task used **exact-match F1** on slot spans; UCD-CS argues this under-rates generative systems whose answers are correct but not string-identical — [arXiv 2009.10047](https://arxiv.org/pdf/2009.10047). The top leaderboard F1 was 0.6598 (COVID-Twitter-BERT system) — [arXiv 2012.10052](https://ar5iv.labs.arxiv.org/html/2012.10052). The JOELIN multitask system reported a 17.2% micro-F1 gain over the BERT baseline — [arXiv 2009.14262](https://arxiv.org/abs/2009.14262).
- **(c) Relevance: Medium.** It is the **closest structural analogue**: custom event types plus slot spans including location, from short, noisy, user-generated text, with an official span-F1 protocol. It is English Twitter about COVID, not Singlish logistics.
- **(d) Limitations:** Tweet text is effectively unrecoverable now that free Twitter API access has ended (inference). Events are organised per event-type subset rather than as free multi-label per message (inference from the per-type counts). No code-switching. Exact-match F1 penalises paraphrased spans.

#### 4.2 IDRISI-RE: location mention recognition in disaster tweets (Suwaileh et al., IP&M 2023)
- **URL / access:** GitHub [rsuwaileh/IDRISI](https://github.com/rsuwaileh/IDRISI), **CC BY 4.0**. De-identified: user IDs withheld and @-mentions masked — [search summary of repo](https://github.com/rsuwaileh/IDRISI); [QSpace record](https://qspace.qu.edu.qa/handle/10576/52846).
- **Size / labels:** About 20.5k human-labelled English tweets with **typed location mentions** (country, city, street and so on) from 19 disasters in 22 English-speaking countries, plus a silver set of about 56.6k auto-labelled tweets. The Arabic sibling IDRISI-RA has about 4.6k gold and 1.2M silver tweets (ACL 2023), and IDRISI-D covers disambiguation — [QSpace](https://qspace.qu.edu.qa/handle/10576/52846); [ACL 2023 long.901](https://aclanthology.org/2023.acl-long.901).
- **(b) Protocol:** Location mention recognition (LMR) baselines, with tests of generalisation across domain and geography — [QSpace](https://qspace.qu.edu.qa/handle/10576/52846). The exact metric was not retrieved (presumably span-level F1).
- **(c) Relevance: Medium (location-span subtask only).** It is the best public training and transfer resource for extracting location spans from short noisy text. It does not cover Singapore address forms (block numbers, postal codes, estates such as "Blk 123 AMK").
- **(d) Limitations:** English only, disaster domain, no Singapore geography.

#### 4.3 HumAID: Human-Annotated Disaster Incidents Data (Alam et al., ICWSM 2021)
- **URL / access:** [QCRI/HumAID-all](https://huggingface.co/datasets/QCRI/HumAID-all) (ungated, **CC BY-NC-SA 4.0**); also on [Mendeley Data](https://data.mendeley.com/datasets/zppcyk2fdt).
- **Size / labels:** More than 77,000 labelled tweets sampled from 24M tweets across 19 disasters (2016–2019) — [arXiv 2104.03090](https://www.arxiv.org/pdf/2104.03090). Humanitarian categories include caution and advice, displaced people and evacuations, infrastructure and utility damage, injured or dead people, **missing or found people**, not humanitarian, and other relevant information — [HF card](https://huggingface.co/datasets/QCRI/HumAID-all).
- **(a) Construction:** Real tweets, crowd-annotated on Amazon Mechanical Turk — [HF card via search](https://huggingface.co/datasets/Firoj/HumAID/blob/main/README.md). The paper claims better label agreement than earlier crisis datasets, but the figures were not retrieved — [ICWSM paper](https://ojs.aaai.org/index.php/ICWSM/article/view/18116).
- **(b) Protocol:** Multiclass classification benchmarks with classic, fastText and transformer models — [arXiv 2104.03090](https://ar5iv.arxiv.org/html/2104.03090). Exact F1 values were not retrieved.
- **(c) Relevance: Low.** It is single-label, English, crisis domain. It is a useful precedent for a custom event-type taxonomy with a "not relevant" class on short noisy text.
- **(d) Limitations:** Non-commercial licence, no spans, no code-switching.

#### 4.4 UCI SMS Spam Collection (Almeida, Gómez Hidalgo, Yamakami, 2011)
- **URL / access:** [UCI ML Repository #228](https://archive.ics.uci.edu/dataset/228/) (CC BY 4.0 per UCI); HF mirror [ucirvine/sms_spam](https://huggingface.co/datasets/ucirvine/sms_spam) (ungated; HF licence tag "unknown").
- **Size / construction:** 5,574 real English SMS made up of 425 spam from Grumbletext (UK), **3,375 ham randomly chosen from the NUS SMS Corpus**, 450 ham from Caroline Tag's PhD thesis, and 1,002 ham plus 322 spam from SMS Spam Corpus v0.1 Big — [UCI](https://archive.ics.uci.edu/ml/datasets/sms%20spam%20collection); [search summary](https://archive.ics.uci.edu/dataset/228/sms+spam+collection).
- **(b) Protocol:** Binary spam/ham. The HF card gives no official protocol ("More Information Needed") — [HF card](https://huggingface.co/datasets/ucirvine/sms_spam).
- **(c) Relevance: Medium (as a source of "none" text only).** It is the **most accessible copy of real Singapore SMS**: one `load_dataset` call, no registration. Its ham subset is natural chit-chat for "none" negatives.
- **(d) Limitations:** Spam/ham labels are irrelevant. The NUS subset is not marked per message (provenance has to be inferred). The texts are old.

#### 4.5 W-NUT 2017 Emerging and Rare Entities (noisy user-generated NER)
- **URL / access:** [leondz/wnut_17](https://huggingface.co/datasets/leondz/wnut_17), CC BY 4.0, 1K–10K rows (Hub listing, 2026-12-15).
- **(c) Relevance: Low.** Generic NER on noisy text, possibly for pre-training a location tagger. The entity types and metrics were not verified in this session.

### Inferences
- The structural template for our task (event type plus typed slot spans from short noisy text, scored with span-level F1) exists in published work: W-NUT 2020 T3 and Zong et al. Its evaluation protocol (per-slot span F1, exact match, with the caveat UCD-CS raises) can be adopted. None of the data transfers linguistically.
- For the location field, IDRISI-RE (CC BY 4.0) is a plausible **auxiliary training** set for a span tagger. A Singapore-specific gazetteer or synthetic addresses are still needed for blocks, streets, postal codes and malls.
- Crisis taxonomies (HumAID's "missing or found people", "not humanitarian") are close conceptual cousins of our MISSING_NOT_FOUND and "none" labels, but they lack the factuality distinction (report versus plan) our task needs.

### Gaps
- Zong et al.'s annotation platform, IAA and factuality handling (whether hypothetical or negated events were excluded) were not retrieved (arXiv blocked).
- HumAID's agreement statistics and benchmark F1 values were not retrieved.
- Crisis-tweet datasets other than HumAID (CrisisLex, CrisisNLP's earlier sets, TREC-IS, CrisisFACTS) were not inventoried individually.

---

## 5. What is the realistic availability of each candidate (HF/GitHub without registration; licence for research use)?

### Takeaway
Most candidates can be downloaded without registration from Hugging Face or GitHub. The exceptions are SEAME (paid LDC licence), Liu et al. 2022 (on request), the full RabakBench and LionGuard sets (not released), the IMDA NSC original (official portal), and W-NUT 2020 T3 (tweet IDs only). Several popular Singlish and Malaysian community uploads carry **no or "unknown" licence**, and a few are **non-commercial**.

### Cited Findings
Availability summary as of 2026-12-15. Hub metadata was read directly; other cells cite their sources.

| Dataset | Where | Registration / gating | Licence | Source |
|---|---|---|---|---|
| NUS SMS Corpus | GitHub WING-NUS (fetch returned 404); SEACrowd repo empty | Unclear; original was free | Public domain per 2011 statement (unverified on current repo) | [Corpora-List 2011](https://listserv.linguistlist.org/pipermail/corpora/2011-September/018310.html); [SEACrowd/nus_sms_corpus](https://huggingface.co/datasets/SEACrowd/nus_sms_corpus) |
| UCI SMS Spam (3,375 NUS ham) | UCI; HF `ucirvine/sms_spam` | None | CC BY 4.0 (UCI); HF tag "unknown" | [UCI #228](https://archive.ics.uci.edu/dataset/228/); [HF](https://huggingface.co/datasets/ucirvine/sms_spam) |
| CoSEM (WhatsApp) | GitHub `wdwgonzales/CoSEM`; SEACrowd loader | None | CC0 1.0 | [SEACrowd/cosem](https://huggingface.co/datasets/SEACrowd/cosem) |
| IMDA NSC | IMDA portal; HF re-uploads | Official portal (not checked); HF copies ungated | Singapore Open Data Licence | [recursal card](https://huggingface.co/datasets/recursal/reprocessed_singapore_national_speech_corpus) |
| MNSC | HF `MERaLiON/...` | Ungated | Not tagged on Hub (NSC-derived) | [HF](https://huggingface.co/datasets/MERaLiON/Multitask-National-Speech-Corpus-v1) |
| RabakBench | HF `govtech/RabakBench` | Ungated, **public subset only** | Custom "govtech-singapore" | [HF](https://huggingface.co/datasets/govtech/RabakBench) |
| LionGuard 2 subset | HF `govtech/lionguard-2-synthetic-instruct` | Ungated | Custom "govtech-singapore" | [HF](https://huggingface.co/datasets/govtech/lionguard-2-synthetic-instruct) |
| SGHateCheck | GitHub | None (README "TBC") | Not verified | [GitHub](https://github.com/Social-AI-Studio/SGHateCheck) |
| Singlish UD treebank (STB/STB-EXT) | GitHub `wanghm92/Sing_Par`; SEACrowd | None | MIT (code; SEACrowd tags data MIT) | [Sing_Par](https://github.com/wanghm92/Sing_Par); [SEACrowd/stb_ext](https://huggingface.co/datasets/SEACrowd/stb_ext) |
| Singlish paraphrasing (Liu 2022) | Authors | **On request** | Not stated | [COLING 2022](https://aclanthology.org/2022.coling-1.345) |
| gabrielchua Singlish→English | HF | Ungated | **CC BY-NC-SA 4.0** | [HF](https://huggingface.co/datasets/gabrielchua/singlish-to-english-synthetic) |
| SEAT | HF (community upload) | Ungated | MIT tag | [HF](https://huggingface.co/datasets/kumarsujit474/singlish-english-aligned-translation-seat) |
| SEAME | LDC2015S04 | **LDC licence (fee for non-members)** | LDC | [LDC](https://catalog.ldc.upenn.edu/LDC2015S04) |
| CodeSwitch-Reddit | SEACrowd / GitHub | None | **Unknown** | [SEACrowd](https://huggingface.co/datasets/SEACrowd/codeswitch_reddit) |
| Manglish NLP dataset | HF | Ungated | MIT | [HF](https://huggingface.co/datasets/ZafranYusof/manglish-nlp-dataset) |
| LinCE | HF | Ungated | Not tagged on Hub | [HF](https://huggingface.co/datasets/lince-benchmark/lince) |
| J&T logistics intents | arXiv paper; data host unverified | Unverified | Paper CC0; data unverified | [arXiv 2603.23172](https://arxiv.org/html/2603.23172) |
| Bitext customer support | HF | Ungated | CDLA-Sharing-1.0 | [HF](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset) |
| ABCD | GitHub | None | MIT | [GitHub](https://github.com/asappresearch/abcd) |
| CLINC150 / BANKING77 | HF | Ungated | CC BY 3.0 / CC BY 4.0 | [CLINC](https://huggingface.co/datasets/clinc/clinc_oos); [Banking77](https://huggingface.co/datasets/PolyAI/banking77) |
| W-NUT 2020 T3 (COVID events) | GitHub | **Tweet IDs only**; text via Twitter API or email | GPL-3.0 (repo) | [GitHub](https://github.com/s4zong/extract_COVID19_events_from_Twitter) |
| IDRISI-RE | GitHub | None | CC BY 4.0 | [IDRISI](https://github.com/rsuwaileh/IDRISI) |
| HumAID | HF / Mendeley | Ungated | **CC BY-NC-SA 4.0** | [HF](https://huggingface.co/datasets/QCRI/HumAID-all) |
| TWCS | Kaggle; HF mirrors | Kaggle account for the original | CC BY-NC-SA 4.0 (secondary source) | [TwitterAPI.io](https://twitterapi.io/blog/twitter-customer-support-dataset) |

- Several AI Singapore evaluation sets on the Hub are **gated** (for example `aisingapore/Safety-Toxicity-Detection` and `aisingapore/NLU-Sentiment-Analysis` return "Access ... is restricted"). The NLU-Sentiment-Analysis language tags are id, jv, su, ta, th and vi, with no Singlish — [aisingapore on HF](https://huggingface.co/aisingapore).

### Inferences
- For a research benchmark, the cleanest legally usable real Singlish text sources are **CoSEM (CC0)** and the **NUS-derived ham in UCI SMS Spam (CC BY 4.0 per UCI)**. Both work as unlabelled negatives or style references with no registration.
- Non-commercial licences (HumAID, gabrielchua, TWCS) and unknown licences (CodeSwitch-Reddit, Malaysia tweets, malaysia-ai crawls) should be kept out of any artefact that might be redistributed commercially.

### Gaps
- Licence files on GitHub could not be opened via the API. Licences for SGHateCheck, the CoSEM repo itself and the J&T data were not confirmed first-hand.

---

## 6. Closest analogues and gaps

### Takeaway
**No public labelled dataset fits the task.** None combines (1) driver-side logistics status reports, (2) Singlish/code-switched chat text, (3) multi-label event tagging with a report-versus-plan distinction, and (4) location-span extraction. Most surveyed resources fail two or more of those requirements. A **custom benchmark is needed**. It should be synthetic, ideally with a small hand-written or native validation slice. Public data can supply realistic "none" text (CoSEM, NUS SMS / UCI ham), Singlish style references, auxiliary location-span training (IDRISI-RE), and evaluation protocols (W-NUT 2020 T3 span F1, CLINC150 out-of-scope handling, SGHateCheck functional tests, J&T native-versus-synthetic comparison).

### Cited Findings
Ranking of the closest analogues and what each one lacks:

| Rank | Analogue | Closest on | What it lacks for our task | Relevance | Source |
|---|---|---|---|---|---|
| 1 (structure) | W-NUT 2020 T3 / Zong et al. COVID event extraction | Event types plus slot spans (including **where**) from short noisy text; span-F1 protocol | Singlish/code-switching; logistics domain; free multi-label per message; explicit report-versus-plan labelling (not verified); retrievable text (IDs only) | Medium | [GitHub](https://github.com/s4zong/extract_COVID19_events_from_Twitter); [arXiv 2009.10047](https://arxiv.org/pdf/2009.10047) |
| 2 (domain) | J&T Express logistics customer-service intent benchmark (2026) | Real logistics text; native-versus-MT evaluation | Driver-side reports; multi-event labels; location spans; Singlish; verified hosting | Medium | [arXiv 2603.23172](https://arxiv.org/html/2603.23172) |
| 3 (register) | CoSEM (WhatsApp) and NUS SMS Corpus | Real Singlish chat and SMS; short and noisy | Any labels; logistics vocabulary (PO/DO/RTS); driver authors | Medium | [SEACrowd/cosem](https://huggingface.co/datasets/SEACrowd/cosem); [arXiv 1112.2468](https://arxiv.org/pdf/1112.2468) |
| 4 (location span) | IDRISI-RE | Human-labelled typed location spans in noisy tweets; CC BY 4.0 | Singapore address forms; event labels; code-switching | Medium (location subtask) | [QSpace](https://qspace.qu.edu.qa/handle/10576/52846) |
| 5 (method) | RabakBench / LionGuard | Localised Singlish multi-label benchmark built with LLM labelers and human validation | Logistics labels; spans; full public data | Low (data) / Medium (method) | [HF Papers 2507.05980](https://huggingface.co/papers/2507.05980) |
| 6 (method) | SGHateCheck | Functional tests for Singlish, including spelling variation | Logistics labels; natural text | Low (data) / Medium (method) | [WOAH 2024](https://aclanthology.org/2024.woah-1.24) |
| 7 (none-class protocol) | CLINC150 | Out-of-scope evaluation design | Domain, language, multi-label | Low (data) / Medium (protocol) | [clinc/clinc_oos](https://huggingface.co/datasets/clinc/clinc_oos) |

- Evidence that synthetic or translated evaluation can mislead: machine-translated test sets overestimate robustness relative to native logistics queries — [arXiv 2603.23172](https://arxiv.org/html/2603.23172v1). LLM-generated labels for sentiment and urgency failed to carry the intended attribute in a synthetic delivery-ticket set — [shaked08 card](https://huggingface.co/datasets/shaked08/food-delivery-support-tickets). Off-the-shelf taggers drop from about 0.97–0.99 to about 0.80–0.82 on Singlish SMS — [arXiv 2410.16156](https://arxiv.org/html/2410.16156v2).

### Inferences
- **Answer to the user's question:** Published evidence and public data are **not enough** to evaluate this task directly. Building a custom benchmark is justified. Synthetic generation is the only practical route without real driver data, and these sources support three design choices:
  1. Seed the "none" class with **real** Singlish chat drawn from CoSEM and NUS SMS / UCI ham, not only LLM-written chit-chat. This counters the synthetic-only bias J&T documents.
  2. Add **functional test slices** in the SGHateCheck/CheckList style: request or plan versus report ("pls PO at 3pm" versus "PO liao"), negation and no-show, acronym and typo variants (DO/DP, RTS), multi-event messages, Chinese-character insertions, Malay/Hokkien particles.
  3. Score location spans with **W-NUT-style span F1**, reporting both exact and relaxed (token-overlap) variants, since UCD-CS shows exact match under-rates generative extractors.
- If any real driver messages become available later, even a few hundred labelled messages would be worth more as a validation set than any public analogue. J&T's native-versus-synthetic gap suggests the two can diverge materially.
- "Transfer task" candidates, ranked by expected usefulness: IDRISI-RE (location spans) > W-NUT 2020 T3 (event+slot framing, if the text can be obtained) > HumAID (event-type taxonomy with a "not relevant" class) > Manglish intents (request versus statement). All are English or Manglish and only weak proxies.

### Gaps
- Not verified: whether any company (Ninja Van, Lalamove, Shopee/SPX, DHL, Grab Express) has published a paper or blog on classifying **driver** messages. Searches returned nothing, but their engineering blogs were not crawled directly.
- Not verified: whether Zong et al. annotate factuality (for example excluding hypothetical "might be positive" tweets). That property would make it a closer analogue for our report-versus-plan rule.
- Not verified first-hand: J&T dataset availability, language coverage and label taxonomy.
- Several key hosts (arXiv, ACL Anthology, IMDA, CrisisNLP, NUS FASS) were blocked in this session. IAA and exact metric values for most benchmarks therefore remain unconfirmed and should be checked before they are quoted in the final report.
