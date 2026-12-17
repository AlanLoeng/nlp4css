# CNN × Kalshi — Research Plan & Shared Methodology

*Discussion draft for the team. Research modules, technical choices, and responsibilities are to be agreed together.*

## Key Questions for Discussion

1. **Measurement routing** ([§4](#4-shared-measurement-methodology)): which dimensions use the two-stage route (screening → few-shot LLM/VLM) and which the three-stage route (LLM annotation → student classifier → full-corpus inference)? Should the student classifier step, which differs from the original no-training plan, be confirmed with Lea first?
2. **Screening** ([§4.2](#42-sample-discovery--selection)): how are captions screened? How is the recall of the frame screen (full OCR combined with the VLM screen) validated?
3. **Codebook boundaries** ([§4.1](#41-concept-operationalization), [§5](#5-candidate-research-dimensions)): do polls, sports betting, fantasy sports and generic odds count as prediction-market content? Is the proposed shared content-type definition (advertisement / network promo / editorial, plus a sponsorship flag) adopted?
4. **Unified data interface** ([§3.3](#33-unified-data-interface)): adopt or revise the proposal, in particular the analysis units and the required sampling metadata.
5. **Module selection and division of work** ([§6](#6-research-modules--workload-distribution)): which modules does each member take for 6 CP / 9 CP, and which dimensions include cross-network comparison?

## TL;DR — Project Overview

**Goal:** Understand how CNN's news coverage changed around its partnership with Kalshi, distinguishing commercial exposure from editorial reporting and broader prediction-market trends. Fox News, MSNBC and CNBC are candidate comparison datasets. The study is descriptive, not causal.

**Research Dimension × Dataset = Research Module.** Choose end-to-end modules rather than dividing the project into isolated processing steps. Each owner defines the measurement, validates it, analyses the results, and writes the corresponding report section. Module selection and scope accommodate the 6 CP / 9 CP workloads.

| Shared plan | Proposed approach |
| --- | --- |
| Data | CNN captions and OCR-derived on-screen text; Fox News, MSNBC and CNBC as candidate datasets. A unified data interface retains the original observations. |
| Measurement | Proposed: route chosen by the rarity of the target. Questions about how prediction markets are covered when they appear: high-recall screening → few-shot LLM classification (two-stage). Corpus-wide questions: human-calibrated codebooks → LLM-generated training labels → lightweight student classifiers → corpus-wide inference (three-stage). Both are validated against independent human labels. |
| Sampling | Keywords, collocations and recurring templates help discover informative examples; they are not substitutes for semantic labels. |
| Research dimensions | Market coverage, commercial integration, topic coverage, predictive framing, source attribution. Commercial/editorial distinctions support the other modules. |
| Scope | Each module measures one dimension on one channel's captions or frames; selecting both modalities of the same channel together allows an optional multimodal analysis. OCR covers all frames; dataset coverage otherwise follows from module choices. |
| Next decisions | Agree on the data interface and the measurement routing, set up and validate screening, prototype classifiers, benchmark full-corpus costs, then choose modules and owners. |

**Why this approach now?** The caption analysis found a roughly 24-fold increase in seed-hit rates around the announcement, substantial growth outside strict Kalshi hits, earlier sponsored content, transcription errors, and frequent repeated advertising. Counting brand mentions alone cannot establish changes in editorial coverage.

**Reading guide:** [Preliminary findings](#11-preliminary-findings) explain the empirical motivation; [shared methodology](#4-shared-measurement-methodology) describes the proposed measurement routes; [module matrix](#6-research-modules--workload-distribution) and [next steps](#8-next-steps) are the main items for team discussion.

## 1. Research Objective

How has CNN's news coverage changed following its partnership with Kalshi, announced on 2 December 2025?

We aim to investigate changes in media attention, commercial integration, topic selection, predictive framing, and information sources. NLP serves as a scalable measurement tool for these social science questions. Our main objective is to describe changes and associations, rather than establish causal effects of the partnership.

### 1.1 Preliminary Findings

The exploratory caption analysis and earlier OCR pilot provide the empirical basis for the next phase. These findings are based on observed caption or frame evidence and keyword/template rules, not validated semantic annotations.

| Preliminary finding | Implication for the research design |
| --- | --- |
| Any-seed hit rates increased from 10.2 to 249.3 minutes per 1,000 captioned hours (December 2024–November 2025 vs. December 2025–November 2026). Non-Kalshi seed-only rates also increased substantially. | Study broader industry trends alongside Kalshi; the increase does not identify a partnership effect or necessarily represent editorial coverage. |
| Kalshi ad evidence appears in September 2025, and a sponsored CNN News Central segment is detected on 17 November, before the 2 December announcement. | Use the announcement as the common before/after reference, and read earlier onsets from monthly trajectories. |
| Adding context-supported transcription variants changes the estimated Kalshi post/pre ratio from 24.5× to 9.4×. | Distinguish exact matches, rule-supported variants and uncertain cases; validate semantic measurements rather than treating spelling as ground truth. |
| Recurring templates account for 59% of Kalshi, 51% of concept-seed and 17% of Polymarket contexts. The Robinhood check found that 292 of 299 Robinhood minutes with a same-minute prediction-market context contain one recurring ad. | Prioritize the commercial/editorial distinction; use recurring text to improve sampling efficiency without removing actual repeated exposure. |
| Collocates include industry terms, scripted text and episodic news topics; generic terms dominate expanded hits outside seed contexts. Temporal stability and templated share help explore these differences, but are not validated semantic labels. | Use corpus statistics for candidate discovery and codebook development, not as a substitute for semantic classification. |

Sources: [*Prediction markets in CNN captions, 2023-01 → 2026-12: seeds, collocations, before / after the Kalshi partnership*](https://github.com/AlanLoeng/nlp4css/blob/d11a88a/captions/report/prediction_markets/README.md) (10 December 2026 version, [PDF](https://github.com/AlanLoeng/nlp4css/blob/d11a88a/captions/report/prediction_markets/REPORT.pdf) pp. 1–4, 6–7, 10–11; [current version](captions/report/prediction_markets/README.md) with data to 15 December); [*CNN × Kalshi: OCR pilot on on-screen text*](OCR/report/REPORT.md) (25 November 2026). See the reports for matching rules, sensitivity analyses and limitations.

## 2. Research Architecture

**Research Dimension × Dataset = Research Module**

This is the central principle for organizing the project and distributing work. A research dimension defines what we want to measure; a dataset defines where we measure it. Each selected combination constitutes an end-to-end research module, supported by shared data infrastructure and measurement methodology.

```mermaid
flowchart TD
    subgraph N["CNN, plus candidate networks Fox News, MSNBC, CNBC"]
        C[Closed captions]
        F[Video frames]
    end
    C --> T[Temporal chunking]
    F --> O[OCR and spatial-temporal chunking]
    T --> U[Unified data interface]
    O --> U
    U --> M[Shared measurement methodology]
    U -.-> MM[Optional joint multimodal input: captions and frames]
    MM -.-> M
    M --> D1[Market coverage]
    M --> D2[Commercial integration]
    M --> D3[Topic coverage]
    M --> D4[Predictive framing]
    M --> D5[Source attribution]
    D1 --> R[Individual and cross-dimensional analysis]
    D2 --> R
    D3 --> R
    D4 --> R
    D5 --> R
```

Rather than dividing the project into isolated data-processing steps, each member takes responsibility for selected research modules, from concept definition and measurement to analysis and interpretation. Shared infrastructure avoids duplicating technical work, and compatible outputs allow findings from different modules to be combined.

## 3. Datasets & Unified Data Interface

### 3.1 Available Datasets

- [US Cable News — Aatman](https://huggingface.co/datasets/aatman/us-cable-news): frames, captions, and programme metadata.
- [CNN Captions — Hazem](https://huggingface.co/datasets/alabiad-hazem/cnn-captions): closed captions.

The Aatman collection also contains captions, frames and metadata for Fox News, MSNBC and CNBC, which are candidate datasets for cross-network comparison. Their coverage differs by channel and month; for example, MSNBC in this collection currently ends in November 2025. Coverage must be checked per channel before a module relies on it.

The existing caption comparison found identical caption records for the programmes shared by the two collections. Their deduplicated CNN caption union contains 33,985 programmes, covering 1 January 2023 to 15 December 2026. The current analysis corpus contains 1,983,839 unique captioned wall-clock minutes after deduplicating overlapping programme boundaries. The coverage report also identifies archive outages and systematic missing commercial-break captions between 26 September 2023 and 12 February 2024. These limitations must be documented and taken into account when interpreting results, particularly advertising trends. Their impact and handling are assessed by the relevant research modules.

The earlier project proposal reported approximately 4.69 million screenshots through June 2026; the current frame inventory and coverage should be established from the uploaded dataset before estimating full-corpus costs. The CNN frames total about 395 GB. Frame spacing is about 30 seconds up to 12 May 2026 and about 5 seconds from 14 May 2026, so comparisons over time need a common sampling grid or share-based measures.

### 3.2 Shared Text Representation

We propose an **OCR-first approach** to the textual information in video frames:

- **Captions:** group temporally related text into suitable analysis units while preserving original timestamps.
- **Frames:** extract text with OCR and group related text spatially and temporally. Retain the original text boxes, timestamps, and frame references so that grouping can be revised without repeating OCR.

Repeated on-screen text can be classified once when its relevant context is equivalent, while preserving all occurrences and their timing for frequency and exposure-related analyses. The original frames remain available for visual research.

OCR is applied to all frames; comparisons over time use the common sampling grid (§3.1). Frames are an independent information channel and may contain content the captions do not, so OCR is not restricted to windows with caption hits. Benchmarks are used to plan the computation, not to decide on sampling.

Both modalities can then use the same text measurement pipeline, although differences in language, context, and information availability mean that classifier performance must be validated for each modality. On-screen text and spoken captions are complementary measurements, not interchangeable observations.

### 3.3 Unified Data Interface

*Proposal for review at the next team meeting. It is based on the actual caption and frame datasets and the existing caption and OCR pilot code.*

**Design principles**

- **Three layers.** *Observations* are the original records: one caption minute, one frame, one OCR line. *Analysis units* are derived from observations and can be regrouped and versioned. *Annotations and predictions* attach to units through `unit_id`; where equivalent units are classified once (`text_registry`), the result is resolved to every unit that points to it. Changing a grouping rule rebuilds units without repeating OCR.
- **Deterministic identifiers** derived from the source data, so that anyone regenerating the tables gets the same IDs. The Internet Archive identifier `<CHANNEL>_<YYYYMMDD>_<HHMMSS>_<Show>` is shared by captions, frames and metadata in all collections and serves as `programme_id`.
- **One alignment key for all modalities and channels:** `channel` (one canonical vocabulary, e.g. `cnn`, `fox_news`, `msnbc`, `cnbc`, mapped from the IA prefixes `CNNW`, `FOXNEWSW`, `MSNBCW`, `CNBC`) + `wall_minute` (UTC, floored to the minute). Captions have no timing finer than one minute, so this is the finest resolution at which captions and frames can be aligned.
- **Original values are kept alongside derived ones**, such as raw and normalised text, and pixel and normalised coordinates.

**Tables** (Parquet, partitioned by channel and month; queryable with DuckDB or pandas)

| Layer | Table | Key | Main fields |
| --- | --- | --- | --- |
| Metadata | `programmes` | `programme_id` | channel, show, start (UTC), observed span (IA metadata has no usable duration), available sources (captions per collection, frames), frame spacing, coverage flags (e.g. missing commercial-break captions, outage days) |
| Observation | `caption_minutes` | `{programme_id}/c/{offset_s}` | wall start, `wall_minute`, source collection, raw and normalised text, `is_canonical` (one record per channel and wall minute where adjacent programmes overlap) |
| Observation | `frames` | `{programme_id}/f/{offset_s}` | wall time, `wall_minute`, location in the source archive, resolution, `on_common_grid` (membership in a common sampling grid across spacing regimes), OCR status |
| Observation | `ocr_lines` | `{frame_id}#{k}` | text, confidence, bounding box in pixels and normalised to 0–1 (frames are 720×402 or 640×476), OCR engine and version |
| Unit | `units` | `{unit_type}:{hash}`, hashing unit type, unitisation version and sorted member IDs | unit type, modality (caption, frame or multimodal), `programme_id`(s), start and end (UTC), member observation IDs (may span modalities), text, context text, recurring-template cluster, unitisation version |
| Unit | `text_registry` | `text_key`, `context_key` | Equivalent text in an equivalent context is classified once; every occurrence in `units` points to it, so exposure counts keep all occurrences |
| Label | `annotations` | `unit_id`, task, annotator, version, `sample_id` | label values, confidence or uncertainty, split (calibration / gold / train / audit), annotator type (human / teacher), `run_id` for teacher annotations, **sampling stratum and inclusion probability** |
| Label | `predictions` | `unit_id`, task, model, run | per-label scores, threshold, codebook version |
| Support | `denominators` | channel, modality, day | captioned minutes, total frames, frames on the common grid, OCR-processed frames, programmes |
| Support | `runs` | `run_id` | code commit, configuration hash, input data version, model and codebook versions |

**Analysis units.** Each module may define its own unit type, provided it records its member observations. Proposed defaults:

- **Captions:** the caption minute, the native resolution. Neighbouring minutes in the same programme can be supplied as context, while the label belongs to the minute. Longer segments can be aggregated from minute labels; the reverse is not possible.
- **Frames:** a screen-text track, i.e. OCR text with the same content at a similar position in consecutive frames of a programme, with first and last appearance and number of frames. Other text in the same frames can be supplied as context.

**Sampling metadata.** Enriched samples (§4.2) can only support corpus-level prevalence estimates if each annotated unit records the sampling stratum and inclusion probability at the time of sampling. These fields are therefore required in `annotations`.

**Storage and access.** Original text, frames and annotations stay in shared team storage, not in the public repository. The repository holds the schema documentation, the scripts that build the tables, and a thin loading module (load units, join annotations and predictions, compute rates with the matching denominators). The existing caption corpus and the OCR pilot's frame and line outputs map onto `caption_minutes`, `frames` and `ocr_lines` directly; screen-text tracks extend the pilot's single-frame spatial chunks across frames.

## 4. Shared Measurement Methodology

We propose to choose the measurement route by the **rarity of the target**. Both routes share the codebook, human calibration and an independent human gold test set (§4.1–4.3).

- **Two-stage route, for rare targets.** When the research question concerns how prediction markets are covered *where they appear*, the target is a small fraction of the corpus: **high-recall screening → few-shot LLM/VLM classification of the screened candidates**. No student classifier is trained. The screening stage defines what the second stage can see, so its recall must be measured (§4.2, §4.6).
- **Three-stage route, for corpus-wide measurement.** When the question concerns the coverage as a whole, such as topics, framing or sources across all programmes, no screening step can narrow the corpus: **LLM annotation of a calibrated sample → trained student classifier → full-corpus inference**. Humans define what should be measured, a capable LLM expands the supervision, and a lightweight task-specific classifier makes repeated measurement over millions of observations practical.

The routing is a proposal for team discussion; how the screening stage is built remains open (§9).

```mermaid
flowchart TD
    A[Social science concept and research question] --> B[Codebook and analysis unit]
    B --> C[Sample discovery and selection]
    C --> D[Small-scale human calibration]
    D --> G[Independent human gold test set]
    D --> S1[High-recall screening]
    S1 --> S2[Few-shot LLM/VLM classification of candidates]
    D --> E[Medium-scale LLM annotation]
    E --> F[Student classifier training]
    F --> H[Evaluation and computational benchmarking]
    S2 --> H
    S1 -.->|screening recall| H
    G --> H
    H -->|three-stage| I[Full-corpus inference]
    H -->|two-stage| T[Classification of screened candidates]
    I --> J[Structured research variables]
    T --> J
    subgraph R2["Two-stage route: rare targets"]
        S1
        S2
        T
    end
    subgraph R3["Three-stage route: corpus-wide measurement"]
        E
        F
        I
    end
```

The gold test set is kept separate from calibration and training. The process is iterative during development, but final measurements should use a documented, fixed specification.

### 4.1 Concept Operationalization

Each research dimension starts with a social science concept and a research question, not a model. Define the observable variable, unit of analysis, labels, and annotation guidelines (codebook). Include relevant boundary cases and distinguish uncertainty or insufficient evidence from negative labels. Use multi-label classification where the measured properties can coexist.

### 4.2 Sample Discovery & Selection

Use inexpensive corpus statistics, seed matching, collocations, and other retrieval rules to discover likely positive examples and informative contexts. This is particularly important for rare phenomena such as prediction-market coverage: uniform random sampling alone would spend much of the annotation budget on negative examples.

Include hard negatives, random samples outside the retrieved candidates, and examples across time periods and programmes. Candidate discovery supports annotation rather than defining the final semantic measurement. A classifier should not simply reproduce the keyword rules that selected its training examples.

Use **template-aware sampling** to reduce redundant annotation of recurring advertisements, sponsor lines and repeated news packages, while preserving diverse contexts and rare classes. Near-duplicate clusters can guide calibration, LLM annotation and train/test grouping. Propagate labels only where the relevant content and context are equivalent; a shared bumper does not guarantee equivalent editorial content. Retain all actual occurrences for exposure and frequency estimates.

**Screening in the two-stage route** has a different role from sample discovery: it decides which units the classifier sees at all, so units it misses cannot be recovered later. It must favour recall over precision. For frames, the proposed screen is the union of a full-corpus OCR-based screen and the VLM screen (§8), which capture complementary evidence: exact on-screen wording on one side, logos and charts without legible text on the other. How captions are screened remains open. Its miss rate must be estimated from stratified random samples of the units it rejects; because positives are rare, these samples should over-sample plausible strata and record their inclusion probabilities (§3.3). The OCR pilot's rule-confirmed Kalshi frames provide a first reference for the frame screen.

The completed caption analysis and earlier OCR pilot provide an empirical starting point for sample discovery. Straightforward observable properties, such as literal brand-name occurrences, can also be measured directly using validated rules.

### 4.3 Small-scale Human Calibration

Develop an initial codebook from relevant literature and actual corpus examples. Each module owner annotates the calibration and gold sets of their own module, so that modules stay separable for workload distribution; members of modules sharing a dimension may share the codebook, not the annotation work. Use pilot LLM annotations and human review to identify where the codebook or annotation prompt needs improvement. With a single annotator per module, inter-annotator agreement is not available and should be reported as a limitation.

Once the standard is sufficiently clear, freeze the codebook for the experiment. Establish an independent human-annotated gold test set that is not used to refine the prompt, choose training examples, tune the classifier, or select its decision thresholds. The human effort is concentrated on defining and validating the measurement, rather than exhaustively labelling the corpus.

### 4.4 Medium-scale LLM Annotation

Use a capable LLM or VLM as a **teacher** to annotate a substantially larger sample according to the calibrated codebook. Models such as Qwen4-35B-A3B are candidates for this role. In the three-stage route the teacher's labels train the student, and a few-shot LLM/VLM serves as a baseline; in the two-stage route the few-shot LLM/VLM, applying the same codebook, is itself the second-stage classifier. Members use the compute resources available to them; the project does not prescribe a single model, API provider or hardware.

Annotation volume should depend on class prevalence, task difficulty, teacher quality, and the student's learning curve. Retain the annotation configuration and provenance, and use validated structured outputs rather than silently treating invalid responses as negative labels.

### 4.5 Student Classifier Training (Three-stage Route)

Train lightweight, task-specific classifiers using the LLM-labelled data and, where appropriate, human calibration examples. An encoder-only transformer with a classification head is a natural starting point for text tasks; the exact model and training strategy remain open to empirical comparison.

The student classifier learns the task-specific decisions represented in the supervision, rather than generating free-form answers for every observation. This makes it possible to run fixed-label classification efficiently and repeatedly without invoking a large generative model for every sample.

For corpus-wide measurement, this route offers:

- **Efficiency:** lower per-sample inference cost and no need for free-form generation or response parsing.
- **Scalability:** practical measurement across millions of observations and multiple research dimensions.
- **Consistency:** a fixed, versioned model and codebook for comparable measurements over time.
- **Reusability:** the ability to process new data and combine results without repeating expensive teacher inference.
- **Accessibility:** potentially less dependence on large GPUs and cluster availability.

Keyword-discovered candidate sets are not the measurement target. A module whose question is corpus-wide uses this route rather than restricting measurement to keyword candidates; a module whose question is conditional on prediction-market presence uses the two-stage route. Where the choice is unclear, it depends on the measurement target, quality, computational cost and reuse value, not on a fixed data-size threshold.

Different dimensions can use separate classifiers, while sharing training, evaluation, and inference utilities. We do not need to enforce a single model architecture or develop a complex framework. Simple rules or existing models remain appropriate when they already provide a sufficiently reliable measurement.

### 4.6 Evaluation & Computational Benchmarking

Evaluate both the teacher and student against independent human annotations. Report task-appropriate metrics, including per-class precision and recall, and examine errors across time periods, programmes, and modalities. Use grouped or deduplicated splits to limit leakage from repeated advertisements and news segments.

For rare phenomena, a high aggregate accuracy is not sufficient: even a small false-positive rate may overwhelm the true signal. Validation should cover cases outside the keyword-retrieved pool. Use representative or appropriately weighted validation samples when estimating corpus-level prevalence; enriched training samples alone cannot establish unbiased prevalence estimates.

Benchmark the student and few-shot LLM/VLM baseline on representative samples, including actual input lengths, preprocessing, output generation where relevant, and I/O. Compare measurement quality, throughput, and estimated full-corpus GPU-hours. For the three-stage route, the student approach should be confirmed empirically rather than assumed to outperform direct inference. For the two-stage route, report the screening stage's estimated recall alongside the classifier's precision and recall.

### 4.7 Production Inference and Outputs

Run the validated measurement, either the student classifier over the target corpus (three-stage) or the screening and few-shot classification over the screened candidates (two-stage), and save structured predictions linked to the unified data interface. Preserve the relevant model, codebook, and dataset versions. Outputs should support subsequent aggregation and joins across research dimensions without repeating inference.

A classifier may be reused on another dataset or modality after its suitability has been validated there. Full-corpus frequency estimates should use appropriate coverage denominators and retain known measurement limitations.

### 4.8 Visual and Multimodal Extensions

OCR-first processing covers textual information in frames, but not every visual phenomenon. A VLM may be useful for non-textual logos, visual prominence, chart presentation, and other genuinely visual properties. Qwen4 or another VLM can be investigated for these tasks if the research value, measurement quality, and measured inference throughput justify the cost. This is an optional extension, not a prerequisite for the core pipeline.

Frames can help identify advertising and other commercial content that captions do not mark. Two uses are distinguished:

- **Assisted annotation and validation:** consulting a limited number of corresponding frames when labelling or validating caption-based measurements. This does not tie a captions module to a frames module.
- **Joint multimodal measurement:** corpus-scale analysis that uses both modalities as input. In the module matrix (§6) it is optional and corresponds to selecting the captions and frames modules of the same channel and dimension together.

## 5. Candidate Research Dimensions

The following dimensions define a candidate research space, not a commitment to implement every classifier or analyse every dataset.

| Dimension | Social science foundation | Operational measurement | Research questions |
| --- | --- | --- | --- |
| **Prediction Market Coverage** | Media attention | Prediction-market relevance; named brands (multiple or unspecified); coverage of the industry itself versus use of market information in other stories. | Has prediction-market coverage increased? Is the change specific to Kalshi or shared by other platforms? |
| **Commercial Integration** | Media commercialization | Advertising versus editorial content; separate, potentially co-occurring indicators for brand mentions, sponsorship, commercial disclosure, branded segments and market-data citations. | How does Kalshi enter CNN's coverage? Does exposure come mainly from advertising or from integration into editorial reporting? |
| **Topic Coverage** | Agenda-setting / media agenda | Topics and issue categories in editorial coverage, both overall and within prediction-market-related content. | Which topics receive more or less coverage over time? In which topics are prediction markets most frequently used? |
| **Predictive Framing** | Framing theory; horse-race framing | Observable emphasis on future outcomes, quantitative uncertainty, winners and losers, and substantive policy or event consequences. | Has news coverage become more prediction-oriented? Does this differ by topic or by the information source being cited? |
| **Source Attribution** | News sourcing / epistemic authority | Sources explicitly cited or used as evidence, such as prediction markets, polls, experts, and official information; potentially multiple sources per segment. | Are prediction markets becoming a more common source of information? Are they used alongside or instead of traditional sources? |

**Commercial Integration is a priority shared measurement.** Its content-type and sponsorship/disclosure variables help distinguish commercial exposure from editorial reporting in Market Coverage, Topic Coverage, Predictive Framing and Source Attribution. Agree on these shared definitions early so other modules can reuse the resulting variables rather than develop incompatible filters.

Proposed minimal shared definition:

- **Content type**, one of: *advertisement* (paid content of an external brand, in the brand's own voice, e.g. calls to action such as "trade on anything" or disclaimers such as "terms apply"); *network promo* (the network promoting its own programmes or partners); *editorial* (the network's own programme content).
- **Sponsorship / partner-data flag**, which can co-occur with any content type: sponsored segments ("the odds, brought to you by Kalshi"), partnership disclosures, and partner data shown in coverage ("SOURCE: KALSHI").
- **Recurrence is the main evidence, not the definition.** Advertisements recur, and near-duplicate clustering (§4.2) finds them cheaply: each recurring cluster is judged once, brand voice or network voice, and the judgement applies to its members where content and context are equivalent. Recurring text is not always advertising: sponsor bumpers, disclosure lines, recurring news graphics such as "THE ODDS · KALSHI PREDICTION TRACKER", promos and re-aired packages recur too. Advertising does not always recur detectably: transcription variants, short campaigns, the missing commercial-break captions (§3.1) and the 30-second frame grid break clusters. Units outside clusters are judged individually.

Each dimension should develop its own literature-grounded operational definitions and codebook. For example, predictive framing need not use a general-purpose media frame taxonomy; it can focus on the specific framing properties relevant to this project. Quantitative language by itself does not establish that a prediction market is the source.

Some research claims require information beyond the broadcast corpora. Determining whether events with prediction markets receive more coverage requires historical market data and a defined comparison set of events. Establishing causal effects or concluding that observed differences constitute media bias would require additional identification assumptions or an explicit comparison standard. These are not implied by the proposed classifiers.

## 6. Research Modules & Workload Distribution

**Research Dimension × Dataset = Research Module**

The matrix below lists candidate modules. Each cell is one research dimension measured on one channel in one modality, which keeps candidate modules at a comparable scale. Cells are candidates, not assigned or mandatory tasks; module selection and owners are decided by the team.

| Dataset (channel × modality) | Prediction Market Coverage | Commercial Integration | Topic Coverage | Predictive Framing | Source Attribution |
| --- | --- | --- | --- | --- | --- |
| CNN captions | TBD | TBD | TBD | TBD | TBD |
| CNN frames | TBD | TBD | TBD | TBD | TBD |
| Fox News captions | TBD | TBD | TBD | TBD | TBD |
| Fox News frames | TBD | TBD | TBD | TBD | TBD |
| MSNBC captions | TBD | TBD | TBD | TBD | TBD |
| MSNBC frames | TBD | TBD | TBD | TBD | TBD |
| CNBC captions | TBD | TBD | TBD | TBD | TBD |
| CNBC frames | TBD | TBD | TBD | TBD | TBD |

**Multimodal (optional)** is not a separate row. It is a joint selection: the captions and frames modules of the same channel and dimension are selected together and analysed with both modalities as joint input (§4.8). Cross-network and cross-modal comparisons (§7) likewise combine existing cells rather than forming new ones.

Each selected module is an end-to-end research contribution. Its owner is responsible for the research question and relevant literature, operational definitions, human annotation and calibration, measurement implementation and validation using the shared pipeline, corpus analysis, interpretation, and the corresponding report section.

Workload can be adjusted for the 6 CP and 9 CP requirements through the number of selected modules and the depth of analysis. Module counts are not a mechanical measure of effort: different concepts have different annotation and validation costs, and cross-dataset reuse may reduce the incremental work. Shared infrastructure contributions should also be recognized.

The main recurring research effort is concept definition, annotation and validation, analysis of results, and report writing. Shared software and data interfaces reduce repetitive engineering. Members can coordinate on a common codebook where the same dimension is measured across multiple datasets, so that the first module of a dimension does not carry the whole definitional effort. Modules may reuse validated measurements from other modules but should remain as independent as possible; reuse does not change their end-to-end ownership.

## 7. Integration of Research Findings

Compatible outputs make it possible to combine variables from independently developed research modules:

- **Topic × Market Coverage:** which issues are associated with prediction-market use?
- **Topic × Framing:** which areas of coverage become more prediction-oriented?
- **Source × Framing:** is the use of market data associated with different ways of presenting events?
- **Brand × Commercial Integration:** how do different platforms obtain exposure in advertising and editorial content?
- **Captions × Frames:** how does spoken coverage differ from on-screen presentation?
- **CNN × other networks:** which changes are specific to CNN, and which are shared across networks?

Temporal comparison is shared across modules, not a separate classification task. Use 2 December 2025, the announcement date, as the common before/after reference for all modules, not as an assumed onset of commercial exposure or an exogenous intervention. Earlier advertising and sponsored content, and the actual timing of changes, are read from monthly trajectories. Distinguish advertising, sponsorship, editorial coverage and broader industry changes. Comparisons should account for corpus coverage, programme composition, measurement error, sparse pre-period observations, and relevant temporal patterns. Cross-modal analyses should use aligned observations and appropriate modality-specific denominators rather than counting the same broadcast twice. Cross-network comparisons should use each channel's own coverage denominators.

## 8. Next Steps

| Task | Expected outcome |
| --- | --- |
| Review completed caption exploration and available frame analyses | Use the empirical findings to refine measurement priorities and identify informative samples; complete any remaining frame exploration as needed. |
| Unified data interface | Review the proposal in §3.3; adopt or revise it before building shared tables. |
| Screening | Combine full-corpus OCR screening with the preliminary VLM frame screen (Aatman; Qwen3.6-35B-A3B, about 4.1 million CNN frames); compare both against the OCR pilot's rule-confirmed Kalshi frames and estimate the combined screen's recall; design caption screening. |
| Classifier implementation exploration | Identify and prototype practical few-shot classification, student classifier and teacher annotation approaches. |
| Inference benchmarking and cost estimation | Measure actual OCR, LLM/VLM, and student classifier throughput on representative samples; estimate full-corpus costs and compute requirements. |
| Research module selection | Agree on the research dimensions, datasets (including other networks and the multimodal scope), owners, and workload distribution. |

The implementation exploration and computational benchmarking can be distributed as separate next-stage tasks. Their results will inform the final technical choices before large-scale annotation or inference begins.

## 9. Open Decisions

- Finalize the unified data interface and common analysis units.
- Agree on routing by target rarity (§4): two-stage for questions conditional on prediction-market presence, three-stage for corpus-wide questions.
- Design caption screening, and validate the recall of the combined frame screen.
- Select practical teacher, few-shot and student implementations based on quality and measured cost.
- Decide whether optional visual analyses and the multimodal scope are worthwhile.
- Select research modules, including which dimensions use cross-network comparison, and agree on responsibilities appropriate to each member's course workload, including shared commercial/editorial measurement and any cross-module dependencies.
- Revise the original proposal and methodology with the team and Lea. In particular, the student classifier training proposed for corpus-wide measurement differs from the original no-training/fine-tuning plan.

