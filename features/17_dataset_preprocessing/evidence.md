# 17_dataset_preprocessing — evidence

What the design in `plan.md` rests on. Nothing here is a plan item.

- **Sections 1 to 4** are the survey of the research on preprocessing for machine translation, with
  Japanese→Chinese first: the main findings, what was already done to our corpora, each of our steps
  (what papers do, why, the trade-offs), and candidate new steps.
- **A1 to A6** are the supporting material: notes on system papers, quotations, measurements on our
  data and on the WMT25 data, the text-dedup assessment, and the references.
- **How it was read**: every paper cited by a key was downloaded and read as PDF text, in full or in
  the sections named in A6, not from search summaries. The papers in A1 and [JPC24] and the WMT25
  system papers were read by Claude directly; the others by three research subagents, whose
  quotations and key numbers Claude spot-checked against the extracted text. Page numbers are the
  printed ones.

## 1. Main findings

1. **Rules first, models second.** Quality-estimation and embedding models keep wrong-language pairs
   and untranslated copies ([Peter23], [Zouhar24], [Herold22]), and copies are the most damaging noise
   ([KK18]). Running our CPU rule steps before the model steps is the right order.
2. **Our largest corpora are already filtered** by the kind of model we planned to run again: CCMatrix
   by LASER margin and two language identifiers, JParaCrawl Chinese by Bicleaner and LaBSE (section 2).
3. **Per row, JParaCrawl Chinese is the strongest ja-zh source**: its 4.6M pairs train as good a model
   as CCMatrix's 12.4M, and titles plus WikiMatrix plus subtitles are far weaker ([JPC24]).
4. **Quality filtering clearly helps NMT trained from scratch** ([Peter23]: top 50 % by CometKiwi, +1.4
   to +2.8 COMET). **For LLM fine-tuning the evidence is thin or negative**: no clear gain ([UvA24]),
   "not very helpful" ([CommandA25]), and filtered web data scored below no fine-tuning at all
   ([ALMA24]; [NTTSU25] for ja-zh).
5. **LLM fine-tuning mostly uses little data**: 10K to 100K pairs was the peak in [ALMA24]; recent systems use
   60k to 126k examples ([Google25], [DLUT25], [CommandA25]). One top system used 10M per direction
   ([Marco25]). Our 1M default is a guess between them, so subsets should be built at several sizes.
6. **The quality models are weak and untrained on ja-zh.** On WMT24 ja→zh, the best separates segments
   only slightly better than a baseline that never sees the source, and xCOMET-QE ranks below
   CometKiwi-22 ([WMT24Metrics]). The ladder's upper rungs are not supported for this pair.
7. **Quality models score longer segments lower** ([Length26]), while the test set is paragraphs and one team
   found sentence-level data no help ([CommandA25]). Top-N selection needs a length check.
8. **Embedding similarity**: a margin beats plain cosine in mining ([Margin19]); LASER cannot see copies
   or wrong language ([Herold22]) and already selected half our data. The ja-zh papers filter with
   LaBSE cosine instead.
9. **De-duplication beyond exact pairs has support**: ignoring punctuation and digits ([BF20], [NLLB22],
   [FE25]) and removing one-sided repeats ([FE25], [ST23], [UvA24]). Exact de-duplication itself is
   never ablated.
10. **Chinese script**: five papers convert Traditional to Simplified, none excludes it; language
    identifiers cannot tell Traditional Chinese from Cantonese ([OpenLID23]), which supports counting
    characters as we do.
11. **Limits of all of this**: nothing above was measured on ja-zh filtering, and almost nothing on LLM
    fine-tuning. The reports from our own data, and a training run per subset, are the real test.

## 2. What was already done to our corpora

Our steps repeat some filtering that the corpus builders already applied. What the papers say:

| Corpus (share of our rows) | How it was made and filtered | Known quality | Source |
|---|---|---|---|
| CCMatrix (45 %) | LASER embeddings, ratio margin over 16 neighbours, kept at margin ≥ 1.06. Before mining: two language identifiers (fastText and LangID) had to agree with confidence, sentences over 500 characters were excluded, sentences de-duplicated. | The authors' own MT systems used margin ≥ 1.07 "and some additional filtering". Not in the audit below. | [CCMatrix21] |
| JParaCrawl Chinese v2.0 (17 %; our `KECL-paracrawl-2wmt24`, by name and size) | Bilingual websites found by crowd workers, crawled with the ParaCrawl pipeline; page-level language id (CLD2); dictionary-based alignment; a ja-zh Bicleaner model, kept at ≥ 0.5; then LaBSE cosine ≥ 0.7. | An NMT model trained on its 4.6M pairs matches one trained on CCMatrix's 12.4M (ja→zh BLEU 31.5 against 28.5, COMET 0.836 against 0.833, six test sets). Sites are Japanese sites translated into Chinese. | [JPC24] |
| MultiCCAligned (16 %) | CCAligned pairs web documents by URL with fastText language id, then aligns sentences inside each document pair with LASER margin. The paper mines pairs with English only, so the ja-zh set is presumably pivoted; how was not found. | Audit of 100-sentence samples: CCAligned en-zh_CN 57 % correct, 31 % misaligned, 10 % not language; en-ja 57 % correct. Over all audited languages 54 % correct weighted by size, 29 % weighted equally. | [CCAligned20], [Audit22] |
| WikiMatrix (5 %) | LASER ratio margin over 4 neighbours after de-duplication and fastText language id. Released down to margin 1.02; the authors recommend 1.04. | "we do not expect that many sentence pairs with a margin as low as 1.02 are good translations". Audit: 51 % of sampled pairs correct weighted by size, 24 % with every language weighted equally (pairs with English). Which cut our copy uses was not verified. | [WikiMatrix21], [Audit22] |
| WikiTitles, WikiMatrix and OpenSubtitles together (16 %) | (as released) | An NMT model trained on these three alone scores ja→zh BLEU 15.1, COMET 0.751: far below either corpus above. | [JPC24] |

- **Trade-off this exposes**: the two largest sources arrive pre-filtered by the kind of model we planned to
  apply again (LASER for CCMatrix, LaBSE for JParaCrawl Chinese), so those scores are partly selected
  already and will look better there than on corpora that were not.
- The audit numbers are for pairs with English and samples of 100; they show the order of magnitude of
  the noise, not a ja-zh measurement.

## 3. Step by step: what papers do, why, and the trade-offs

No paper measures any of these filters on Japanese–Chinese, and almost all measure NMT trained from
scratch, not LLM fine-tuning. Thresholds below are other people's settings on other pairs: starting
points for reading our reports, not values to copy.

### 3.1 `length_statistics` (lengths, ratio, identical sides, junk)

| What papers do | Why | Trade-off |
|---|---|---|
| **Remove identical and near-identical sides**: identical ([TeamJ24]); over 75 % identical words ([UvA24]); at least 60 % token overlap ([Chaudhary19], [WMT20Filt] baseline, [ST23]) | Untranslated copies are the most damaging noise: adding copies equal to 5 % of the data cut NMT BLEU from 27.2 to 17.6, and 20 % made 60 % of outputs copies ([KK18]). Quality and embedding models do not catch them (3.4, 3.5) | Identical pairs "may have value, such as the list of country names" ([KK18]). Japanese and Chinese share Han characters, so an overlap threshold from other pairs is untested here |
| **Maximum length**: 100 words ([OF20]); 200 words ([BAI22]); 256 tokens ([UvA24]); 150 tokens ([Yishu23], [LanBridge22]); 120 tokens ([HWTSC21]); 500 characters before mining ([CCMatrix21]) | Very long segments are often several sentences glued together or misaligned | Removing long sentences had a "negligible" effect ([FE25]). The test set is paragraphs (3.6), so long pairs are the scarce, useful ones |
| **Minimum length**: 5 tokens ([Yishu23], [LanBridge22]; best of 3, 4, 5 in [FE25]); 3 tokens on both sides ([ST23]); 2 words ([BAI22]); 15 characters, for back-translations only ([NLLB22]) | Short pairs are "often badly aligned" ([BF20]) and language id and embeddings are unreliable on them (3.3, 3.5) | Short pairs are not harmful in themselves: segments of up to 5 tokens changed BLEU by +0.4 to +0.8 ([KK18]). Such rules are "too severe" for clean corpora ([BF20]); 46.8 % of pairs removed by three rules of this kind were correct ([ST23]) |
| **Length ratio**: below 3 ([OF20], [UvA24], [Yishu23], [LanBridge22], [HWTSC21]); 0.4 to 2.5 ([BAI22]); 9.0 with a per-language correction ([NLLB22]); unstated in [TeamJ24], [Marco25] | Catches partial translations and misalignment | "the least impactful single heuristic" ([FE25]). On data already filtered by a classifier, length, ratio and similar rules removed only 0.4 % ([OF20]) |
| **Junk rules**: over 50 % non-alphabetic characters ([BAI22]); under 70 % alphabetic ([ST23]); a high share of non-alphabetic characters ([Marco25]); mismatched numbers ([WMT18Filt], [OF20]); unequal brackets or digits, repeated characters ([TeamJ24], [Yishu23], [LanBridge22]) | 10 % of the audited CCAligned en-zh sample was not language at all ([Audit22]). In a classifier over filter scores, language id and matching numerals had "by far the highest weights" ([OF20]) | Thresholds were set for Latin scripts; kanji numerals and full-width digits would need handling. No paper isolates these rules' effect |

- **Selection**: the step stores lengths in characters, the ratio, identical sides and empty sides, and
  filters only empty and identical sides by default; length and ratio limits are set from the report.
  The evidence supports that order of priority: copies matter most, the ratio least.
- **Also in the plan**: junk-rule columns (N2), without a default filter.
- **Options**: a near-copy overlap column (candidate N6).

### 3.2 `deduplicate`

| What papers do | Why | Trade-off |
|---|---|---|
| **Exact pair de-duplication**: [TeamJ24] (`sort`), [UvA24], [Salamandra25], [NLLB22]; sentence-level before mining in [CCMatrix21], [WikiMatrix21] | "duplicates and near duplicates are poor content to be given to learning systems" ([BF20]) | Its effect is never isolated: the WMT filtering tasks released data already de-duplicated, and switching it off changed nothing on an already-filtered 10M set (BLEU 25.76 against 25.69; [PC26], Catalan→Japanese) |
| **Looser matching**: ignore casing, accents, diacritics and digits, keep the best-scored copy ([BF20]); strip punctuation and replace digits ([NLLB22]); ignore punctuation and numbers ([FE25]) | Web text repeats templates: 9.3 % of raw ParaCrawl pairs "are identical or just differ in numbers and punctuation" ([BF20]). Matching without punctuation and numbers beat exact matching in 89 % of experiments ([FE25]) | Merges rows that are not copies of each other (our loose level's largest group has 47,781 rows). How much it removes depends on the corpus: 24.5 % of OpenSubtitles, 0.7 % of WikiMatrix ([BF20]) |
| **One-sided de-duplication**: remove one-to-many and many-to-one pairs ([UvA24]); target-side for mined data ([NLLB22]); keep the best-scored pair per repeated side ([ST23]) | Against a baseline, removing repeats on both sides won in 94 % of experiments, target-only 89 %, source-only 83 % ([FE25]). After it, BLEU rose 19.1 → 20.0 and 30.4 → 31.9 while the data shrank from 4.67M to 2.08M ([ST23]). Many targets for one source, or one target for many, blur the mapping ("target-side collapse", [Salamandra25], in a multilingual setting) | Removes genuine alternative translations and about a fifth of our rows (measured in the plan). Both ablations are low-resource pairs and NMT |
| **Rank before cutting**: the top-scored pairs "can contain very repetitive sentences", so a repetition penalty is applied before taking the top N ([BAI22]) | A score alone concentrates near-identical rows | One more pass |
| **Near-duplicate hashing (MinHash)**: on monolingual documents only ([TeamJ24], [IOL24]) | Repeated documents in crawled text | Not used on sentence pairs by any paper read; see A5 |
| **Machine-translated or many-language content**: sentences found in 8 or more languages score 6.2 quality points below those in 2 ([Thompson24]) | Much multi-way parallel web text is machine translated | Detecting it needs the other language pairs; no training experiment |

- **Selection**: exact pair matching stays the default, and the `loose` and one-sided modes stay
  options, which is now better grounded than when they were added: three papers use a loose match and
  two ablations favour one-sided removal. Their cost on our data is known (9.5 % and about 20 %).
  De-duplication already runs before any sorting, which is what [BAI22] asks for.
- **Option**: none new. The plan now suggests comparing a `loose` and a one-sided variant in the first
  subsets.

### 3.3 `language_id` and the Chinese script

| What papers do | Why | Trade-off |
|---|---|---|
| fastText language id on both sides: [TeamJ24], [UvA24], [HWTSC21], [IOL24], [CommandA25]; a tool not named in [Marco25]; CLD3 in [NTTSU24]; Lingua in [Salamandra25]; two identifiers that must agree in [CCMatrix21] | Wrong-language text makes a model produce the wrong language ([UvA24] citing Kreutzer et al.); it is what embedding and quality models miss (3.4, 3.5) | On the noisiest CCAligned languages, filtering both sides by language id raised median precision from 13.8 % to 43.9 % but "this comes at a steep cost of 77.5% loss in recall" ([Audit22]): a hard filter can discard most of the good rows |
| A confidence threshold: 0.8 in [LanBridge22]; 0.5 by default and 0.9 for high-resource languages in [NLLB22]; "say, 70%" in [GlotLID23] | Fewer false positives | Recall drops as the threshold rises ([GlotLID23]); "predictions tend to be more robust for long sentences" ([NLLB22]), and 11 % of our rows are titles |
| A script or character rule next to the model: kana check in [TeamJ24] and [NTTSU24]; at least 50 % of characters in the expected script in [NLLB22]; non-native characters at most 0.4 in [LanBridge22], [Yishu23]; Unicode-range filters for the Serbian scripts in [Google25] | Identifiers are biased between close languages and scripts ([WMT25F] on Serbian); n-gram identifiers over-trigger on repeated or spaced-out characters ([Caswell20]) | Valid Japanese titles in Han characters only fail a kana rule: 9.1 % of our source rows, 42 to 46 % of the title corpora (section 5) |
| Convert Traditional Chinese to Simplified: [TeamJ24] (OpenCC), [Salamandra25] (Hanzi Identifier, then OpenCC, on the WMT25 data), [HWTSC21], [LanBridge22], [Yishu23] | The task's target is Simplified; converting keeps the pairs ("to augment the bitext data", [TeamJ24]) | Rewrites text. No paper measures the effect, and none excludes the rows instead |

- **Japanese against Simplified Chinese is the easy case for the model on full sentences**: FLORES F1 is
  1.000 for Japanese and 0.989 for Simplified Chinese with OpenLID. **Traditional Chinese and Cantonese
  are not**: 0.661 and 0.006, and native speakers "were unable to distinguish with high confidence
  between Yue and Chinese (Traditional)" ([OpenLID23]). That is the published basis for not trusting a
  model label for the script and counting characters instead.
- **Selection** (unchanged): GlotLID with its full label set, kana and Han counts, the default filter
  (Japanese source, Mandarin target, no kana in the target), the script decided by character counts,
  and `include_traditional` as a filter setting. Converting stays in "Left for later" in the plan.
- **Options not taken**: a second identifier that must agree ([CCMatrix21]); a probability threshold; an
  expected-script share. All can be added without recomputing.

### 3.4 `comet_quality` (CometKiwi, xCOMET)

| What papers do | Why | Trade-off |
|---|---|---|
| Keep the top 50 % by CometKiwi on data that is already rule-cleaned, for NMT trained from scratch ([Peter23]) | Better data beats more data: COMET-22 en→ja 82.3 → 83.7, ja→en 75.9 → 78.0, en→zh 79.7 → 82.5; a random 50 % hurts | No gain on a technical-domain test; Bible-style text is discarded; English-centred pairs only |
| A fixed threshold: CometKiwi-22 ≥ 65 for ja-zh ([UvA24]); ≥ 0.75 with Bicleaner 0.5 for pre-training text, and an xCOMET ensemble ≥ 0.85 for fine-tuning records ([Tower24]); a band of 0.5 to 0.88 ([NTTSU25]); CometKiwi-XXL with no threshold given ([Marco25]); `wmt23-cometkiwi-da-xl` ([DLUT25]) | Remove misaligned and poor translations left after the rules | None of these thresholds is ablated. Scores are not comparable across language pairs ([Zouhar24]), so a threshold from another pair does not transfer |
| Remove the bottom 25 % per corpus by a document-level average ([CommandA25]) | A relative cut needs no calibration | The authors found quality filtering "not very helpful" for an already strong LLM |

What the quality models cannot do, which decides where they sit in the pipeline:

- **They keep wrong-language and untranslated pairs.** A QE filter kept 43.8 % of wrong-language and
  47.6 to 63.8 % of untranslated synthetic noise where Bicleaner kept 0 % ([Peter23], Table 5).
  CometKiwi "does not have a mechanism to read a reference (language) making it inherently incapable
  of distinguishing output languages", and an empty target scores 0.32 to 0.54 ([Zouhar24]). So the
  rule steps must run first; this is why the CPU steps run before the model steps.
- **They were not trained on ja-zh.** Every CometKiwi-22 fine-tuning pair includes English, and its
  weakest pair was en-ja ([Kiwi22]). For the WMT24 metrics task "ja→zh [is a] new language pair, and no
  fine-tuning data exists" ([WMT24Metrics]).
- **On ja-zh they separate good from bad segments only slightly.** Segment-level accuracy on the WMT24
  ja→zh MQM data ([WMT24Metrics], Table 13): MetricX-24-Hybrid-QE 0.530, MetricX-24-QE 0.522,
  CometKiwi-XXL 0.494, CometKiwi-22 0.490, a baseline that sees only the translation 0.481,
  xCOMET-QE 0.463, BLEU 0.435. Those are MT outputs, not mined pairs, where errors are grosser.
- **Bigger is not clearly better.** On ja-zh xCOMET-QE is below CometKiwi-22 and CometKiwi-XXL is level
  with it (above). Across pairs, CometKiwi-XL barely improves on the 2022 model (average Spearman
  0.664 against 0.661) and XXL reaches 0.685 ([Kiwi23]). xCOMET's advantage is hallucination detection
  (AUROC 0.885 to 0.902 against 0.839 for CometKiwi-XXL, de-en; [xCOMET24]).
- **They penalise length.** Joining one to five error-free segments lowers CometKiwi by 1.5 to 5.6
  points and MetricX-24-QE by 4.0 to 8.0 ([Length26]). Between two equally good translations of one
  source the preference is mixed: CometKiwi picks the shorter 60.4 % of the time into English but
  50.4 % out of English, and xCOMET-XL picks the longer for en→ja (42.4 %); 50 % is unbiased. Measured
  on 200 to 500 token inputs with English on one side, not on single sentences or ja-zh. Input is cut
  at 512 tokens.
- **No released model corrects for it.** [Length26] retrain MetricX-QE to predict errors per unit of
  length, which flattens the penalty and stays within 1.5 points on the standard metric evaluation,
  but only as a diagnostic; the part read names no released checkpoint. The correction available to us
  is in selection: rank within length bands (3.6). The plan's quality-step reports show the score by
  length band, so the size of the effect on our rows is measured before any cut.
- **Practical**: half precision gives the same scores to three significant figures and is about 30 %
  faster; scores change between `unbabel-comet` versions ([Zouhar24]).

- **Selection**: CometKiwi-22 stays the first pass on everything that survives the CPU steps, used for relative
  cuts on our own distribution, never with a threshold copied from another pair. The larger models
  stay available (the request names xCOMET), but the published ja-zh evidence does not support them as
  a better ranking; the plan records that as a risk, with a cheap check on the public WMT24
  ja→zh annotations before GPU time is spent on the larger models. Half precision becomes the default.

### 3.5 `laser_similarity`

| What papers do | Why | Trade-off |
|---|---|---|
| Score a pair by a **margin**: its cosine relative to the average cosine of each side's nearest neighbours ([Margin19]; used to build [WikiMatrix21], [CCMatrix21]; for filtering in [Chaudhary19]) | Plain cosine "suffers from the scale of cosine similarity not being globally consistent across different sentences". In mining, F1 on en-de is 77.0 to 82.8 with cosine against 94.8 with the ratio margin | Needs neighbours from the whole corpus, or from chunks (ParaCrawl margins were computed "in batches of 5 million sentences"). The measured gap is for mining, not for scoring fixed pairs |
| Filter existing pairs by **LaBSE cosine**: below 0.5 dropped, 0.7 for synthetic data ([TeamJ24]); 0.4 to 0.9 kept ([NTTSU24]); ≥ 0.7 ([JPC24], [HWTSC21]); used in [Salamandra25]; ≥ 0.6 chosen "by manually inspecting sampled data" ([LaBSE22]) | A plain cosine from this encoder is usable without neighbours, and it is the encoder the ja-zh papers use | Pairs above the threshold "may still be noisy" ([LaBSE22]). Only [NTTSU24] sets an upper limit, and gives no reason. No paper compares LASER and LaBSE as filters |
| Add rules around the embedding score: wrong language and at least 60 % token overlap between the sides set to the lowest score ([Chaudhary19]) | "The standalone LASER system fails to detect any noise stemming from incorrect languages" ([Herold22]) | LASER margin flags only 14 to 15 % of untranslated copies and 59 % of very short segments, where language id alone flags 97 % of copies ([Herold22], synthetic noise, de-en) |

- **Circularity**: CCMatrix and WikiMatrix (half our rows) were selected by LASER margin in the first
  place, so a LASER score on them is not independent evidence. No paper measuring this was found; it
  follows from how the corpora were built (section 2).
- **Selection**: LASER cosine stays one more column, as planned, and is not a condition for running any
  other step. Its known weaknesses (not a margin, blind to copies and wrong language, circular on half the
  data) are the reason.
- **Also in the plan**: a `labse_similarity` step (N1). Three ja-zh system papers ([TeamJ24],
  [NTTSU24], [Salamandra25]) and the builders of JParaCrawl Chinese filter with it, it has published
  thresholds for plain cosine, and it is a different encoder from the one that mined CCMatrix and
  WikiMatrix. It is partly circular on JParaCrawl Chinese instead, which was already cut at 0.7.

### 3.6 Subsets: how much data, and which rows

| What papers do | Why | Trade-off |
|---|---|---|
| Fine-tune LLMs on **little, high-quality data**: 58K human-written pairs in all ([ALMA24]); 100k pairs ([DLUT25]); 126,000 documents ([CommandA25]); 60k sources per pair ([Google25]); 53k to 300k ([UvA24]) | "LLaMA-2-7B peaks with 10K and 100K training data before experiencing a decline" ([ALMA24], en→ru). At 10K pairs per direction, en→xx COMET was 84.73 with no parallel data, 83.15 with random web data, 83.98 with filtered web data and 86.49 with human-written data ([ALMA24], Table 3) | Web-mined data, even filtered, scored below no fine-tuning at all in that study. [NTTSU25] saw the same for ja-zh with Qwen3-14B (xCOMET 70.20 after fine-tuning against 73.55 before) |
| Fine-tune on **a lot of cleaned data**: 10M pairs per direction, 13 directions, then 800,000 re-translated pairs per direction ([Marco25], Qwen3-14B) | Scale and coverage; the discarded data "often contains valuable lexical and syntactic diversity", so its sources are kept and the targets regenerated by a stronger model | No ablation against the base model or against less data. Ranked first to third in 12 constrained directions by human evaluation |
| Select by **difficulty or by what the model gets wrong**, not by quality alone: drop the easiest 25 % by a source-difficulty score, then keep only documents where the human translation beats the model's own ([CommandA25]) | On a random 100k documents "only 8.2% documents had human translations whose quality was deemed higher than translations from Command A"; among the 100,000 most difficult, 20.1 % | The difficulty score also ranks broken text as difficult, so it only works on data that is already clean |
| Prefer **document-level or long-context data** ([CommandA25]) | "Early ablations revealed that sentence-level parallel data was not helpful to further improve the MT capabilities over the parent model" | Long parallel documents are scarce; ours are sentence pairs |
| Replace or add **synthetic targets** from a stronger model ([Marco25], [Google25], [UvA25]) | Cleaner targets than web-mined ones | Out of scope here: it rewrites the target side |

- **The test set is paragraphs, not sentences.** WMT25 ja→zh has 106 documents (59 speech, 32 news, 13
  social, 2 literary); a source document has a median of 376 characters and a paragraph a median of 37
  (A4). Quality models score longer segments lower (3.4), so a top-N cut pulls the subset away from
  the test set's lengths.
- **Selection**: subsets stay as designed (row lists, one sort column, a pool, top or random), and the
  plan now says to build them at several sizes (10k, 100k, 1M) and to include a no-fine-tuning control
  in the first training comparison, because the published evidence is that more mined data can hurt.
  Sampling randomly from a pool, the default in the example recipe, is the hedge against the
  length penalty; the subset report shows the length distribution against the test set's.
- **Options**: ranking within length bands (the only correction for the length penalty available
  without a new model, 3.4); a difficulty score (candidate N7); keeping only rows where the reference
  beats the base model's own translation (candidate N8).

## 4. Candidate new steps

"Add" means the evidence is strong and the cost low. The developer took all four of those into the
plan (N1 to N4); the others are not in the build.

| # | Candidate | Who does it, and why | Cost and risk | Recommendation |
|---|---|---|---|---|
| N1 | **`labse_similarity`**: LaBSE cosine per pair | [TeamJ24], [NTTSU24], [Salamandra25], [JPC24], [HWTSC21]. Plain cosine has published thresholds (0.5 to 0.7), and the encoder is not the one that mined half our data (3.5) | One more environment and one more GPU pass. Partly circular on JParaCrawl Chinese, already cut at 0.7 | **In the plan** (section 4), next to LASER |
| N2 | **Junk-rule columns**: share of characters that are not letters, mismatched numbers, repeated characters, unequal brackets | [BAI22], [ST23], [Marco25], [TeamJ24], [Yishu23], [LanBridge22], [OF20]. Non-language text was 10 % of an audited CCAligned sample, and numeral matching was one of the two strongest signals in [OF20] (3.1) | CPU only. Thresholds come from Latin-script data; numbers need kanji and full-width handling | **In the plan** (section 4) as columns of `length_statistics`, no default filter |
| N3 | **Check the quality models on ja→zh before trusting the ladder**: score the public WMT24 ja→zh human annotations with each model | [WMT24Metrics] did this for some models: xCOMET-QE came out below CometKiwi-22. The XL models were not tested alone (3.4) | A few GPU minutes on 8,400 translations (560 source segments, 14 systems and the reference; counted in the public file). Tells us about MT output, not mined pairs | **In the plan** (section 9), before the larger models |
| N4 | **A flag for pairs longer than the quality model's input** (512 tokens) | The limit is in the COMET code: target and source are joined into one input and cut at 512 tokens, so the end of the source is lost (3.4) | Two columns in `comet_quality` | **In the plan** (section 4) |
| N5 | **`metricx_quality`**: MetricX-24-QE | Best learned metric on ja→zh segments, and trained on synthetic under-translation and duplication ([WMT24Metrics], [MetricX24]); used for selection by [Google25] | A larger model (mT5-XL or XXL) and its own environment; also penalises length ([Length26]) | Later: decide from N3 |
| N6 | **Near-copy overlap column**: share of one side's characters found in the other | [Chaudhary19], [ST23], [WMT20Filt], [UvA24]; copies are the worst noise ([KK18]) | Cheap. Legitimate shared Han characters make the threshold uncertain for this pair | Later: identical sides and the kana rule already catch most copies |
| N7 | **Source difficulty score** (Sentinel-25-src), dropping the easiest rows | [CommandA25]: quality filtering alone was "not very helpful" for a strong model; difficulty filtering raised the share of documents worth learning from 8.2 % to 20.1 % | Another model. Ranks broken text as difficult, so only after cleaning | Later, on shortlists |
| N8 | **Keep only rows where the reference beats the base model's own translation** | [CommandA25] | Translating every candidate with the base model, then scoring both | Later, on shortlists |
| N9 | **Read 100 pairs per corpus by hand** | [Audit22]: "a quick scan of 100 sentences can be sufficient" to see what a corpus is | Needs a reader of both languages; no code (the step reports already write sample rows) | **Do** when the first reports exist |
| N10 | **A second language identifier that must agree** | [CCMatrix21] | Another model pass; loses recall on short text | Later |
| N11 | **Bicleaner or Bicleaner AI** | [JPC24], [Tower24]; 0 % of wrong-language and untranslated noise kept in [Peter23] | Needs a ja-zh model; [JPC24] trained its own on in-house data. No public ja-zh model was found | No |
| N12 | **Regenerate targets with a stronger model** | [Marco25], [Google25], [UvA25] | Rewrites the target side; a different project | No (out of scope) |
| N13 | **Word-alignment scores or language-model perplexity** | [Yishu23], [LanBridge22], [HWTSC21], [IOL24] | Older NMT practice; the quality models cover the same ground | No |

## A1. System papers and corpus papers read by Claude

- **Chinese script.** Five convert Traditional to Simplified: [TeamJ24], [HWTSC21], [LanBridge22],
  [Yishu23] and [Salamandra25]. The others do not mention the script. None removes Traditional rows
  and none says it keeps both. Team-J's wording: "We converted Chinese data written in traditional
  characters to simplified characters to augment the bitext data". SalamandraTA's, on the WMT25
  training data: "The Chinese side of all datasets were first processed using the Hanzi Identifier
  to detect Traditional Chinese, which was subsequently converted to Simplified Chinese using
  OpenCC" (p. 625).
- **Team-J WMT24** (en-ja, ja-zh, constrained; 33 rules, its Table 1). On ja-zh bitext: drop identical
  source and target, NFKC, rule filters, language id (kana heuristics plus fastText), exact
  de-duplication with `sort`, too-long rows, token-ratio limits, LaBSE similarity below 0.5 dropped
  (0.7 for synthetic data). MinHash near-duplicate removal on monolingual data only.
- **UvA-MT WMT24** (ja-zh among three pairs): longer than 256 tokens, more than 75 % identical words
  on both sides, token ratio above 3.0, duplicates, fastText language id, and **rows with one-to-many
  or many-to-one mappings** are removed. ja-zh: 22,642,553 raw, 12,560,471 after cleaning (45 %
  removed), 6,679,265 after keeping `wmt22-cometkiwi-da` at 65 or above (80 for en-zh and en-ja).
  Reported effect of the score filter on their NMT system for ja-zh: +0.2 BLEU on the WMT24 test
  set. For a fine-tuned LLaMA2 (en-zh) they report no clear gain from refining the set further.
- **NTTSU WMT25** (Qwen3-14B, constrained, ja-zh): for continued pre-training data they keep WMT25
  pairs with CometKiwi-22 **between 0.5 and 0.88** (an upper limit too) and clean with bifixer.
  - Their ja-zh comparison on the WMT24 test set (their Table 4): the base model scores MetricX-24
    3.51 and xCOMET 73.55; supervised fine-tuning alone 4.17 and 70.20 (worse on both); continued
    pre-training alone failed to generate; both together 5.43 and 63.97. Their submitted ja-zh
    system used neither and was tuned by preference optimisation on 20,000 and 10,000 sources.
  - One team's data and settings, with no error bars; it is context for what this pipeline's
    subsets are for, not a result about them.
- **NTTSU WMT24**: LaBSE similarity kept between 0.4 and 0.9 on JParaCrawl (en-ja and ja-zh).
- **HW-TSC WMT21** (ru-zh): ratio above 3 or below 0.3, more than 120 tokens, language id,
  fast-align (about 10 % removed), full-width to half-width, LaBSE at 0.7 for Russian-Chinese.
- **Yishu WMT23 and Lan-Bridge WMT22** (near-identical lists): ratio beyond 1:3, more than 150
  tokens, fewer than 5 tokens, unequal brackets or digits, non-native character share above 0.4,
  then the top 80 % by fast-align score.
- **GTCOM/DLUT WMT24** (ja-zh): says only that filtering uses "human rules, language models, and
  repetition cleaning" as in its earlier paper. **IOL Research WMT24**: fastText, MinHash
  de-duplication and KenLM, described for documents.
- **Marco-MT-Algharb WMT25** [Marco25] (Qwen3-14B, 13 directions including ja→zh, constrained;
  section 2, p. 589). Cleaning: normalisation of punctuation, spacing and casing; length-ratio and
  non-alphabetic-share filters; language id; CometKiwi-XXL, threshold not given. 10M pairs per
  direction for fine-tuning, then 800,000 of the discarded pairs per direction with targets
  regenerated by DeepSeek-V3. ja→zh xCOMET-XXL: 66.99 after fine-tuning, 68.27 with reinforcement
  learning, 69.44 with its decoding; GPT-4o 65.94 (Table 2). No row for the base model.
- **Command A Translate WMT25** [CommandA25] (23 languages including Japanese and Chinese; sections
  2.2 to 2.4, pp. 790–791). Rules, fastText language id, bottom 25 % by document-level quality
  removed, easiest 25 % by Sentinel-25-src removed, then only documents where the human translation
  beats the model's own. 126,000 documents in the end. "Early ablations revealed that sentence-level
  parallel data was not helpful to further improve the MT capabilities over the parent model."
- **SalamandraTA WMT25** [Salamandra25] (p. 615–616): LaBSE filtering, off-target pairs removed with
  the Lingua identifier, de-duplication, Bifixer punctuation normalisation. Repeated sides from
  multi-parallel data caused "target-side collapse, where the model produces off-target translations
  because many-to-one alignments blur the mapping".
- **Google WMT25** [Google25] (p. 723–724): no mined bitext; 60k sources per pair chosen by how much
  sampling improves on greedy decoding, targets generated by Gemini and selected by MetricX-24-QE;
  Unicode-range filters to keep Serbian output in the right script.
- **DLUT/GTCOM WMT25** [DLUT25] (five pairs; ja-zh is not among those named): `wmt23-cometkiwi-da-xl`
  filtering; LLM fine-tuning on a 100k-pair set for 3 epochs.
- **UvA-MT WMT25** [UvA25]: trains on GPT-4o-mini translations of the test sources scored by
  CometKiwi-XXL, not on filtered bitext. **Kaze-MT** is zero-shot and **SRPOL**'s paper is about
  decoding; **Shy-hunyuan-MT** and **In2X** do not describe cleaning of the WMT bitext.
- **JParaCrawl Chinese v2.0** [JPC24] (pp. 3–6): see section 2. Its Table 4, ja→zh, average of six
  test sets (BLEU, COMET): CCMatrix 28.5, 0.833; WikiTitles + WikiMatrix + OpenSubtitles 15.1, 0.751;
  JParaCrawl Chinese 31.5, 0.836; all five 32.1, 0.846. On its WMT23-style test set the crowdsourced
  corpus alone (32.1 BLEU) beats all five together (29.5).

## A2. Language id: quotations

Quotations are verbatim from the PDFs. The key in brackets is the paper's entry in A6; pages are the
printed page numbers.

- **[TeamJ24]** Team-J at WMT 2024 (en-ja, ja-zh), section 2.3 "Data Cleaning", p. 212:
  - "Language detection. To ensure the collection of data in the target language, we used language
    detection (20) in Table 1. Simple heuristic language detection methods are implemented in
    Hojichar, such as a method that checks for the presence of hiragana or katakana. Alongside these
    simple methods, we also used FastText-based language detection (Joulin et al., 2017b,a)."
  - Table 1, rules applied to the ja-zh bitext: "(1) Discard content having identical source and
    target", "(20) Discard content not in expected languages", "(27) Convert traditional Chinese to
    simplified Chinese" (rule 27 is ticked for the ja-zh bitext only).
  - "Conversion of traditional Chinese to simplified Chinese. We converted Chinese data written in
    traditional characters to simplified characters to augment the bitext data ((27) in Table 1). We
    used OpenCC for these conversions."
- **[UvA24]** UvA-MT at WMT24 (en-zh, en-ja, ja-zh), section 2 "Data Preprocessing", p. 177:
  - "Language-level Cleaning – Removing off-target sentences using the FastText language
    identification tool (Joulin et al., 2016). – Excluding sentences exhibiting one-to-many or
    many-to-one mappings, for example, a single source sentence having multiple different target
    sentences."
  - "Eliminating sentences where over 75% of the words on both the source and target sides are
    identical."
  - "we removed 29%, 22%, and 45% of the data for en→zh, en→ja, and ja→zh directions." (all cleaning
    steps together, not language id alone)
  - Paragraph "Quality-Estimation Filtering", p. 178: "incorrect language and non-linguistic contents
    could affect the model in generating off-target or hallucinated outputs (Kreutzer et al., 2022)."
    and "Peter et al. (2023) shows that using QE metrics is not as effective at detecting translation
    noises like untranslated sentences, but is much better at identifying more fine-grained problems
    in the data, like small translation or grammatical errors."
- **[LanBridge22]** Lan-Bridge MT at WMT 2022, p. 268: "we only choose those high-quality resources,
  and simply apply language identification using fasttext (Joulin et al., 2017) with an ID threshold
  of 0.8 and knowledge-based rules". Rule list, p. 269: "Delete corpus with a proportion of non-native
  language characters exceeding 0.4".
- **[Yishu23]** Yishu at WMT2023 (en-zh, zh-en), rule list on the paper's second page: "Remove corpora
  with non-native character ratios greater than 0.4."
- **[HWTSC21]** HW-TSC at the WMT 2021 Triangular MT task (ru-zh), section 2.2.1 "Data Filtering",
  p. 326: "Apply langid (Joulin et al., 2016b,a) to filter sentences in other languages." and "We
  perform the additional steps to process Chinese data: • Convert traditional Chinese characters to
  simplified ones. • Convert fullwidth forms to halfwidth forms."
- **[NTTSU24]** NTTSU at WMT2024, p. 271, on Japanese speech transcripts (not bitext): "we applied the
  Compact Language Detector v3 (CLD3) to filter non-Japanese language. Next, we excluded the
  transcriptions that did not contain Japanese-specific characters".
- **[IOL24]** IOL Research at WMT24, p. 148, on monolingual documents: "we employed fastText (Joulin
  et al., 2017) for language identification, the minLSH algorithm for document deduplication, and
  KenLM (Heafield, 2011) tool for filtering the documents with high perplexity."
- **[WMT25F]** Findings of the WMT25 General MT Shared Task, section 5.1, p. 369 (on system outputs,
  all language pairs):
  - "we ran language identification on the outputs of the systems using fasttext (Joulin et al.,
    2017b,a), considering a system-language pair problematic if the target language is incorrectly
    detected in more than 10% of examples."
  - "In the case of Serbian, these misclassifications appear to be mainly a consequence of the
    language identification tool's bias: when the same outputs are transcribed into Cyrillic, Serbian
    is correctly detected."
  - "Copying source text instead of translating it can pose challenges for automatic evaluation
    tools, particularly those that reward semantic similarity without taking into account the
    intended target language."
  - "The results in Table 7 show that, in this setup, source copying does not artificially inflate
    scores as might be expected. Scores for source-only outputs are well below those for the
    reference". Table 7, p. 370, CometKiwi-XL: "Source 0.23", "Ref. 0.55".
- **[GlotLID23]** GlotLID paper (arXiv:2310.16248v3), by PDF page:
  - Section 2, p. 2: "Reliable LID can eliminate various types of noise ... including data from other
    languages and non-linguistic data – that is frequent, especially in web-crawled content. By
    adjusting the confidence threshold, users will have control over the level of quality of the
    corpora they create." and "we may want to retain only sentences identified with a high confidence
    (say, 70%)."
  - Section 2, p. 2, on broad label coverage: "it reduces the risk that a language not covered is
    misclassified as a closely related covered language."
  - Section 4, p. 4: "we can accumulate probabilities over language varieties to get a good estimate
    of the probability of the macrolanguage. To this end, we simply add to the macrolanguage
    probability the probabilities of its varieties."
  - Section 5, p. 6: "If the confidence score for a predicted label falls below the threshold, the
    model should label the input text as “undetermined”."
  - Section 6, p. 7: "increasing θ lowers F1 (because recall is hurt) and lowers FPR (because
    precision is increased)." and "On FLORES, F1 is slightly worse and FPR slightly better compared
    with OpenLID and NLLB."
- Not in any of the nine system papers: GlotLID (all use fastText's own model, langid or CLD3), a
  language-id threshold other than Lan-Bridge's 0.8, or a measured effect of language-id filtering.

## A3. Measurements on the raw data

All in the sandbox, on all 27,415,580 rows, counts only, with throwaway scripts (not pipeline code).
The duplicate counts are in the `deduplicate` step of `plan.md`.

**Chinese script.** Target lines were tested for six very common characters that differ between the
two scripts (Traditional 這 們 說 對 麼 沒, Simplified 这 们 说 对 么 没):

- 1,018,333 lines (3.7 %) contain a Traditional form and no Simplified form; 5,155,854 (18.8 %) the
  reverse; 5,044 both; 21,236,349 (77.5 %) none of the twelve.
- Among the lines these characters decide, about 1 in 6 is Traditional, so 3.7 % is a lower bound.
- By corpus (Traditional-only lines): ccmatrix 779,434 (6.3 % of its lines; 2,494,975
  Simplified-only), wikimatrix 132,092 (10.0 %; 91,242 Simplified-only), bible_uedin 72,784 (58.6 %;
  0 Simplified-only), opensubtitles 15,051, tanzil 4,784 (38.4 %).
- The `zho_CN` corpora are almost free of it except opensubtitles (1.2 %).
- Limits: six character pairs decide under a quarter of the lines, and one Simplified marker (没) is
  also a Japanese character.

**Kana** (hiragana and katakana), all rows, counts only:

| Rows | Count | Share | Where |
|---|---|---|---|
| All | 27,415,580 | | |
| Source without any kana | 2,488,211 | 9.1 % | multiccaligned 796,771 (18.6 % of it), wikititles 693,134 (41.7 %), xlent 644,192 (46.1 %), ccmatrix 211,842 (1.7 %) |
| ...of which the source has Han characters | 1,741,594 | 6.4 % | multiccaligned 793,805, wikititles 528,865 |
| Target with kana | 136,051 | 0.5 % | paracrawl-2wmt24 55,913, wikimatrix 42,289, ccmatrix 11,767; wikimedia 3,739 (16.2 % of it) |
| Source identical to target | 254,527 | 0.9 % | xlent 167,241 (12.0 %), wikititles 62,870 (3.8 %) |

## A4. The WMT25 task data

From the organisers' public repository (`github.com/wmt-conference/wmt25-general-mt`): 106 ja-zh
documents, the reference and 41 systems' outputs.

- The pair is coded `ja-zh_CN`, and the organisers' prompt for it begins "You are a professional
  Japanese-to-Simplified Chinese translator, tasked with providing translations suitable for use in
  China (zh_CN)."
- Script, with the six character pairs of A3 counted as characters: the reference has 1 Traditional
  marker against 1,192 Simplified. 30 of the 41 systems contain no Traditional marker, among them
  NTTSU, In2x, Algharb, UvA-MT, Qwen2.5-7B and Qwen3-235B. The highest shares are Llama-3.1-8B 4.7 %
  (4 documents mostly Traditional), EuroLLM-9B 1.7 %, NLLB 1.2 %, EuroLLM-22B 1.0 %.
- Limits: those systems were given a prompt that names Simplified Chinese (the experiments in
  `egs/wmt25/jpn-zho` say "Translate Japanese to Chinese"), and the Qwen models measured are not the
  Qwen3.5 checkpoints used here.
- The WMT25 ja-zh reference (106 documents, 884 paragraphs) contains no kana at all.
- The organisers' fastText labels for the 41 systems' ja-zh outputs
  (`analysis/language_identification.json` in the WMT25 repository): 372 of 13,694 units labelled
  Japanese (2.7 %); only one system has none. Gemini-2.5-Pro has 6 of 334 and its output does contain
  kana in 10 paragraphs, so at least part of those labels is real Japanese text, not tool error.
- Lengths: the 106 source documents have a median of 376 characters (mean 674, longest 10,744).
  Split on line breaks they are 885 paragraphs with a median of 37 characters and a 90th percentile
  of 223. Domains: speech 59, news 32, social 13, literary 2. "Each source text is an entire
  document", and ja→zh was evaluated with MQM ([WMT25F], p. 356).

**The WMT24 ja→zh human annotations** (used by the plan's check of the quality models, section 9):
`generalMT2024/mqm_generalMT2024_jazh.tsv` in `github.com/google/wmt-mqm-human-evaluation`, counted
with a throwaway script.

- 12,872 annotation rows covering 8,400 translations: 560 source segments from 197 documents, each
  translated by 14 systems and the human reference (`refA`), one annotator per translation, 8
  annotators in all.
- 4,224 rows say "No-error", so about half the translations have a human score of zero.
- Source segments: median 95 characters, 90th percentile 180, longest 531.
- Error weights from the repository's README: minor 1, major 5, minor punctuation 0.1,
  non-translation 25.

**How COMET cuts long input** (`comet/encoders/base.py` and `comet/models/multitask/unified_metric.py`
on GitHub's `master`, read, not run): each text is cut at the encoder's limit, then target and source
are joined in that order and the result is cut at 512 tokens, so a long pair loses the end of its
source.

**LaBSE** (`sentence-transformers/LaBSE` on the Hugging Face hub): 470.9M parameters, Apache 2.0, not
gated, `max_seq_length` 256.

## A5. text-dedup

`github.com/ChenghaoMou/text-dedup`, read at commit `7538f3e` (2026-03-09), version 0.4.1, Apache
2.0. Considered for the `deduplicate` step of `plan.md` and not used.

- **Where it comes from**: [TeamJ24] section 2.3, p. 212: "we performed exact deduplication using
  the sort command ((28) in Table 1) and fuzzy deduplication using MinHash (Broder, 1997) ((29) in
  Table 1). We used the text-dedup tool (Mou et al., 2023) for implementation." In their Table 1,
  rule 29 (fuzzy) is ticked for the Japanese and Chinese monolingual data only, and rule 28 (exact)
  for the bitext. [IOL24] also uses MinHash on monolingual documents. None of the nine papers uses
  near-duplicate matching on bitext.
- **What it offers**: MinHash with LSH and SimHash for near-duplicates, a Bloom filter for exact
  copies, suffix arrays for repeated substrings. Each is a script over one Hugging Face dataset on
  one machine, configured by a TOML file.
- **Why not for exact matching**: its Bloom filter runs in one process, has an error rate (non-copies
  removed), keeps the first row only and gives no group ids. The plan's hash columns are exact up to
  hash collisions and support `keep`, `rank_by` and one-sided matching.
- **Why not as it is for near-duplicates**: its MinHash and SimHash split text on non-word
  characters (`config/algorithms/minhash.py`, `_get_tokenize_func`) and drop texts with fewer than
  `min_length` (default 5) tokens. Japanese and Chinese have no spaces, so a sentence is one token
  per clause. Suspected from the code and reproduced on made-up sentences with the two functions
  copied out (an 11-word English sentence: 11 tokens, kept; a Japanese and a Chinese sentence of
  two clauses: 2 tokens each, dropped; four clauses: 4 tokens, dropped). Not confirmed by running
  the package. It suits Team-J's use, long monolingual documents, better than sentence pairs.
- **Other costs**: Python 3.12 or newer, installed by cloning the repository, with `datasets`,
  `polars` and others; candidate groups are built in memory for the whole dataset, which is
  unmeasured at 27M rows; no shards and no resume.
- **If near-duplicate matching is wanted later**: it becomes its own step directory with its own
  environment, whose pass 1 writes a cluster id per row (text-dedup can save clusters without
  filtering) and whose pass 2 is the `deduplicate` filter with that id as the group. It needs
  character n-grams in place of the word split, either as a patch to text-dedup or with another
  MinHash library. Whether it would find anything the `loose` level does not is unmeasured; a
  character-shingle run on one shard would show it.

## A6. References

Keys used in this file and in `plan.md`. All were read as PDF text; "sections" names what was read
when it was not the whole paper.

**Japanese–Chinese systems and corpora**
- [TeamJ24] Kudo et al., "Document-level Translation with LLM Reranking: Team-J at WMT 2024 General
  Translation Task" (en-ja, ja-zh): https://aclanthology.org/2024.wmt-1.14.pdf
- [UvA24] Tan et al., "UvA-MT's Participation in the WMT24 General Translation Shared Task" (en-zh,
  en-ja, ja-zh): https://aclanthology.org/2024.wmt-1.11.pdf
- [GTCOM24] Zong et al., "GTCOM and DLUT's Neural Machine Translation Systems for WMT24" (en-ja,
  ja-zh): https://aclanthology.org/2024.wmt-1.15.pdf
- [NTTSU24] Kondo et al., "NTTSU at WMT2024 General Translation Task": https://aclanthology.org/2024.wmt-1.20.pdf
- [NTTSU25] Zhang Yin et al., "NTTSU at WMT2025 General Translation Task": https://aclanthology.org/2025.wmt-1.41.pdf
- [Marco25] "Marco Large Translation Model at WMT2025: Transforming Translation Capability in LLMs via
  Quality-Aware Training and Decoding" (sections 1–3): https://aclanthology.org/2025.wmt-1.33.pdf
- [Salamandra25] "From SALAMANDRA to SALAMANDRATA: BSC Submission for WMT25 General Machine
  Translation Shared Task" (data sections and appendix): https://aclanthology.org/2025.wmt-1.37.pdf
- [CommandA25] "Command A Translate: Raising the Bar of Machine Translation with Difficulty
  Filtering" (section 2): https://aclanthology.org/2025.wmt-1.55.pdf
- [Google25] Finkelstein et al., "Google Translate's Research Submission to WMT2025" (section 2):
  https://aclanthology.org/2025.wmt-1.48.pdf
- [DLUT25] "DLUT and GTCOM's Large Language Model Based Translation System for WMT25" (data and
  results sections): https://aclanthology.org/2025.wmt-1.49.pdf
- [UvA25] Wu et al., "UvA-MT's Participation in the WMT25 General Translation Shared Task" (data
  section): https://aclanthology.org/2025.wmt-1.45.pdf
- [JPC24] Nagata et al., "A Japanese-Chinese Parallel Corpus Using Crowdsourcing for Web Mining"
  (arXiv:2405.09017v1): https://arxiv.org/abs/2405.09017
- [WMT25F] Kocmi et al., "Findings of the WMT25 General Machine Translation Shared Task: Time to Stop
  Evaluating on Easy Test Sets" (overview and section 5.1): https://aclanthology.org/2025.wmt-1.22.pdf
- [WMT24Metrics] Freitag et al., "Findings of the WMT24 Metrics Shared Task" (baselines, Tables 9
  and 13): https://aclanthology.org/2024.wmt-1.2.pdf

**Other system papers with a Chinese side**
- [IOL24] Zhang et al., "IOL Research Machine Translation Systems for WMT24 General Machine
  Translation Shared Task": https://aclanthology.org/2024.wmt-1.8.pdf
- [Yishu23] Chen et al., "Yishu: Yishu at WMT2023 Translation Task": https://aclanthology.org/2023.wmt-1.11.pdf
- [LanBridge22] Han et al., "Lan-Bridge MT's Participation in the WMT 2022 General Translation Shared
  Task": https://aclanthology.org/2022.wmt-1.19.pdf
- [HWTSC21] Li et al., "HW-TSC's Participation in the WMT 2021 Triangular MT Shared Task" (ru-zh):
  https://aclanthology.org/2021.wmt-1.37.pdf

**Noise, rules and de-duplication**
- [KK18] Khayrallah and Koehn 2018, "On the Impact of Various Types of Noise on Neural Machine
  Translation": https://aclanthology.org/W18-2709.pdf
- [WMT18Filt], [WMT19Filt], [WMT20Filt] Koehn et al., findings of the WMT parallel corpus filtering
  tasks (methods, data and length sections): https://aclanthology.org/W18-6453.pdf,
  https://aclanthology.org/W19-5404.pdf, https://aclanthology.org/2020.wmt-1.78.pdf
- [OF20] Aulamo et al. 2020, "OpusFilter: A Configurable Parallel Corpus Filtering Toolbox":
  https://aclanthology.org/2020.acl-demos.20.pdf
- [BF20] Ramírez-Sánchez et al. 2020, "Bifixer and Bicleaner: two open-source tools to clean your
  parallel data": https://aclanthology.org/2020.eamt-1.31.pdf
- [BAI22] Zaragoza-Bernabeu et al. 2022, "Bicleaner AI" (sections 1–3.2, 4): https://aclanthology.org/2022.lrec-1.87.pdf
- [Audit22] Kreutzer et al. 2022, "Quality at a Glance: An Audit of Web-Crawled Multilingual
  Datasets" (sections 4 and 7, Tables 3, 11, 12): https://aclanthology.org/2022.tacl-1.4.pdf
- [Thompson24] Thompson et al. 2024, "A Shocking Amount of the Web is Machine Translated" (arXiv
  version; sections 3, 4.4): https://arxiv.org/abs/2401.05749
- [FE25] Fernando et al. 2025, "Improving the Quality of Web-mined Parallel Corpora of Low-Resource
  Languages using Debiasing Heuristics" (sections 2.3–5.1): https://arxiv.org/abs/2502.19074
- [ST23] Steingrímsson et al. 2023, "Filtering Matters: Experiments in Filtering Training Sets for
  MT" (section 3.2, Tables 1, 4): https://aclanthology.org/2023.nodalida-1.58.pdf
- [PC26] Mash et al. 2026, "ParaCLEAN: Improving Translation Quality Through Systematic Parallel Data
  Cleaning" (sections 3–5): https://aclanthology.org/2026.lrec-1.527.pdf
- [Herold22] Herold et al. 2022, "Detecting Various Types of Noise for Neural Machine Translation"
  (sections 2–5, Table 2): https://aclanthology.org/2022.findings-acl.200.pdf

**Quality estimation and data selection**
- [Peter23] Peter et al. 2023, "There's no Data Like Better Data: Using QE Metrics for MT Data
  Filtering": https://aclanthology.org/2023.wmt-1.50.pdf
- [Kiwi22] Rei et al. 2022, "CometKiwi: IST-Unbabel 2022 Submission for the Quality Estimation Shared
  Task" (sections 1, 3.1, 4.1, 6): https://aclanthology.org/2022.wmt-1.60.pdf
- [Kiwi23] Rei et al. 2023, "Scaling up CometKiwi" (sections 1–4.1): https://aclanthology.org/2023.wmt-1.73.pdf
- [xCOMET24] Guerreiro et al., "xCOMET: Transparent Machine Translation Evaluation through
  Fine-grained Error Detection" (arXiv v1; sections 3–8): https://arxiv.org/abs/2310.10482
- [Zouhar24] Zouhar et al. 2024, "Pitfalls and Outlooks in Using COMET": https://arxiv.org/abs/2408.15366
- [Tower24] Alves et al. 2024, "Tower: An Open Multilingual Large Language Model for
  Translation-Related Tasks" (section 2, appendix C): https://arxiv.org/abs/2402.17733
- [ALMA24] Xu et al., "A Paradigm Shift in Machine Translation: Boosting Translation Performance of
  Large Language Models" (sections 3–6.2): https://arxiv.org/abs/2309.11674
- [Length26] Zhang et al., "Penalizing Length: Uncovering Systematic Bias in Quality Estimation
  Metrics" (sections 1–5.1): https://arxiv.org/abs/2510.22028
- [MetricX24] Juraska et al. 2024, "MetricX-24: The Google Submission to the WMT 2024 Metrics Shared
  Task" (sections 1–3, appendix D.2): https://arxiv.org/abs/2410.03983

**Embedding similarity, mining and language id**
- [Margin19] Artetxe and Schwenk 2019, "Margin-based Parallel Corpus Mining with Multilingual
  Sentence Embeddings": https://aclanthology.org/P19-1309.pdf
- [WikiMatrix21] Schwenk et al. 2021, "WikiMatrix" (sections 3–5): https://aclanthology.org/2021.eacl-main.115.pdf
- [CCMatrix21] Schwenk et al. 2021, "CCMatrix: Mining Billions of High-Quality Parallel Sentences on
  the Web" (sections 3–5): https://aclanthology.org/2021.acl-long.507.pdf
- [CCAligned20] El-Kishky et al. 2020, "CCAligned" (sections 3, 4, 6): https://aclanthology.org/2020.emnlp-main.480.pdf
- [LaBSE22] Feng et al. 2022, "Language-agnostic BERT Sentence Embedding" (sections 3–7):
  https://aclanthology.org/2022.acl-long.62.pdf
- [Chaudhary19] Chaudhary et al. 2019, "Low-Resource Corpus Filtering using Multilingual Sentence
  Embeddings": https://aclanthology.org/W19-5435.pdf
- [NLLB22] NLLB Team 2022, "No Language Left Behind" (sections 5.1.3–5.2.1, 8.1.4 only):
  https://arxiv.org/abs/2207.04672
- [OpenLID23] Burchell et al. 2023, "An Open Dataset and Model for Language Identification"
  (sections 3.3, 6): https://aclanthology.org/2023.acl-short.75.pdf
- [Caswell20] Caswell et al. 2020, "Language ID in the Wild" (sections 2–5): https://aclanthology.org/2020.coling-main.579.pdf
- [GlotLID23] Kargaran et al., "GlotLID: Language Identification for Low-Resource Languages"
  (arXiv:2310.16248v3; the quoted sections): https://arxiv.org/abs/2310.16248

**Code and data read directly**
- text-dedup, commit `7538f3e` (2026-03-09): https://github.com/ChenghaoMou/text-dedup
- WMT25 general MT data (test set, references, system outputs): https://github.com/wmt-conference/wmt25-general-mt

**Looked for and not found**
- Any measurement of a preprocessing filter on Japanese–Chinese data.
- A controlled comparison of selecting by threshold, by top N, or by a score band.
- A comparison of LASER and LaBSE as filters, or a study of re-scoring mined data with the encoder
  that mined it.
- How the Japanese–Chinese MultiCCAligned set was built.
- The training language pairs of CometKiwi-23 and xCOMET (their model cards are gated).
