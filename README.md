# Resources
A curated list of resources for the processing of Slovak language.

## Table of contents

- [Models and tools](MODELS.md)
- [Pages](#pages)
- [Corpora, datasets, vocabularies](#corpora-datasets-vocabularies)
  - [Web](#web)
  - [Question Answering](#question--answering)
  - [Vocabularies and WordNet](#vocabularies-and-wordnet)
  - [Morpho-syntactic](#morpho-syntactic)
  - [Parallel](#parallel)
  - [Semantic textual similarity](#semantic-textual-similarity)
  - [Sentiment](#sentiment)
  - [Hate Speech](#hate-speech)
  - [Fact Checking](#fact-checking)
  - [Biases](#biases)
  - [Instructions](#instructions)
  - [Named Entity Recognition](#named-entity-recognition)
  - [Spelling](#spelling)
  - [Summarization](#summarization)
  - [Natural Language Inference](#natural-language-inference)
  - [Topic Classification](#topic-classification)

## Pages

* [Slovak resources](https://github.com/essential-data/nlp-sk-interesting-links) by Essential Data
* [Slovak speech and language processing ](https://nlp.kemt.fei.tuke.sk) at KEMT FEI TUKE with tools, demos and language resources.
* [Slovak National Corpus](https://korpus.sk/)
* [Slovak AI Hub](https://slaih.sk)
* [Slovak NLP on Hugging Face](https://huggingface.co/slovak-nlp)

## Corpora, datasets, vocabularies

### Benchmarks

#### [skLEP](https://huggingface.co/datasets/slovak-nlp/sklep)

- Slovak natural language understanding benchmark with nine tasks spanning token-level, sentence-pair, and document-level evaluation
- SkMTEB uses the semantic textual similarity (`sts`) and recognizing textual entailment (`rte`) subsets

Reference: Šuppa et al. (2025). [skLEP: A Slovak General Language Understanding Benchmark](https://aclanthology.org/2025.findings-acl.1371/).

### Web

#### [FineWeb2](https://huggingface.co/datasets/ivykopal/fineweb2-slovak)

- the Slovak Portion of The FineWeb2 Dataset.
- 14.1 billion words across more than 26.5 million documents.
- sourced from 96 CommonCrawl snapshots, spanning the summer of 2013 to April 2024, and processed using datatrove,

Reference: Penedo, G., et al. (2025). [FineWeb2: One Pipeline to Scale Them All — Adapting Pre-Training Data Processing to Every Language](https://arxiv.org/abs/2506.20920).

#### [Multilingual C4](https://github.com/allenai/allennlp/discussions/5265)

- Created for training [mT5](https://aclanthology.org/2021.naacl-main.41/).
- Contains 67GB Slovak part.
- Available in Tensorflow format and HuggingFace JSON format.
- Can be downloaded from https://github.com/allenai/allennlp/discussions/5056 using git LFS.

Reference: Xue, L., et al. (2021). "mT5: A Massively Multilingual Pre-trained Text-to-Text Transformer," In Proceedings of NAACL 2021, pp. 483-498. https://aclanthology.org/2021.naacl-main.41/

#### [Common Crawl](https://commoncrawl.org/)

- Open repository of web crawl data
- Monthly crawls containing petabytes of data
- Raw web page data, extracted metadata and text extractions
- Data available in multiple formats (WARC, WAT, WET)
- Can be accessed via AWS S3 or other cloud providers
- Includes Slovak language web pages


#### [SkTenTen](https://www.sketchengine.eu/sktenten-slovak-corpus/)

* automatic POS (SNK)
* source: web
* can be downloaded from [Clarin](https://lindat.cz/repository/xmlui/handle/11858/00-097C-0000-0001-CCDB-0?show=full)

Reference: Jakubíček, M., Kilgarriff, A., Kovář, V., Rychlý, P., & Suchomel, V. (2013). "The TenTen Corpus Family," In 7th International Corpus Linguistics Conference CL 2013, pp. 125-127. https://www.sketchengine.eu/wp-content/uploads/The_TenTen_Corpus_2013.pdf

#### [OSCAR](https://oscar-project.org/)

* deduplicated
* source: Common Crawl

Reference: Abadji, J., et al. (2022). "Towards a Cleaner Document-Oriented Multilingual Crawled Corpus," In Proceedings of LREC 2022, pp. 4344-4355. https://aclanthology.org/2022.lrec-1.463/

#### [Aranea](http://ucts.uniba.sk/aranea_about/)

* automatic lemmatization, MSD, POS ([AUT](http://ucts.uniba.sk/aranea_about/aut.html), ensemble lemmatization+POS)
* source: web

Reference: BENKO, Vladimír. The Aranea Corpora Family: Ten+ Years of Processing Web-Crawled Data. In Lecture Notes in Computer Science : Text, Speech, and Dialogue. Proceedings, Part 1. - Heidelberg : Springer, 2024, vol. 15048, pp. 55-70.

#### [HPLT web corpus (2.0)](https://www.juls.savba.sk/hpltskcorp.html)

* filtered, lemmatized and MSD tagged web corpus based on HPLT dataset
* 5B tokens

#### [Web corpus ARANEUM + HPLT + FineWeb2](https://www.juls.savba.sk/webskahfcorp.html)

* unified, filtered, deduplicated, lemmatized and MSD tagged web corpus based on ARANEA, HPLT and FineWeb2 datasets
* 10B tokens

#### [Corpus of Court Decisions](https://www.juls.savba.sk/justicecorp.html)

* court decisions of Slovak courts
* anonymized
* lemmatized, MSD tagged, syntactically parsed
* 12B tokens

#### HC Corpora

- Historical multilingual collection of unannotated texts, including Twitter posts
- The original download page is unavailable. A [newspaper subset](https://www.kaggle.com/alvations/old-newspapers) is archived on Kaggle.


#### [HPLT dataset(s)](https://hplt-project.org/datasets/v4.0)

- The [v3 release](https://hplt-project.org/datasets/v3.0) lists 40.21 billion tokens and 36.37 million documents for Slovak (`slk_Latn`)


### Speech

#### [TrePal](https://huggingface.co/datasets/streams-sro/trepal)

- Slovak parliament speech with transcripts for speech recognition (ASR)
- 471.5 hours, 140,420 clips from 190 members of the National Council of the Slovak Republic (November 2024 to September 2026)
- aligned to the official National Council records
- license: CC BY 4.0

### Question  Answering

#### [SK QUAD](https://huggingface.co/datasets/TUKE-DeutscheTelekom/skquad)

- Manually annotated Slovak question-answering dataset in SQuAD 2.0 format
- Contains "unanswerable questions"
- 91,165 examples in the linked release

Reference: D. Hládek, J. Staš, J. Juhár and T. Koctúr, "Slovak Dataset for Multilingual Question Answering," in IEEE Access, vol. 11, pp. 32869-32881, 2023, doi: [10.1109/ACCESS.2023.3262308](https://doi.org/10.1109/ACCESS.2023.3262308)

#### [Slovak Financial Exam](https://huggingface.co/datasets/TUKE-KEMT/slovak-financial-exam)

- The dataset contains 1334 questions from the official financial advisor certification
- Each question has 5 possible answers, exactly one is correct

Reference: Hládek, D., Sopkovič, K., Staš, J., Sokolová, Z., & Pleva, M. (2025). [Financial Question-answering Dataset for Slovak Language Model Evaluation](https://journals.savba.sk/index.php/jc/article/view/6136). Jazykovedný časopis, 76(1), 247–257.

#### [Exam Slovak MathBio](https://huggingface.co/datasets/dokato/exam-slovak-mathbio)

- Part of [INCLUDE](https://arxiv.org/abs/2411.19799)
- 131 multiple-choice mathematics and biology questions from Slovak university entrance exams

Reference: Koto, F. et al., "INCLUDE: Evaluating Multilingual Language Understanding with Regional Knowledge," arXiv preprint arXiv:2411.19799, 2024

#### [Slovak SQUAD](https://huggingface.co/datasets/TUKE-DeutscheTelekom/squad-sk)

- Machine translation of SQUAD 2.0 Database
- 135,968 examples in the linked release

Reference: Based on Rajpurkar, P., Jia, R., & Liang, P., "Know What You Don't Know: Unanswerable Questions for SQuAD," in Proceedings of ACL, 2018

#### [qa2d-sk](https://huggingface.co/datasets/ctu-aic/qa2d-sk)

- Slovak version of the Question to Declarative Sentence (QA2D)
- Machine-translated using DeepL service
- 70k questions and answers

Reference: J. Drchal, H. Ullrich, T. Mlynář, and V. Moravec, "Pipeline and Dataset Generation for Automated Fact-checking in Almost Any Language," Neural Computing and Applications, vol. 36, pp. 19023–19054, 2024, doi: [10.1007/s00521-024-10113-5](https://doi.org/10.1007/s00521-024-10113-5)

#### [Slovak BoolQ](https://huggingface.co/datasets/crabz/boolq_sk)

- 5 000 yes-no questions
- Each example is a triplet of (question, passage, answer), with the title of the page as optional additional context
- Machine translated
- Can be used also for summarization

Reference: Based on C. Clark, K. Lee, M.-W. Chang, T. Kwiatkowski, M. Collins, and K. Toutanova, "BoolQ: Exploring the Surprising Difficulty of Natural Yes/No Questions," in Proceedings of NAACL-HLT, 2019, pp. 2924–2936

#### [MQA](https://huggingface.co/datasets/clips/mqa)

- 785,101 FAQ and 4,615 community QA entries for Slovak, as reported by the dataset card
- Each entry contains a question and one or more answers
- Data are parsed from [Common Crawl](https://commoncrawl.org/)
- Questions are divided into: frequently asked questions (FAQ) and Community Question Answering (CQA)

Reference: De Bruyn, M., Lotfi, E., Buhmann, J., & Daelemans, W. (2021). [MFAQ: a Multilingual FAQ Dataset](https://aclanthology.org/2021.mrqa-1.1/).

#### [WebFAQ](https://huggingface.co/datasets/PaDaS-Lab/webfaq)

- 178K question-answer pairs for the Slovak language
- Data obtained from FAQ pages gathered from [Common Crawl](https://commoncrawl.org/)
- Data also contains metadata, such as topic, question type

Reference: Dinzinger, M., Caspari, L., Ghosh Dastidar, K., Mitrović, J., & Granitzer, M. (2025). [WebFAQ: A Multilingual Collection of Natural Q&A Datasets for Dense Retrieval](https://arxiv.org/abs/2502.20936).

#### [Okapi MMLU](https://huggingface.co/datasets/jon-tow/okapi_mmlu)

- Translated version of the [MMLU](https://huggingface.co/datasets/cais/mmlu) dataset across 30 languages, including Slovak
- sk-bench uses the [LightEval release](https://huggingface.co/datasets/lighteval/okapi_mmlu)

Reference: Based on D. Hendrycks, C. Burns, S. Basart, A. Zou, M. Mazeika, D. Song, and J. Steinhardt, "Measuring Massive Multitask Language Understanding," in Proceedings of ICLR, 2021

#### [Multilingual Hellaswag](https://huggingface.co/datasets/alexandrainst/m_hellaswag)

- Translated version of the [HellaSwag](https://huggingface.co/datasets/Rowan/hellaswag) dataset across 35 languages, including Slovak
- Translated using GPT-3.5-Turbo

Reference: Based on R. Zellers, A. Holtzman, Y. Bisk, A. Farhadi, and Y. Choi, "HellaSwag: Can a Machine Really Finish Your Sentence?" in Proceedings of ACL, 2019, pp. 4791–4800

#### [Multilingual ARC](https://huggingface.co/datasets/alexandrainst/m_arc)

- Translated version of the [ARC](https://huggingface.co/datasets/allenai/ai2_arc) dataset across 35 languages, including Slovak
- Translated using GPT-3.5-Turbo

Reference: Based on P. Clark, I. Cowhey, O. Etzioni, T. Khot, A. Sabharwal, C. Schoenick, and O. Tafjord, "Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge," arXiv preprint arXiv:1803.05457, 2018

#### [Multilingual TruthfulQA](https://huggingface.co/datasets/alexandrainst/m_truthfulqa)

- Translated version of the [TruthfulQA](https://huggingface.co/datasets/truthfulqa/truthful_qa) dataset across 35 languages, including Slovak
- Translated using GPT-3.5-Turbo

Reference: Based on S. Lin, J. Hilton, and O. Evans, "TruthfulQA: Measuring How Models Mimic Human Falsehoods," in Proceedings of ACL, 2022, pp. 3214–3252

#### [e-testy.sk](https://huggingface.co/datasets/slovak-nlp/e-testy-sk)

- 1,834 Slovak secondary-school questions from e-testy.sk, with single-choice, multiple-choice, and free-text formats
- 27 questions have associated images

Reference: Šuppa et al. (2026). [sk-bench](https://aclanthology.org/2026.emnlp-main.2639/).

#### [Slovak School Exams Test (Preprocessed)](https://huggingface.co/datasets/slovak-nlp/slovak-school-exams-test-preprocessed)

- 2,004 questions on Slovak language and literature from school-leaving, entrance, ninth-grade, and higher-education exams
- Includes multiple-choice and open-ended questions. The preprocessed release removes letter prefixes from the answer options.

Reference: Šuppa et al. (2026). [sk-bench](https://aclanthology.org/2026.emnlp-main.2639/).

#### [Scio Tests (Slovak)](https://huggingface.co/datasets/slovak-nlp/scio-testy)

- 2,714 multiple-choice questions from Slovak-language university admissions test booklets
- Covers general academic aptitude, biology, mathematics, and chemistry

Reference: Šuppa et al. (2026). [sk-bench](https://aclanthology.org/2026.emnlp-main.2639/).

#### [Slovak Driving Test Dataset](https://huggingface.co/datasets/slovak-nlp/driving-test-dataset-slovak)

- 1,412 multiple-choice questions from the official Slovak driving licence theory question bank
- 344 questions include an image

Reference: Šuppa et al. (2026). [sk-bench](https://aclanthology.org/2026.emnlp-main.2639/).

#### [Slovak Trivia](https://huggingface.co/datasets/slovak-nlp/slovak_trivia)

- 353 native Slovak trivia questions covering culture, geography, and general knowledge

Reference: Šuppa et al. (2026). [sk-bench](https://aclanthology.org/2026.emnlp-main.2639/).

#### [MultiWikiQA](https://huggingface.co/datasets/alexandrainst/multi-wiki-qa)

- Multilingual extractive question-answering dataset with LLM-generated questions and answers based on Wikipedia articles
- The Slovak portion contains 4,997 examples

Reference: Smart, D. S. (2025). [MultiWikiQA: A Reading Comprehension Benchmark in 300+ Languages](https://arxiv.org/abs/2509.04111).

#### [Belebele](https://huggingface.co/datasets/facebook/belebele)

- Parallel multiple-choice reading comprehension benchmark based on FLORES-200 passages
- 900 questions per language variant, including Slovak (`slk_Latn`)

Reference: Bandarkar et al. (2024). [The Belebele Benchmark: a Parallel Reading Comprehension Dataset in 122 Language Variants](https://aclanthology.org/2024.acl-long.44/).

#### [Okapi ARC Challenge](https://huggingface.co/datasets/jon-tow/okapi_arc_challenge)

- Okapi machine translation of the ARC Challenge multiple-choice science questions, including a Slovak subset
- The Slovak test split has 1,169 questions

Reference: Šuppa et al. (2026). [sk-bench](https://aclanthology.org/2026.emnlp-main.2639/).

#### [Global-MMLU-Lite](https://huggingface.co/datasets/CohereLabs/Global-MMLU-Lite)

- Multilingual multiple-choice knowledge benchmark with human-translated or human-reviewed questions
- The Slovak subset (`sk`) contains 400 questions, split evenly between culturally sensitive and culturally agnostic items

#### [SlovakCOPA](https://huggingface.co/datasets/NaiveNeuron/SlovakCOPA)

- 600 parallel English and standard Slovak examples for commonsense causal reasoning
- Each item asks which of two alternatives is the more plausible cause or effect of a premise

### Retrieval and Reranking

#### [SK-QuAD Retrieval](https://huggingface.co/datasets/TUKE-KEMT/retrieval-skquad)

- Slovak passage retrieval benchmark derived from [SK-QUAD](https://huggingface.co/datasets/TUKE-DeutscheTelekom/skquad)
- Provides queries, candidate passages, and graded relevance judgments in BEIR format

Reference: Šuppa et al. (2026). [SkMTEB](https://aclanthology.org/2026.acl-long.2114/).

#### [SK-QuAD Reranking](https://huggingface.co/datasets/TUKE-KEMT/reranking-skquad)

- Reranking benchmark derived from [SK-QUAD](https://huggingface.co/datasets/TUKE-DeutscheTelekom/skquad)
- Each query has relevant and irrelevant candidate passages to rank

Reference: Šuppa et al. (2026). [SkMTEB](https://aclanthology.org/2026.acl-long.2114/).

#### [Dr.Max Pharmacy Reranking](https://huggingface.co/datasets/slovak-nlp/slovak-pharmacy-drmax-reranking)

- Slovak reranking dataset based on questions and pharmacist answers from Dr.Max
- Gated access under CC BY-NC-ND 4.0

Reference: Šuppa et al. (2026). [SkMTEB](https://aclanthology.org/2026.acl-long.2114/).

#### [MojaLekáreň Pharmacy Reranking](https://huggingface.co/datasets/slovak-nlp/slovak-pharmacy-mojalekaren-reranking)

- Slovak reranking dataset based on questions and pharmacist answers from MojaLekáreň
- Gated access under CC BY-NC-ND 4.0

Reference: Šuppa et al. (2026). [SkMTEB](https://aclanthology.org/2026.acl-long.2114/).

### Vocabularies and WordNet

#### [Slovak WordNet](https://korpus.sk/en/corpora-and-databases/databases/slovak-wordnet/)

- A database of semantic relations. It describes semantic relations between the most frequent Slovak nouns, adjectives, verbs and adverbs following the general model of English WordNet. Slovak entries (synsets) are mapped to English synsets.
- The database currently contains 25 000 synsets. It has been made available to give an insight into the data and processing technologies.

Reference:

Ondrej Dzurjuv, Ján Genči and Radovan Garabík: Generating Sets of Synonyms between Languages. In: Natural Language Processing, Multilinguality. Proceedings of the 6th International Conference SLOVKO 2011. Eds. D. Majchráková, R. Garabík. November 2011, Tribun, Brno.

#### [MULTEXT-East free lexicons 4.0](https://www.clarin.si/repository/xmlui/handle/11356/1041)

- form, lemma, POS (Multext East)

#### [Slovak Word Analogies](https://huggingface.co/datasets/slovak-nlp/word-analogies-sk)

- Open-ended Slovak word analogy completion based on lexical relations from the Slovak Conceptual Dictionary
- sk-bench evaluates 2,651 items from the dataset

Reference: Šuppa et al. (2026). [sk-bench](https://aclanthology.org/2026.emnlp-main.2639/).

### Morpho-syntactic

#### [SKJ1](https://huggingface.co/datasets/slovak-nlp/SKJ1)

- 100 five-option multiple-choice questions on Slovak grammar correction
- Prepared by Marek Dobeš and Peter Bednár

Reference: Šuppa et al. (2026). [sk-bench](https://aclanthology.org/2026.emnlp-main.2639/).

#### [Slohry](https://huggingface.co/datasets/slovak-nlp/slohry)

- About 6,000 items across four Slovak inflectional morphology tasks, based on NLP4SK and Slovak National Corpus paradigms
- Gated access under CC BY 4.0

Reference: Šuppa et al. (2026). [sk-bench](https://aclanthology.org/2026.emnlp-main.2639/).

#### [HamleDT](https://ufal.mff.cuni.cz/hamledt)

- HArmonized Multi-LanguagE Dependency Treebank
- Integrates 42 treebanks

Reference: Zeman, D., Dušek, O., Mareček, D., Popel, M., Ramasamy, L., Štěpánek, J., Žabokrtský, Z., & Hajič, J. (2014). HamleDT: Harmonized Multi-Language Dependency Treebank. Language Resources and Evaluation, 48(4), 601-637. doi: [10.1007/s10579-014-9275-2](https://doi.org/10.1007/s10579-014-9275-2)


#### [Korpus právnych predpisov v slovenčine](https://www.juls.savba.sk/legalcorp.html)

- Korpus obsahuje texty právnych predpisov (aktuálnych aj minulých) v slovenčine. Okrem automatickej lematizácie a morfologickej anotácie je korpus anotovaný aj syntakticky
- 45 miliónov tokenov

Reference: Garabík, R. (2022). Corpus of Slovak legislative documents. Jazykovedný časopis, 73(2), 175-189.

#### [Morphological vocabulary](https://korpus.sk/en/corpora-and-databases/databases/morphology-database/)

- About 99,000 lemmas. Each lemma is provided with a full paradigm along with morphological tags representing grammatical information.
- The database currently holds about 1.1 million unique word forms, for a total of 3.2 million entries after homonyms are included.
- form, lemma, POS+MSD (SNK)
- source: SNK

Reference: Slovak National Corpus. Morphology Database. Available at: https://korpus.sk/en/corpora-and-databases/databases/morphology-database/

#### [Slovak Dependency Treebank](https://lindat.cz/repository/xmlui/handle/11234/1-1822)

- tokenization, segmentation, UPOS, XPOS (SNK), UD, lemma
- manual annotation
- format: conllu, PDT tagset
- source: SNK

Reference: Gajdošová, K., Šimková, M., et al. (2016). Slovak Dependency Treebank. LINDAT/CLARIAH-CZ digital library at the Institute of Formal and Applied Linguistics (ÚFAL), Faculty of Mathematics and Physics, Charles University. Available at: http://hdl.handle.net/11234/1-1822

#### [Slovak Universal Dependencies](https://universaldependencies.org/treebanks/sk_snk/index.html)

A conversion of the Slovak Dependency Treebank into Universal Dependency tagset.

- [GitHub page](https://github.com/UniversalDependencies/UD_Slovak-SNK)
- tokenization, segmentation, UPOS, XPOS (SNK), UD, lemma
- manual annotation
- format: conllu, UD tagset
- source: SNK

Reference: Zeman, D. (2017). Slovak Dependency Treebank in Universal Dependencies. Journal of Linguistics/Jazykovedný časopis, 68, 385-395. doi: [10.1515/jazcas-2017-0048](https://doi.org/10.1515/jazcas-2017-0048) 


#### [Artificial Treebank with Ellipsis](https://lindat.mff.cuni.cz/repository/xmlui/handle/11234/1-2616)

- tokenization, segmentation, UPOS, XPOS (SNK), UD, lemma
- format: conllu
- source: Slovak UD, SNK

Reference: Mikulová, M., Cinková, S., & Mírovský, J. (2018). Artificial Treebank with Ellipsis. LINDAT/CLARIAH-CZ digital library at the Institute of Formal and Applied Linguistics (ÚFAL), Faculty of Mathematics and Physics, Charles University. Available at: http://hdl.handle.net/11234/1-2616


### Parallel

#### [ACoLi Corpora](https://github.com/acoli-repo/acoli-corpora)

- Corpus collection maintained by the Applied Computational Linguistics group at the University of Augsburg
- The Biblical collection includes a [verse-aligned Slovak Bible](https://github.com/acoli-repo/acoli-corpora/tree/master/biblical/data/indoeuropean-other/slavic/slk_slovak) in CES/XML format
- The [Teddy corpus](https://github.com/acoli-repo/acoli-corpora/tree/master/teddy) includes Slovak TED Talk subtitles in WebVTT format

#### [ŠarišSet](https://huggingface.co/datasets/kiviki/SarisSet)

- Corpus of the Šariš dialect
- 4.7k examples
- Authors: Viktória Ondrejová and Marek Šuppa

Reference: Ondrejová, V., & Šuppa, M. (2024). ŠarišSet: A Parallel Corpus for the Šariš Dialect. Available at: https://huggingface.co/datasets/kiviki/SarisSet


#### [OpenSubtitles](https://opus.nlpl.eu/datasets/OpenSubtitles)

- Multilingual parallel corpus of film and television subtitles, including Slovak
- [OpenSubtitles v2018 mirror](https://huggingface.co/datasets/alamios/OpenSubtitles-v2018)

Reference: Lison, P., & Tiedemann, J. (2016). OpenSubtitles2016: Extracting Large Parallel Corpora from Movie and TV Subtitles. In Proceedings of the 10th International Conference on Language Resources and Evaluation (LREC 2016), pp. 923-929.


#### [VoxPopuli](https://github.com/facebookresearch/voxpopuli)

- source: Europarl
- speech, vectors, language

Reference: Wang, C., Rivière, M., Lee, A., Wu, A., Talnikar, C., Haziza, D., Williamson, M., Pino, J., & Dupoux, E. (2021). VoxPopuli: A Large-Scale Multilingual Speech Corpus for Representation Learning, Semi-Supervised Learning and Interpretation. In Proceedings of ACL-IJCNLP 2021, pp. 993-1003. doi: [10.18653/v1/2021.acl-long.80](https://doi.org/10.18653/v1/2021.acl-long.80)


#### [Czech-Slovak Parallel Corpus](https://lindat.mff.cuni.cz/repository/xmlui/handle/11858/00-097C-0000-0006-AADF-0)

- automatic POS (SNK)
- source: Acquis, Europarl, EU-journal, EC-Europa, OPUS

Reference: Garabík, R., & Gajdošová, K. (2013). Czech-Slovak Parallel Corpus. LINDAT/CLARIAH-CZ digital library at the Institute of Formal and Applied Linguistics (ÚFAL), Faculty of Mathematics and Physics, Charles University. Available at: http://hdl.handle.net/11858/00-097C-0000-0006-AADF-0

#### [English-Slovak Parallel Corpus](https://lindat.mff.cuni.cz/repository/xmlui/handle/11858/00-097C-0000-0006-AAE0-A)

- automatic POS (SNK)
- source: Acquis, Europarl, EU-journal, EC-Europa, OPUS

Reference: Garabík, R., & Gajdošová, K. (2013). English-Slovak Parallel Corpus. LINDAT/CLARIAH-CZ digital library at the Institute of Formal and Applied Linguistics (ÚFAL), Faculty of Mathematics and Physics, Charles University. Available at: http://hdl.handle.net/11858/00-097C-0000-0006-AAE0-A

#### [NTREX-128](https://github.com/MicrosoftTranslator/NTREX)

- Machine translation evaluation corpus based on the WMT 2019 English news test set
- 1,997 sentences across 123 documents, with human translations into 128 target languages, including [Slovak](https://github.com/MicrosoftTranslator/NTREX/blob/main/NTREX-128/newstest2019-ref.slk.txt)
- Released under CC BY-SA 4.0

Reference: Federmann, C., Kocmi, T., & Xin, Y. (2022). NTREX-128 – News Test References for MT Evaluation of 128 Languages. In Proceedings of the First Workshop on Scaling Up Multilingual Evaluation, pp. 21–24. doi: [10.18653/v1/2022.sumeval-1.4](https://doi.org/10.18653/v1/2022.sumeval-1.4)

#### [English-Slovak parallel corpus of texts from The Ministry of Justice of the Slovak Republic](https://hdl.handle.net/21.11129/0000-000D-F908-2)

- Dataset of various English-Slovak legal texts within agenda of the Ministry
- plain text format aligned at the sentence level, the size: 112580 words
- It was converted into a 2895-TUs English-Slovak resource in TMX format

Reference: ELRC Consortium. English-Slovak parallel corpus of texts from The Ministry of Justice of the Slovak Republic. Available at: http://hdl.handle.net/21.11129/0000-000D-F908-2

#### [English-Slovak parallel corpus of texts from The Ministry of Culture of the Slovak Republic](https://data.europa.eu/data/datasets/elrc_329?locale=en)

- Dataset of various English-Slovak legal texts within agenda of the Ministry
- plain text format aligned at the sentence level
- the size: 105791 words
- It is converted into a 2609-TUs English-Slovak resource in TMX format

Reference: ELRC Consortium. English-Slovak parallel corpus of texts from The Ministry of Culture of the Slovak Republic. Available at: https://data.europa.eu/data/datasets/elrc_329

#### [MultiHPLT v3](https://opus.nlpl.eu/datasets/MultiHPLT)

- Multiway parallel web corpus built by aligning HPLT bitexts through English
- See the [HPLT data release report](https://hplt-project.org/HPLT_D3_2_Clean_and_filtered_data_sets_augmented_with_metadata.pdf) for parallel corpus coverage and methodology

#### [Paracrawl](https://www.paracrawl.eu/)

- Parallel web Corpus with Slovak Part
- 3.3 million sentences English-Slovak

Reference: Bañón, M., Chen, P., Haddow, B., Heafield, K., Hoang, H., Esplà-Gomis, M., Forcada, M. L., Kamran, A., Kirefu, F., Koehn, P., Ortiz Rojas, S., Pla Sempere, L., Ramírez-Sánchez, G., Sarrías, E., Strelec, M., Thompson, B., Waites, W., Wiggins, D., & Zaragoza, J. (2020). ParaCrawl: Web-Scale Acquisition of Parallel Corpora. In Proceedings of ACL 2020, pp. 4555-4567. doi: [10.18653/v1/2020.acl-main.417](https://doi.org/10.18653/v1/2020.acl-main.417)

#### [WikiMatrix](https://github.com/facebookresearch/LASER/tree/main/tasks/WikiMatrix)

- Unsupervised processing of Wikipedia to obtain parallel corpora
- Used LASER embeddings
- 85 different languages, 1620 language pairs, 134M parallel sentences, out of which 34M are aligned with English

Reference: Schwenk, H., Chaudhary, V., Sun, S., Gong, H., & Guzmán, F. (2021). WikiMatrix: Mining 135M Parallel Sentences in 1620 Language Pairs from Wikipedia. In Proceedings of EACL 2021, pp. 1351-1361. doi: [10.18653/v1/2021.eacl-main.115](https://doi.org/10.18653/v1/2021.eacl-main.115)

### Semantic textual similarity

#### [STSB-sk](https://huggingface.co/datasets/crabz/stsb-sk/tree/main)

- Machine translated by OPUS-en-sk model
- Sentence similarity dataset contains two sentences with a floating-point number between 0 and 5 as a target, where the highest number means higher similarity. The dataset contains train: 5 749, validation: 1 500 and test: 1 379 examples.
- Referenced from this [report](https://huggingface.co/ApoTro/slovak-t5-small/resolve/main/SlovakT5_report.pdf) by J. Agarský.

#### [Slovak STS Synthetic](https://huggingface.co/datasets/slovak-nlp/slovak-sts-synthetic)

- Pairs SlovakSum sentences with GPT-5-generated counterparts on a similarity scale from 0 to 5
- 4,926 training pairs and 298 test pairs scored by three annotators
- Gated access under CC BY-NC 4.0

Reference: Šuppa et al. (2026). [SkMTEB](https://aclanthology.org/2026.acl-long.2114/).

### Sentiment

#### [SentiSK](https://huggingface.co/datasets/TUKE-KEMT/senti-sk)

- Corpus of sentiment in Slovak social media.
- Manually annotated Slovak Facebook comments with negative, neutral, and positive labels
- The dataset card describes 34,006 collected comments. The linked Hugging Face release lists 23,825 rows.
- Author: Zuzana Sokolová

Reference: Zuzana, Sokolová, Harahus Maroš, Daniel Hládek, and Staš Ján. "Annotated Slovak Datasets for Toxicity, Hate Speech, and Sentiment Analysis." Jazykovedny Casopis 76, no. 1 (2025): 279-289.

#### [The Nuclear News V4 Dataset](https://huggingface.co/datasets/eoplumbum/v4_nuclear_power_articles)

- A multilingual dataset consisting of 33,104 unique news articles
- Sourced from 12 online news platforms across the Visegrád Group (V4) countries — Poland, Czech Republic, Slovakia, and Hungary — published between 1998 and 2025. The goal of the dataset is to analyze media narratives surrounding nuclear energy in Central Europe.
- 30 percent in Slovak
- Annotated by language modes for overall sentiment toward nuclear energy, sentiment of the headline (pessimistic ↔ optimistic), degree of sensationalism / alarmism in the headline

Reference: Nuclear News V4 Dataset. (2025). Available at: https://huggingface.co/datasets/eoplumbum/v4_nuclear_power_articles


#### [Sentiment Analysis Data for the Slovak Language](https://huggingface.co/datasets/DGurgurov/slovak_sa)

- 5k items
- positive and negative class

Reference: Samuel Pecar, Marian Simko, and Maria Bielikova. 2019. [Improving Sentiment Classification in Slovak Language](https://aclanthology.org/W19-3716/). In Proceedings of the 7th Workshop on Balto-Slavic Natural Language Processing, pages 114–119, Florence, Italy. Association for Computational Linguistics.

#### [Slovak_sentiment](https://huggingface.co/datasets/sepidmnorozy/Slovak_sentiment)

- Unknown/undocumented source
- positive/negative


#### [Twitter sentiment for 15 European languages](https://www.clarin.si/repository/xmlui/handle/11356/1054)

- source: Twitter
- 3 categories - positive, negative, neutral

Reference: Mozetič, I., Grčar, M., & Smailović, J. (2016). Twitter sentiment for 15 European languages. Slovenian language resource repository CLARIN.SI. Available at: http://hdl.handle.net/11356/1054

#### SentiGrade

- 1,588 Slovak Facebook comments annotated across five categories
- The original FIIT STU download page is unavailable.


#### [STS2-sk](https://github.com/kinit-sk/slovakbert-auxiliary/tree/main/sentiment_reviews)

- Machine translated
- Sentiment analysis dataset, binary classification task: positive sentiment, negative sentiment. It includes reviews from 7 categories with positive, neutral and negative sentiment labels.
- Source: [Slovakbert auxiliary repository](https://github.com/kinit-sk/slovakbert-auxiliary/tree/main/sentiment_reviews) by Matúš Pikuliak, Štefan Grivalský, Martin Konôpka, Miroslav Blšták, Martin Tamajka, Viktor Bachratý, Marián Šimko, Pavol Balážik, Michal Trnka, and Filip Uhlárik, 2021
- Referenced from this [report](https://huggingface.co/ApoTro/slovak-t5-small/resolve/main/SlovakT5_report.pdf) by J. Agarský.

Reference: Pikuliak, M., et al. (2022). [SlovakBERT: Slovak Masked Language Model](https://aclanthology.org/2022.findings-emnlp.530/). Findings of EMNLP 2022.

#### [sk csfd movie reviews](https://huggingface.co/datasets/fewshot-goes-multilingual/sk_csfd-movie-reviews)

- CSFD Movie Reviews
- 25k items
- sk-bench uses the [MTEB release](https://huggingface.co/datasets/mteb/slovak_movie_review_sentiment) for binary sentiment evaluation

Reference: van der Goot, R., et al. (2021). From Masked Language Modeling to Translation: Non-English Auxiliary Tasks Improve Zero-shot Spoken Language Understanding. In Proceedings of NAACL-HLT 2021, pp. 2479-2497. doi: [10.18653/v1/2021.naacl-main.197](https://doi.org/10.18653/v1/2021.naacl-main.197)

#### [Massive Multilingual Sentiment Corpora](https://huggingface.co/datasets/Brand24/mms)

- Collection of multiple datasets across various languages
- Contains also the data for Slovak
- positive (29K) / neutral (13K) / negative (14K) labels

### Hate Speech

#### [ToxicSK](https://huggingface.co/datasets/TUKE-KEMT/toxic-sk)

- Corpus of toxic speech in social networks
- The linked release contains 8,809 manually annotated Facebook comments with binary toxicity labels.
- Author: Zuzana Sokolová

Reference: Zuzana, Sokolová, Harahus Maroš, Daniel Hládek, and Staš Ján. "Annotated Slovak Datasets for Toxicity, Hate Speech, and Sentiment Analysis." Jazykovedny Casopis 76, no. 1 (2025): 279-289.

#### [Hate Speech Slovak](https://huggingface.co/datasets/TUKE-KEMT/hate_speech_slovak)

- 13k items
- Crowdsourced hate and offensive speech in Facebook comments
- binary classification

Reference: Zuzana, Sokolová, Harahus Maroš, Daniel Hládek, and Staš Ján. "Annotated Slovak Datasets for Toxicity, Hate Speech, and Sentiment Analysis." Jazykovedny Casopis 76, no. 1 (2025): 279-289.

### Fact Checking

#### [MultiClaim](https://github.com/kinit-sk/multiclaim)

- Multilingual fact checking database with Slovak part
- Contains 28k posts in 27 languages from social media, 206k fact-checks in 39 languages written by professional fact-checkers, as well as 31k connections between these two groups.

#### [Demagog](https://corpora.kiv.zcu.cz/fact-checking/) 

- 9.1k Czech, 2.8k Polish and 12.6k Slovak labeled claims with reasoning: demagog.zip (~16.5 MB)

#### [DemagogSK](https://huggingface.co/datasets/NaiveNeuron/DemagogSK)

- Demagog.sk Vyroky is a collection of fact-checked political statements scraped from Demagog.sk. Each record contains the original claim, the speaker, the fact-check verdict, and the supporting analysis written by the Demagog.sk editorial team.
- 20k Slovak fact checks

#### [qacg-sk](https://huggingface.co/datasets/ctu-aic/qacg-sk)

- Machine translated facts with evidence representend as references to Wikipedia pages.
- 350k items


### Biases

#### [GEST](https://github.com/kinit-sk/gest)

- GEST dataset used to measure gender-stereotypical reasoning in language models and machine translation systems.


### Instructions

#### [IFEval-SK](https://huggingface.co/datasets/slovak-nlp/ifeval-sk)

- 537 prompts adapted from IFEval to evaluate instruction following in Slovak
- Uses automatic checks adapted to Slovak for constraints such as output format, length, and keyword use

Reference: Šuppa et al. (2026). [sk-bench](https://aclanthology.org/2026.emnlp-main.2639/).

#### [SlovAlpaca](https://huggingface.co/datasets/blip-solutions/SlovAlpaca)

- Machine translation of the [Stanford Alpaca](https://github.com/tatsu-lab/stanford_alpaca)
- 40k annotations

#### [AYA Collection](https://huggingface.co/datasets/CohereLabs/aya_collection_language_split)

- 4.2 M records for the Slovak language
- Machine tanslated using the NLLB 3.3B model

#### [CohereLabs/xP3x](https://huggingface.co/datasets/CohereLabs/xP3x)

- xP3x (Crosslingual Public Pool of Prompts eXtended) is a collection of prompts & datasets across 277 languages & 16 NLP tasks
- the Slovak Part has 5.5 mil rows.
- https://arxiv.org/abs/2211.01786

#### [Trojsten Benchmark](https://github.com/gardenerik/trojsten-benchmark/tree/master)

- Collection of Slovak mathematical problems and solutions
- a Slovak-language dataset of 1,108 high-school competition problems with reference solutions across mathematics, physics, and programming,
- Source: Trojsten competition

### Named Entity Recognition

#### [Contextualized Language Model-based Named Entity Recognition in Slovak Texts](https://github.com/vidosuba/slovak-NER)

- Manually annotated set
- Diploma thesis at Commeius University
- PER, ORG, LOC, MISC annotations
- cca 7k sentences

#### [Universal NER (UNER) Slovak SNK](https://github.com/UniversalNER/UNER_Slovak-SNK)

- 8,48k train, 1k dev and 2k test sentences from Universal Dependencies
- Human annotated by 2 annotators as part of the [Universal NER](https://www.universalner.org/) project
- PER, ORG, LOC annotations
- [AYA Instruction format](https://huggingface.co/datasets/universalner/uner_llm_inst_slovak)

Reference: Zhou, W., et al. "Universal NER: A Gold-Standard Multilingual Named Entity Recognition Benchmark," arXiv preprint arXiv:2311.09122, 2023. https://arxiv.org/abs/2311.09122

#### [WikiGold](https://huggingface.co/datasets/NaiveNeuron/wikigoldsk)

- More than 10,000 manually annotated named entities from Slovak Wikipedia
- Repository: https://github.com/NaiveNeuron/WikiGoldSK

Reference: Šuba, D., Šuppa, M., Kubík, J., Hamerlik, E., & Takáč, M. (2023). [WikiGoldSK: Annotated Dataset, Baselines and Few-Shot Learning Experiments for Slovak Named Entity Recognition](https://arxiv.org/abs/2304.04026).

#### [DaMuEL](https://b2find.eudat.eu/dataset/68113207-3ac4-5d3f-9bc6-16e571879b23)

- A Large Multilingual Dataset for Entity Linking
- Slovak part has 41.0M tokens and 1366.4k entities
- named entity types (PER, ORG, LOC, EVENT, BRAND, WORK_OF_ART, MANUFACTURED)

Reference: Kubeša, D., & Straka, M. (2023). [DaMuEL: A Large Multilingual Dataset for Entity Linking](https://arxiv.org/abs/2306.09288).

#### [Polyglot NER](https://huggingface.co/datasets/rmyeid/polyglot_ner)

- automatically annotated Wikipedia for Named Entities
- massively multilingual
- Slovak part has 500k sentences.

Reference: Al-Rfou, R., Kulkarni, V., Perozzi, B., & Skiena, S. (2015). "Polyglot-NER: Massive multilingual named entity recognition," In Proceedings of the 2015 SIAM International Conference on Data Mining, pp. 586-594. https://arxiv.org/abs/1410.3791

#### [WikiANN](https://huggingface.co/datasets/unimelb-nlp/wikiann)

- annotation extracted from wikipedia links
- Slovak part has 40k sentences

Reference: Pan, X., Zhang, B., May, J., Nothman, J., Knight, K., & Ji, H. (2017). "Cross-lingual Name Tagging and Linking for 282 Languages," In Proceedings of ACL 2017, pp. 1946–1958. https://aclanthology.org/P17-1178/

#### [ju-bezdek/conll2003-SK-NER](https://huggingface.co/datasets/ju-bezdek/conll2003-SK-NER)

- Translated version of the original CONLL2003 dataset (translated from English to Slovak via Google translate)

Reference: Based on Tjong Kim Sang, E. F., & De Meulder, F. (2003). "Introduction to the CoNLL-2003 Shared Task: Language-Independent Named Entity Recognition," In Proceedings of CoNLL-2003, pp. 142-147. https://aclanthology.org/W03-0419/

#### [CNEC 2.0 cs2sk](https://www.juls.savba.sk/ner_en.html)

- CNEC 2.0 Czech model machine translated to Slovak & filtered
- CNEC entity hierarchy
- source: JÚĽŠ SAV

Reference: Based on Ševčíková, M., Žabokrtský, Z., & Krůza, O. (2007). "Named Entities in Czech: Annotating Data and Developing NE Tagger," In Text, Speech and Dialogue, pp. 188-195. Springer.


### Relation Extraction

#### [Multi-CrossRE](https://github.com/mainlp/CrossRE/tree/main/multi-crossre_data)

- Multilingual extension of the [English CrossRE benchmark](https://github.com/mainlp/CrossRE), with machine translations into 26 languages, including Slovak
- Entity and relation annotations across six domains: artificial intelligence, literature, music, news, politics, and natural science

Reference: Bassignana, E., Ginter, F., Pyysalo, S., van der Goot, R., & Plank, B. (2023). Multi-CrossRE: A Multi-Lingual Multi-Domain Dataset for Relation Extraction. In Proceedings of the 24th Nordic Conference on Computational Linguistics (NoDaLiDa), pp. 80–85. https://aclanthology.org/2023.nodalida-1.9/

### Spelling

#### [CHIBY](https://www.juls.savba.sk/errcorp.html)

- Corpus of spelling errors created from edits in Wikipedia
- spelling errors are sorted into 5 categories

#### [CHIBY Classification](https://huggingface.co/datasets/slovak-nlp/chiby-classification)

- Binary sentence correctness benchmark derived from CHIBY, covering spelling, diacritics, and capitalization
- 3,432 labeled sentences from 1,716 reviewed pairs. Gated access under CC BY-SA 4.0.

Reference: Šuppa et al. (2026). [sk-bench](https://aclanthology.org/2026.emnlp-main.2639/).

### Summarization

#### [Eur Lex Sum](https://huggingface.co/datasets/dennlinger/eur-lex-sum/viewer/slovak)

- Multilingual Summarization Dataset
- Slovak part has 1.3k rows.

Reference: Aumiller, D., Choubey, P. K., & Gertz, M. (2022). "EUR-Lex-Sum: A Multi- and Cross-lingual Dataset for Long-form Summarization in the Legal Domain," In Proceedings of EMNLP 2022, pp. 7626-7639. https://aclanthology.org/2022.emnlp-main.519/

#### [SlovakSum](https://huggingface.co/datasets/NaiveNeuron/slovaksum)

- Approximately 207,000 articles with headlines and short summaries from multiple Slovak news outlets

Reference: Ondrejová, V., & Šuppa, M. (2024). [SlovakSum: A Large Scale Slovak Summarization Dataset](https://aclanthology.org/2024.lrec-main.1298/). LREC-COLING 2024, pp. 14916–14922.

#### [SMESum](https://huggingface.co/datasets/NaiveNeuron/SMESum)

- Reproduction of the 2020 SME news corpus with 80,003 articles
- The headline and introduction together form the reference summary

Reference: Šuppa, M., & Adamec, J. (2020). [A Summarization Dataset of Slovak News Articles](https://aclanthology.org/2020.lrec-1.830/). LREC 2020, pp. 6725–6730.

#### [Slovak Gigaword](https://huggingface.co/datasets/Plasmoxy/gigatrue-slovak)

- Synthetic [Gigaword](https://www.tensorflow.org/datasets/catalog/gigaword) dataset translated to Slovak using [SeamlessM4T-v2](https://huggingface.co/docs/transformers/en/model_doc/seamless_m4t_v2).
- 3,974,454 examples across all splits
- Same as https://huggingface.co/datasets/Plasmoxy/gigatrue but translated to Slovak.

Reference: Based on Napoles, C., Gormley, M., & Van Durme, B. (2012). "Annotated Gigaword," In Proceedings of the Joint Workshop on Automatic Knowledge Base Construction and Web-scale Knowledge Extraction (AKBC-WEKEX), pp. 95-100. https://aclanthology.org/W12-3018/

#### [FMI_Summarization](https://huggingface.co/datasets/FMISummarization/FMI_Summarization)

- 1788 record for the Slovak language
- Dataset created from European laws - EurLex

Reference: Zmiycharov, V., Tsonkov, T., & Koychev, I. (2024). [EurLexSummarization](https://aclanthology.org/2024.clib-1.22/). CLIB 2024.

### Natural Language Inference

#### [ANLI_SK](https://huggingface.co/datasets/ivykopal/anli_sk)

- 103K samples
- Translated version of [ANLI](https://huggingface.co/datasets/facebook/anli) using the Google Translate

#### [NLI-SK-annotated](https://huggingface.co/datasets/NaiveNeuron/NLI-SK-annotated)

- 800 Slovak premise–hypothesis pairs with handwritten hypotheses and human labels
- Gated access

Reference: Šuppa et al. (2026). [SkMTEB](https://aclanthology.org/2026.acl-long.2114/).

### Topic Classification

#### [Sib-200](https://huggingface.co/datasets/mteb/sib200)

- Topic classification dataset consisting of 205 languages
- 1K samples with 7 categories (science, geography, entertainment, politics, health, travel, sports)
- Data obtained from the FLORES-200

Reference: Adelani, D. I., et al. (2024). [SIB-200: A Simple, Inclusive, and Big Evaluation Dataset for Topic Classification in 200+ Languages and Dialects](https://aclanthology.org/2024.eacl-long.14/). EACL 2024.

#### [Pravda.sk URL-based Clustering Dataset](https://huggingface.co/datasets/NaiveNeuron/pravda-sk-url-clustering)

- This dataset contains 15,000 Slovak news articles categorized by their URL structure. Articles are organized into 50 categories across 11 subdomains, providing a hierarchical classification based on editorial decisions.

#### [Pravda.sk Tag-based Clustering](https://huggingface.co/datasets/NaiveNeuron/pravda-sk-tag-clustering)

- 15,000 Slovak news articles grouped into 50 thematic categories derived from article tags

Reference: Šuppa et al. (2026). [SkMTEB](https://aclanthology.org/2026.acl-long.2114/).

#### [SlovakSum URL-based Clustering](https://huggingface.co/datasets/mteb/SlovakSumURLClustering)

- 10,871 SlovakSum news articles grouped into 12 editorial categories based on URL structure
- MTEB release of the [kiviki/slovaksum-url-clustering dataset](https://huggingface.co/datasets/kiviki/slovaksum-url-clustering)

Reference: Šuppa et al. (2026). [SkMTEB](https://aclanthology.org/2026.acl-long.2114/).

### Keyphrase Extraction

#### [SlovKE](https://huggingface.co/datasets/NaiveNeuron/SlovKE)

- 227,432 Slovak scientific abstracts with author-assigned keyphrases scraped from the Slovak Central Register of Theses
- Benchmarked with unsupervised baselines (YAKE, TextRank, KeyBERT with SlovakBERT) and KeyLLM (GPT-3.5-turbo)
- The evaluation code repository cited in the paper is currently unavailable.

Reference: Števaňák, D., & Šuppa, M. (2026). [SlovKE: A Large-Scale Dataset and LLM Evaluation for Slovak Keyphrase Extraction](https://arxiv.org/abs/2603.15523).

