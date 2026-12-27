# Topic-Controlled Authorship Attribution of LLM-Generated Text

This repository holds the code of the M.Sc. thesis "Topic-Controlled Authorship Attribution of LLM-Generated Text" by Ido Shalom (Department of Statistics and Data Science, The Hebrew University of Jerusalem).<br>
The thesis itself is in the file `Thesis.pdf`.

The task is to decide which of five language models generated a given document.<br>
The method of the thesis first represents the topic of every document, then estimates for every language model a word distribution within every topic (a topic-conditioned fingerprint), and attributes a new document to the model under which its words are most likely.<br>
The experiments are run on the RAID dataset.

## Installation

The code was written in Python 3.10.0.<br>
Two environments were used, because BERTopic needs different library versions.

```
pip install -r requirements.txt            # all notebooks except the two BERTopic notebooks
pip install -r requirements-bertopic.txt   # the two BERTopic notebooks and Embedding Data/compute_embeddings.py
```

The notebooks are opened with Jupyter or with VS Code.<br>
The three scripts in `LLM as Topic Model/` also need vLLM and transformers, which were installed on the computing cluster and are not listed in the requirements files.

Two more things are needed before running:

1. **The RAID dataset.** It is loaded inside the notebooks with `from raid.utils import load_data` (the `raid-bench` package), which downloads the data on the first call.
2. **The fastText language identification model.** Download `lid.176.bin` from https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin and place it in the main folder of the repository.

Run every notebook from the folder in which it is located.<br>
All paths in the code are relative to that folder.

## Usage example

Open `LDA - RAID for Thesis.ipynb` and run all the cells.<br>
The notebook loads RAID, selects the five language models, filters and splits the data, fits LDA with 50 topics, estimates the fingerprints and attributes the test documents.<br>
The last part prints the accuracy on the test set, 71.10%, which is the LDA row of Table 1 in the thesis.<br>
The notebook also saves the prediction of every test document in `RAID Length Analysis/` and the topic vectors in `RAID Topic Vectors/`, where the later notebooks read them.

All the notebooks are uploaded with their outputs, so the results can also be read without running anything.

## Contents

### The methods of the main experiment (main folder)

| Notebook | Role in the thesis |
|---|---|
| `LDA - K Search.ipynb` | Selection of the number of LDA topics by cross-validation (Section 5.3.1) |
| `LDA - RAID for Thesis.ipynb` | The method with LDA as the topic representation (Section 5.3.1) |
| `BERTopic - Hyperparameter.ipynb` | Selection of the BERTopic hyperparameters by cross-validation (Section 5.3.2) |
| `BERTopic - RAID for Thesis.ipynb` | The method with BERTopic as the topic representation (Section 5.3.2) |
| `LLM as Topic Model/` | The method with LLMTopic as the topic representation (Section 5.3.3), see below |
| `Domain as Topic - RAID for Thesis.ipynb` | Domain as Topic (Section 5.3.4) |
| `No-Topic - RAID for Thesis.ipynb` | No-Topic (Section 5.3.4) |
| `Linear SVM - C Search.ipynb` | Selection of C for the linear classifier by cross-validation (Section 5.3.4) |
| `Linear SVM - RAID for Thesis.ipynb` | TF-IDF with a Linear SVM (Section 5.3.4) |

### The analyses of the results

| Notebook | Role in the thesis |
|---|---|
| `RAID Confidence Intervals/Confidence Intervals - RAID.ipynb` | Confidence intervals of the test accuracies and of the differences between methods (Section 5.4.1) |
| `RAID Length Analysis/Combined Length Analysis-RAID.ipynb` | Accuracy as a function of document length |
| `RAID - Fingerprint Interpretability.ipynb` | The fingerprints of the five language models within one topic |
| `LLM as Topic Model/Topic-Domain Analysis - RAID.ipynb` | The relation between the LLMTopic topics and the RAID domains |
| `RAID Topic Vectors/Topic Vector Only Classifier - RAID.ipynb` | A classifier that sees only the topic vector (Appendix B) |

### The complementary experiments (Section 5.5)

| Folder | Role in the thesis |
|---|---|
| `RAID Topic-Aware SVM/` | The linear classifier with topic and word interaction features, with the RAID domains and with the LDA topics as the topic.<br>For each of the two there is a C search notebook and a final notebook. |
| `RAID Skewed Training/` | Training sets in which the domain is related to the language model (details in Appendix F).<br>Run `Data Preparation` first.<br>Then run `LDA K Search` and `LDA`, and only after them `Topic-Aware SVM C Search` and `Topic-Aware SVM`, which read the topic vectors that the `LDA` notebook saves.<br>`Linear SVM C Search` and `Linear SVM` can be run at any point after `Data Preparation`.<br>Each final notebook reads the result file that its search notebook saves, and these three result files are included. |

### LLMTopic (`LLM as Topic Model/`)

The process has the following steps, in this order.<br>
The steps that query Qwen3 need a GPU and were run on a computing cluster.<br>
Every step is run once for each version of Qwen3 (`qwen3_14b` and `qwen3_8b`).

1. `LLM Qwen - RAID for Thesis.ipynb`, first part: prepares the input files of Qwen3 in `data/`.
2. `topic_discovery_queries.py`: Qwen3 proposes topics for the discovery documents (Prompt 1).
3. `check_topic_discovery.ipynb`: checks the answers and cleans the topic labels.
4. Semantic clustering of the topic labels (Prompt 3).<br>
   `Prompts.md` gives the prompt for both versions of Qwen3, and describes the three prompts of the process (Appendix D of the thesis).
5. `check_semantic_clustering.ipynb`: checks the clusters and ranks them.<br>
   The first $K$ clusters are the fixed topics.
6. `fixed_topic_distribution_queries.py` (training documents) and `discovery_test_topic_distribution_queries.py` (discovery and test documents): Qwen3 assigns every document weights over the fixed topics (Prompt 2).
7. `check_topic_distribution.ipynb` and `check_discovery_test_topic_distribution.ipynb`: check the answers and apply the output adjustment.
8. `LLM Topics - K Selection CV.ipynb`: selects the number of topics $K$ by cross-validation.<br>
   Steps 6 and 7 are run for every candidate $K$ before it.
9. `LLM Qwen - RAID for Thesis.ipynb`, the rest of the notebook: estimates the fingerprints and attributes the test documents.<br>
   The version of Qwen3 is selected in the notebook with `TOPIC_MODEL_KEY`.

The scripts are run as follows, here for Qwen3-14B with 130 topics:

```
python topic_discovery_queries.py --model-key qwen3_14b
python fixed_topic_distribution_queries.py --model-key qwen3_14b --topic-method semantic --top-k 130
python discovery_test_topic_distribution_queries.py --model-key qwen3_14b --topic-method semantic --top-k 130 --split discovery
python discovery_test_topic_distribution_queries.py --model-key qwen3_14b --topic-method semantic --top-k 130 --split test
```

`outputs/qwen3_14b/` and `outputs/qwen3_8b/` hold the saved results of steps 2 to 7: the discovered topics, the input and the result of the semantic clustering, and the adjusted topic assignments for the selected number of topics (130 for Qwen3-14B, 40 for Qwen3-8B).<br>
With these files, step 9 can be run without a GPU.

## Order of running

1. The notebooks of the methods can be run independently of each other.<br>
   Each of them saves the predictions of the test documents in `RAID Length Analysis/`, and the topic-based ones also save topic vectors in `RAID Topic Vectors/`.
2. BERTopic is run in three steps: run `BERTopic - RAID for Thesis.ipynb` up to the cell that saves the documents in `Embedding Data/`, run `Embedding Data/compute_embeddings.py`, and then continue the notebook.<br>
   `BERTopic - Hyperparameter.ipynb` reads the same embeddings, so it is run after the first two steps.
3. `RAID - Fingerprint Interpretability.ipynb` is run after `LLM Qwen - RAID for Thesis.ipynb`, which saves the fingerprints it reads.<br>
   `Topic Vector Only Classifier - RAID.ipynb` needs the topic vectors of both versions of Qwen3, so the LLMTopic notebook is run once for each version before it.
4. `Topic Vector Only Classifier - RAID.ipynb` and `Topic-Aware SVM (LDA) - RAID.ipynb` are run after the notebooks of the methods, since they read the saved topic vectors.
5. The notebooks of the length analysis and of the confidence intervals only read the prediction files in `RAID Length Analysis/`.<br>
   These files are included, so both notebooks can be run directly.

## Files that are not included

The following files are created by the code and are not uploaded, mostly because of their size: the document embeddings, the topic vectors, the fingerprints of LLMTopic, the intermediate files of the hyperparameter searches, and the texts of RAID.

The raw answers of Qwen3 are not included, and the topic assignments are included only for the selected number of topics.<br>
Therefore the four `check_` notebooks and `LLM Topics - K Selection CV.ipynb` can be run only after the scripts that query Qwen3 are run.<br>
Their saved outputs show the results.

The figures in the thesis are restyled versions of the plots that the notebooks produce, with the same data.

## Contact

Ido Shalom, idoshalom1997@gmail.com
