# Prompts of LLMTopic

The three prompts of the LLMTopic process (Section 5.3.3 of the thesis) appear in Appendix D of the thesis.

- **Prompt 1 (topic discovery)** and **Prompt 2 (assignment with weights)** were given to Qwen3. Their text is in the scripts `topic_discovery_queries.py`, `fixed_topic_distribution_queries.py` and `discovery_test_topic_distribution_queries.py`.
- **Prompt 3 (semantic clustering)** was given to Claude Fable 5.1, once for each version of Qwen3, together with the file `outputs/<version>/semantic_clustering/input/merged_topic_vocab.csv`. The two versions of the prompt are given below. They differ only in the number of topics and in the name of the output file. The results are in `outputs/<version>/semantic_clustering/results/`.

## Prompt 3 - Qwen3-14B version

```
I have attached a CSV containing 6,406 topics discovered by a language model. Each topic has a unique topic_id and a topic label.
Your task is to perform GLOBAL SEMANTIC CLUSTERING of the entire topic vocabulary.
Use your semantic understanding to organize all topics into meaningful, coherent clusters.

Clustering principles:
- Consider all 6,406 topics as one global clustering problem.
- You have complete freedom to determine the number of clusters and their semantic granularity.
- Group topics based on their semantic meaning and conceptual relationships.
- Prioritize semantic coherence. Do not force unrelated topics into the same cluster. Clusters may be small or contain a single topic if no meaningful grouping exists.
- Every original topic must be assigned to exactly one cluster, with no omissions or duplicate assignments.
- Give each cluster a concise, meaningful, and unique English name consisting of one or two words maximum.
- Do not use embeddings, K-Means, external clustering models, or algorithmic similarity heuristics. Clustering decisions must come from your own language-model reasoning.
- Python may be used for reading, writing, formatting, and validating files, but not for determining semantic assignments.
- Perform the clustering globally, not as independent batches.

Required output:
Generate only one downloadable CSV file named semantic_topic_clusters_14b.csv.
- Each column represents one semantic cluster, with its name as the column header.
- Under each column, list all original topics assigned to that cluster.
- Each cell must contain the original topic ID and label in the format topic_id | topic.
- Preserve all original topic IDs and labels exactly as provided.
- Clusters may contain different numbers of topics; leave unused cells empty.

Validation:
Before delivering the file, programmatically verify that all 6,406 original topic IDs appear exactly once, with no missing, duplicated, or invented IDs, and that their original labels are preserved.

Final response:
Provide only the downloadable CSV file. Do not include explanations, summaries, statistics, or descriptions of your clustering process.
```

## Prompt 3 - Qwen3-8B version

```
I have attached a CSV containing 9,553 topics discovered by a language model. Each topic has a unique topic_id and a topic label.
Your task is to perform GLOBAL SEMANTIC CLUSTERING of the entire topic vocabulary.
Use your semantic understanding to organize all topics into meaningful, coherent clusters.

Clustering principles:
- Consider all 9,553 topics as one global clustering problem.
- You have complete freedom to determine the number of clusters and their semantic granularity.
- Group topics based on their semantic meaning and conceptual relationships.
- Prioritize semantic coherence. Do not force unrelated topics into the same cluster. Clusters may be small or contain a single topic if no meaningful grouping exists.
- Every original topic must be assigned to exactly one cluster, with no omissions or duplicate assignments.
- Give each cluster a concise, meaningful, and unique English name consisting of one or two words maximum.
- Do not use embeddings, K-Means, external clustering models, or algorithmic similarity heuristics. Clustering decisions must come from your own language-model reasoning.
- Python may be used for reading, writing, formatting, and validating files, but not for determining semantic assignments.
- Perform the clustering globally, not as independent batches.

Required output:
Generate only one downloadable CSV file named semantic_topic_clusters_8b.csv.
- Each column represents one semantic cluster, with its name as the column header.
- Under each column, list all original topics assigned to that cluster.
- Each cell must contain the original topic ID and label in the format topic_id | topic.
- Preserve all original topic IDs and labels exactly as provided.
- Clusters may contain different numbers of topics; leave unused cells empty.

Validation:
Before delivering the file, programmatically verify that all 9,553 original topic IDs appear exactly once, with no missing, duplicated, or invented IDs, and that their original labels are preserved.

Final response:
Provide only the downloadable CSV file. Do not include explanations, summaries, statistics, or descriptions of your clustering process.
```
