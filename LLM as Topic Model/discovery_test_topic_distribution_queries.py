from pathlib import Path
import argparse
import json
import time
import pandas as pd
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams
from transformers import AutoTokenizer

# ============================================================
# Configuration
# ============================================================

# Main directory: the folder of this script (it holds data/ and outputs/).
RAID_DIR = Path(__file__).resolve().parent

# Shared RAID input data.
DATA_DIR = RAID_DIR / "data"

# Command-line arguments

parser = argparse.ArgumentParser()

parser.add_argument(
    "--model-key",
    type=str,
    required=True,
    choices=["qwen3_8b", "qwen3_14b"],
    help="Qwen model to use.")

parser.add_argument(
    "--top-k",
    type=int,
    required=True,
    help="Number of highest-frequency topics to use.")

parser.add_argument(
    "--topic-method",
    type=str,
    default="original",
    choices=["original", "semantic"],
    help="Topic method: original topics or semantic clusters.")

parser.add_argument(
    "--split",
    type=str,
    required=True,
    choices=["discovery", "test"],
    help="Dataset split to process.")

parser.add_argument(
    "--sample-n-source-ids",
    type=int,
    default=None,
    help="Optional number of source_ids for a small smoke-test run.")

args = parser.parse_args()

MODEL_KEY = args.model_key
TOP_K_TOPICS = args.top_k
TOPIC_METHOD = args.topic_method
RUN_SPLIT = args.split
SAMPLE_N_SOURCE_IDS = args.sample_n_source_ids

SPLIT_INPUT_PATHS = {
    "discovery": DATA_DIR / "discovery_llm_input.csv",
    "test": DATA_DIR / "test_llm_input.csv",}

INPUT_PATH = SPLIT_INPUT_PATHS[RUN_SPLIT]

if TOP_K_TOPICS <= 0:
    raise ValueError(
        "TOP_K_TOPICS must be a positive integer.")

# Model configuration
MODEL_CONFIGS = {
    "qwen3_8b": "Qwen/Qwen3-8B",
    "qwen3_14b": "Qwen/Qwen3-14B",}

LLM_MODEL_NAME_OR_PATH = MODEL_CONFIGS[MODEL_KEY]

# Model-specific input and output paths
OUTPUT_BASE_DIR = RAID_DIR / "outputs" / MODEL_KEY

if TOPIC_METHOD == "semantic":
    FIXED_TOPICS_PATH = (OUTPUT_BASE_DIR/ "semantic_clustering"/ "results"/ "semantic_cluster_counts.csv")
    TOPIC_DISTRIBUTION_DIR = (OUTPUT_BASE_DIR/ "semantic_clustering"/ "topic_distribution")

else:
    FIXED_TOPICS_PATH = (OUTPUT_BASE_DIR/ "topic_discovery"/ "merged_topic_counts.csv")
    TOPIC_DISTRIBUTION_DIR = (OUTPUT_BASE_DIR/ "topic_distribution")

# Each model, topic method, K, and split gets its own output directory.
OUTPUT_DIR = (TOPIC_DISTRIBUTION_DIR/ f"top_{TOP_K_TOPICS:04d}"/ RUN_SPLIT)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Sampling / batching configuration

# Used only if SAMPLE_N_SOURCE_IDS is not None.
RANDOM_SAMPLE_SOURCE_IDS = True
RANDOM_STATE = 1997

# One source_id per batch, usually about five documents.
BATCH_SIZE_SOURCE_IDS = 1

# Skip completed batches so interrupted jobs can resume.
SKIP_EXISTING_BATCHES = True

# ============================================================
# Load fixed topic list
# ============================================================

def load_fixed_topics() -> pd.DataFrame:
    # Load the full maximum topic list created after discovery.
    topic_pool = pd.read_csv(FIXED_TOPICS_PATH)

    # Sort topics by discovery frequency.
    topic_pool = (
        topic_pool
        .sort_values(
            ["n_documents", "topic"],
            ascending=[False, True]
        ).reset_index(drop=True))

    # Select the requested top-K topics for the current run.
    fixed_topics = (topic_pool.head(TOP_K_TOPICS).copy().reset_index(drop=True))

    # Stop if the source file contains fewer topics than requested.
    if len(fixed_topics) != TOP_K_TOPICS:
        raise ValueError(
            f"Expected {TOP_K_TOPICS} topics, "
            f"but found only {len(fixed_topics)}.")

    # Keep only the columns needed for this stage.
    fixed_topics = fixed_topics[["topic_id", "topic", "n_documents"]].copy()
    return fixed_topics

def format_topic_list_for_prompt(
    fixed_topics: pd.DataFrame,
    batch_id: int
) -> str:
    # Use a different but reproducible topic order for each batch.
    shuffled_topics = (
        fixed_topics
        .sample(
            frac=1,
            random_state=RANDOM_STATE + batch_id
        ).reset_index(drop=True))

    lines = []

    # Format each allowed topic with its ID and exact name.
    for row in shuffled_topics.itertuples(index=False):
        lines.append(f'topic_id={row.topic_id} | topic="{row.topic}"')

    # Join all topic lines into one text block.
    return "\n".join(lines)

# ============================================================
# Prompt construction
# ============================================================

def build_distribution_prompt(
    document_text: str,
    fixed_topics: pd.DataFrame,
    batch_id: int
) -> str:
    # Format the allowed topics in a shuffled order for this batch.
    topic_list_text = format_topic_list_for_prompt(
        fixed_topics=fixed_topics,
        batch_id=batch_id)

    prompt = f"""
Return only a valid JSON object that can be parsed by json.loads in Python.

Context:
Act as a semantic topic distribution model for the following document.
You are given a closed list of allowed topics.
The topic IDs and the order of the topics are completely arbitrary and do not
indicate importance.

Task:
Assign a probability distribution over the allowed topics that are
meaningfully present in the document.

Instructions:
Consider every topic in the allowed-topic list.
Select only topics that describe the document's main subject or a substantial
recurring theme, not topics suggested only by isolated words.
Interpret every topic name as one complete semantic concept.
If one or more topics are directly supported, return only those topics.
Only if no topic is directly supported, return the topic or topics that are
the closest semantic matches to the document as a whole.
Use only exact topic names from the allowed-topic list.
Return each selected topic at most once.
Never return topics with zero probability.
The weights must sum exactly to 1.0.
Always return at least one topic.
Do not include explanations, markdown, comments, or text outside the JSON object.

Input:
Allowed topics:
{topic_list_text}

Document:
{document_text}

Output:
Return a JSON object containing one "topic_distribution" array.
Each item in the array must contain:
- "topic": the exact topic name from the allowed-topic list
- "weight": the probability as a string with exactly three decimal places
""".strip()
    
    return prompt

# ============================================================
# vLLM query
# ============================================================

# Load the tokenizer used to build Qwen's chat-formatted prompts.
tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_NAME_OR_PATH)

# Initialize the model with the same settings used in topic discovery.
llm_engine = LLM(
    model=LLM_MODEL_NAME_OR_PATH,
    max_model_len=40960,
    gpu_memory_utilization=0.92,)

def build_sampling_params(
    fixed_topics: pd.DataFrame
) -> SamplingParams:
    # These are the only topic names that Qwen is allowed to generate.
    allowed_topic_names = fixed_topics["topic"].tolist()

    # Allowed positive probability values from 0.001 to 1.000.
    allowed_weights = [f"{i / 1000:.3f}" for i in range(1, 1001)]
    
    # Enforce the exact JSON structure and restrict "topic"
    # to the closed list of allowed topic names.
    topic_distribution_schema = {
        "type": "object",
        "properties": {
            "topic_distribution": {
                "type": "array",
                "minItems": 1,
                "maxItems": TOP_K_TOPICS,
                "items": {
                    "type": "object",
                    "properties": {
                        "topic": {
                            "type": "string",
                            "enum": allowed_topic_names,
                        },
                        "weight": {
                            "type": "string",
                            "enum": allowed_weights,    
                        },
                    },
                    "required": [
                        "topic",
                        "weight",
                    ],
                    "additionalProperties": False,
                },
            },
        },
        "required": [
            "topic_distribution",
        ],
        "additionalProperties": False,
    }

    structured_outputs_params = StructuredOutputsParams(
        json=topic_distribution_schema)

    return SamplingParams(
        temperature=0.7,
        seed=1997,
        max_tokens=32768,
        structured_outputs=structured_outputs_params,)

def add_topic_ids_to_response(
    raw_response: str,
    fixed_topics: pd.DataFrame
) -> str:
    # Parse the structured JSON returned by Qwen.
    response_data = json.loads(raw_response)

    # Create the deterministic mapping from exact topic name to topic ID.
    topic_to_id = dict(zip(fixed_topics["topic"],fixed_topics["topic_id"]))

    enriched_distribution = []

    for item in response_data["topic_distribution"]:
        topic_name = item["topic"]

        # Ignore an unrecognized topic instead of stopping the run.
        if topic_name not in topic_to_id:
            continue

        enriched_distribution.append({
            "topic_id": int(topic_to_id[topic_name]),
            "topic": topic_name,
            "weight": float(item["weight"]),
        })

    enriched_response = {"topic_distribution": enriched_distribution}

    return json.dumps(enriched_response,ensure_ascii=False,indent=2)

def query_llm_distribution(
    document_text: str,
    fixed_topics: pd.DataFrame,
    batch_id: int,
    sampling_params: SamplingParams
) -> str:
    # Build the user prompt with the shuffled topic order for this batch.
    user_prompt = build_distribution_prompt(
        document_text=document_text,
        fixed_topics=fixed_topics,
        batch_id=batch_id)

    # Wrap the prompt in Qwen's expected chat structure.
    messages = [{"role": "user", "content": user_prompt}]

    # Apply the official Qwen chat template and disable thinking mode.
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False)

    # Query the model and keep the original raw response.
    outputs = llm_engine.generate([prompt], sampling_params)

    completion = outputs[0].outputs[0]
    raw_response = completion.text

    try:
        enriched_response = add_topic_ids_to_response(
            raw_response=raw_response.strip(),
            fixed_topics=fixed_topics
        )

    except json.JSONDecodeError:
        print(
            f"JSONDecodeError | "
            f"finish_reason={completion.finish_reason} | "
            f"output_tokens={len(completion.token_ids)}",
            flush=True,
        )
        print(
            f"response_end={repr(raw_response[-500:])}",
            flush=True,
        )

        enriched_response = json.dumps(
            {"topic_distribution": []},
            ensure_ascii=False,
            indent=2,
        )

    return enriched_response

# ============================================================
# Data loading
# ============================================================

def load_split_sample() -> pd.DataFrame:
    # Load the selected split input file.
    df = pd.read_csv(INPUT_PATH).reset_index(drop=True)

    # Keep source_id groups together.
    # This does not change source_id or query_id values.
    df = (
        df
        .sort_values(["source_id", "model", "query_id"])
        .reset_index(drop=True))

    # Full run mode:
    # If SAMPLE_N_SOURCE_IDS is None, use the full selected split.
    if SAMPLE_N_SOURCE_IDS is None:
        return df

    all_source_ids = df["source_id"].drop_duplicates()

    # Select a reproducible random sample of source_ids.
    if RANDOM_SAMPLE_SOURCE_IDS:
        selected_source_ids = (
            all_source_ids
            .sample(
                n=min(SAMPLE_N_SOURCE_IDS, len(all_source_ids)),
                random_state=RANDOM_STATE
            ).tolist())

    # Otherwise, select the first source_ids in the sorted data.
    else:
        selected_source_ids = (
            all_source_ids
            .iloc[:SAMPLE_N_SOURCE_IDS]
            .tolist())

    # Keep all documents belonging to the selected source_ids.
    df_sample = df[df["source_id"].isin(selected_source_ids)].copy()

    # Restore a consistent order after filtering.
    df_sample = (
        df_sample
        .sort_values(["source_id", "model", "query_id"])
        .reset_index(drop=True))

    return df_sample

# ============================================================
# Batch iterator by source_id
# ============================================================

def iter_batches_by_source_id(df: pd.DataFrame, batch_size_source_ids: int):
    source_ids = df["source_id"].unique().tolist()

    for start in range(0, len(source_ids), batch_size_source_ids):
        batch_id = start // batch_size_source_ids
        batch_source_ids = source_ids[start:start + batch_size_source_ids]

        batch_df = df[df["source_id"].isin(batch_source_ids)].copy()

        yield batch_id, batch_source_ids, batch_df

# ============================================================
# Run one batch
# ============================================================

def run_one_batch(
    batch_id: int,
    batch_df: pd.DataFrame,
    fixed_topics: pd.DataFrame,
    sampling_params: SamplingParams
) -> pd.DataFrame:

    # Store one output row for each document in the batch.
    results = []

    # Query the model separately for every document.
    for row in batch_df.itertuples(index=False):

        raw_response = query_llm_distribution(
            document_text=row.doc_text_for_llm,
            fixed_topics=fixed_topics,
            batch_id=batch_id,
            sampling_params=sampling_params
        )

        # Save document identifiers and the original model response.
        results.append({
            "split": RUN_SPLIT,
            "batch_id": batch_id,
            "query_id": row.query_id,
            "source_id": row.source_id,
            "original_prompt": row.prompt,
            "model": row.model,
            "doc_text_for_llm": row.doc_text_for_llm,
            "raw_response": raw_response,
        })

    # Convert all document results from this batch into a DataFrame.
    return pd.DataFrame(results)


# ============================================================
# Timing records
# ============================================================

def save_batch_time(timing_path: Path, timing_record: dict) -> None:
    timing_df = pd.DataFrame([timing_record])

    if timing_path.exists():
        timing_df.to_csv(timing_path, mode="a", header=False, index=False)
    else:
        timing_df.to_csv(timing_path, index=False)

# ============================================================
# Main
# ============================================================

def main() -> None:
    print("Starting fixed-topic document distribution run",flush=True)

    # Load the selected top-K topic list.
    fixed_topics = load_fixed_topics()

    # Build one structured-output configuration for the entire run.
    sampling_params = build_sampling_params(fixed_topics=fixed_topics)

    # Save the exact topic list used in this run.
    selected_topics_path = (OUTPUT_DIR / "selected_fixed_topics.csv")
    fixed_topics.to_csv(selected_topics_path,index=False,encoding="utf-8-sig")

    # Load the selected split documents.
    df = load_split_sample()

    print(
        f"Running {RUN_SPLIT} on {len(df)} documents, "
        f"{df['source_id'].nunique()} source_ids, "
        f"top {TOP_K_TOPICS} topics",
        flush=True)

    # Create the directory for individual batch files.
    batch_output_dir = OUTPUT_DIR / "batches"
    batch_output_dir.mkdir(parents=True,exist_ok=True)

    # Save the runtime of each newly completed batch.
    timing_path = OUTPUT_DIR / "batch_times.csv"

    for batch_id, batch_source_ids, batch_df in iter_batches_by_source_id(
        df=df,
        batch_size_source_ids=BATCH_SIZE_SOURCE_IDS):
        # Define the output file for the current batch.
        output_path = (
            batch_output_dir
            / f"docs_dist_{RUN_SPLIT}_batch_{batch_id:04d}.csv")

        # Skip batches that were already completed.
        if SKIP_EXISTING_BATCHES and output_path.exists():
            if batch_id % 50 == 0:
                print(f"Completed up to batch {batch_id}",flush=True)
            continue

        start_time = time.perf_counter()

        # Query Qwen for all documents in the current batch.
        batch_results = run_one_batch(
            batch_id=batch_id,
            batch_df=batch_df,
            fixed_topics=fixed_topics,
            sampling_params=sampling_params)

        # Save the raw model responses immediately.
        batch_results.to_csv(
            output_path,
            index=False,
            encoding="utf-8-sig")

        runtime_seconds = (time.perf_counter() - start_time)

        # Save timing information for the current batch.
        save_batch_time(
            timing_path,
            {
                "split": RUN_SPLIT,
                "batch_id": batch_id,
                "n_documents": len(batch_df),
                "n_source_ids": len(batch_source_ids),
                "runtime_seconds": runtime_seconds,
            }
        )

        if batch_id % 50 == 0:
            print(f"Completed up to batch {batch_id}",flush=True)

    print("Finished fixed-topic document distribution run",flush=True)
    print(f"Split: {RUN_SPLIT}",flush=True)
    print(f"Output directory: {OUTPUT_DIR}",flush=True)


if __name__ == "__main__":
    main()
