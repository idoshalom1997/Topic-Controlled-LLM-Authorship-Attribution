from pathlib import Path
import time
import json
import pandas as pd
import argparse
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

# ============================================================
# Configuration
# ============================================================

# Main directory: the folder of this script (it holds data/ and outputs/).
BASE_DIR = Path(__file__).resolve().parent

# Shared RAID input data.
DATA_DIR = BASE_DIR / "data"

# Discovery input file.
DISCOVERY_INPUT_PATH = DATA_DIR / "discovery_llm_input.csv"


# Command-line arguments
parser = argparse.ArgumentParser()

parser.add_argument(
    "--model-key",
    type=str,
    required=True,
    choices=["qwen3_8b", "qwen3_14b"],
    help="Qwen model to use.")

args = parser.parse_args()
MODEL_KEY = args.model_key


# Model configuration
MODEL_CONFIGS = {
    "qwen3_8b": "Qwen/Qwen3-8B",
    "qwen3_14b": "Qwen/Qwen3-14B",}

LLM_MODEL_NAME_OR_PATH = MODEL_CONFIGS[MODEL_KEY]

# Model-specific discovery output directory.
OUTPUT_DIR = (BASE_DIR/ "outputs"/ MODEL_KEY/ "topic_discovery")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Full discovery run.
SAMPLE_N_SOURCE_IDS = None

# Random source_id sampling from discovery input.
RANDOM_SAMPLE_SOURCE_IDS = True
RANDOM_STATE = 1997

# 1 source_id per batch = about 5 documents per batch.
BATCH_SIZE_SOURCE_IDS = 1

# If True, completed batches are not rerun.
# This is useful if a job stops and we want to continue later.
SKIP_EXISTING_BATCHES = True

# ============================================================
# Build topic discovery prompt
# ============================================================

def build_topic_prompt(document_text: str) -> str:
    prompt = f"""
Return only a valid JSON object that can be parsed by json.loads in Python.

Context:
Act as a semantic topic discovery model for the following document.

Task:
Identify the broad semantic topics that are meaningfully present in the document.

Instructions:
Avoid overlapping labels - if two labels describe the same idea, keep only the broader one.
Always return at least one topic.
Use lowercase English topic labels.
Each topic label should be one or two words only.
Return only topic labels as strings.
Use singular topic labels when natural.
Do not include explanations, markdown, or any text outside the JSON object.

Input:
Document:
{document_text}

Output:
Return the answer in this exact JSON structure:
{{
  "topics": [
    "topic label"
  ]
}}
""".strip()

    return prompt
# ============================================================
# vLLM query
# ============================================================

tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL_NAME_OR_PATH)

llm_engine = LLM(
    model=LLM_MODEL_NAME_OR_PATH,
    max_model_len=16384,
    gpu_memory_utilization=0.92,
)

sampling_params = SamplingParams(
    temperature=0,
    max_tokens=256,
)

def query_llm(document_text: str) -> str:
    user_prompt = build_topic_prompt(document_text)

    messages = [
        {"role": "user", "content": user_prompt}
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

    outputs = llm_engine.generate([prompt], sampling_params)
    raw_response = outputs[0].outputs[0].text

    return raw_response.strip()


# ============================================================
# Data loading
# ============================================================

def load_discovery_sample() -> pd.DataFrame:
    df = pd.read_csv(DISCOVERY_INPUT_PATH).reset_index(drop=True)

    # Keep source_id groups together.
    # This does not change source_id values.
    df = (
        df
        .sort_values(["source_id", "model", "query_id"])
        .reset_index(drop=True)
    )

    # Full run mode:
    # If SAMPLE_N_SOURCE_IDS is None, use the full discovery file.
    if SAMPLE_N_SOURCE_IDS is None:
        return df

    all_source_ids = df["source_id"].drop_duplicates()

    if RANDOM_SAMPLE_SOURCE_IDS:
        selected_source_ids = (
            all_source_ids
            .sample(
                n=min(SAMPLE_N_SOURCE_IDS, len(all_source_ids)),
                random_state=RANDOM_STATE
            )
            .tolist()
        )
    else:
        selected_source_ids = (
            all_source_ids
            .iloc[:SAMPLE_N_SOURCE_IDS]
            .tolist()
        )

    df_sample = df[df["source_id"].isin(selected_source_ids)].copy()

    df_sample = (
        df_sample
        .sort_values(["source_id", "model", "query_id"])
        .reset_index(drop=True)
    )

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

def make_document_prefix(text: str, n_chars: int = 300) -> str:
    text = "" if pd.isna(text) else str(text)
    text = " ".join(text.split())
    return text[:n_chars]

def run_one_batch(batch_id: int, batch_df: pd.DataFrame) -> pd.DataFrame:
    results = []

    for row in batch_df.itertuples(index=False):

        raw_response = query_llm(row.doc_text_for_llm)

        results.append({
            "batch_id": batch_id,
            "query_id": row.query_id,
            "source_id": row.source_id,
            "original_prompt": row.prompt,
            "model": row.model,
            "document_prefix": make_document_prefix(row.doc_text_for_llm, n_chars=300),
            "raw_response": raw_response,
        })

    return pd.DataFrame(results)


# ============================================================
# Parse discovered topics
# ============================================================

def extract_topic_labels(raw_response: str) -> list[str]:
    """
    Extract topic labels from a valid JSON response.

    Expected model output:
    {
      "topics": [
        "topic label"
      ]
    }

    This function intentionally does not aggressively clean or repair
    model outputs. If the model does not return valid JSON, the document
    contributes no parsed topics, but the raw response is still saved
    in the batch output files.
    """
    text = str(raw_response).strip()

    parsed = json.loads(text)
    topics = parsed.get("topics", [])

    labels = []

    for topic in topics:
        if isinstance(topic, str):
            label = topic.strip()

            if label:
                labels.append(label)

    # Count each topic at most once per document
    return list(dict.fromkeys(labels))


def build_topic_outputs(all_results: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []

    for row in all_results.itertuples(index=False):
        try:
            labels = extract_topic_labels(row.raw_response)
        except Exception:
            labels = []

        for topic in labels:
            rows.append({
                "query_id": row.query_id,
                "topic": topic
            })

    topic_mentions = pd.DataFrame(rows)

    if len(topic_mentions) == 0:
        topic_vocab = pd.DataFrame(columns=["topic_id", "topic"])
        topic_counts = pd.DataFrame(columns=["topic_id", "topic", "n_documents"])
        return topic_vocab, topic_counts

    topic_counts = (
        topic_mentions
        .drop_duplicates(["query_id", "topic"])
        .groupby("topic", as_index=False)
        .agg(n_documents=("query_id", "nunique"))
        .sort_values(["n_documents", "topic"], ascending=[False, True])
        .reset_index(drop=True)
    )

    topic_counts.insert(0, "topic_id", range(len(topic_counts)))

    topic_vocab = topic_counts[["topic_id", "topic"]].copy()

    return topic_vocab, topic_counts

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
    print("Starting topic discovery run", flush=True)

    df = load_discovery_sample()

    print(
        f"Running on {len(df)} documents, {df['source_id'].nunique()} source_ids",
        flush=True
    )

    batch_output_dir = OUTPUT_DIR / "batches"
    batch_output_dir.mkdir(parents=True, exist_ok=True)

    timing_path = OUTPUT_DIR / "batch_times.csv"

    all_results = []

    for batch_id, batch_source_ids, batch_df in iter_batches_by_source_id(
        df=df,
        batch_size_source_ids=BATCH_SIZE_SOURCE_IDS
    ):
        output_path = batch_output_dir / f"discovery_batch_{batch_id:04d}.csv"

        if SKIP_EXISTING_BATCHES and output_path.exists():
            batch_results = pd.read_csv(output_path)

        else:
            start_time = time.perf_counter()

            batch_results = run_one_batch(batch_id, batch_df)
            batch_results.to_csv(output_path, index=False, encoding="utf-8-sig")

            runtime_seconds = time.perf_counter() - start_time

            save_batch_time(
                timing_path,
                {
                    "batch_id": batch_id,
                    "n_documents": len(batch_df),
                    "runtime_seconds": runtime_seconds,
                }
            )

        if batch_id % 50 == 0:
            print(f"Completed up to batch {batch_id}", flush=True)

        all_results.append(batch_results)

    all_results = pd.concat(all_results, ignore_index=True)

    topic_vocab, topic_counts = build_topic_outputs(all_results)

    topic_vocab_csv_path = OUTPUT_DIR / "discovered_topic_vocabulary.csv"
    topic_counts_csv_path = OUTPUT_DIR / "discovered_topic_counts.csv"

    topic_vocab.to_csv(topic_vocab_csv_path, index=False, encoding="utf-8-sig")
    topic_counts.to_csv(topic_counts_csv_path, index=False, encoding="utf-8-sig")

    print("Finished topic discovery run", flush=True)
    print(f"Saved topic vocabulary: {topic_vocab_csv_path}", flush=True)
    print(f"Saved topic counts: {topic_counts_csv_path}", flush=True)
    print(f"Number of unique discovered topics: {len(topic_vocab)}", flush=True)


if __name__ == "__main__":
    main()