import os

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional for minimal environments

    def load_dotenv(*_args, **_kwargs):
        return False


load_dotenv()

HF_TOKEN = os.environ.get("HF_TOKEN")
DEFAULT_REPO_ID = os.environ.get("DATASET_REPO_ID", "orguss/cc_data")
DEFAULT_DATASET_FILENAME = os.environ.get("DATASET_FILENAME", "cc_sample_data.json")
DEFAULT_OUTPUT_PATH = os.environ.get(
    "PIPELINE_OUTPUT_PATH", "results/processed_sizes.json"
)
DEFAULT_SIZE_MODEL = os.environ.get("SIZE_PARSER_MODEL", "ollama/llama3.2:3b")
