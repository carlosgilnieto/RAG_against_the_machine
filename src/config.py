# Defaults
RAW_DATA_DIR = "data/raw/vllm-0.10.1"
INDEX_DIR = "data/processed"
RESULTS_DIR = "data/output/search_results_and_answer"
CACHE_DIR = "data/cache"

# Outputs
SEARCH_CACHE_DIR = "data/cache/search"
ANSWER_CACHE_DIR = "data/cache/answer"

DATASET_PATH = "data/datasets/AnsweredQuestions/dataset_code_public.json"
STUDENT_RESULT_PATH = ("data/output/search_results/"
                       "UnansweredQuestions/dataset_code_public.json")
SEARCH_RESULTS_DIR = "data/output/search_results"
ANSWER_RESULTS_DIR = "data/output/search_results_and_answer"

# Answer
MAX_CTXT_TOKENS = 20000
MAX_SRCS_CTXT = 3
EVAL_KS = [1, 2, 3, 4, 5, 10]

# Hybrid_Indexer
HYBRID_C = 60

# LLM Models
MODEL_NAME = "Qwen/Qwen3-0.6B"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
PROMPT_VERSION = 1

# Manifest
MANIFEST_V = 1
CHUNKER_V = 1

# Persistant Filenames
META = "meta.json"
SOURCES = "sources.json"
SEMANTIC_INDEX = "semantic.npy"
MANIFEST = "manifest.json"
