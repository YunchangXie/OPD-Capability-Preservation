# Source at the repository root to select the pinned training inputs.
export OPD_ASSET_ROOT="${OPD_ASSET_ROOT:-$HOME/.local/share/opd}"
export OPD_OUTPUT_ROOT="${OPD_OUTPUT_ROOT:-$OPD_ASSET_ROOT/outputs/opd_verl}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export OPD_STUDENT_MODEL="$OPD_ASSET_ROOT/models/Qwen3-1.7B"
export OPD_TEACHER_MODEL="$OPD_ASSET_ROOT/models/Qwen3-8B"
export OPD_REFERENCE_MODEL="$OPD_STUDENT_MODEL"
export OPD_TRAIN_FILE="$OPD_ASSET_ROOT/datasets/OT3/train.parquet"
export OPD_VAL_FILE="$OPD_ASSET_ROOT/datasets/GSM8K_validation/validation.jsonl"

# Same immutable 200-example general dataset used by General Replay.
export OPD_REPLAY_REPO="Rawrou010724/no-robots-qwen3-1.7b-replay-200-seed42-v1"
export OPD_REPLAY_REVISION="a97c0f8e65da55ec056578e8e5a25cf0aaa78aec"
export OPD_REPLAY_SHA256="0af0d11a9dbc1cdc089bb8f2d6af0b661c219441779fe956314778daca3cd519"
export OPD_REPLAY_TOKENIZER_SHA256="43837566e4e6822dc485e9cff5d5e2dd058f70ef2b63b9383e0c60be3538f170"
export OPD_REPLAY_FILE="$OPD_ASSET_ROOT/datasets/no_robots/frozen/replay.jsonl"
