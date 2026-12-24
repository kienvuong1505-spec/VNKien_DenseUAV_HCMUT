#!/usr/bin/env bash
# =============================================================================
# run_colab.sh - DenseUAV Unified (FSRA / RadialDecayRingHead + Building-Mask Lebesgue Hybrid)
# One command on Google Colab: checks -> deps -> data -> smoke test -> train/resume
#                              -> feature extraction -> R@K / SDM@K / MA@K -> Drive
#
#   from google.colab import drive; drive.mount('/content/drive')      # Python cell
#   !bash /content/drive/MyDrive/DenseUAV_unified/run_colab.sh \
#        --data-root /content/drive/MyDrive/DenseUAV_data --backbone ViTB-224 \
#        --exp RDR --epochs 120 --batch-size 16 --run-hybrid
#
# Experiments:
#   B0     SingleBranch(global = CLS) + CE + WeightedSoftTriplet + KL
#   FSRA   FSRA(block=2)              + CE + WeightedSoftTriplet + KL
#   RDR    RadialDecayRingHead        + CE + WeightedSoftTriplet + KL + ContinuousLoss (configs/vit_radial_hcmut.yaml)
#   custom --head NAME [--train-config YAML]
# Results go to <output-root>/results/<run-name>/   (run-name defaults to the exp, e.g. B3)
# Every option can also be given as an environment variable (see defaults below).
# Exit codes: 0 ok, 1 setup error, 2 train/eval error, 3 CUDA OOM, 4 resume config mismatch
# =============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ----------------------------- defaults (env overridable) ---------------------
CODE_DIR="${CODE_DIR:-$SCRIPT_DIR}"
DATA_ROOT="${DATA_ROOT:-}"
DATA_ARCHIVE="${DATA_ARCHIVE:-}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/content/drive/MyDrive/DenseUAV_results}"
WORK_DIR="${WORK_DIR:-/content/denseuav_work}"
BACKBONE="${BACKBONE:-ViTB-224}"
EXP="${EXP:-RDR}"
EPOCHS="${EPOCHS:-120}"
BATCH_SIZE="${BATCH_SIZE:-16}"
ACCUM_STEPS="${ACCUM_STEPS:-1}"
LR="${LR:-0.003}"
NUM_WORKERS="${NUM_WORKERS:-auto}"
SEED="${SEED:-666}"
GEO_RADIUS="${GEO_RADIUS:-60}"
GEO_MIN_DIST="${GEO_MIN_DIST:-1.0}"
GEO_BATCH_RATIO="${GEO_BATCH_RATIO:-1.0}"
CONT_WEIGHT="${CONT_WEIGHT:-}"
CONT_ALPHA="${CONT_ALPHA:-0.01}"
CONT_RADIUS_M="${CONT_RADIUS_M:-60}"
SAMPLER="${SAMPLER:-auto}"              # auto | geo | random
FREEZE_EPOCHS="${FREEZE_EPOCHS:-0}"
LOAD_FROM="${LOAD_FROM:-}"
BACKBONE_WEIGHTS="${BACKBONE_WEIGHTS:-}"
RUN_NAME="${RUN_NAME:-}"
COPY_DATA="${COPY_DATA:-auto}"          # auto: copy to /content when the data is on Drive
RESUME="${RESUME:-auto}"                # auto | no
EVAL_CKPT="${EVAL_CKPT:-last}"          # last | best
CHECKPOINT="${CHECKPOINT:-}"            # explicit checkpoint for --eval-only
CONFIG="${CONFIG:-}"                    # explicit opts.yaml for --eval-only
SAVE_EVERY="${SAVE_EVERY:-1}"
MAX_ITERS="${MAX_ITERS:-0}"
HEAD_OVERRIDE="${HEAD_OVERRIDE:-}"
HEAD_POOL_OVERRIDE="${HEAD_POOL_OVERRIDE:-}"
TRAIN_CONFIG="${TRAIN_CONFIG:-}"
BLOCK="${BLOCK:-}"
RUN_HYBRID="${RUN_HYBRID:-0}"
HYBRID_CONFIG="${HYBRID_CONFIG:-configs/vit_lebesgue_hybrid.yaml}"
SEG_BACKEND="${SEG_BACKEND:-}"
SEG_MODEL_ID="${SEG_MODEL_ID:-}"
BUILDING_INDEX="${BUILDING_INDEX:-}"
CACHE_DIR="${CACHE_DIR:-}"
EVAL_ONLY=0; SKIP_SMOKE=0; SMOKE_ONLY=0; SKIP_INSTALL=0; SKIP_TESTS=0; ALLOW_CPU=0
OVERWRITE=0; NO_PRETRAINED=0; SKIP_EVAL=0
SET_ARGS=()
EXTRA_ARGS=()

usage() { sed -n '2,22p' "$0"; cat <<'EOF'

Options:
  --data-root DIR        DenseUAV root (contains train/ test/ Dense_GPS_*.txt) or its parent
  --data-archive FILE    .zip/.tar(.gz) of the dataset on Drive -> extracted once to --work-dir
  --backbone NAME        ViTB-224 (default) | ViTS-224
  --exp B0|FSRA|RDR|custom
  --train-config YAML    unified YAML config for train.py (e.g. configs/vit_radial_hcmut.yaml)
  --set KEY=VALUE        override YAML config key (repeatable, e.g. --set loss.continuous.enabled=true)
  --epochs N  --batch-size N  --accum-steps N  --lr F  --seed N  --num-workers N|auto
  --geo-radius M  --geo-min-dist M  --geo-batch-ratio F
  --cont-weight F  --cont-alpha F  --cont-radius-m M   (ContinuousLoss)
  --sampler auto|geo|random
                         (auto = geo if ContinuousLoss enabled else random; geo = neighbor without replacement)
  --freeze-backbone-epochs K
  --load-from CKPT       DenseUAV-format checkpoint to initialise (must match the backbone)
  --backbone-weights F   local timm weights if HuggingFace is not reachable
  --output-root DIR      default /content/drive/MyDrive/DenseUAV_results
  --run-name NAME        results/<NAME> (default = exp)
  --code-dir DIR  --work-dir DIR  --copy-data auto|yes|no
  --resume auto|no  --overwrite
  --eval-only [--checkpoint CKPT] [--config opts.yaml] [--eval-ckpt last|best]
  --run-hybrid           also run Building-Mask Lebesgue descriptor + hybrid A0..A10 ablation + visualizations
  --hybrid-config YAML   config for hybrid pipeline (default: configs/vit_lebesgue_hybrid.yaml)
  --seg-backend NAME     hf_segformer | heuristic | custom (default: from --hybrid-config)
  --seg-model-id ID      HuggingFace model id for building segmentation (default: SegFormer-B2 LoveDA)
  --building-index IDX   class index for building in segmenter logits
  --cache-dir DIR        persistent mask/geometry cache folder (default: <output-root>/cache)
  --skip-smoke  --smoke-only  --skip-install  --skip-tests  --skip-eval
  --head NAME --head-pool P   (only with --exp custom)
  --block N                   (override model block / partition count; omit to use train-config or default 1)
  --save-every N  --max-iters-per-epoch N (debug)  --allow-cpu (debug)  --no-pretrained (debug)
  -- ARGS...             extra arguments passed verbatim to train.py
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-root) DATA_ROOT="$2"; shift 2;;
    --data-archive) DATA_ARCHIVE="$2"; shift 2;;
    --backbone) BACKBONE="$2"; shift 2;;
    --exp) EXP="$2"; shift 2;;
    --train-config) TRAIN_CONFIG="$2"; shift 2;;
    --set) SET_ARGS+=(--set "$2"); shift 2;;
    --epochs) EPOCHS="$2"; shift 2;;
    --batch-size) BATCH_SIZE="$2"; shift 2;;
    --accum-steps) ACCUM_STEPS="$2"; shift 2;;
    --lr) LR="$2"; shift 2;;
    --seed) SEED="$2"; shift 2;;
    --num-workers) NUM_WORKERS="$2"; shift 2;;
    --geo-radius) GEO_RADIUS="$2"; shift 2;;
    --geo-min-dist) GEO_MIN_DIST="$2"; shift 2;;
    --geo-batch-ratio) GEO_BATCH_RATIO="$2"; shift 2;;
    --cont-weight) CONT_WEIGHT="$2"; shift 2;;
    --cont-alpha) CONT_ALPHA="$2"; shift 2;;
    --cont-radius-m) CONT_RADIUS_M="$2"; shift 2;;
    --sampler) SAMPLER="$2"; shift 2;;
    --freeze-backbone-epochs) FREEZE_EPOCHS="$2"; shift 2;;
    --load-from) LOAD_FROM="$2"; shift 2;;
    --backbone-weights) BACKBONE_WEIGHTS="$2"; shift 2;;
    --output-root) OUTPUT_ROOT="$2"; shift 2;;
    --run-name) RUN_NAME="$2"; shift 2;;
    --code-dir) CODE_DIR="$2"; shift 2;;
    --work-dir) WORK_DIR="$2"; shift 2;;
    --copy-data) COPY_DATA="$2"; shift 2;;
    --resume) RESUME="$2"; shift 2;;
    --overwrite) OVERWRITE=1; shift;;
    --eval-only) EVAL_ONLY=1; shift;;
    --checkpoint) CHECKPOINT="$2"; shift 2;;
    --config) CONFIG="$2"; shift 2;;
    --eval-ckpt) EVAL_CKPT="$2"; shift 2;;
    --run-hybrid) RUN_HYBRID=1; shift;;
    --hybrid-config) HYBRID_CONFIG="$2"; shift 2;;
    --seg-backend) SEG_BACKEND="$2"; shift 2;;
    --seg-model-id) SEG_MODEL_ID="$2"; shift 2;;
    --building-index) BUILDING_INDEX="$2"; shift 2;;
    --cache-dir) CACHE_DIR="$2"; shift 2;;
    --skip-smoke) SKIP_SMOKE=1; shift;;
    --smoke-only) SMOKE_ONLY=1; shift;;
    --skip-install) SKIP_INSTALL=1; shift;;
    --skip-tests) SKIP_TESTS=1; shift;;
    --skip-eval) SKIP_EVAL=1; shift;;
    --head) HEAD_OVERRIDE="$2"; shift 2;;
    --head-pool) HEAD_POOL_OVERRIDE="$2"; shift 2;;
    --block) BLOCK="$2"; shift 2;;
    --save-every) SAVE_EVERY="$2"; shift 2;;
    --max-iters-per-epoch) MAX_ITERS="$2"; shift 2;;
    --allow-cpu) ALLOW_CPU=1; shift;;
    --no-pretrained) NO_PRETRAINED=1; shift;;
    -h|--help) usage; exit 0;;
    --) shift; EXTRA_ARGS=("$@"); break;;
    *) echo "Unknown option: $1 (see --help)"; exit 1;;
  esac
done

export PYTHONUNBUFFERED=1 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
PY="${PYTHON:-python3}"
ts() { date '+%Y-%m-%d %H:%M:%S'; }
LOG_FILE=""
log() { local m="[$(ts)][run_colab] $*"; echo "$m"; [[ -n "$LOG_FILE" ]] && echo "$m" >> "$LOG_FILE"; return 0; }
die() { local code="${2:-1}"; log "ERROR: $1"; exit "$code"; }
hr() { log "------------------------------------------------------------------"; }
run_logged() {  # run a command, mirror its output to the log, return the command's exit code
  if [[ -n "$LOG_FILE" ]]; then "$@" 2>&1 | tee -a "$LOG_FILE"; return "${PIPESTATUS[0]}"
  else "$@"; return $?; fi
}

# ----------------------------- experiment definition -------------------------
case "$EXP" in
  B0)   HEAD=SingleBranch;        HEAD_POOL=global; DEF_CONT=0;   BLOCK="${BLOCK:-1}";;
  FSRA) HEAD=FSRA;                HEAD_POOL=max;    DEF_CONT=0;   BLOCK="${BLOCK:-2}";;
  RDR)  HEAD=RadialDecayRingHead; HEAD_POOL=global; DEF_CONT=0.1; BLOCK="${BLOCK:-2}"
        TRAIN_CONFIG="${TRAIN_CONFIG:-configs/vit_radial_hcmut.yaml}"
        if [[ "$SAMPLER" == auto ]]; then SAMPLER="geo"; fi;;
  custom) HEAD="${HEAD_OVERRIDE:-}"
          if [[ -n "$HEAD_POOL_OVERRIDE" ]]; then HEAD_POOL="$HEAD_POOL_OVERRIDE"
          elif [[ -z "$TRAIN_CONFIG" ]]; then HEAD_POOL="global"
          else HEAD_POOL=""; fi
          DEF_CONT=0
          [[ -n "$HEAD" ]] || die "--exp custom needs --head";;
  *) die "--exp must be B0, FSRA, RDR or custom (got '$EXP')";;
esac
if [[ "$EXP" != custom && ( -n "$HEAD_OVERRIDE" || -n "$HEAD_POOL_OVERRIDE" ) ]]; then
  die "--head/--head-pool only with --exp custom (B0/FSRA/RDR have fixed heads)"
fi
CONT_WEIGHT="${CONT_WEIGHT:-$DEF_CONT}"
is_pos() { "$PY" -c "import sys; sys.exit(0 if float('$1') > 0 else 1)"; }
[[ "$SAMPLER" == auto || "$SAMPLER" == geo || "$SAMPLER" == random ]] || die "--sampler must be auto, geo, or random"
[[ "$RESUME" == auto || "$RESUME" == no ]] || die "--resume must be auto or no"
RUN_NAME="${RUN_NAME:-$EXP}"
OUT_DIR="$OUTPUT_ROOT/results/$RUN_NAME"

# ----------------------------- Drive / folders --------------------------------
for p in "$OUTPUT_ROOT" "$DATA_ROOT" "$DATA_ARCHIVE" "$CODE_DIR"; do
  if [[ "$p" == /content/drive/* && ! -d /content/drive/MyDrive && ! -d /content/drive/Shareddrives ]]; then
    echo "Google Drive is not mounted. Run first in a Python cell:"
    echo "  from google.colab import drive; drive.mount('/content/drive')"
    exit 1
  fi
done
mkdir -p "$OUT_DIR" "$WORK_DIR" || die "cannot create $OUT_DIR or $WORK_DIR"
LOG_FILE="$OUT_DIR/run_colab_$(date '+%Y%m%d_%H%M%S').log"
hr; log "DenseUAV Unified | exp=$EXP head=$HEAD head_pool=${HEAD_POOL:-from_config} block=${BLOCK:-auto} cont_weight=$CONT_WEIGHT sampler=$SAMPLER geo_ratio=$GEO_BATCH_RATIO"
log "backbone=$BACKBONE epochs=$EPOCHS batch=$BATCH_SIZE accum=$ACCUM_STEPS lr=$LR seed=$SEED | train_config=${TRAIN_CONFIG:-none}"
if ((${#SET_ARGS[@]} > 0)); then
  log "config_overrides: ${SET_ARGS[*]}"
fi
log "code=$CODE_DIR | output=$OUT_DIR | work=$WORK_DIR"; hr

# ----------------------------- 1. GPU / CUDA ----------------------------------
check_gpu() {
  log "[1/9] GPU / CUDA"
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>&1 | while read -r l; do log "  nvidia-smi: $l"; done
  else
    log "  nvidia-smi not found"
  fi
  "$PY" - <<'EOF' 2>&1 | tee -a "$LOG_FILE"
import torch, sys
print("  torch", torch.__version__, "| CUDA build", torch.version.cuda, "| cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("  GPU: {} | {:.1f} GB | capability {}.{}".format(p.name, p.total_memory / 1024**3, p.major, p.minor))
sys.exit(0 if torch.cuda.is_available() else 3)
EOF
  local c=${PIPESTATUS[0]}
  if [[ $c -ne 0 ]]; then
    if [[ $ALLOW_CPU -eq 1 ]]; then log "  WARNING: no CUDA -> CPU debug mode (--allow-cpu). NOT for real experiments."
    else die "No CUDA GPU. Colab: Runtime > Change runtime type > GPU (T4/L4/A100). (--allow-cpu only for debugging)"; fi
  fi
}

# ----------------------------- 2. dependencies --------------------------------
install_deps() {
  log "[2/10] Python dependencies (torch/torchvision are NOT reinstalled)"
  if [[ $SKIP_INSTALL -eq 1 ]]; then log "  skipped (--skip-install)"; return; fi
  local missing
  missing=$("$PY" - <<'EOF'
import importlib
need = {'timm': 'timm', 'pytorch_metric_learning': 'pytorch-metric-learning', 'scipy': 'scipy', 'yaml': 'pyyaml',
        'tqdm': 'tqdm', 'cv2': 'opencv-python-headless', 'matplotlib': 'matplotlib', 'PIL': 'pillow',
        'einops': 'einops', 'shapely': 'shapely', 'transformers': 'transformers',
        'segmentation_models_pytorch': 'segmentation-models-pytorch', 'huggingface_hub': 'huggingface-hub'}
miss = []
for mod, pkg in need.items():
    try:
        m = importlib.import_module(mod)
        if mod == 'timm':
            v = tuple(int(x) for x in m.__version__.split('.')[:2])
            if v < (0, 9):
                miss.append('timm>=0.9')
    except Exception:
        miss.append(pkg)
print(' '.join(miss))
EOF
)
  local torch_before; torch_before=$("$PY" -c "import torch; print(torch.__version__)")
  if [[ -n "$missing" ]]; then
    log "  installing: $missing"
    pip list --format=freeze 2>/dev/null | grep -iE '^(torch|torchvision|torchaudio)==' > "$WORK_DIR/torch_constraints.txt" || true
    # shellcheck disable=SC2086
    run_logged pip install -q -c "$WORK_DIR/torch_constraints.txt" $missing || die "pip install failed"
  else
    log "  all present"
  fi
  local torch_after; torch_after=$("$PY" -c "import torch; print(torch.__version__)")
  [[ "$torch_before" == "$torch_after" ]] || die "torch changed from $torch_before to $torch_after - aborting"
  log "  torch $torch_after | timm $("$PY" -c 'import timm; print(timm.__version__)')"
}

# ----------------------------- 3. data ----------------------------------------
resolve_root() {  # print the directory that contains train/ and test/
  local r="$1"
  if [[ -d "$r/train/satellite" ]]; then echo "$r"; return 0; fi
  if [[ -d "$r/DenseUAV/train/satellite" ]]; then echo "$r/DenseUAV"; return 0; fi
  local f; f=$(find "$r" -maxdepth 3 -type d -path '*/train/satellite' 2>/dev/null | head -1)
  [[ -n "$f" ]] && { dirname "$(dirname "$f")"; return 0; }
  return 1
}
prepare_data() {
  log "[3/9] dataset"
  if [[ -n "$DATA_ARCHIVE" ]]; then
    [[ -f "$DATA_ARCHIVE" ]] || die "--data-archive not found: $DATA_ARCHIVE"
    local dest="$WORK_DIR/data_archive"
    if [[ -f "$dest/.extract_complete" ]] && grep -qxF "$DATA_ARCHIVE" "$dest/.extract_complete"; then
      log "  archive already extracted in $dest"
    else
      rm -rf "$dest"; mkdir -p "$dest"
      log "  extracting $DATA_ARCHIVE -> $dest"
      case "$DATA_ARCHIVE" in
        *.zip) unzip -q "$DATA_ARCHIVE" -d "$dest" || die "unzip failed";;
        *.tar|*.tar.gz|*.tgz) tar -xf "$DATA_ARCHIVE" -C "$dest" || die "tar failed";;
        *) die "unsupported archive type: $DATA_ARCHIVE";;
      esac
      echo "$DATA_ARCHIVE" > "$dest/.extract_complete"
    fi
    DATA_ROOT="$dest"
  fi
  [[ -n "$DATA_ROOT" ]] || die "--data-root (or --data-archive) is required"
  [[ -d "$DATA_ROOT" ]] || die "data root not found: $DATA_ROOT"
  local root; root=$(resolve_root "$DATA_ROOT") || die "no train/satellite under $DATA_ROOT"
  DATA_ROOT="$root"
  for d in train/drone train/satellite test/query_drone test/gallery_satellite; do
    [[ -d "$DATA_ROOT/$d" ]] || die "missing folder $DATA_ROOT/$d"
  done
  for f in Dense_GPS_train.txt Dense_GPS_ALL.txt; do
    [[ -s "$DATA_ROOT/$f" ]] || die "missing GPS file $DATA_ROOT/$f"
  done
  head -1 "$DATA_ROOT/Dense_GPS_train.txt" | grep -qE '^train/.+ E[0-9.]+ N[0-9.]+' || \
    die "unexpected format in Dense_GPS_train.txt (expected 'train/... E<lon> N<lat> h'): $(head -1 "$DATA_ROOT/Dense_GPS_train.txt")"
  grep -q '^test/' "$DATA_ROOT/Dense_GPS_train.txt" && die "Dense_GPS_train.txt contains test/ lines - refusing"

  if [[ "$COPY_DATA" == yes || ( "$COPY_DATA" == auto && "$DATA_ROOT" == /content/drive/* ) ]]; then
    local local_root="$WORK_DIR/data/DenseUAV"
    if [[ -f "$local_root/.copy_complete" ]] && grep -qxF "$DATA_ROOT" "$local_root/.copy_complete"; then
      log "  using local copy $local_root"
    else
      local free_gb; free_gb=$(df -Pk "$WORK_DIR" | awk 'NR==2 {printf "%d", $4/1024/1024}')
      log "  copying dataset Drive -> $local_root (free disk ${free_gb} GB; DenseUAV needs ~16 GB). This is done once per runtime."
      [[ "$free_gb" -ge 17 ]] || die "not enough local disk (${free_gb} GB) - use --copy-data no"
      mkdir -p "$local_root"
      local t0=$SECONDS
      if command -v rsync >/dev/null 2>&1; then
        rsync -a --info=progress2 --exclude '*.zip' --exclude '*.tar*' "$DATA_ROOT/" "$local_root/" || die "rsync failed"
      else
        cp -a "$DATA_ROOT/." "$local_root/" || die "copy failed"
      fi
      echo "$DATA_ROOT" > "$local_root/.copy_complete"
      log "  copy done in $(( (SECONDS - t0) / 60 )) min"
    fi
    DATA_ROOT="$local_root"
  fi
  local ntd nts nq ng
  ntd=$(find "$DATA_ROOT/train/drone" -mindepth 1 -maxdepth 1 -type d | wc -l)
  nts=$(find "$DATA_ROOT/train/satellite" -mindepth 1 -maxdepth 1 -type d | wc -l)
  nq=$(find "$DATA_ROOT/test/query_drone" -mindepth 1 -maxdepth 1 -type d | wc -l)
  ng=$(find "$DATA_ROOT/test/gallery_satellite" -mindepth 1 -maxdepth 1 -type d | wc -l)
  log "  root $DATA_ROOT | train classes drone=$ntd satellite=$nts | query classes=$nq | gallery classes=$ng"
  [[ "$ntd" -eq "$nts" ]] || die "train/drone and train/satellite have different class counts"
  if [[ "$nts" -ne 2256 || "$nq" -ne 777 || "$ng" -ne 3033 ]]; then
    log "  WARNING: expected 2256 / 777 / 3033 classes for the official DenseUAV split"
  fi
}

# ----------------------------- 4. code workspace ------------------------------
prepare_code() {
  log "[4/10] code workspace"
  [[ -f "$CODE_DIR/train.py" ]] || die "train.py not found in --code-dir $CODE_DIR"
  CODE_RUN="$WORK_DIR/code"
  mkdir -p "$CODE_RUN"
  if command -v rsync >/dev/null 2>&1; then
    rsync -a --delete --exclude 'checkpoints/' --exclude 'results/' --exclude 'cache/' --exclude '.git/' --exclude '__pycache__/' \
      --exclude '*.pth' --exclude '*.mat' --exclude '*.pyc' "$CODE_DIR/" "$CODE_RUN/" || die "rsync code failed"
  else
    rm -rf "$CODE_RUN"; mkdir -p "$CODE_RUN"
    (cd "$CODE_DIR" && tar --exclude='./checkpoints' --exclude='./results' --exclude='./cache' --exclude='*.pth' --exclude='*.mat' -cf - .) | \
      (cd "$CODE_RUN" && tar -xf -) || die "copy code failed"
  fi
  # proper package markers (Windows may have renamed them, HF 'datasets' may shadow ours)
  for d in datasets losses models models/Backbone models/Head models/geometry optimizers tool; do
    [[ -d "$CODE_RUN/$d" ]] && { [[ -f "$CODE_RUN/$d/__init__.py" ]] || : > "$CODE_RUN/$d/__init__.py"; }
  done
  find "$CODE_RUN" -name '*.sh' -exec sed -i 's/\r$//' {} + 2>/dev/null || true
  log "  $CODE_RUN"
}

# ----------------------------- 5. pretrained / checkpoint ---------------------
timm_name() {
  case "$1" in
    ViTB-224) echo vit_base_patch16_224;; ViTS-224) echo vit_small_patch16_224;;
    ViTS-384) echo vit_small_patch16_384;; *) echo "";;
  esac
}
check_pretrained() {
  log "[5/10] pretrained weights / checkpoint"
  if [[ -n "$LOAD_FROM" ]]; then
    [[ -f "$LOAD_FROM" ]] || die "--load-from not found: $LOAD_FROM"
    run_logged "$PY" "$CODE_RUN/tool/check_checkpoint.py" --ckpt "$LOAD_FROM" --backbone "$BACKBONE" \
      --head "$HEAD" --build || die "--load-from checkpoint is not compatible with $BACKBONE"
  fi
  if [[ $NO_PRETRAINED -eq 1 ]]; then
    log "  WARNING: --no-pretrained -> random backbone init (debug only, results meaningless)"; return
  fi
  if [[ -n "$BACKBONE_WEIGHTS" ]]; then
    [[ -f "$BACKBONE_WEIGHTS" ]] || die "--backbone-weights not found: $BACKBONE_WEIGHTS"
    log "  local backbone weights: $BACKBONE_WEIGHTS"; return
  fi
  local tn; tn=$(timm_name "$BACKBONE")
  if [[ -z "$tn" ]]; then log "  (no pre-download check for $BACKBONE)"; return; fi
  run_logged "$PY" - "$tn" <<'EOF' || die "cannot download ImageNet weights for $BACKBONE from HuggingFace (pass --backbone-weights FILE)"
import sys, timm
m = timm.create_model(sys.argv[1], pretrained=True)
cfg = getattr(m, 'pretrained_cfg', {}) or {}
print("  pretrained OK: {} ({} tensors, embed_dim {})".format(cfg.get('hf_hub_id') or cfg.get('url') or sys.argv[1],
      len(m.state_dict()), getattr(m, 'embed_dim', '?')))
EOF
}

# ----------------------------- common train.py arguments ----------------------
build_train_args() {
  local nw="$NUM_WORKERS"
  if [[ "$nw" == auto ]]; then nw=$(nproc 2>/dev/null || echo 2); [[ "$nw" -gt 8 ]] && nw=8; fi
  NW="$nw"
  TRAIN_ARGS=()
  if [[ -n "$TRAIN_CONFIG" ]]; then
    local tc="$TRAIN_CONFIG"
    [[ -f "$tc" ]] || tc="$CODE_RUN/$TRAIN_CONFIG"
    [[ -f "$tc" ]] || die "--train-config not found: $TRAIN_CONFIG"
    TRAIN_ARGS+=(--config "$tc")
  fi
  TRAIN_ARGS+=(${SET_ARGS[@]+"${SET_ARGS[@]}"})
  if is_pos "$CONT_WEIGHT" && [[ -n "$TRAIN_CONFIG" ]]; then
    TRAIN_ARGS+=(--set "loss.continuous.enabled=true" --set "loss.continuous.weight=$CONT_WEIGHT"
                 --set "loss.continuous.alpha=$CONT_ALPHA" --set "loss.continuous.radius=$CONT_RADIUS_M")
  fi
  TRAIN_ARGS+=(--name "$RUN_NAME" --exp "$EXP" --data_dir "$DATA_ROOT/train" --gps_file "$DATA_ROOT/Dense_GPS_train.txt"
    --gpu_ids 0 --num_worker "$nw" --seed "$SEED"
    --backbone "$BACKBONE" --head "$HEAD" --num_bottleneck 512
    --h 224 --w 224 --batchsize "$BATCH_SIZE" --accum_steps "$ACCUM_STEPS" --lr "$LR" --num_epochs "$EPOCHS"
    --lr_milestones orig --droprate 0.5 --sample_num 1 --ra satellite --re satellite --cj no --rr uav
    --cls_loss CELoss --feature_loss WeightedSoftTripletLoss --kl_loss KLLoss
    --geo_radius "$GEO_RADIUS" --geo_min_dist "$GEO_MIN_DIST"
    --cont_weight "$CONT_WEIGHT" --cont_alpha "$CONT_ALPHA" --cont_radius_m "$CONT_RADIUS_M"
    --sampler "$SAMPLER" --geo_batch_ratio "$GEO_BATCH_RATIO" --freeze_backbone_epochs "$FREEZE_EPOCHS"
    --save_every "$SAVE_EVERY" --max_iters_per_epoch "$MAX_ITERS")
  [[ -n "$HEAD_POOL" ]] && TRAIN_ARGS+=(--head_pool "$HEAD_POOL")
  if [[ -n "$BLOCK" ]]; then
    TRAIN_ARGS+=(--block "$BLOCK")
  elif [[ -z "$TRAIN_CONFIG" ]]; then
    TRAIN_ARGS+=(--block 1)
  fi
  [[ -n "$LOAD_FROM" ]] && TRAIN_ARGS+=(--load_from "$LOAD_FROM")
  [[ -n "$BACKBONE_WEIGHTS" ]] && TRAIN_ARGS+=(--backbone_weights "$BACKBONE_WEIGHTS")
  [[ $NO_PRETRAINED -eq 1 ]] && TRAIN_ARGS+=(--backbone_pretrained 0)
  TRAIN_ARGS+=(${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"})
  return 0
}

oom_help() {
  hr
  log "CUDA OUT OF MEMORY with --backbone $BACKBONE --batch-size $BATCH_SIZE. Nothing was changed automatically."
  if [[ "$BATCH_SIZE" -ge 4 ]]; then
    log "  Option 1: --batch-size $((BATCH_SIZE / 2)) --accum-steps $((ACCUM_STEPS * 2))"
    log "            (same optimizer batch for CE/KL; triplet hard-mining + geo pairs then use the micro-batch)."
    log "            Use the SAME setting across compared runs to keep the comparison fair."
  fi
  log "  Option 2: a larger GPU (Runtime > Change runtime type: L4 / A100)."
  log "  Option 3: --backbone ViTS-224 = a DIFFERENT experiment (report it separately)."
  hr
}

# ----------------------------- 6. unit tests + smoke --------------------------
run_unit_tests() {
  log "[6/10] unit tests"
  if [[ $SKIP_TESTS -eq 1 ]]; then log "  skipped (--skip-tests)"; return; fi
  run_logged "$PY" "$CODE_RUN/tests/test_modified_denseuav.py" --data_root "$DATA_ROOT" --fast || die "unit tests failed"
  (cd "$CODE_RUN" && run_logged "$PY" -m unittest discover -s tests -p "test_*.py") || die "geometry/registry unit tests failed"
}
make_smoke_root() {  # tiny test tree (symlinks) to exercise the ORIGINAL evaluators end-to-end
  "$PY" - "$DATA_ROOT" "$1" <<'PYEOF'
import os, shutil, sys
src, dst = sys.argv[1], sys.argv[2]
shutil.rmtree(dst, ignore_errors=True)
for sub in ('query_drone', 'gallery_satellite'):
    os.makedirs(os.path.join(dst, 'test', sub))
os.symlink(os.path.join(src, 'Dense_GPS_ALL.txt'), os.path.join(dst, 'Dense_GPS_ALL.txt'))
qd, gd = os.path.join(src, 'test', 'query_drone'), os.path.join(src, 'test', 'gallery_satellite')
queries = sorted(os.listdir(qd))[:5]
gallery = [q for q in queries if os.path.isdir(os.path.join(gd, q))]
n_img = sum(len(os.listdir(os.path.join(gd, g))) for g in gallery)
for g in sorted(os.listdir(gd)):          # evaluateDistance.py needs >= 100 gallery images (SDM@100)
    if n_img >= 110:
        break
    if g not in gallery:
        gallery.append(g)
        n_img += len(os.listdir(os.path.join(gd, g)))
for q in queries:
    os.symlink(os.path.join(qd, q), os.path.join(dst, 'test', 'query_drone', q))
for g in gallery:
    os.symlink(os.path.join(gd, g), os.path.join(dst, 'test', 'gallery_satellite', g))
print("  smoke test tree: {} query classes, {} gallery classes ({} images)".format(len(queries), len(gallery), n_img))
PYEOF
}
run_smoke() {
  log "[7/9] smoke test (real batches forward/backward + checkpoint round trip + evaluator pipeline)"
  if [[ $SKIP_SMOKE -eq 1 ]]; then log "  skipped (--skip-smoke)"; return; fi
  local sd="$WORK_DIR/smoke/$RUN_NAME"; rm -rf "$sd"; mkdir -p "$sd"
  run_logged "$PY" "$CODE_RUN/train.py" "${TRAIN_ARGS[@]}" --output_dir "$sd" --smoke_test --smoke_iters 3
  local c=$?
  if [[ $c -eq 3 ]]; then oom_help; exit 3; fi
  [[ $c -eq 0 ]] || die "smoke test failed (exit $c) - see $sd/smoke_test.log" 2
  "$PY" - "$sd/smoke_report.json" <<'EOF' | tee -a "$LOG_FILE"
import json, sys
r = json.load(open(sys.argv[1]))
mem = r.get('gpu_peak_mem_gb'); tot = r.get('gpu_total_mem_gb')
print("  smoke OK: loss {:.3f} -> {:.3f} | pairs {} | peak GPU mem {} / {} GB | ckpt {} MB".format(
    r['iters'][0]['loss'], r['iters'][-1]['loss'], r.get('total_pairs'), mem, tot, r.get('checkpoint_size_mb')))
if mem and tot and mem > 0.85 * tot:
    print("  WARNING: peak memory > 85% of the GPU - the full run may OOM; consider halving --batch-size")
EOF
  # evaluator pipeline on a tiny symlinked test set (numbers are NOT results)
  local sr="$WORK_DIR/smoke_root"; make_smoke_root "$sr" | tee -a "$LOG_FILE"
  mkdir -p "$sd/eval"
  ( cd "$sd/eval" && \
    "$PY" "$CODE_RUN/test.py" --config "$sd/opts.yaml" --checkpoint "$sd/last.pth" --test_dir "$sr/test" \
          --out_dir "$sd/eval" --batchsize 32 --num_worker 2 --gpu_ids 0 > "$sd/eval/test.log" 2>&1 && \
    "$PY" "$CODE_RUN/evaluate_gpu.py" > "$sd/eval/evaluate_gpu.log" 2>&1 && \
    "$PY" "$CODE_RUN/evaluateDistance.py" --root_dir "$sr" > "$sd/eval/evaluateDistance.log" 2>&1 && \
    "$PY" "$CODE_RUN/tool/export_metrics.py" --exp_dir "$sd/eval" --root_dir "$sr" --smoke > "$sd/eval/export.log" 2>&1 )
  local e=$?
  [[ $e -eq 0 ]] || die "smoke evaluation failed - see logs in $sd/eval" 2
  log "  smoke evaluation pipeline OK (test.py -> evaluate_gpu.py -> evaluateDistance.py -> export_metrics.py)"
  rm -f "$sd/last.pth" "$sd/eval/pytorch_result_1.mat"
  if [[ $SMOKE_ONLY -eq 1 ]]; then log "--smoke-only: stopping here"; exit 0; fi
}

# ----------------------------- 8. train / resume ------------------------------
run_train() {
  log "[8/9] training -> $OUT_DIR"
  local resume_arg=()
  if [[ -f "$OUT_DIR/last.pth" ]]; then
    if [[ "$RESUME" == no && $OVERWRITE -eq 0 ]]; then
      die "$OUT_DIR already has last.pth. Use --resume auto, another --run-name, or --overwrite"
    fi
    if [[ "$RESUME" == auto ]]; then
      # train.py first checks that the saved config equals the requested one (exit 4 otherwise),
      # then either continues (model, optimizer, scheduler, GradScaler, epoch, RNG) or, if the
      # run is already complete, exits without touching anything.
      log "  found $OUT_DIR/last.pth -> resume/complete check"
      resume_arg=(--resume auto)
    fi
  fi
  local t0=$SECONDS
  run_logged "$PY" "$CODE_RUN/train.py" "${TRAIN_ARGS[@]}" --output_dir "$OUT_DIR" ${resume_arg[@]+"${resume_arg[@]}"}
  local c=$?
  if [[ $c -eq 3 ]]; then oom_help; exit 3; fi
  if [[ $c -eq 4 ]]; then die "existing run in $OUT_DIR was trained with another config - use another --run-name (or --resume no --overwrite)" 4; fi
  [[ $c -eq 0 ]] || die "training failed (exit $c) - see $OUT_DIR/train.log. Re-run the same command to resume." 2
  log "  training finished in $(( (SECONDS - t0) / 60 )) min"
}

# ----------------------------- 9. evaluation ----------------------------------
run_eval() {
  log "[9/10] feature extraction + metrics"
  if [[ $SKIP_EVAL -eq 1 ]]; then log "  skipped (--skip-eval)"; return; fi
  local ckpt="${CHECKPOINT:-$OUT_DIR/$EVAL_CKPT.pth}"
  [[ -f "$ckpt" ]] || die "checkpoint not found: $ckpt"
  local cfg="${CONFIG:-$OUT_DIR/opts.yaml}"
  [[ -f "$cfg" ]] || die "opts.yaml not found: $cfg (pass --config)"
  if [[ "$cfg" != "$OUT_DIR/opts.yaml" ]]; then cp "$cfg" "$OUT_DIR/opts.yaml"; fi
  local t0=$SECONDS
  ( cd "$OUT_DIR" && run_logged "$PY" "$CODE_RUN/test.py" --config "$OUT_DIR/opts.yaml" --checkpoint "$ckpt" \
        --test_dir "$DATA_ROOT/test" --out_dir "$OUT_DIR" --batchsize 128 --num_worker "$NW" --gpu_ids 0 ) \
    || die "test.py failed" 2
  ( cd "$OUT_DIR" && run_logged "$PY" "$CODE_RUN/evaluate_gpu.py" ) || die "evaluate_gpu.py failed" 2
  ( cd "$OUT_DIR" && run_logged "$PY" "$CODE_RUN/evaluateDistance.py" --root_dir "$DATA_ROOT" ) || die "evaluateDistance.py failed" 2
  run_logged "$PY" "$CODE_RUN/tool/export_metrics.py" --exp_dir "$OUT_DIR" --root_dir "$DATA_ROOT" \
    --checkpoint "$ckpt" --exp "$EXP" || die "export_metrics.py failed" 2
  run_logged "$PY" "$CODE_RUN/tool/compare_experiments.py" --results_root "$OUTPUT_ROOT/results" || true
  log "  evaluation done in $(( (SECONDS - t0) / 60 )) min"
}

# ----------------------------- 10. Lebesgue hybrid evaluation -----------------
run_hybrid() {
  if [[ $RUN_HYBRID -ne 1 ]]; then return; fi
  log "[10/10] Building-Mask Lebesgue descriptor + Hybrid evaluation (A0..A10)"
  local feat="$OUT_DIR/pytorch_result_1.mat"
  [[ -f "$feat" ]] || die "pytorch_result_1.mat not found in $OUT_DIR (run without --skip-eval first)" 2
  local hcfg="$HYBRID_CONFIG"
  [[ -f "$hcfg" ]] || hcfg="$CODE_RUN/$HYBRID_CONFIG"
  [[ -f "$hcfg" ]] || die "--hybrid-config not found: $HYBRID_CONFIG"
  local backend="$SEG_BACKEND"
  local mid="$SEG_MODEL_ID"
  if [[ -z "$backend" && -z "$mid" ]]; then
    read -r backend mid < <("$PY" - "$CODE_RUN" "$hcfg" <<'PYEOF'
import sys
sys.path.insert(0, sys.argv[1])
from tool.config import load_config
sc = (load_config(sys.argv[2]).get('segmentation') or {})
print(sc.get('backend') or 'hf_segformer', sc.get('model_id') or '')
PYEOF
    )
  elif [[ -z "$backend" && -n "$mid" ]]; then
    backend="hf_segformer"
  elif [[ "$backend" == "hf_segformer" && -z "$mid" ]]; then
    mid="wu-pr-gw/segformer-b2-finetuned-with-LoveDA"
  fi
  local cdir="${CACHE_DIR:-$OUTPUT_ROOT/cache}"
  local tag="$backend"
  if [[ -n "$mid" && "$backend" != "heuristic" ]]; then
    tag="${backend}_$(echo "$mid" | tr '/:.' '_')"
  fi
  local mask_cache="$cdir/masks/$tag"
  local geo_cache="$cdir/geometry/$tag"
  local hyb_out="$OUT_DIR/hybrid"
  mkdir -p "$mask_cache" "$geo_cache" "$hyb_out"
  local h_sets=(--set "segmentation.backend=$backend")
  if [[ "$backend" == "heuristic" ]]; then
    h_sets+=(--set "segmentation.model_id=null" --set "segmentation.validated=false")
  elif [[ -n "$mid" ]]; then
    h_sets+=(--set "segmentation.model_id=$mid" --set "segmentation.validated=true")
  fi
  [[ -n "$BUILDING_INDEX" ]] && h_sets+=(--set "segmentation.building_index=$BUILDING_INDEX")
  h_sets+=(${SET_ARGS[@]+"${SET_ARGS[@]}"})

  log "  [10a] extracting building masks -> $mask_cache (backend=$backend${mid:+, model=$mid})"
  run_logged "$PY" "$CODE_RUN/scripts/extract_building_masks.py" \
    --data_root "$DATA_ROOT" --split test --config "$hcfg" "${h_sets[@]}" \
    --workers "$NW" --batch_size 16 --out "$mask_cache" || die "extract_building_masks.py failed" 2

  log "  [10b] extracting Lebesgue geometry features -> $geo_cache"
  run_logged "$PY" "$CODE_RUN/scripts/extract_geometry_features.py" \
    --mask_cache "$mask_cache" --config "$hcfg" "${h_sets[@]}" \
    --out "$geo_cache" || die "extract_geometry_features.py failed" 2

  log "  [10c] running hybrid evaluation & ablation suite (A0..A10) -> $hyb_out"
  run_logged "$PY" "$CODE_RUN/scripts/evaluate_hybrid.py" \
    --features "$feat" --geometry "$geo_cache" --gps "$DATA_ROOT/Dense_GPS_ALL.txt" \
    --config "$hcfg" "${h_sets[@]}" --ablation all --out "$hyb_out" || die "evaluate_hybrid.py failed" 2

  log "  [10d] generating geometry & Top-K visualizations -> $hyb_out/visualizations"
  run_logged "$PY" "$CODE_RUN/scripts/visualize_geometry.py" \
    --data_root "$DATA_ROOT" --mask_cache "$mask_cache" --geometry "$geo_cache" \
    --features "$feat" --config "$hcfg" "${h_sets[@]}" --num_pairs 4 \
    --out "$hyb_out/visualizations" || log "  WARNING: visualize_geometry.py non-fatal error"
}

summary() {
  hr
  log "DONE. Files in $OUT_DIR:"
  ls -1 "$OUT_DIR" | grep -E 'metrics.json|train_log.csv|config.json|last.pth|best.pth|results.txt|SDM|MA@|plot_|geo_report|hybrid' | \
    while read -r f; do log "  $f"; done
  [[ -f "$OUT_DIR/hybrid/ablation_table.md" ]] && log "  hybrid ablation table: $OUT_DIR/hybrid/ablation_table.md (+ ablation_table.csv)"
  [[ -f "$OUTPUT_ROOT/results/comparison.csv" ]] && log "  comparison table: $OUTPUT_ROOT/results/comparison.csv (+ comparison.md)"
  hr
}

# ----------------------------- main -------------------------------------------
check_gpu
install_deps
prepare_data
prepare_code
build_train_args
if [[ $EVAL_ONLY -eq 1 ]]; then
  log "[5-8/10] --eval-only: skipping training"
  run_eval
  run_hybrid
  summary
  exit 0
fi
check_pretrained
run_unit_tests
run_smoke
run_train
run_eval
run_hybrid
summary
exit 0
