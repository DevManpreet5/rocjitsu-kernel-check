# source this file: caches, temp files and the emulator's runtime folder all stay inside this repo
export RJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$RJ"/{tmp/sbx,cache,run,logs,build}
export TMPDIR=$RJ/tmp PIP_CACHE_DIR=$RJ/cache/pip XDG_CACHE_HOME=$RJ/cache TRITON_CACHE_DIR=$RJ/cache/triton
unset CUDA_VISIBLE_DEVICES      # HIP obeys it too: an empty value would hide the emulated GPU
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
[ -d "$RJ/venv" ] && . "$RJ/venv/bin/activate"
SP=$(echo "$RJ"/venv/lib/python3*/site-packages)
export ROCM_CORE=$SP/_rocm_sdk_core ROCM_DEVEL=$SP/_rocm_sdk_devel
export ROCM_PATH=$ROCM_CORE HIP_PATH=$ROCM_CORE LD_LIBRARY_PATH=$ROCM_CORE/lib ROCJITSU_RUNTIME_DIR=$RJ/run
export PATH=$ROCM_DEVEL/bin:$ROCM_CORE/bin:$ROCM_CORE/lib/llvm/bin:$PATH
export TRITON_DEFAULT_FP_FUSION=1
LOW="nice -n 19${CPUS:+ taskset -c $CPUS}"      # lowest priority; CPUS=0-3 keeps everything on these cores
