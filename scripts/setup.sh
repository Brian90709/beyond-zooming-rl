#!/bin/bash
# Clone the two upstream repos at the commits this pilot was run on and apply its patches:
#   third_party/beyond-zooming  jorgetyrakowski/beyond-zooming @060cf90 + patches/beyond-zooming.patch
#                               (evaluation: the prompt_global policy, i.e. the whole-image restore tool)
#   third_party/DeepEyes        Visual-Agent/DeepEyes @11d20c6 + patches/deepeyes.patch
#                               (training: bz_toolbox.py tool envs, bz_ocr.py reward, three registration lines)
# Then follow the beyond-zooming README for its eval env, data download (MME-RealWorld) and restorer weights.
set -euo pipefail
source "$(dirname "$0")/env.sh"
clone() {  # url dir commit patch
  [ -d "$2" ] || git clone "$1" "$2"
  git -C "$2" checkout -q "$3"
  if git -C "$2" apply --check "$4" 2>/dev/null; then git -C "$2" apply "$4"; echo "$2: patched"
  else echo "$2: patch already applied or does not apply, check 'git -C $2 status'"; fi
}
clone https://github.com/jorgetyrakowski/beyond-zooming.git "$BZ_UPSTREAM" 060cf908544fd5639dc15964e9fbf533add6136d \
  "$ROOT/patches/beyond-zooming.patch"
clone https://github.com/Visual-Agent/DeepEyes.git "$BZ_DEEPEYES" 11d20c6be32b2cf62c914e0c73a06db2f9a7e3a1 \
  "$ROOT/patches/deepeyes.patch"
