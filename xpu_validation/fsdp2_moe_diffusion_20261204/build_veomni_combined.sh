#!/bin/bash
# Rebuild VeOmni main 964a761d + PR #1387 + the FlashAttention-2 commits of PR #1461 (doc conflicts take main's text).
# Usage: bash build_veomni_combined.sh <target-dir>
set -eo pipefail
dir=${1:?target dir}
git clone -q https://github.com/ByteDance-Seed/VeOmni.git "$dir"
cd "$dir"
git -c advice.detachedHead=false checkout -q 964a761d372c0e4214c906feab5be59f0684b7e3
git fetch -q origin pull/1387/head:pr1387 pull/1461/head:pr1461
git checkout -q -b combined/xpu-20261204
git -c user.name=kit -c user.email=kit@localhost merge -q --no-edit 5b24d40
for c in d3b7b6ab 4865a28f 5556c11a 2900362d 75ce6fad 27d39b0d 501b45a5 0cdd81f8 aabdcf43 04bb9e00; do
  if ! git -c user.name=kit -c user.email=kit@localhost cherry-pick "$c" >/dev/null 2>&1; then
    for f in $(git diff --name-only --diff-filter=U); do
      case $f in *.md) git checkout --ours -- "$f"; git add "$f";; *) echo "code conflict in $f"; exit 1;; esac
    done
    if git diff --cached --quiet; then git cherry-pick --skip; else GIT_EDITOR=true git -c user.name=kit -c user.email=kit@localhost cherry-pick --continue >/dev/null; fi
  fi
done
echo "tree $(git rev-parse HEAD^{tree})  (expected 7e3589709fc439e40755f400c2d12fa238a5f19e)"
