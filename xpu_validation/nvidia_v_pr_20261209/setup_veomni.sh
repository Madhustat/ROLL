#!/usr/bin/env bash
# usage: setup_veomni.sh <dir>   -> <dir>/{v0.1.12,v0.1.14,main}/veomni (source trees only; used via PYTHONPATH, nothing installed)
set -e; D=$1; mkdir -p $D && cd $D
for v in 0.1.12 0.1.14; do
  rm -rf dl_$v v$v && mkdir -p dl_$v v$v
  pip download --no-deps --only-binary=:all: veomni==$v -d dl_$v
  python -m zipfile -e dl_$v/veomni-$v-*.whl v$v
done
rm -rf main_src main && git clone -q https://github.com/ByteDance-Seed/VeOmni.git main_src && git -C main_src checkout -q 77da9cf8ae98170b2a93d28300b2262aa1e512d9
mkdir -p main && cp -r main_src/veomni main/
for v in v0.1.12 v0.1.14 main; do ls -d $D/$v/veomni; done
