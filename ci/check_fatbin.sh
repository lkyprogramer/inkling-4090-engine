#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Synthetic Minds LTD
#
# Static architecture gate (spec 01 §7, spec 08 L6, R-HW-5). Needs nvcc + cuobjdump, no GPU.
# Usage: ASTRAL_CUDA_ARCHS=80,90a,100a,120a ci/check_fatbin.sh
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
ARCHS=${ASTRAL_CUDA_ARCHS:-80}
TARGET="$ROOT/target/fatbin-check"
EXPECT="$ROOT/ci/sass_expectations.txt"
IFS=',' read -r -a ARCH_LIST <<< "$ARCHS"
if [[ ! "$ARCHS" =~ ^[[:space:]]*[0-9]+[af]?[[:space:]]*(,[[:space:]]*[0-9]+[af]?[[:space:]]*)*$ ]]; then
  echo "FAIL: invalid ASTRAL_CUDA_ARCHS '$ARCHS'" >&2
  exit 1
fi
mkdir -p "$TARGET"
RUN=$(mktemp -d "$TARGET/run.XXXXXX")
REPORT="$RUN/report"
mkdir "$REPORT"
echo "SASS dumps: $REPORT"

echo "== building kernels for: $ARCHS"
if ! ASTRAL_CUDA_ARCHS="$ARCHS" cargo build -q --release -p astral-kernels-src --target-dir "$RUN/build" > "$REPORT/build.log" 2>&1; then
  echo "FAIL: kernel build for [$ARCHS]; see $REPORT/build.log" >&2
  exit 1
fi

# Cargo supports both flat package-hash and nested package/hash build outputs.
find "$RUN/build" -type f \( -path '*/build/astral-kernels-src-*/out/*.fatbin' \
  -o -path '*/build/astral-kernels-src/*/out/*.fatbin' \) | sort > "$REPORT/fatbins.txt"
fail=0
for source in "$ROOT"/crates/kernels-src/cu/*.cu; do
  module=$(basename "$source" .cu)
  fatbins=$(awk -F/ -v name="$module.fatbin" '$NF == name' "$REPORT/fatbins.txt")
  if [[ -z "$fatbins" || "$fatbins" == *$'\n'* ]]; then
    echo "FAIL: expected one fatbin for $module"
    fail=1
    continue
  fi
  if ! cuobjdump --list-elf "$fatbins" > "$REPORT/$module.elf" 2> "$REPORT/$module.elf.err"; then
    echo "FAIL: cuobjdump --list-elf failed for $module"
    fail=1
    continue
  fi
  for arch in "${ARCH_LIST[@]}"; do
    arch=${arch//[[:space:]]/}
    if ! grep -Eq "\.sm_${arch}\.cubin[[:space:]]*$" "$REPORT/$module.elf"; then
      echo "FAIL: $module missing sm_$arch cubin"
      fail=1
      continue
    fi
    dump="$REPORT/$module.sm_$arch.sass"
    header=$arch
    if [[ "$arch" == *[af] ]]; then
      header="${arch%[af]}(${arch: -1})?"
    fi
    if ! cuobjdump -sass -arch "sm_$arch" "$fatbins" > "$dump" 2> "$dump.err"; then
      echo "FAIL: cuobjdump -sass failed for $module sm_$arch"
      fail=1
    elif ! awk -v expected="^sm_$header\$" '
        $1 == "arch" && $2 == "=" { seen++; if ($3 !~ expected) wrong = 1 }
        END { exit(seen != 1 || wrong) }
      ' "$dump" ||
         ! grep -Eq '^[[:space:]]*Function[[:space:]]*:' "$dump"; then
      echo "FAIL: no sm_$arch functions disassembled for $module"
      fail=1
    fi
  done
done

for arch in "${ARCH_LIST[@]}"; do
  arch=${arch//[[:space:]]/}
  applicable=0
  while read -r module kernel scope regex || [[ -n "${module:-}" ]]; do
    [[ -z "${module:-}" || "$module" == \#* ]] && continue
    [[ "$scope" == "*" || "$scope" == "$arch" ]] || continue
    applicable=1
    dump="$REPORT/$module.sm_$arch.sass"
    if [[ ! -s "$dump" ]] || ! awk -v kernel="$kernel" '
        $1 == "Function" && $2 == ":" { selected = ($3 == kernel); hits += selected }
        END { exit(hits != 1) }
      ' "$dump"; then
      echo "FAIL: expected one $module:$kernel on sm_$arch"
      fail=1
      continue
    fi
    # Match an opcode on an actual instruction line within the selected function.
    instructions=$(awk -v kernel="$kernel" '
        $1 == "Function" && $2 == ":" { selected = ($3 == kernel); next }
        selected && $1 ~ /^\/\*[[:xdigit:]]+\*\/$/ {
          print ($2 ~ /^@/ ? $3 : $2)
        }
      ' "$dump")
    if [[ -n "$regex" ]] && grep -Eq "^($regex)([.]|$)" <<< "$instructions"; then
      echo "ok    $module:$kernel sm_$arch matches /$regex/"
    else
      echo "FAIL: $module:$kernel sm_$arch does not match /$regex/"
      fail=1
    fi
  done < "$EXPECT"
  if [[ "$applicable" == 0 ]]; then
    echo "FAIL: no SASS expectations for sm_$arch"
    fail=1
  fi
done

[ "$fail" -eq 0 ] && echo "PASS" || { echo "FAILED"; exit 1; }
