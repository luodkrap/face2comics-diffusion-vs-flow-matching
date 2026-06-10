#!/usr/bin/env bash
# 최종 논문 제출용 docx 빌드 (재현 가능)
# - 표지(_titlepage.md) + 본문 6섹션(frontmatter 제거) + 참고문헌 자동 생성
# - \cite{a,b} → [@a; @b] 변환 후 pandoc --citeproc 로 IEEE 번호 인용 + 참고문헌
# - §IV 그림(M-1/2/3, N, P, Q)은 04-results.md 의 ![](경로) 로 임베드
# 사용법: bash 03-reports/final-2026-06-12/build-final-paper.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$REPO_ROOT"

PAPER_DIR="03-reports/final-2026-06-12"
REFS="01-research/literature/summaries/refs.bib"
CSL="$PAPER_DIR/ieee.csl"
OUT="$PAPER_DIR/연구논문_박도울_2026-06-12.docx"

SECTIONS=(
  "$PAPER_DIR/01-introduction.md"
  "$PAPER_DIR/02-related-work.md"
  "$PAPER_DIR/03-methods.md"
  "$PAPER_DIR/04-results.md"
  "$PAPER_DIR/05-discussion.md"
  "$PAPER_DIR/06-conclusion.md"
)

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
MERGED="$TMP/merged.md"

# 표지 (frontmatter 없음)
cat "$PAPER_DIR/_titlepage.md" > "$MERGED"
printf '\n\n' >> "$MERGED"

# 초록 + 목차 (표지와 본문 사이)
cat "$PAPER_DIR/_frontmatter.md" >> "$MERGED"
printf '\n\n' >> "$MERGED"

# 본문 6섹션: 첫 YAML frontmatter 블록 제거 후 병합
for f in "${SECTIONS[@]}"; do
  awk 'BEGIN{fm=0} NR==1 && $0=="---"{fm=1; next} fm==1 && $0=="---"{fm=0; next} fm==0{print}' "$f" >> "$MERGED"
  printf '\n\n' >> "$MERGED"
done

# 참고문헌 헤더 + bibliography 삽입 위치
printf '# 참고문헌\n\n::: {#refs}\n:::\n' >> "$MERGED"

# \cite{a,b} → [@a; @b] (pandoc citeproc 인식 형식)
perl -0777 -i -pe 's/\\cite\{([^}]*)\}/ "[\@" . join("; \@", split(\/\s*,\s*\/, $1)) . "]" /ge' "$MERGED"

pandoc "$MERGED" \
  -o "$OUT" \
  --citeproc \
  --csl "$CSL" \
  --bibliography "$REFS" \
  -M lang=en-US \
  --resource-path "$REPO_ROOT"

# 가독성 후처리: 본문 맑은 고딕 10pt + 줄간격 1.5 + 그림/표/캡션 가운데 정렬
python3 "$PAPER_DIR/style-docx.py" "$OUT"

echo "빌드 완료: $OUT"
