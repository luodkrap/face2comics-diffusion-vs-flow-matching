# Figure Template — Failure-Mode Panel (§IV / §V 용)

본 문서는 사용자가 `sample-inventory.csv` 분류를 완료한 후 AI Coder / Writer 가 논문 §IV·§V 에서 사용할 failure-mode panel figure 를 제작할 때 참조하는 레이아웃 명세이다. 실제 figure 제작은 이 명세에 따라 별도 단계에서 수행한다.

---

## 1. Panel 구성 권장안

### 1-A. 주 figure (§IV 정성적 결과 패널)

**구성:** 5 범주 × 2 대표 샘플 = 총 10 셀

**레이아웃 옵션 A (권장): 5행 × 2열 — 범주별 2 예시**

```
       Sample 1                    Sample 2
 +------------------+  +------------------+
 | identity_drift   |  | identity_drift   |   row 1
 +------------------+  +------------------+
 | structural_artiF |  | structural_artiF |   row 2
 +------------------+  +------------------+
 | color_desat      |  | color_desat      |   row 3
 +------------------+  +------------------+
 | line_style_mis.  |  | line_style_mis.  |   row 4
 +------------------+  +------------------+
 | background_corr  |  | background_corr  |   row 5
 +------------------+  +------------------+
```

각 셀은 단일 이미지가 아닌 3-up triplet 으로 구성한다:

```
[ source face | GT comic | generated output ]
```

3-up 형식으로 각 셀 내부를 배치하면 전체 figure 는 5행 × (2 샘플 × 3 이미지) = 5행 × 6열이 된다.

**레이아웃 옵션 B (대안): 2행 × 5열 — 범주별 1 예시**

공간 제약이 있을 때 사용한다. 상단 행 = 입력/GT/생성 triplet, 하단 행 = 다른 모델의 같은 범주 대표 예시. 캡션 구분 부호는 (a)~(e) 또는 (i)~(v).

---

### 1-B. 보조 figure (§V 논의 패널, 선택)

모델별(SD1.5 vs RF) 동일 샘플의 나란히 비교. 같은 입력 이미지에 대해 두 모델의 출력을 옆에 배치하여 실패 모드 차이를 직접 대조.

```
[ source face | SD1.5 output | RF output | GT comic ]
```

이 4-up 을 대표 3~5개 샘플에 대해 수직으로 나열.

---

## 2. 대표 샘플 선정 방법 (사용자 결정 사항)

사용자가 `sample-inventory.csv` 의 `primary_label` 컬럼을 채운 뒤, 다음 기준으로 각 범주의 대표 2 샘플을 선정한다.

1. `primary_label` 이 해당 범주인 행 중 `severity: severe` 또는 `moderate` 인 행을 우선 검토한다.
2. 후보 중 `notes` 에 특이 사항이 없고, 다른 범주와 혼재가 적은 (secondary_label 없는) 행을 선호한다.
3. SD1.5 와 RF 에서 각 1 샘플씩 선정하면 모델 대조 논의에 유리하다.
4. 최종 선정된 `row_id` 를 `figure-template.md` 의 아래 "선정 결과" 섹션에 직접 기입한다.

**선정 결과 (사용자가 채울 것):**

| 범주 | 대표 샘플 1 (row_id) | 대표 샘플 2 (row_id) |
|---|---|---|
| identity_drift | | |
| structural_artifact | | |
| color_desat | | |
| line_style_mismatch | | |
| background_corruption | | |

---

## 3. 캡션 양식 (LaTeX placeholder)

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=\linewidth]{figures/failure-modes-panel.pdf}
  \caption{
    실패 모드 분류 패널. 각 행은 하나의 실패 범주를 대표하는 2개 샘플을 나타낸다.
    각 셀 내부는 \textbf{[입력 얼굴 사진 | 정답 만화(GT) | 생성 이미지]} 3장의 나란히 비교이다.
    (a) 정체성 표류 --- \texttt{sd15-cfg12} sample\_idx=3 (얼굴 기하학적 왜곡),
    (b) 구조적 산물 --- \texttt{rf-cfg5} sample\_idx=1 (헤일로 아티팩트),
    (c) 색조 탈채 --- \texttt{rf-cfg1} sample\_idx=0 (피부 그라데이션 잔류),
    (d) 라인 스타일 불일치 --- \texttt{rf-cfg3} sample\_idx=2 (얇은 불연속 선),
    (e) 배경 손상 --- \texttt{rf-cfg7.5} sample\_idx=4 (배경 붕괴).
    괄호 안 식별자 및 설명은 분류 완료 후 실제 row\_id 로 대체한다.
  }
  \label{fig:failure-modes}
\end{figure}
```

---

## 4. 빈도 분포 표 양식

사용자가 `sample-inventory.csv` 를 채우면 `classify.ipynb` 의 검증 셀이 아래 형식의 집계 결과를 출력한다. 이 표를 §IV 또는 §V 에 그대로 삽입한다.

### 마크다운 표 skeleton (빈 상태)

```markdown
| 실패 범주 | SD1.5 (n=25) | RF (n=25) | 전체 (n=50) | 전체 % |
|---|---|---|---|---|
| acceptable | | | | |
| identity_drift | | | | |
| structural_artifact | | | | |
| color_desat | | | | |
| line_style_mismatch | | | | |
| background_corruption | | | | |
| **합계** | **25** | **25** | **50** | **100%** |
```

> 주의: 다중 라벨을 허용하므로 행 합계가 샘플 수를 초과할 수 있다 (primary_label 기준 집계 시 중복 없음; secondary_label 포함 집계 시 중복 발생). 표에서는 primary_label 기준 집계를 기본으로 하고, secondary_label 포함 집계는 footnote 에 별도 기재한다.

### CFG 스케일별 cross-tab skeleton

```markdown
| CFG | identity_drift | structural_artifact | color_desat | line_style_mismatch | background_corruption | acceptable |
|---|---|---|---|---|---|---|
| 1 | | | | | | |
| 3 | | | | | | |
| 5 | | | | | | |
| 7.5 | | | | | | |
| 12 | | | | | | |
```

이 표는 CFG 스케일이 특정 실패 모드와 체계적으로 연관되는지를 §V 논의에서 해석하는 데 사용한다. 예: 높은 CFG 에서 `identity_drift` 빈도 증가 여부.

---

## 5. 최종 figure 제작 요청 (후속 단계)

사용자가 분류를 완료하면 아래 정보를 AI Coder 에게 전달한다.

- `sample-inventory.csv` commit 완료 (repo 에 push).
- "대표 샘플 선정 결과" 표 (위 섹션 2) 채워서 전달.
- 원하는 레이아웃 옵션 선택 (A 또는 B).

AI Coder 는 선정된 row_id 에 해당하는 grid PNG 에서 해당 sample_idx 를 crop 하고, triplet 을 조합하여 PDF/PNG 로 출력하는 figure-generation 스크립트를 작성한다.
