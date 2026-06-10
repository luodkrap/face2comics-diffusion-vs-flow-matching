# failure-taxonomy 디렉터리 안내

본 디렉터리는 CFG sweep 결과(50개 생성 이미지)에 대한 실패 모드 분류(failure-mode taxonomy) 작업의 모든 산출물을 보관한다. 분류 결과는 최종 논문 §IV (Results) 의 실패 모드 빈도 표와 §V (Discussion) 의 정성적 패널 figure 작성에 직접 인용된다.

---

## 파일 목록

| 파일 | 설명 |
|---|---|
| `taxonomy-schema.md` | 6개 라벨의 정의, 판단 기준, 경계 사례 처리 규칙, 판단 절차 |
| `sample-inventory.csv` | 50샘플 분류 대장. AI 가 메타데이터(row_id~source_grid) 사전 입력. 사용자가 primary_label/secondary_label/severity/notes 채움. |
| `figure-template.md` | 논문 §IV·§V 용 failure-mode panel figure 레이아웃 명세 및 LaTeX 캡션 양식 |
| `README.md` | 이 파일 |

---

## 작업 흐름 (Step-by-Step)

### 단계 1. taxonomy-schema.md 읽기

`taxonomy-schema.md` 를 열어 6개 라벨(`acceptable`, `identity_drift`, `structural_artifact`, `color_desat`, `line_style_mismatch`, `background_corruption`) 의 정의와 판단 절차(4절)를 숙지한다. 경계 사례 처리 규칙(3절)을 특히 주의 깊게 읽는다.

### 단계 2. grid PNG 확인

`02-code/notebooks/04-sweep/outputs/` 아래의 10개 grid PNG 를 열거나, Colab 에서 `02-code/notebooks/05-failure-taxonomy/classify.ipynb` 를 실행하여 시각화한다.

```
grid 파일 명명 규칙:
  {model}-cfg{scale}-seed42-grid.png
  예: sd15-cfg5-seed42-grid.png, rf-cfg7p5-seed42-grid.png

각 grid 레이아웃:
  상단 행 = 입력 얼굴 사진 (source face), 좌에서 우로 sample_idx 0-4
  하단 행 = 생성 이미지 (generated output), 동일 순서
```

### 단계 3. sample-inventory.csv 의 4개 빈 컬럼 채우기

`sample-inventory.csv` 를 텍스트 에디터(VS Code) 또는 Google Sheets 에서 열어 다음 4개 컬럼을 채운다. Colab 위젯 입력은 지원되지 않는다.

| 컬럼 | 허용 값 | 필수 여부 |
|---|---|---|
| `primary_label` | `acceptable` / `identity_drift` / `structural_artifact` / `color_desat` / `line_style_mismatch` / `background_corruption` | 필수 |
| `secondary_label` | 같은 enum, 또는 빈칸 | 선택 (다중 라벨 시 기입) |
| `severity` | `mild` / `moderate` / `severe` / 빈칸(`acceptable` 인 경우) | 실패 라벨이면 필수 |
| `notes` | 자유 텍스트 | 선택 |

**작업 분량 기대치.** 50개 전수 분류 권장. 시간이 부족하면 모델 × CFG 매트릭스에서 균등 표집(각 (model, cfg) 셀당 2–3 샘플 = 약 20–30개)으로 줄인다.

### 단계 4. classify.ipynb 검증 셀 실행

`02-code/notebooks/05-failure-taxonomy/classify.ipynb` 의 Cell 4 (Validation + frequency distribution) 를 실행하여 다음을 확인한다.

- `VALIDATION PASS` 출력 여부 (enum 위반, 누락, 공존 오류 없음)
- 5 범주 × 2 모델 빈도 cross-tab 출력
- 마크다운 표(논문 삽입용) 복사

오류가 있으면 지적된 row_id 를 수정한 뒤 재실행한다.

### 단계 5. 완료 후 commit 및 후속 작업

1. `sample-inventory.csv` 를 저장하고 repo 에 `git commit` + `git push` 한다.
2. `figure-template.md` 의 "대표 샘플 선정 결과" 표를 채운다 (각 범주당 대표 2 샘플의 row_id).
3. AI Writer 에게 §IV 결과 작성을 발주한다. 발주 시 다음을 첨부한다:
   - `sample-inventory.csv` (채워진 상태)
   - `figure-template.md` (대표 샘플 선정 완료 상태)
   - `01-research/experiments/run-2026-05-03.md` (정량 결과 수치)

---

## CSV 컬럼 스펙 요약

```
row_id        : 1-50 (sequential, AI 사전 입력)
model         : sd15 | rf (AI 사전 입력)
cfg           : 1 | 3 | 5 | 7.5 | 12 (AI 사전 입력)
seed          : 42 (AI 사전 입력)
sample_idx    : 0-4 (grid 내 좌-우 컬럼 순서, AI 사전 입력)
source_grid   : 해당 grid PNG 경로 (AI 사전 입력)
primary_label : (사용자 채움)
secondary_label: (사용자 채움, 선택)
severity      : (사용자 채움)
notes         : (사용자 채움, 선택)
```

---

## 주의 사항

- **grid 에 GT comic 이 포함되지 않는다.** sweep 의 `save_visual_grid()` 함수는 입력 얼굴(상단 행)과 생성 이미지(하단 행)만 저장한다. GT comic 을 참조할 경우 데이터셋의 `comics/` 폴더에서 파일명(stem)으로 직접 확인한다.
- **다중 라벨 최대 2개.** 3개 이상 실패가 관찰되면 지배적 2개만 선정하고 `notes` 에 기재한다.
- **`acceptable` 은 단독 라벨.** `acceptable` 과 실패 라벨을 동시에 부여할 수 없다.
- **빈칸은 빈 문자열.** CSV 저장 시 `null` / `NaN` 이 아닌 빈 문자열(`""`)로 유지한다.
