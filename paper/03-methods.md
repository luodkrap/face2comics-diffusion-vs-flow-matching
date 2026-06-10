---
title: "확산 모델과 플로우 매칭을 이용한 얼굴-만화 변환 성능 비교 연구"
section: "III. 방법론"
lang: ko
---

# III. 방법론

## A. 문제 정식화

본 연구는 페어드(paired) 영상-영상 변환 문제를 다음과 같이 정식화한다. 입력 도메인은 얼굴 사진 영상 $x \in \mathcal{X}$이고, 대상 도메인은 만화 영상 $y \in \mathcal{Y}$이다. 학습 및 평가에 사용되는 페어드 데이터셋은 $\mathcal{D} = \{(x_i, y_i)\}_{i=1}^{N}$으로 표기하며, 각 쌍은 동일 인물의 사진과 그에 대응하는 만화를 구성한다. 비교 대상 모델은 조건부 분포 $p(y \mid x)$의 샘플 $\hat{y}$를 생성하며, 두 모델군에 동일하게 적용되는 텍스트 프롬프트가 추가 조건으로 작용한다.

본 연구는 추론 전용(inference-only) 비교를 수행한다. 두 모델군의 가중치는 사전학습 체크포인트로 고정되며, 어떠한 미세 조정(fine-tuning)도 수행하지 않는다. 사전학습 체크포인트의 학습 과정은 본 연구의 범위 밖이며, 이하 모든 분석은 추론 시점의 거동에 한정된다. 이 설계 선택은 두 가지 목적을 동시에 달성한다. 첫째, 모델 학습 조건 차이에 의한 교란 변수를 제거한다. 둘째, 추가 학습 자원 없이 사전학습 백본을 변환 과업에 즉시 배치하는 실용적 시나리오를 반영한다.

---

## B. 두 생성 모델군의 추론 시점 정식화

두 생성 모델군은 추론 시점에서 구동 방정식과 CFG 형식이 모두 다르다. 상세한 이론적 전개는 §II에서 이미 다루었으므로, 본 소단원은 실험 설계에 직결되는 추론 시점 공식과 핵심 차이를 압축적으로 기술한다.

**Score 기반 확산 모델 (SD1.5).** 잠재 확산 모델(LDM, Latent Diffusion Model) \cite{rombach2022ldm}을 기반으로 하는 Stable Diffusion 1.5는 잠재 공간에서 역시간 score를 반복 추정하여 샘플을 생성한다. 페어드 변환에는 Img2Img 부분 노이즈 부여 방식 \cite{meng2022sdedit}을 적용한다. 이 방식은 입력 영상의 잠재 표현에 중간 타임스텝 $t^*$까지만 노이즈를 주입한 뒤, 역방향 디노이저를 종단까지 실행함으로써 별도 학습 없이 사전학습 백본을 구조적 변환에 활용한다. 추론 시점의 score-CFG \cite{ho2022cfg}는 다음과 같다.

$$
\tilde{s}_\theta(x_t, t, c) = s_\theta(x_t, t, \emptyset) + w \cdot \left[s_\theta(x_t, t, c) - s_\theta(x_t, t, \emptyset)\right] \tag{1}
$$

DDIM 솔버 \cite{song2021ddim} 50 스텝과 strength 0.7을 적용하여 샘플당 약 36 NFE를 소요한다.

**Velocity 기반 플로우 매칭 (RF InstaFlow-0.9B).** InstaFlow-0.9B \cite{liu2024instaflow}는 rectified flow \cite{liu2023rectifiedflow}를 통해 SD1.5를 1회 reflow 증류(distillation)한 모델이다. 잠재 오토인코더와 텍스트 인코더는 SD1.5와 공유하며, 핵심 생성 메커니즘만 결정론적 ODE 적분으로 대체된다. 추론 시점의 velocity-CFG \cite{esser2024sd3}는 다음과 같다.

$$
\tilde{v}_\theta(x_t, t, c) = v_\theta(x_t, t, \emptyset) + w \cdot \left[v_\theta(x_t, t, c) - v_\theta(x_t, t, \emptyset)\right] \tag{2}
$$

EulerDiscreteScheduler 25 스텝과 strength 0.75를 적용하여 샘플당 약 18 NFE를 소요한다.

**두 CFG 형식의 비대칭성.** 식 (1)과 식 (2)는 형식적으로 대칭이나 수학적으로 동치가 아니다. 가우시안 조건부 경로 \cite{lipman2023fm} 아래에서 속도장 $u_t$와 스코어 함수 $\nabla\log p_t$는 시간 의존적 affine 관계 $u_t = \alpha(t)\nabla\log p_t + \beta(t)x + \gamma(t)$로 연결된다. 이 등가식은 선두차 근사(to leading order)에 불과하며, $\beta(t)x + \gamma(t)$ 항은 score-CFG에 존재하지 않는 비-score-정렬 drift를 추가한다. 따라서 동일한 명목 스케일 $w$는 두 모델군에서 동일한 유효 안내 강도를 의미하지 않는다. 이것이 CFG 스케일을 단일 통제 축으로 삼는 본 실험의 이론적 근거이다.

---

## C. 통제된 CFG sweep 프로토콜

**데이터 분할.** 실험에 사용되는 데이터셋은 Sxela/face2comics v1.0.0 \cite{sxela2021face2comics}으로, 512×512 해상도의 페어드 얼굴 사진-만화 이미지 10,000쌍으로 구성된다. 80/10/10 비율로 학습·검증·시험 분할하였으며 split_seed=0으로 고정하여 인덱싱을 결정론적으로 재현 가능하게 하였다. 추론 전용 비교에는 검증 부분집합의 처음 200쌍을 사용한다. 이 200쌍은 두 모델군에 정확히 동일한 순서로 입력된다.

**CFG 스케일 grid.** 안내 스케일을 $w \in \{1, 3, 5, 7.5, 12\}$로 설정하여 score-CFG와 velocity-CFG 양측에 동등하게 적용한다. $w=7.5$는 SD1.5의 `diffusers` 라이브러리 기본값으로서 비교 기준점 역할을 하며, $w=1$과 $w=12$는 각각 낮은 안내와 높은 안내의 극단을 포함한다.

**시드 고정.** 샘플링 시드는 단일 시드(seed=42)로 고정하였다. 다중 시드 분산 추정은 본 연구의 현재 한계이며, §IV 및 §V의 후속 절제 실험(ablation study)에서 다룬다.

**모델 입력 정합성.** 두 파이프라인은 동일한 텍스트 프롬프트, 동일한 페어드 영상 인덱스, 동일한 잠재 인코더(SD1.5의 VAE — InstaFlow가 공유)를 사용한다. 이로써 모델군의 핵심 생성 메커니즘 이외의 변동 요인을 제거한다.

**NFE 회계 규약.** NFE는 출력 영상 1장당 솔버 스텝 수로 정의하며, CFG 활성 여부와 무관하게 각 스텝을 1 NFE로 카운트한다. 이 관습을 적용하면 SD1.5는 50 스텝 × strength 0.7 ≈ 36 NFE이고, InstaFlow는 25 스텝 × strength 0.75 ≈ 18 NFE이다. (별도 실행인 §IV §E 절제 실험의 NFECounter는 동일 SD1.5 50-스텝 설정에서 35 NFE를 기록하며, 이 1 NFE 차이는 두 실행 간 계측 차이로 해석에 영향을 주지 않는다.) CFG가 활성화된 경우 각 솔버 스텝에서 조건부와 무조건부 순방향 연산이 함께 수행되나(CFG-batched 구현), 이는 솔버 스텝 단위 계측에는 반영되지 않는다. 이 규약은 두 파이프라인에 동일하게 적용되어 NFE 수준의 추론 비용 비교를 일관되게 유지한다.

**하드웨어.** 모든 실험은 Google Colab Pro NVIDIA A100 40 GB 단일 세션에서 fp16 혼합 정밀도로 수행하였다. 전체 sweep의 wall-clock 시간은 53.8분이다.

---

## D. 평가 지표 및 한계

**FID (Fréchet Inception Distance).** §II §C에서 개념을 도입한 분포 거리 지표 \cite{heusel2017fid}로, 본 연구의 1차 정량 평가 축이다. 구현은 clean-fid 0.1.35를 이용하며, 200쌍 검증 부분집합 위에서 각 (모델, CFG) 셀별로 단일 값을 산출한다. 본 지표는 소표본에서 편향이 알려져 있으므로(§D 한계 참조), 절댓값 비교가 아닌 동일 sweep 내 모델군 및 CFG 스케일 간 상대 비교 목적으로 한정한다.

**IS (Inception Score).** Salimans 등 \cite{salimans2016is}이 제안한 지표로, torchmetrics 라이브러리의 InceptionScore 구현을 사용한다. 본 연구에서는 FID 거리값을 보완하여 출력 다양성을 별도 축으로 추적하는 용도로 도입한다. IS의 하한값 1은 모든 출력이 단일 클래스에 집중된 퇴화 상태에 대응하므로, IS가 1에 근접하는 셀은 출력 다양성 붕괴(mode collapse) 진단의 1차 신호로 사용된다.

**LPIPS (Learned Perceptual Image Patch Similarity).** Zhang 등 \cite{zhang2018lpips}이 제안한 참조 기반 지각 거리 지표로, lpips 0.1.4 라이브러리의 AlexNet 백본을 사용한다. 본 페어드 변환 환경에서는 각 생성 출력 $\hat{y}_i$와 그 정답 만화 $y_i$의 쌍별 거리를 직접 계산할 수 있다는 점에서, 분포 기반 지표(FID, IS)와 상호 보완적이다. 본 연구에서는 각 셀의 200쌍 LPIPS 평균과 표준편차를 함께 보고한다.

**NFE 및 샘플당 지연(latency).** NFE는 §C의 규약에 따르며, 지연은 A100 fp16 환경에서 200장 평균 wall-clock으로 측정한다. SD1.5의 샘플당 지연은 약 1.87 s이고, InstaFlow는 약 1.00 s로 약 1.87배의 속도 우위가 존재한다. 단, §IV §E의 NFE 절제 실험 기준에서는 RF 최선 운영점(NFE=2, 0.17 s/샘플)과 SD1.5 최선 운영점(NFE=50, 1.88 s/샘플) 사이의 격차가 약 11배로 확대된다.

**§IV의 결과 제시 형식.** §IV에서는 CFG 스케일 5개 × 모델 2개의 10개 셀에 걸쳐 위 4개 지표를 집계한 표와, CFG 스케일 대비 FID·IS·LPIPS 응답 곡선을 나타내는 3패널 그림, 그리고 대표 샘플 정성 비교 표를 제시한다.

**알려진 한계.** 본 연구의 실험 설계에는 다음과 같은 네 가지 알려진 한계가 있으며, 이를 명시한다.

첫째, 단일 시드(seed=42)를 사용하였으므로 셀 내 분산을 추정할 수 없다. 다중 시드 반복은 §IV·§V의 후속 절제 실험(ablation study) 과제로 미룬다.

둘째, 플로우 매칭 측 체크포인트가 InstaFlow-0.9B 단종(一種)에 한정된다. 더 큰 rectified flow 모델(예: SD3 기반 증류 모델)로의 일반화는 본 연구에서 검증되지 않는다.

셋째, 검증 부분집합이 N=200으로 소규모이다. FID는 소표본에서 편향이 발생하는 것으로 알려져 있으며, 본 연구의 FID 값은 동일 sweep 내 상대 비교 목적으로만 해석되어야 하며 절댓값으로서의 결론적 해석은 적절하지 않다.

넷째, clean-fid 라이브러리가 RF(rectified flow) 모델의 CFG 스케일 $w=3$ 및 $w=5$ 조건에서 `LinAlgWarning: Matrix is singular`를 발생시켰다. 이는 해당 조건에서 생성된 영상의 Inception 특징 공분산이 수치적으로 계수 결핍(rank-deficient) 상태임을 의미하며, 출력 다양성이 극히 낮음과 일관되는 징후이다. 해당 FID 값은 정밀한 수치로 해석하지 않고 "매우 큼"으로 정성적으로 처리한다.
