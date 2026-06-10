---
title: "확산 모델과 플로우 매칭을 이용한 얼굴-만화 변환 성능 비교 연구"
section: "I. 서론"
lang: ko
---

# I. 서론

페어드(paired) 영상-영상 변환은 입력 영상과 그에 대응하는 정답 영상이 학습 및 평가 시점 모두에서 주어지는 형태로, 생성 모델의 구조적 통제력을 평가하기에 적합한 벤치마크이다. 얼굴-만화 스타일 변환(face-to-comics)은 이 문제의 특히 난이도 높은 사례에 해당한다. 모델은 사진 고유의 질감·조명 정보를 제거하는 동시에 인물의 정체성을 유지해야 하며, 만화 도메인 특유의 평면 잉크 라인 미학을 재현해야 한다. 나아가 인터랙티브 응용을 고려하면 허용 가능한 추론 지연(latency) 내에서 이를 달성해야 한다. 이 과업의 유력한 후보로 두 생성 모델군이 부상하고 있다. score 기반 확산 모델(score-based diffusion model) \cite{ho2020ddpm,song2021scoresde}은 확률론적 순방향 과정을 통해 오염된 영상에서 스코어 함수 $\nabla_{x_t} \log p_t(x_t)$를 추정하고, 역시간 솔버를 실행해 샘플을 생성한다. 반면 플로우 매칭(flow matching) 모델 \cite{lipman2023fm,liu2023rectifiedflow}은 잡음에서 데이터로 향하는 결정론적 속도장 $v_\theta(x_t, t)$를 학습하여, 직선에 가까운 경로를 따라 훨씬 적은 함수 평가 횟수(NFE, Number of Function Evaluations)로 샘플을 생성한다. 두 모델군은 모두 classifier-free guidance(이하 CFG) \cite{ho2022cfg}를 통해 조건부 생성을 지원하며, 사용자가 선택한 스케일 $w$에서 무조건부 기준선으로부터 조건부 방향으로 모델 출력을 외삽(extrapolation)한다.

두 모델군은 기반 백본이 동일하더라도 추론 시점에서 세 가지 방식으로 분기한다. 첫째, 생성 동역학이 다르다. score 기반 모델은 추정된 스코어로 구동되는 역시간 확률미분방정식(SDE)을 적분하고, 플로우 매칭 모델은 추정된 속도장으로 구동되는 결정론적 상미분방정식(ODE)을 적분한다. 둘째, CFG의 수학적 형식이 다르다. score 장에 동일한 선형 외삽 공식을 적용하면 안내 강도가 첨예화된 사후 분포 $p_w(x \mid c) \propto p(x) \cdot p(c \mid x)^{w+1}$ \cite{ho2022cfg}에 의해 결정된다. 반면 속도장에 동일한 공식을 적용하면 메커니즘이 수학적으로 다른 대상에 이식된다. Lipman 등 \cite{lipman2023fm}의 가우시안 조건부 경로 아래에서 속도와 스코어는 시간 의존적 affine 관계 $u_t = \alpha(t)\nabla\log p_t + \beta(t)x + \gamma(t)$로 연결되므로, 동일한 명목 스케일 $w$는 고정된 안내 강도가 아니라 시간에 따라 변화하는 유효 안내 강도에 해당한다 \cite{esser2024sd3}. 여기서 $\beta(t)x + \gamma(t)$ 항은 score-CFG에는 존재하지 않는 비-score-정렬 drift를 추가하므로, 이 등가성은 선두차 근사(to leading order)에 불과하다. 셋째, 추론 비용이 다르다. Stable Diffusion 1.5 Img2Img 파이프라인은 DDIM 50 step에 strength 0.7을 적용하여 샘플당 약 36 NFE를 소요하는 반면, Rectified Flow InstaFlow-0.9B는 Euler 25 step에 strength 0.75를 적용하여 약 18 NFE를 소요한다 \cite{liu2024instaflow,rombach2022ldm}.

확산 모델과 플로우 매칭을 비교한 선행 연구는 대부분 CIFAR-10, ImageNet 등 표준 벤치마크에서의 비페어드 클래스 조건부 생성 \cite{lipman2023fm,liu2023rectifiedflow,tong2024otcfm}에 초점을 맞추거나, 아키텍처·모델 용량·노이즈 스케줄을 동시에 변화시키는 학습 시점 분석을 수행하였다. 본 연구가 파악한 범위에서, 데이터셋·평가 코드·하드웨어·영상 해상도를 양 군에 동일하게 고정한 채 CFG 스케일을 단일 통제 축으로 두고 CFG 응답 곡선을 직접 측정한 페어드 영상-영상 비교 연구는 없다. score-CFG와 velocity-CFG의 거동 차이는 이론적으로 지적된 바 있으나 \cite{esser2024sd3}, 동일 조건에서의 FID, Inception Score(IS), LPIPS 응답 곡선 분기는, 본 연구가 아는 한, 페어드 변환 벤치마크에서 직접 측정된 사례가 없다.

본 논문은 Sxela/face2comics v1.0.0 \cite{sxela2021face2comics} — 512×512 페어드 얼굴 사진-만화 이미지 10,000쌍의 공개 데이터셋 — 위에서 추론-전용(inference-only) 비교를 수행한다. 실험 조건은 두 모델군에 동일하게 고정하며, CFG 스케일 $w \in \{1, 3, 5, 7.5, 12\}$를 Stable Diffusion 1.5 (score-CFG, \cite{rombach2022ldm,ho2022cfg})와 Rectified Flow InstaFlow-0.9B (velocity-CFG, \cite{liu2024instaflow,liu2023rectifiedflow}) 양측에 동등하게 적용한다. 평가는 FID \cite{heusel2017fid}, IS \cite{salimans2016is}, LPIPS \cite{zhang2018lpips}, NFE, 샘플당 지연을 지표로, 80/10/10 분할의 고정된 200장 검증 부분집합(단일 시드)에 대해 수행하였다. 모든 실험은 Google Colab Pro NVIDIA A100 40 GB 세션에서 53.8분의 wall-clock 시간 내에 완료되었다. 본 CFG sweep 결과는 단일 시드·200장 조건의 예비 증거이며, NFE×CFG 절제 실험(§IV §E)에서 일부 대표 조건에 한해 3-seed 분산을 보완 측정하였다. 전 셀에 걸친 다중 시드 반복은 후속 과제로 남긴다. 본 절의 결과는 이론적 예측과 부합하는 예비 증거로 읽혀야 하며 정량적으로 결정적인 주장이 아님을 명시한다.

본 연구의 기여는 세 가지이다.

1. **C1 — 통합 추론-전용 평가 프로토콜.** CFG 스케일을 유일한 통제 축으로 두고, score 기반 (SD1.5)과 velocity 기반 (RF InstaFlow-0.9B) 생성 모델군을 동일 페어드 face2comics 검증 분할 위에서 동등 조건으로 배치한다. 이를 통해 동일 조건 아래 안내 스케일 민감도를 최초로 직접 측정하는 평가 환경을 구성한다.

2. **C2 — 두 모델군 간 CFG 거동 분기에 관한 예비 정량 증거.** score-CFG는 \cite{ho2022cfg}에서 기술된 전형적인 U자형 FID 곡선을 산출함이 관찰된다. SD1.5는 $w = 5$에서 최저 FID 119.81을 달성하며, 양 극단($w=1$에서 164.51, $w=12$에서 132.90)에서 분포 거리가 상승한다. 반면 velocity-CFG는 동일 스케일 범위에서 407–426에 걸친 근-평탄 FID 고원을 보이며, 이는 SD1.5의 최선 결과(FID 119.81)보다 약 3.4배 높은 수준이다. 또한 RF의 IS는 1.13–1.37 구간에 고착되어, 출력 다양성 붕괴(mode collapse)와 일관되는 결과를 보인다. 이 수치는 단일 시드·200장 예비 조건에서 도출된 것이며, velocity-CFG가 동일 명목 스케일에서 score-CFG와 비등가임을 예측하는 이론과 부합하는 예비 증거이다.

3. **C3 — 실패 모드 분류 예고.** 정량적 격차를 정성적 범주로 정초하는 분류 체계를 예고한다. 출력 검토에서 반복적으로 나타나는 다섯 가지 실패 카테고리를 식별하였다: 정체성 표류(얼굴 특징의 기하학적 변형), 구조적 산물(정답 만화에 없는 헤일로·블로킹), 색조 탈채(사진의 그라데이션이 만화 출력에 잔류), 라인 스타일 불일치(목표 스타일과 다른 펜 획 두께), 배경 손상(비일관적이거나 노이즈가 섞인 배경 영역). 50장 층화 검증 쌍에서 도출한 전체 모델별 빈도표는 §IV §D에서 전개한다.

이하 본 논문의 구성은 다음과 같다. §II에서 관련 연구를 검토하고, §III에서 두 생성 모델군과 CFG sweep 프로토콜을 형식화하며, §IV에서 실험 결과를 보고하고, §V에서 한계와 실패 모드 분류를 논의하며, §VI에서 결론을 맺는다.
