```{=openxml}
<w:p><w:pPr><w:tabs><w:tab w:val="right" w:pos="9000"/></w:tabs></w:pPr><w:r><w:rPr><w:b/><w:sz w:val="24"/></w:rPr><w:t>◎ 논 문</w:t></w:r><w:r><w:tab/></w:r><w:r><w:rPr><w:sz w:val="20"/></w:rPr><w:t>2026-1 연구논문</w:t></w:r></w:p>
<w:p/>
<w:p/>
<w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:rPr><w:b/><w:sz w:val="34"/></w:rPr><w:t>확산 모델과 플로우 매칭을 이용한 얼굴-만화 변환 성능 비교 연구</w:t></w:r></w:p>
<w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:rPr><w:sz w:val="24"/></w:rPr><w:t>박도울</w:t></w:r><w:r><w:rPr><w:sz w:val="24"/><w:vertAlign w:val="superscript"/></w:rPr><w:t>†</w:t></w:r></w:p>
<w:p/>
<w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:rPr><w:sz w:val="30"/></w:rPr><w:t>Comparative Analysis of Diffusion and Flow Matching Models for Face-to-Comic Translation</w:t></w:r></w:p>
<w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:rPr><w:sz w:val="24"/></w:rPr><w:t>Doul Park</w:t></w:r><w:r><w:rPr><w:sz w:val="24"/><w:vertAlign w:val="superscript"/></w:rPr><w:t>†</w:t></w:r></w:p>
<w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:rPr><w:sz w:val="18"/></w:rPr><w:t>† 연세대학교 기계공학부 · 학번 2019145002 · 지도교수 주철민 교수 · 강의교수 신동준 교수 · 제출일 2026년 6월 12일</w:t></w:r></w:p>
<w:p/>
```

*Key Words : Diffusion model (확산 모델), Flow matching (플로우 매칭), Rectified Flow, Classifier-free guidance (CFG), Face-to-comics translation (얼굴-만화 변환), FID, Inference efficiency (추론 효율)*

```{=openxml}
<w:p/>
<w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:rPr><w:b/><w:sz w:val="24"/></w:rPr><w:t>ABSTRACT</w:t></w:r></w:p>
```

This study presents a quantitative and qualitative comparison of the accuracy–efficiency trade-off between two representative families of generative models on the paired face-to-comics image translation task. A score-based diffusion model (Stable Diffusion 1.5) and a velocity-based flow matching model (Rectified Flow InstaFlow-0.9B) both control conditional generation through classifier-free guidance (CFG), yet the same guidance formula acts on mathematically different objects when applied to a score field versus a velocity field. To the best of our knowledge, this behavioral difference has not been directly measured under matched conditions on a paired translation benchmark. We therefore construct an inference-only evaluation protocol that fixes the dataset, evaluation code, and hardware identically across both families and treats the CFG scale as the sole controlled axis, measuring FID, IS, LPIPS, NFE, and per-sample latency response curves over CFG scales w ∈ {1, 3, 5, 7.5, 12} on the face2comics validation split, complemented by an NFE×CFG ablation and a qualitative failure-mode taxonomy. The score-based model exhibits a U-shaped FID curve with a minimum of 119.81 at w = 5, whereas the velocity-based model remains on a flat plateau of 407–426 across the entire CFG range — roughly 3.4× higher FID — together with output-diversity collapse (low IS). The velocity-based model, however, attains its best quality and roughly 11× faster inference at a single-step (NFE = 2) operating point, so the two families occupy opposite extremes of the quality–speed Pareto frontier. We conclude that an identical nominal CFG scale does not imply an identical effective guidance strength across the two families, and that the choice of model family is itself an explicit trade-off between quality and efficiency.

```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```
