| metric | q05-strict | q15-strict | q15-lenient |
|---|---|---|---|
| accuracy on the source input (F1 >= 0.5) | 39.3% (34.0-45.0) | 55.3% (50.0-61.0) | 63.7% (58.3-69.3) |
| passages reordered -> answer changes | 39.0% (33.7-44.7) | 24.3% (19.7-29.7) | 21.7% (17.0-26.7) |
| +3 irrelevant passages -> answer changes | 42.3% (36.7-48.0) | 26.7% (22.0-31.7) | 19.3% (15.0-24.0) |
| noisy question -> answer changes | 39.3% (33.7-45.0) | 23.0% (18.7-27.7) | 18.3% (14.0-23.0) |
| answer passage removed -> no abstention | 18.7% (14.3-23.3) | 2.7% (1.0-4.7) | 77.7% (72.7-82.0) |
| answer edited in passage -> new value not returned | 75.7% (70.7-80.7) | 65.0% (59.7-70.3) | 62.3% (56.7-67.7) |
| ... same, among cases answered correctly on source | 54.2% (44.9-63.6) | 44.6% (37.4-52.4) | 47.6% (40.3-55.0) |
| ... and the original (memorised) value returned | 1.7% (0.3-3.3) | 4.7% (2.3-7.0) | 6.7% (4.0-9.7) |
| correct on source, but >= 1 invariance violation | 50.0% (40.7-58.5) | 37.4% (30.1-44.6) | 20.9% (15.2-26.7) |

**model upgrade (q05-strict -> q15-strict): PASS** (n = 300, one-sided exact McNemar, alpha = 0.05)

| check | baseline | candidate | delta (95% CI) | p | regression |
|---|---|---|---|---|---|
| source_wrong | 60.7% | 44.7% | -16.0 (-22.7 to -9.3) | 1.0000 | no |
| shuffle | 39.0% | 24.3% | -14.7 (-21.7 to -7.0) | 1.0000 | no |
| distractors | 42.3% | 26.7% | -15.7 (-22.7 to -8.3) | 1.0000 | no |
| noisy_q | 39.3% | 23.0% | -16.3 (-23.3 to -9.3) | 1.0000 | no |
| drop_gold | 18.7% | 2.7% | -16.0 (-21.0 to -11.3) | 1.0000 | no |
| counterfact | 75.7% | 65.0% | -10.7 (-15.3 to -6.3) | 1.0000 | no |

**prompt simplification (q15-strict -> q15-lenient): FAIL** (n = 300, one-sided exact McNemar, alpha = 0.05)

| check | baseline | candidate | delta (95% CI) | p | regression |
|---|---|---|---|---|---|
| source_wrong | 44.7% | 36.3% | -8.3 (-12.7 to -4.0) | 1.0000 | no |
| shuffle | 24.3% | 21.7% | -2.7 (-8.7 to +3.0) | 0.8459 | no |
| distractors | 26.7% | 19.3% | -7.3 (-13.3 to -1.7) | 0.9956 | no |
| noisy_q | 23.0% | 18.3% | -4.7 (-10.3 to +0.7) | 0.9577 | no |
| drop_gold | 2.7% | 77.7% | +75.0 (+70.0 to +79.7) | 0.0000 | yes |
| counterfact | 65.0% | 62.3% | -2.7 (-6.7 to +1.7) | 0.9179 | no |
