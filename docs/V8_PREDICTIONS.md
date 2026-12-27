# V8 predictions for fresh real data (written BEFORE the runs)

Source rule: docs/V8_RULE_PREREG.md (induced on the synthetic discovery half
only, before its validation half was scored). Meta-features computed on TRAIN
units only (data/external/v8_metafeatures.json): context R^2 = fraction of
sensor-summary variance explained by regime means; K = number of regimes.

| dataset | K | context R^2 | predicted winner | why |
|---|---|---|---|---|
| PRONOSTIA-full (17 bearings, 3 conditions) | 3 | 0.006 | self-baseline | every tree leaf gives self the largest predicted margin; context explains almost no sensor variance |
| XJTU-SY full (if obtained) | 3 | ~0.08 (mirror estimate) | self-baseline | same rule path |
| Paderborn KAt (if obtained) | 4 | unknown | self-baseline | same rule path |

The rule predicts the self-baseline for every dataset: in the synthetic sweep
the self-baseline won all 279 runs, so the winner prediction is trivially the
majority class and its hit rate is uninformative. The informative content of
the rule is in the margin trees (all predicted margins for res/random are
negative).

Known in advance that the rule cannot explain C-MAPSS, where the conditional
residual wins - the synthetic generator does not reproduce that world. This is
reported as a failure of the rule, not explained away.

Observed outcomes (filled in AFTER the runs, for honest scoring):
- PRONOSTIA-full: see docs/V8_REPORT.md Stage 3.
- Previously observed (not fresh): XJTU-SY self, PRONOSTIA self, milling self,
  battery random encoder, N-CMAPSS random encoder, C-MAPSS residual.
  Rule hit rate on those six: 3 of 6.
