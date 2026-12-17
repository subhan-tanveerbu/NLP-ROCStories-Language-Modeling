# Assignment hand-calculation checkpoint

The assignment handout supplies this target table for its tiny corpus:

| Sentence | Chain Rule | Bigram | Trigram |
|---|---:|---:|---:|
| Ali plays with bat | 0.75 | 0.5625 | 0.5625 |
| Sara plays with racket | 0.25 | 0.0625 | 0.0625 |
| Ali plays with racket | 0 | 0.1875 | 0.1875 |

Corpus counts: `Ali plays with bat` = 6 and `Sara plays with racket` = 2.

**Important verification task:** the handout's expected values must be reproduced exactly by the checkpoint implementation before final submission. Show the conditional probability for every token and multiply them. Do not silently alter the expected values or claim the check passed unless your executed code produces them. The count-model implementation in `statistical_lm.py` is the general corpus model; this special checkpoint should be separately unit-tested because the handout's table uses its own stated convention.
