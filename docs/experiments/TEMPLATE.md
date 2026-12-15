# <Title, e.g. "Entropy coefficient sweep on 1v2 Locusts">

> **Bottom line** — *<Short title, ≤ 70 characters>* · kind `experiment` · verdict `in-progress`
> **Q:** <The question in one sentence, ≤ 160 characters.>
> **A:** <Filled at close-out, ≤ 220 characters: what was found, the key number, the decision it led to. Until then: "Running.">

<!-- The three lines above are the entry's row in the index (README.md is generated from them:
     `poetry run python tools/analysis/experiment_index.py build`). kind: experiment | diagnostic | sim-port |
     validation | scope | infra. verdict: confirmed | rejected | inconclusive | mixed | measured | ported |
     decided | prepared | superseded | in-progress. Delete this comment. -->

Date: YYYY-MM-DD · Status: in-progress | concluded
Git: megamek-gym `<hash>`, megamek `<hash>`

## Hypothesis

<What we expect to happen and why. Written before launching.>

## Setup

- Configs: `configs/<...>.yaml`
- Baseline: <run or config this deviates from>
- Key deltas: <what changed vs the baseline>

## Runs

<!-- paste output of: poetry run python experiments.py md 'runs/<glob>' --eval -->

## Results

<Observations. tb_summary.py diagnostics excerpts if relevant.>

## Conclusion

<Answer to the hypothesis.>

## Next steps

<Follow-ups, ranked. Each one that is taken up becomes ONE line in DIRECTIONS.md (an experiment direction) or
../TODO.md (engineering work) that links back here; the detail stays in this section.>
