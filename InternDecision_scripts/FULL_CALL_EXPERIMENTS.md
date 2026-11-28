# Intern-Decision full-call Fine-EQA experiments

Two configurations use the same baseline navigation path. Prismatic
`prism-dinosiglip+7b` scores image directions; TSDF selects the next move.
Intern-Decision-4B handles relevant-room selection, the visual stopping decision,
and the EAC judge. The final answer is the only difference:

| Configuration | Final QA |
| --- | --- |
| `config_intern_full_generate_qa.yaml` | The loaded Intern checkpoint's underlying `model.generate`, with the current image when exploration stops |
| `config_intern_full_qwen_qa.yaml` | Local Qwen3.5-4B, with the same answer prompt as the previous Qwen run |

The room decision scores each named room with a binary yes/no field and retains
up to three rooms whose probability of "yes" is at least 0.5. The stopping
decision uses the current RGB frame. If the step budget is exhausted, final QA
uses the existing no-image guess prompt. The EAC judge uses Intern choice fields
for grounding (0, 0.5, 1) and accuracy (1 to 5); its serialized value remains
compatible with `evaluation.score`.

The two configs are mutually exclusive with the separate `jev` and
`intern_decision` modes. The Intern-generate configuration has no Qwen
callback. In each episode result, `region_backend`, `stop_backend`,
`answer_backend`, and `judge_backend` record the active model.

Run one question, for example:

```bash
printf '[0]\n' > /tmp/intern-one-index.json
python main.py -cf InternDecision_scripts/config_intern_full_qwen_qa.yaml \
  --indices-file /tmp/intern-one-index.json --output-dir /tmp/intern-one
```

The EAC judge has changed from the Qwen baseline. Raw EAC metrics from these
runs therefore reflect both the model and judge change. Rejudge both answer
sets with the same judge before attributing metric differences to answering or
navigation.
