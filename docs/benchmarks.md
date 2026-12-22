# Community benchmarks

`oaeval benchmark` lets you share an aggregate-only summary of one saved
report with the community benchmark repository,
[OpenAgentHQ/openagent-eval-benchmarks](https://github.com/OpenAgentHQ/openagent-eval-benchmarks).
It is opt-in for every submission. `oaeval run` never sends anything, and no
setting turns submission on. The design is in
[RFC 0001](rfcs/0001-opt-in-community-benchmarks.md), with the decisions
recorded in issue #438.

## Preview a payload

```bash
oaeval benchmark preview latest --task general_qa
```

`preview` prints the exact JSON a submission would contain. It reads the
saved report and makes no network request.

## Submit a payload

```bash
oaeval benchmark submit latest --task general_qa
```

`submit` shows the destination and the payload, says that the entry will be
public, and asks for confirmation. The default answer is no. When you
confirm, it opens a pre-filled issue form in the benchmarks repository in
your browser. OpenAgent Eval itself makes no network request, but the payload
is part of the form's address, so GitHub receives it as soon as your browser
loads the form, even if you then close the tab. The entry becomes public only
when you select **Submit new issue**.

`submit` needs the full report that `oaeval run` saved, by its ID or
`latest`. A JSON export made with `--output json` keeps only a few example
results, so its scores wouldn't describe the run, and `submit` rejects it.

`--yes` skips the prompt for automation. It applies to that one command and
is never saved as a default.

If no browser can be opened, the command prints the issue URL so you can open
it yourself. Your local evaluation and report are unaffected, and you can run
the command again at any time.

## What is sent

Only these fields, from schema version 1. Anything else is never sent.

| Field | Contents |
|-------|----------|
| `schema_version` | `1` |
| `openagent_eval_version` | The version that produced the report |
| `task` | The label you pass with `--task`: `general_qa`, `customer_support`, `technical_docs`, `code`, `legal`, `medical`, `finance`, `education`, `ecommerce` or `other` |
| `pipeline` | `rag` or `agent` |
| `sample_count` | Successful evaluations in the run |
| `metrics` | Mean scores of built-in quality metrics over the items that didn't fail, rounded to 2 decimal places |
| `config.retriever` | The configured retriever name if it is a built-in one, or `other`. A plugin installed under a built-in name is reported as that built-in. Always `other` for agent runs, which use no retriever |
| `config.top_k` | Retrieval depth bucket: `1-3`, `4-5`, `6-10`, `11-20` or `21+`. An unset `k` counts as the default of 5. `null` for agent runs |

A submission never includes prompts, questions, answers, ground truth,
retrieved contexts, per-item results, dataset names or paths, model names,
environment variables, API keys, provider settings or run names. Latency,
token count, cost and plugin metrics are left out too.

## Minimum sample count

A report needs at least 10 successful evaluations, and a metric is included
only if at least 10 items that didn't fail were scored on it. Failed items get
placeholder scores of 0, so they are left out of the means, as is the score of a
metric that raised an error. Items whose retrieval failed don't count either,
because they were answered from the dataset's own context. A report that falls
short is rejected before any browser opens.

## Who sees what

- The entry is public in the benchmarks repository.
- GitHub receives the payload when your browser loads the form, before you
  file anything.
- The issue is filed from your GitHub account, so your GitHub username is
  public on it.
- GitHub sees network details such as your IP address when you file the
  issue. Aggregate scores are not a guarantee of anonymity, especially for a
  small or unusual dataset.

## Moderation, retention and removal

The OpenAgentHQ maintainer reviews and moderates the benchmarks repository.
Entries stay published until someone asks for them to be removed. To remove
an entry, open an issue in the benchmarks repository. The project runs no
server, so it keeps no request logs; GitHub's own logging and retention
apply. Once public data has been copied or cached elsewhere, complete removal
may not be possible.
