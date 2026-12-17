# Variant comparison example

Compares three retrieval depths (`k` of 1, 2 and 3) on the same two items,
offline, and ranks them.

From the repository root:

```bash
oaeval run examples/variant-comparison/config.yaml
oaeval --json run examples/variant-comparison/config.yaml
```

`top-3` wins: it retrieves every expected context, so its `context_recall`
is 1.0. Each variant's report is saved in `./reports`, with a
`comparison-<time>.txt` beside them.
