The `pgvector` retriever now maps L2 distances above 1 with `1 / (1 + distance)`, so they stay distinct and non-zero instead of all scoring 0.0. (#494) (@srimon12)
