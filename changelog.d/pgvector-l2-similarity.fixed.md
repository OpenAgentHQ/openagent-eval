The `pgvector` retriever now scores L2 distances using `1 / (1 + distance)`. Distances of 1 or greater now produce distinct, positive scores. (#494) (@srimon12)
