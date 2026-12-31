LLM judge now reads top-level JSON scores and rejects booleans. A score found only in a nested object such as `{"result": {"score": 0.9}}` now raises a metric error. (#710) (@Harshit-2118)
