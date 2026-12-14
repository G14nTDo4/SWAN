# Pathology Agent Benchmark Comparison

| Agent | N | Correct | Acc (%) | Avg Steps | Avg ROIs | Avg Images | Avg VLM Calls | Avg LLM Calls | Avg Tokens | Avg Time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `baseline` | 30 | 11 | 36.67 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 1337.1 | 6.40 |
| `pathagent` | 30 | 13 | 43.33 | 1.30 | 3.67 | 3.67 | 3.67 | 3.77 | 6765.7 | 53.79 |
| `pathnavigate` | 30 | 15 | 50.00 | 1.23 | 3.70 | 3.70 | 3.70 | 1.23 | 4028.1 | 41.64 |
| `beacon` | 30 | 14 | 46.67 | 1.53 | 4.17 | 4.17 | 4.17 | 4.37 | 8449.4 | 59.79 |
