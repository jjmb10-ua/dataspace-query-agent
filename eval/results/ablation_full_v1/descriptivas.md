### Benchmark `extraction` (8.4)

| metric | gemma4 | llama3.1 | llama3.2 | qwen3 |
|---|---|---|---|---|
| total | 53 | 53 | 53 | 53 |
| scored | 43 | 43 | 43 | 43 |
| parse_ok | 53 | 53 | 53 | 53 |
| macro_f1 | 0.5078 | 0.4583 | 0.4671 | 0.6182 |
| explicit_f1_mean | 0.2791 | 0.3488 | 0.2326 | 0.3953 |
| implicit_f1_mean | 0.7442 | 0.5814 | 0.7442 | 0.7442 |
| summary_f1_mean | 0.1628 | 0.0930 | 0.2326 | 0.4806 |
| catalogs_f1_mean | 0.8450 | 0.8101 | 0.6589 | 0.8527 |
| aggregation_type_accuracy | 0.3721 | 0.1163 | 0.2093 | 0.7907 |
| sql_scored | 34 | 34 | 34 | 34 |
| sql_macro_score_mean | 0.5172 | 0.3054 | 0.1912 | 0.5964 |
| sql_tables_f1_mean | 0.7500 | 0.3814 | 0.1471 | 0.6961 |
| sql_aggregations_f1_mean | 0.3235 | 0.2059 | 0.1471 | 0.4706 |
| sql_group_by_f1_mean | 0.2647 | 0.2059 | 0.1471 | 0.5588 |
| latency_s_mean | 54.8460 | 70.5800 | 24.1600 | 214.4440 |

### Benchmark `sql_direct` (8.5)

| metric | gemma4 | llama3.1 | llama3.2 | qwen3 |
|---|---|---|---|---|
| total | 34 | 34 | 34 | 34 |
| parse_ok | 17 | 17 | 21 | 28 |
| sql_macro_score_mean | 0.3121 | 0.2631 | 0.3660 | 0.6479 |
| sql_tables_f1_mean | 0.3725 | 0.2059 | 0.3431 | 0.7108 |
| sql_aggregations_f1_mean | 0.1765 | 0.2549 | 0.3529 | 0.5000 |
| sql_group_by_f1_mean | 0.2353 | 0.2941 | 0.2941 | 0.5882 |
| latency_s_mean | 48.3890 | 24.0010 | 4.5020 | 236.2020 |

### Benchmark `sql_from_gold` (8.4b)

| metric | gemma4 | llama3.1 | llama3.2 | qwen3 |
|---|---|---|---|---|
| total | 34 | 34 | 34 | 34 |
| parse_ok | 28 | 24 | 14 | 28 |
| sql_macro_score_mean | 0.6699 | 0.5122 | 0.2288 | 0.7091 |
| sql_tables_f1_mean | 0.7843 | 0.7059 | 0.1176 | 0.8137 |
| sql_select_cols_f1_mean | 0.6471 | 0.4608 | 0.1961 | 0.6471 |
| sql_aggregations_f1_mean | 0.5294 | 0.2500 | 0.1765 | 0.6176 |
| sql_group_by_f1_mean | 0.6471 | 0.4216 | 0.2647 | 0.7353 |
| join_match_rate | 0.6765 | 0.6176 | 0.3235 | 0.6765 |
| where_match_rate | 0.7353 | 0.6176 | 0.2941 | 0.7647 |
| latency_s_mean | 35.0350 | 18.5860 | 5.6590 | 241.1600 |