# 逐题交叉分析：选择题 medqa_mcq

比较 gateway-deepseek / baseline（`20261126-102531-gateway-deepseek-baseline-medqa_mcq`）、gateway-deepseek / kg（`20261127-215116-gateway-deepseek-kg-medqa_mcq`）、local-qwen3-5-9b / baseline（`20261127-164417-local-qwen3-5-9b-baseline-medqa_mcq`）、local-qwen3-5-9b / kg（`20261128-152023-local-qwen3-5-9b-kg-medqa_mcq`）、local-qwen3-5-9b / kg_gnn（`20261128-212542-local-qwen3-5-9b-kg_gnn-medqa_mcq`） 共有的 3,426 道题。差值都是后者减前者，括号里是 95% 置信区间。

## 各次运行

| 运行 | 答对 | 准确率 | 未提交 | 只有它答错 |
|---|---|---|---|---|
| gateway-deepseek / baseline | 3242 | 94.6% | 3 | 16 |
| gateway-deepseek / kg | 3246 | 94.8% | 2 | 9 |
| local-qwen3-5-9b / baseline | 3060 | 89.3% | 0 | 76 |
| local-qwen3-5-9b / kg | 3063 | 89.4% | 0 | 51 |
| local-qwen3-5-9b / kg_gnn | 3062 | 89.4% | 3 | 61 |

“只有它答错”是其余运行都答对、只有这一次运行答错的题数。

## 两两比较

| 对比（后者相对前者） | 准确率之差（95% 置信区间） | 都对 | 只有前者对 | 只有后者对 | 都错 | 选同一个选项 |
|---|---|---|---|---|---|---|
| gateway-deepseek / baseline → gateway-deepseek / kg | +0.12%（−0.38% 到 +0.61%） | 3207 | 35 | 39 | 145 | 97.6% |
| gateway-deepseek / baseline → local-qwen3-5-9b / baseline | −5.31%（−6.30% 到 −4.35%） | 3003 | 239 | 57 | 127 | 90.9% |
| gateway-deepseek / baseline → local-qwen3-5-9b / kg | −5.22%（−6.16% 到 −4.29%） | 3014 | 228 | 49 | 135 | 91.3% |
| gateway-deepseek / baseline → local-qwen3-5-9b / kg_gnn | −5.25%（−6.22% 到 −4.32%） | 3011 | 231 | 51 | 133 | 91.3% |
| gateway-deepseek / kg → local-qwen3-5-9b / baseline | −5.43%（−6.42% 到 −4.50%） | 3006 | 240 | 54 | 126 | 90.9% |
| gateway-deepseek / kg → local-qwen3-5-9b / kg | −5.34%（−6.25% 到 −4.44%） | 3022 | 224 | 41 | 139 | 91.8% |
| gateway-deepseek / kg → local-qwen3-5-9b / kg_gnn | −5.37%（−6.30% 到 −4.47%） | 3018 | 228 | 44 | 136 | 91.5% |
| local-qwen3-5-9b / baseline → local-qwen3-5-9b / kg | +0.09%（−0.79% 到 +0.96%） | 2942 | 118 | 121 | 245 | 92.2% |
| local-qwen3-5-9b / baseline → local-qwen3-5-9b / kg_gnn | +0.06%（−0.82% 到 +0.96%） | 2939 | 121 | 123 | 243 | 92.1% |
| local-qwen3-5-9b / kg → local-qwen3-5-9b / kg_gnn | −0.03%（−0.88% 到 +0.82%） | 2953 | 110 | 109 | 254 | 93.0% |

## 所有运行合起来看

全部答对 2,833 道，至少一次运行答对 3,327 道，全部答错 99 道（按题型：其他 60 道、检查 7 道、治疗 17 道、诊断 15 道）。

测试集里题干重复出现的同一道题共 26 组（选项打乱或换过干扰项）。同一组里前后选了同一个选项内容的：gateway-deepseek / baseline 26 组、gateway-deepseek / kg 26 组、local-qwen3-5-9b / baseline 26 组、local-qwen3-5-9b / kg 24 组、local-qwen3-5-9b / kg_gnn 25 组。

## 选了哪个字母

| 运行 | A | B | C | D |
|---|---|---|---|---|
| gateway-deepseek / baseline | 785 | 898 | 922 | 818 |
| gateway-deepseek / kg | 787 | 898 | 931 | 808 |
| local-qwen3-5-9b / baseline | 791 | 919 | 905 | 811 |
| local-qwen3-5-9b / kg | 782 | 911 | 920 | 813 |
| local-qwen3-5-9b / kg_gnn | 797 | 885 | 932 | 809 |
| 标准答案 | 779 | 926 | 902 | 819 |
