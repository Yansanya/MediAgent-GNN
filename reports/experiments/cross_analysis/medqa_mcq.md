# 逐题交叉分析：选择题 medqa_mcq

比较 gateway-deepseek（`20261126-102531-gateway-deepseek-baseline-medqa_mcq`）、gateway-glm-flash（`20261126-130240-gateway-glm-flash-baseline-medqa_mcq`）、gateway-qwen-flash-next（`20261126-133845-gateway-qwen-flash-next-baseline-medqa_mcq`） 共有的 3,426 道题。差值都是后者减前者，括号里是 95% 置信区间。

## 各次运行

| 运行 | 答对 | 准确率 | 未提交 | 只有它答错 |
|---|---|---|---|---|
| gateway-deepseek | 3242 | 94.6% | 3 | 37 |
| gateway-glm-flash | 3239 | 94.5% | 0 | 44 |
| gateway-qwen-flash-next | 3242 | 94.6% | 0 | 52 |

“只有它答错”是其余运行都答对、只有这一次运行答错的题数。

## 两两比较

| 对比（后者相对前者） | 准确率之差（95% 置信区间） | 都对 | 只有前者对 | 只有后者对 | 都错 | 选同一个选项 |
|---|---|---|---|---|---|---|
| gateway-deepseek → gateway-glm-flash | −0.09%（−0.70% 到 +0.53%） | 3185 | 57 | 54 | 130 | 96.4% |
| gateway-deepseek → gateway-qwen-flash-next | +0.00%（−0.64% 到 +0.64%） | 3177 | 65 | 65 | 119 | 95.8% |
| gateway-glm-flash → gateway-qwen-flash-next | +0.09%（−0.58% 到 +0.79%） | 3170 | 69 | 72 | 115 | 95.5% |

## 所有运行合起来看

全部答对 3,133 道，至少一次运行答对 3,324 道，全部答错 102 道（按题型：其他 60 道、检查 7 道、治疗 20 道、诊断 15 道）。

测试集里题干重复出现的同一道题共 26 组（选项打乱或换过干扰项）。同一组里前后选了同一个选项内容的：gateway-deepseek 26 组、gateway-glm-flash 26 组、gateway-qwen-flash-next 25 组。

## 选了哪个字母

| 运行 | A | B | C | D |
|---|---|---|---|---|
| gateway-deepseek | 785 | 898 | 922 | 818 |
| gateway-glm-flash | 774 | 897 | 934 | 821 |
| gateway-qwen-flash-next | 781 | 908 | 927 | 810 |
| 标准答案 | 779 | 926 | 902 | 819 |
