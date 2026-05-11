import numpy as np
import pandas as pd
from scipy.stats import shapiro, ttest_rel, wilcoxon


def significance_marker(p_value):
    """
    根据 p-value 返回显著性标记。
    """
    if p_value < 0.001:
        return "***"
    elif p_value < 0.01:
        return "**"
    elif p_value < 0.05:
        return "*"
    else:
        return "ns"


def single_paired_statistical_test(
    mu_results,
    comparison_results,
    comparison_name,
    alpha=0.05,
    alternative="greater"
):
    """
    将三个 session 下所有 subject 的结果合并后，
    计算某一种实验设置与 μ 之间的整体 p-value。

    参数
    ----
    mu_results:
        使用 μ 作为分类器输入时的结果，形状为 [num_sessions, num_subjects]
        例如 [3, 15]

    comparison_results:
        需要与 μ 比较的实验结果，例如 σ²、μ+σ²、[μ,σ²]
        形状必须与 mu_results 一致

    comparison_name:
        当前比较对象名称，例如 "sigma^2"

    alpha:
        显著性水平，默认 0.05

    alternative:
        检验方向：
        - "greater": 检验 μ 是否显著优于当前比较方法
        - "two-sided": 检验二者是否存在显著差异
        - "less": 检验 μ 是否显著低于当前比较方法

    返回
    ----
    dict
    """

    mu_results = np.asarray(mu_results, dtype=float)
    comparison_results = np.asarray(comparison_results, dtype=float)

    if mu_results.shape != comparison_results.shape:
        raise ValueError(
            f"{comparison_name} 的结果形状与 μ 结果不一致，"
            f"当前 mu_results.shape={mu_results.shape}, "
            f"comparison_results.shape={comparison_results.shape}"
        )

    if mu_results.ndim != 2:
        raise ValueError(
            "输入结果应为二维结构，形状应为 [num_sessions, num_subjects]。"
        )

    num_sessions, num_subjects = mu_results.shape

    # 将三个 session 的所有 subject 结果合并
    mu_all = mu_results.reshape(-1)
    comparison_all = comparison_results.reshape(-1)

    # 配对差值：μ - 当前比较方法
    diff = mu_all - comparison_all

    # Shapiro-Wilk 正态性检验
    shapiro_stat, shapiro_p = shapiro(diff)

    # 如果配对差值满足正态性，使用 paired t-test
    # if shapiro_p >= alpha:
    #     test_name = "Paired t-test"

    #     stat, p_value = ttest_rel(
    #         mu_all,
    #         comparison_all,
    #         alternative=alternative
    #     )

    #     df = len(mu_all) - 1
    #     statistic_name = "t-value"

    # # 如果配对差值不满足正态性，使用 Wilcoxon signed-rank test
    # else:
    test_name = "Wilcoxon signed-rank test"

    if np.allclose(diff, 0):
        stat = 0.0
        p_value = 1.0
    else:
        stat, p_value = wilcoxon(
            mu_all,
                comparison_all,
                alternative=alternative,
                zero_method="wilcox"
            )

    df = "N/A"
    statistic_name = "Wilcoxon statistic"

    result = {
        "Comparison": f"mu vs. {comparison_name}",
        "Baseline": "mu",
        "Compared Method": comparison_name,
        "Num Sessions": num_sessions,
        "Num Subjects": num_subjects,
        "Num Pairs": len(mu_all),

        "Mu Mean": np.mean(mu_all),
        "Compared Mean": np.mean(comparison_all),
        "Mean Difference": np.mean(diff),

        "Shapiro-Wilk W": shapiro_stat,
        "Shapiro-Wilk p": shapiro_p,
        "Normality": "Satisfied" if shapiro_p >= alpha else "Not satisfied",

        "Test Used": test_name,
        "Statistic Name": statistic_name,
        "Statistic": stat,
        "df": df,
        "alpha": alpha,
        "p-value": p_value,
        "Significance": significance_marker(p_value)
    }

    return result


def batch_paired_statistical_test(
    mu_results,
    comparison_results_dict,
    alpha=0.05,
    alternative="greater",
    save_path="mu_comparison_statistical_test_results.xlsx"
):
    """
    批量计算 σ²、μ+σ²、[μ,σ²] 与 μ 之间的 p-value，
    并将结果保存到同一个 Excel 表格中。
    """

    all_results = []

    for comparison_name, comparison_results in comparison_results_dict.items():
        result = single_paired_statistical_test(
            mu_results=mu_results,
            comparison_results=comparison_results,
            comparison_name=comparison_name,
            alpha=alpha,
            alternative=alternative
        )

        all_results.append(result)

    df_results = pd.DataFrame(all_results)

    if save_path is not None:
        df_results.to_excel(save_path, index=False)

    return df_results


if __name__ == "__main__":

    # =============================
    # 1. μ 的实验结果
    # 这里放使用 μ 作为分类器输入时的结果
    # 形状：[3, 15]
    # =============================
    mu_results = [
        [
            100.0000, 100.0000, 92.9929, 92.5178, 94.5368,
            93.1116, 100.0000, 100.0000, 100.0000, 96.5558,
            100.0000, 93.9430, 100.0000, 100.0000, 100.0000
        ],
        [
            100.0000, 93.5867, 100.0000, 75.5344, 93.1116,
            93.9430, 100.0000, 100.0000, 100.0000, 93.9430,
            100.0000, 87.6485, 100.0000, 100.0000, 100.0000
        ],
        [
            100.0000, 100.0000, 93.5867, 93.9430, 87.8860,
            100.0000, 100.0000, 100.0000, 93.1116, 100.0000,
            100.0000, 93.9430, 100.0000, 93.9430, 100.0000
        ]
    ]

    # =============================
    # 2. 三种需要与 μ 比较的实验结果
    # 请将下面示例数据替换为您真实的实验结果
    # 每一种实验结果都应为 [3, 15]
    # =============================
    comparison_results_dict = {
    "sigma^2": [
        [
            100.0000, 100.0000, 92.9929, 81.5914, 89.3112,
            92.9929, 100.0000, 100.0000, 94.5368, 88.5986,
            100.0000, 100.0000, 100.0000, 100.0000, 100.0000
        ],
        [
            100.0000, 97.5059, 80.1663, 75.8907, 92.9929,
            86.1045, 100.0000, 100.0000, 96.3183, 93.9430,
            100.0000, 87.8860, 87.8860, 100.0000, 100.0000
        ],
        [
            100.0000, 80.2850, 100.0000, 73.7530, 96.0808,
            93.1116, 100.0000, 95.7245, 91.2114, 93.1116,
            100.0000, 92.9929, 94.5368, 93.1116, 100.0000
        ]
    ],

    "mu + sigma^2": [
        [
            100.0000, 100.0000, 92.9929, 87.0546, 94.5368,
            93.9430, 100.0000, 94.5368, 93.1116, 94.5368,
            100.0000, 100.0000, 93.9430, 100.0000, 100.0000
        ],
        [
            100.0000, 94.2993, 86.2233, 75.8907, 100.0000,
            75.6532, 100.0000, 100.0000, 100.0000, 100.0000,
            100.0000, 80.7601, 100.0000, 100.0000, 100.0000
        ],
        [
            100.0000, 95.8432, 92.1615, 78.3848, 92.9929,
            100.0000, 100.0000, 100.0000, 100.0000, 95.4869,
            100.0000, 100.0000, 93.9430, 93.1116, 100.0000
        ]
    ],

    "[mu, sigma^2]": [
        [
            97.3872, 93.1116, 92.9929, 100.0000, 94.5368,
            93.9430, 100.0000, 100.0000, 94.5368, 94.5368,
            100.0000, 100.0000, 100.0000, 100.0000, 100.0000
        ],
        [
            100.0000, 96.4371, 93.1116, 79.8100, 92.1615,
            80.0475, 93.5867, 100.0000, 93.1116, 93.9430,
            100.0000, 87.0546, 100.0000, 94.5368, 100.0000
        ],
        [
            100.0000, 94.2993, 93.1116, 70.3088, 94.5368,
            93.9430, 93.9430, 100.0000, 86.2233, 100.0000,
            100.0000, 93.9430, 100.0000, 93.1116, 100.0000
        ]
    ],
    }

    # =============================
    # 3. 批量计算三种实验与 μ 的 p-value
    # =============================
    results = batch_paired_statistical_test(
        mu_results=mu_results,
        comparison_results_dict=comparison_results_dict,
        alpha=0.05,
        alternative="greater",
        save_path="mu_comparison_SEED_corss_session_statistical_test_results.xlsx"
    )

    print(results)