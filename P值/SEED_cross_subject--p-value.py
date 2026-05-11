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


def single_overall_paired_statistical_test(
    full_results,
    variant_results,
    variant_name,
    dataset_name="SEED",
    alpha=0.05,
    alternative="greater"
):
    """
    对完整模型和某一个消融模型进行整体配对统计检验。

    参数
    ----
    full_results:
        完整模型结果，形状为 [num_sessions, num_subjects]，例如 [3, 15]

    variant_results:
        某一个消融模型结果，形状应与 full_results 一致

    variant_name:
        消融模型名称，例如 "w/o L_recon"

    dataset_name:
        数据集名称，例如 "SEED"

    alpha:
        显著性水平，默认 0.05

    alternative:
        检验方向：
        - "greater": 完整模型是否显著优于消融模型
        - "two-sided": 二者是否存在显著差异
        - "less": 完整模型是否显著低于消融模型

    返回
    ----
    dict
    """

    full_results = np.asarray(full_results, dtype=float)
    variant_results = np.asarray(variant_results, dtype=float)

    # 检查形状是否一致
    if full_results.shape != variant_results.shape:
        raise ValueError(
            f"{variant_name} 的结果形状与完整模型不一致："
            f"full_results.shape={full_results.shape}, "
            f"variant_results.shape={variant_results.shape}"
        )

    # 要求输入为 [num_sessions, num_subjects]
    if full_results.ndim != 2:
        raise ValueError(
            "输入结果应为二维结构，形状应为 [num_sessions, num_subjects]。"
        )

    num_sessions, num_subjects = full_results.shape

    # 将所有 session 和 subject 的结果合并
    full_all = full_results.reshape(-1)
    variant_all = variant_results.reshape(-1)

    # 配对差值：完整模型 - 消融模型
    diff = full_all - variant_all

    # Shapiro-Wilk 正态性检验
    shapiro_stat, shapiro_p = shapiro(diff)

    # 如果差值满足正态性，则使用 paired t-test
    # if shapiro_p >= alpha:
    #     test_name = "Paired t-test"

    #     stat, p_value = ttest_rel(
    #         full_all,
    #         variant_all,
    #         alternative=alternative
    #     )

    #     df = len(full_all) - 1
    #     statistic_name = "t-value"

    # 如果差值不满足正态性，则使用 Wilcoxon signed-rank test
    # else:
    test_name = "Wilcoxon signed-rank test"

    if np.allclose(diff, 0):
        stat = 0.0
        p_value = 1.0
    else:
        stat, p_value = wilcoxon(
            full_all,
            variant_all,
            alternative=alternative,
            zero_method="wilcox"
            )

    df = "N/A"
    statistic_name = "Wilcoxon statistic"

    result = {
        "Dataset": dataset_name,
        "Comparison": f"SCVAE-Net vs. {variant_name}",
        "Variant": variant_name,
        "Num Sessions": num_sessions,
        "Num Subjects": num_subjects,
        "Num Pairs": len(full_all),

        "Full Mean": np.mean(full_all),
        "Variant Mean": np.mean(variant_all),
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


def batch_overall_paired_statistical_test(
    full_results,
    variant_results_dict,
    dataset_name="SEED",
    alpha=0.05,
    alternative="greater",
    save_path="ablation_statistical_test_results.xlsx"
):
    """
    批量计算多个消融模型与完整模型之间的整体 p-value，
    并将结果保存到同一个 Excel 表格中。

    参数
    ----
    full_results:
        完整模型结果，形状为 [num_sessions, num_subjects]

    variant_results_dict:
        字典形式，key 为消融模型名称，value 为该消融模型结果。
        例如：
        {
            "w/o L_recon": [...],
            "w/o L_sup": [...],
            ...
        }

    dataset_name:
        数据集名称，例如 "SEED"

    alpha:
        显著性水平

    alternative:
        检验方向

    save_path:
        Excel 保存路径

    返回
    ----
    pandas.DataFrame
    """

    all_results = []

    for variant_name, variant_results in variant_results_dict.items():
        result = single_overall_paired_statistical_test(
            full_results=full_results,
            variant_results=variant_results,
            variant_name=variant_name,
            dataset_name=dataset_name,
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
    # 1. 完整模型 SCVAE-Net 结果
    # 形状：[3, 15]
    # =============================
    full_results = [
        [
            100.0000, 100.0000, 92.9929, 93.9430, 100.0000,
            100.0000, 100.0000, 86.1045, 100.0000, 91.6865,
            100.0000, 100.0000, 80.0475, 100.0000, 100.0000
        ],
        [
            100.0000, 92.9929, 100.0000, 92.0428, 93.1116,
            95.0119, 93.9430, 100.0000, 100.0000, 100.0000,
            100.0000, 82.4228, 80.0475, 73.0404, 100.0000
        ],
        [
            100.0000, 86.2233, 100.0000, 93.9430, 94.5368,
            86.2233, 93.9430, 100.0000, 100.0000, 100.0000,
            100.0000, 87.0546, 86.2233, 100.0000, 100.0000
        ]
    ]
    # =============================
    # 2. 五种消融模型结果
    # 请将下面的数据替换成您真实的实验结果
    # 每一种消融模型都应为 [3, 15]
    # =============================
variant_results_dict = {
    "w/o L_recon": [
        [
            93.1116, 94.2993, 81.4727, 100.0000, 94.5368,
            97.3872, 100.0000, 86.1045, 89.4299, 93.1116,
            100.0000, 100.0000, 93.9430, 99.0499, 100.0000
        ],
        [
            100.0000, 89.3112, 100.0000, 88.4798, 93.1116,
            93.9430, 83.1354, 100.0000, 100.0000, 90.2613,
            85.9857, 81.5914, 80.0475, 80.2850, 81.5914
        ],
        [
            100.0000, 86.2233, 100.0000, 100.0000, 94.5368,
            93.1116, 93.9430, 95.7245, 100.0000, 93.1116,
            100.0000, 87.0546, 79.3349, 100.0000, 100.0000
        ]
    ],

    "w/o L_sup": [
        [
            99.5249, 100.0000, 92.9929, 93.9430, 94.5368,
            87.5297, 96.9121, 90.2613, 100.0000, 87.0546,
            100.0000, 93.9430, 80.7601, 100.0000, 100.0000
        ],
        [
            90.2613, 87.2922, 100.0000, 94.5368, 86.1045,
            100.0000, 80.8789, 100.0000, 100.0000, 85.9857,
            100.0000, 81.5914, 73.0404, 73.0404, 93.1116
        ],
        [
            93.1116, 86.1045, 100.0000, 93.9430, 82.3040,
            90.3800, 95.9620, 93.9430, 100.0000, 93.1116,
            100.0000, 87.0546, 86.2233, 100.0000, 100.0000
        ]
    ],

    "w/o L_mmd": [
        [
            87.0546, 78.1473, 73.7530, 93.1116, 87.6485,
            75.7720, 86.2233, 87.0546, 85.9857, 81.9477,
            93.1116, 83.1354, 61.8765, 89.3112, 74.4656
        ],
        [
            86.2233, 80.4038, 100.0000, 78.0285, 80.0475,
            87.0546, 68.6461, 87.6485, 100.0000, 93.1116,
            86.2233, 67.4584, 74.3468, 73.1591, 87.6485
        ],
        [
            72.5653, 71.0214, 100.0000, 62.9454, 80.7601,
            86.2233, 82.0665, 93.5867, 100.0000, 78.6223,
            100.0000, 79.2162, 80.2850, 80.5226, 100.0000
        ]
    ],

    "w/o L_kl": [
        [
            100.0000, 99.6437, 93.9430, 93.1116, 92.9929,
            81.4727, 100.0000, 93.1116, 87.5297, 93.1116,
            100.0000, 93.9430, 87.0546, 92.0428, 100.0000
        ],
        [
            86.2233, 86.9359, 100.0000, 88.4798, 86.2233,
            100.0000, 80.6413, 100.0000, 100.0000, 94.1805,
            100.0000, 68.6461, 79.3349, 74.2280, 94.5368
        ],
        [
            100.0000, 86.1045, 100.0000, 93.9430, 94.5368,
            86.2233, 97.6247, 98.2185, 100.0000, 93.1116,
            100.0000, 87.0546, 93.1116, 100.0000, 100.0000
        ]
    ],
    "w/o CA block": [
        [100.0000, 100.0000, 93.9430, 93.9430, 94.5368, 88.4798, 100.0000, 79.4537, 92.9929, 93.1116, 100.0000, 93.9430, 92.9929, 91.0926, 100.0000],
        [79.3349, 87.2922, 100.0000, 88.4798, 93.1116, 92.9929, 87.6485, 100.0000, 100.0000, 88.1235, 100.0000, 81.5914, 80.0475, 87.2922, 87.0546],
        [100.0000, 87.4109, 100.0000, 93.9430, 94.5368, 93.1116, 97.8622, 100.0000, 100.0000, 88.5986, 100.0000, 93.1116, 79.8100, 100.0000, 100.0000]
    ]}

    # =============================
    # 3. 批量计算五个消融实验的 p-value
    # =============================

results = batch_overall_paired_statistical_test(
        full_results=full_results,
        variant_results_dict=variant_results_dict,
        dataset_name="SEED",
        alpha=0.05,
        alternative="greater",
        save_path="SEED_cross_subject_ablation_statistical_test_results.xlsx"
    )
print(results)