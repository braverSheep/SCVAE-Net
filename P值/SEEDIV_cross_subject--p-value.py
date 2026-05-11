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
            56.8743, 74.7356, 71.6804, 73.4430, 87.3090,
            62.7497, 74.1481, 56.1692, 80.0235, 67.2150,
            69.0952, 77.3208, 85.6639, 52.2914, 85.5464
        ],
        [
            87.0192, 93.2692, 94.4712, 70.9135, 73.6779,
            57.8125, 95.1923, 81.3702, 65.2644, 74.6394,
            73.7981, 77.8846, 75.7212, 70.5529, 84.7356
        ],
        [
            76.8856, 82.4818, 78.7105, 79.4404, 82.2384,
            63.1387, 84.7932, 77.3723, 72.9927, 72.0195,
            58.6375, 67.0316, 62.0438, 88.6861, 75.3041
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
            63.2197, 76.0282, 70.2703, 64.1598, 74.3831,
            63.6898, 76.3807, 62.3972, 78.6134, 65.9224,
            72.9730, 72.3854, 73.0905, 49.4712, 67.8026
        ],
        [
            87.6202, 91.5865, 92.4279, 72.5962, 75.6010,
            46.0337, 90.0240, 74.8798, 70.3125, 70.6731,
            65.6250, 71.9952, 74.8798, 65.0240, 87.7404
        ],
        [
            65.3285, 73.7226, 71.4112, 60.3406, 81.5085,
            65.9367, 86.8613, 69.4647, 54.2579, 80.4136,
            53.8929, 62.6521, 58.3942, 73.3577, 63.2603
        ]
    ],
    "w/o L_sup": [
        [
            67.4501, 73.5605, 66.7450, 64.9824, 78.1434,
            56.7568, 74.6181, 56.8743, 68.9777, 70.2703,
            73.5605, 69.4477, 77.9083, 47.3561, 64.7474
        ],
        [
            91.1058, 86.6587, 91.4663, 69.7115, 74.2788,
            57.3317, 89.0625, 69.4712, 67.5481, 72.4760,
            64.5433, 72.7163, 74.2788, 65.3846, 84.8558
        ],
        [
            66.9100, 87.4696, 75.3041, 70.9246, 85.0365,
            61.3139, 86.9830, 73.6010, 67.1533, 77.6156,
            50.1217, 68.9781, 60.0973, 84.6715, 69.2214
        ]
    ],

    "w/o L_mmd": [
        [
            60.7521, 62.8672, 56.1692, 47.9436, 70.7403,
            52.9965, 71.9154, 51.7039, 78.6134, 67.6851,
            61.6921, 65.9224, 60.8696, 52.2914, 66.7450
        ],
        [
            78.6058, 76.4423, 70.1923, 65.2644, 59.6154,
            53.1250, 88.4615, 63.9423, 55.7692, 72.5962,
            66.3462, 77.2837, 52.4038, 63.1010, 59.2548
        ],
        [
            76.6423, 72.7494, 57.6642, 57.4209, 67.3966,
            61.8005, 80.2920, 80.2920, 75.1825, 58.8808,
            52.4331, 66.0584, 53.1630, 81.9951, 75.1825
        ]
    ],

    "w/o L_kl": [
        [
            63.8073, 71.7979, 65.8049, 65.6874, 81.3161,
            54.6416, 78.4959, 56.7568, 75.4407, 69.4477,
            75.4407, 68.0376, 75.0881, 47.2385, 71.9154
        ],
        [
            86.6587, 88.3413, 87.1394, 70.6731, 72.7163,
            49.5192, 84.2548, 82.3317, 67.6683, 74.8798,
            67.4279, 78.1250, 80.2885, 66.2260, 85.9375
        ],
        [
            71.4112, 81.7518, 66.9100, 66.7883, 69.5864,
            68.0049, 80.1703, 76.3990, 65.3285, 81.7518,
            54.0146, 65.0852, 57.0560, 79.4404, 63.9903
        ]
    ],
    "w/o CA block": [
        [
            57.4618, 77.7908, 66.3925, 70.1528, 82.6087,
            60.1645, 71.7979, 51.7039, 78.6134, 85.7814,
            84.0188, 72.7380, 72.8555, 47.8261, 76.8508
        ],
        [
            90.3846, 81.4904, 90.2644, 65.6250, 65.6250,
            49.7596, 91.7067, 70.7933, 82.3317, 75.0000,
            61.7788, 72.5962, 83.1731, 72.7163, 86.0577
        ],
        [
            74.3309, 87.1046, 76.6423, 76.3990, 84.7932,
            57.2993, 88.6861, 81.0219, 71.1679, 71.2895,
            58.7591, 63.0170, 61.3139, 81.7518, 69.3431
        ]
    ]
    }

    # =============================
    # 3. 批量计算五个消融实验的 p-value
    # =============================

results = batch_overall_paired_statistical_test(
        full_results=full_results,
        variant_results_dict=variant_results_dict,
        dataset_name="SEEDIV",
        alpha=0.05,
        alternative="greater",
        save_path="SEEDIV_cross_subject_ablation_statistical_test_results.xlsx"
    )
print(results)