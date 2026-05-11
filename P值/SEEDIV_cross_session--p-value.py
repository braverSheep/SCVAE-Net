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
            77.5558, 84.2538, 71.7979, 94.7121, 73.0905,
            67.5676, 84.6063, 88.6016, 82.1387, 66.2750,
            65.6874, 73.9130, 51.5864, 76.7333, 81.3161
        ],
        [
            83.0529, 90.9856, 84.0144, 83.0529, 80.4087,
            86.0577, 90.1442, 87.5000, 66.8269, 76.5625,
            57.6923, 78.0048, 85.5769, 87.9808, 100.0000
        ],
        [
            76.5207, 91.8491, 66.7883, 89.0511, 77.4939,
            98.0535, 90.7543, 94.4039, 72.9927, 68.7348,
            65.5718, 67.7616, 63.1387, 84.3066, 89.9027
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
            68.5076, 82.4912, 70.9753, 92.1269, 71.4454,
            65.9224, 72.1504, 88.7192, 81.0811, 54.1716,
            63.1022, 69.3302, 53.2315, 81.4336, 87.7791
        ],
        [
            84.7356, 88.2212, 82.3317, 84.0144, 78.0048,
            81.8510, 92.0673, 87.5000, 62.2596, 76.6827,
            50.6010, 71.9952, 78.4856, 88.9423, 100.0000
        ],
        [
            69.9513, 73.7226, 69.4647, 86.4964, 70.1946,
            87.8345, 88.3212, 92.8224, 65.2068, 72.7494,
            72.0195, 70.3163, 66.6667, 86.3747, 95.0122
        ]
    ],

    "w/o L_sup": [
        [
            72.5029, 86.3690, 71.2103, 84.1363, 71.6804,
            71.2103, 79.7885, 87.3090, 79.2009, 60.0470,
            68.6251, 76.6157, 55.4642, 75.7932, 85.8989
        ],
        [
            82.3317, 92.4279, 78.7260, 82.2115, 79.8077,
            79.5673, 92.0673, 90.3846, 64.7837, 79.3269,
            50.9615, 74.1587, 80.5288, 87.2596, 100.0000
        ],
        [
            73.4793, 89.2944, 67.1533, 86.9830, 72.0195,
            97.4453, 96.5937, 91.7275, 69.7080, 75.3041,
            68.4915, 67.1533, 74.2092, 92.2141, 95.3771
        ]
    ],

    "w/o L_mmd": [
        [
            69.4477, 69.6827, 70.9753, 86.3690, 70.7403,
            60.3995, 81.9036, 78.8484, 64.5123, 46.5335,
            58.7544, 74.0306, 68.3901, 81.9036, 77.5558
        ],
        [
            70.9135, 66.5865, 75.7212, 83.5337, 70.7933,
            73.7981, 86.8990, 86.0577, 66.8269, 76.5625,
            51.9231, 79.5673, 81.0096, 87.6202, 100.0000
        ],
        [
            73.4793, 61.9221, 46.9586, 84.3066, 66.4234,
            88.5645, 83.4550, 85.2798, 53.0414, 70.8029,
            74.9392, 69.2214, 69.5864, 82.3601, 90.3893
        ]
    ],
    "w/o L_kl": [
        [
            71.3278, 89.1892, 77.4383, 90.9518, 74.2656,
            66.0400, 75.0881, 85.6639, 77.3208, 50.1763,
            68.6251, 70.0353, 51.5864, 73.0905, 80.1410
        ],
        [
            78.7260, 84.4952, 76.3221, 84.6154, 77.8846,
            87.0192, 90.3846, 90.3846, 59.2548, 80.6490,
            54.3269, 78.6058, 82.5721, 86.6587, 100.0000
        ],
        [
            74.3309, 81.5085, 74.6959, 88.0779, 65.0852,
            95.2555, 90.0243, 90.0243, 59.0024, 62.5304,
            60.7056, 60.4623, 62.7737, 88.3212, 90.7543
        ]
    ],
    "w/o CA block": [
        [
            71.9154, 88.9542, 66.9800, 96.0047, 64.6298,
            62.9847, 79.5535, 85.6639, 75.2056, 60.8696,
            67.2150, 78.6134, 55.1116, 86.6040, 74.0306
        ],
        [
            83.5337, 94.1106, 84.1346, 90.5048, 80.7692,
            74.2788, 88.9423, 90.3846, 66.3462, 83.6538,
            56.9712, 65.1442, 80.2885, 88.9423, 100.0000
        ],
        [
            67.1533, 82.8467, 62.5304, 87.7129, 70.6813,
            85.6448, 88.4428, 85.6448, 67.2749, 67.5182,
            72.5061, 65.3285, 61.8005, 88.5645, 92.2141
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
        save_path="SEEDIV_cross_session_ablation_statistical_test_results.xlsx"
    )
print(results)