# -*- coding: utf-8 -*-
"""
tc_v1_train_predict_all_in_one.py

V1 一体化脚本：训练 -> 测试集评估 -> 保存模型 -> 特征重要性 -> 外部验证 -> 候选镍酸盐预测。

依赖：
    pip install numpy pandas scikit-learn joblib matplotlib

基础运行：
    python tc_v1_train_predict_all_in_one.py \
        --data cu_fe_ni_max_tc_plus_recent_nickelates.csv \
        --out_dir v1_all_outputs \
        --candidates La10Ni8O26 La9PrNi8O26 La9SmNi8O26 \
        --make_plots

带外部验证集：
    python tc_v1_train_predict_all_in_one.py \
        --data cu_fe_ni_max_tc_plus_recent_nickelates.csv \
        --validation recent_cu_fe_tc_validation_set_2024_2026.csv \
        --out_dir v1_all_outputs \
        --candidates La10Ni8O26 La9PrNi8O26 La9SmNi8O26 \
        --make_plots

说明：
    这个 V1 版本只使用化学式生成组分特征，不使用晶体结构、空间群、压力或晶格常数。
    因此它适合作为候选材料筛选和交叉验证证据，而不是单独证明材料一定具有高 Tc。
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


# ==========================================================
# 1. 基本配置
# ==========================================================
MODEL_VERSION = "V1 all-in-one composition-only Tc model"
RANDOM_STATE = 2023
TEST_SIZE = 0.10
VALID_SIZE = 0.10
DEFAULT_MODEL_PATH = "tc_model_bundle_v1_all_in_one.joblib"

SYMBOLS: List[str] = [
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
]
SYMBOL_TO_Z = {s: i + 1 for i, s in enumerate(SYMBOLS)}

# 周期表周期，按原子序数近似生成
PERIOD_MAP: Dict[int, int] = {}
for z in range(1, 119):
    if z <= 2:
        PERIOD_MAP[z] = 1
    elif z <= 10:
        PERIOD_MAP[z] = 2
    elif z <= 18:
        PERIOD_MAP[z] = 3
    elif z <= 36:
        PERIOD_MAP[z] = 4
    elif z <= 54:
        PERIOD_MAP[z] = 5
    elif z <= 86:
        PERIOD_MAP[z] = 6
    else:
        PERIOD_MAP[z] = 7

# 族序数。用紧凑方式构造，和 V1 中的粗粒度 GROUP_MAP 一致：镧系/锕系近似归为第 3 族。
GROUP_MAP: Dict[str, int] = {}
for row in [
    ["H", "He"],
    ["Li", "Be", "B", "C", "N", "O", "F", "Ne"],
    ["Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar"],
]:
    if len(row) == 2:
        GROUP_MAP[row[0]] = 1
        GROUP_MAP[row[1]] = 18
    else:
        groups = [1, 2, 13, 14, 15, 16, 17, 18]
        GROUP_MAP.update(dict(zip(row, groups)))

for row in [
    ["K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr"],
    ["Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe"],
]:
    GROUP_MAP.update(dict(zip(row, list(range(1, 19)))))

for el, group in zip(["Cs", "Ba"], [1, 2]):
    GROUP_MAP[el] = group
for el in ["La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu"]:
    GROUP_MAP[el] = 3
GROUP_MAP.update(dict(zip(["Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn"],
                          [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18])))

for el, group in zip(["Fr", "Ra"], [1, 2]):
    GROUP_MAP[el] = group
for el in ["Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr"]:
    GROUP_MAP[el] = 3
GROUP_MAP.update(dict(zip(["Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og"],
                          [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18])))


# ==========================================================
# 2. 数据读取
# ==========================================================
def detect_columns(df: pd.DataFrame) -> Tuple[str, str]:
    """自动识别训练数据中的化学式列和 Tc 列。"""
    formula_candidates = ["name", "material", "formula", "composition", "compound"]
    target_candidates = ["Tc", "tc", "Tc_K", "Tc_best_K", "Tc_literature_best_K", "critical_temp", "target", "y"]

    formula_col = next((c for c in formula_candidates if c in df.columns), None)
    target_col = next((c for c in target_candidates if c in df.columns), None)

    if formula_col is None or target_col is None:
        raise ValueError(
            f"无法识别列名。当前列名: {list(df.columns)}\n"
            f"化学式列候选: {formula_candidates}\n"
            f"Tc列候选: {target_candidates}"
        )
    return formula_col, target_col


def load_training_data(path: str, tc_max: Optional[float]) -> Tuple[pd.DataFrame, str, str]:
    """
    读取训练集并清洗：
    1. 删除空化学式和空 Tc；
    2. 删除 Tc <= 0；
    3. 可选过滤 Tc > tc_max；
    4. 同一化学式保留最高 Tc。
    """
    df_raw = pd.read_csv(path)
    formula_col, target_col = detect_columns(df_raw)

    df = df_raw[[formula_col, target_col]].copy()
    df.columns = ["formula", "Tc"]
    df["formula"] = df["formula"].astype(str).str.strip()
    df["Tc"] = pd.to_numeric(df["Tc"], errors="coerce")

    df = df.dropna(subset=["formula", "Tc"])
    df = df[df["formula"] != ""]
    df = df[df["Tc"] > 0]
    if tc_max is not None:
        df = df[df["Tc"] <= tc_max]

    df = (
        df.groupby("formula", as_index=False)["Tc"]
        .max()
        .sort_values("Tc", ascending=False)
        .reset_index(drop=True)
    )
    return df, "formula", "Tc"


# ==========================================================
# 3. 化学式解析
# ==========================================================
def normalize_formula(formula: str) -> str:
    """把 La₃Ni₂O₇、La3Ni2O7-δ、O7-x 等写法尽量规范成可解析形式。"""
    formula = str(formula).strip()
    subscript_map = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
    formula = formula.translate(subscript_map)
    formula = formula.replace("−", "-").replace("–", "-").replace("—", "-")
    formula = formula.replace("δ", "").replace("Delta", "").replace("delta", "")
    formula = formula.replace(" ", "").replace("_", "").replace("·", "")
    formula = formula.replace(",", "")

    # O7-x / O7+x / O7-y -> O7。注意：这只是为了模型解析，不代表精确氧含量。
    formula = re.sub(r"([A-Z][a-z]?)(\d*\.?\d*)[+\-][A-Za-z]+", r"\1\2", formula)
    return formula


def parse_formula_recursive(formula: str, start: int = 0, end: Optional[int] = None) -> Dict[str, float]:
    """递归解析化学式，支持一层或多层括号。"""
    if end is None:
        end = len(formula)
    composition: Dict[str, float] = {}
    i = start

    while i < end:
        if formula[i] == "(":
            depth = 1
            j = i + 1
            while j < end and depth > 0:
                if formula[j] == "(":
                    depth += 1
                elif formula[j] == ")":
                    depth -= 1
                j += 1
            if depth != 0:
                raise ValueError(f"括号不匹配: {formula}")

            inner = parse_formula_recursive(formula, i + 1, j - 1)
            k = j
            num = ""
            while k < end and (formula[k].isdigit() or formula[k] == "."):
                num += formula[k]
                k += 1
            multiplier = float(num) if num else 1.0
            for el, amt in inner.items():
                composition[el] = composition.get(el, 0.0) + amt * multiplier
            i = k

        elif formula[i].isupper():
            el = formula[i]
            i += 1
            if i < end and formula[i].islower():
                el += formula[i]
                i += 1
            if el not in SYMBOL_TO_Z:
                raise ValueError(f"未知元素符号: {el}, formula={formula}")

            num = ""
            while i < end and (formula[i].isdigit() or formula[i] == "."):
                num += formula[i]
                i += 1
            amt = float(num) if num else 1.0
            if amt <= 0:
                raise ValueError(f"元素计量数异常: {formula}")
            composition[el] = composition.get(el, 0.0) + amt

        else:
            # 跳过残余变量字符，例如 x、y、+、-
            i += 1

    return composition


def parse_formula(formula: str) -> Dict[str, float]:
    formula = normalize_formula(formula)
    comp = parse_formula_recursive(formula)
    if not comp or sum(comp.values()) <= 0:
        raise ValueError(f"无法解析化学式: {formula}")
    return comp


# ==========================================================
# 4. V1 特征工程：135维组分特征
# ==========================================================
def composition_to_features(composition: Dict[str, float]) -> Dict[str, float]:
    total_atoms = float(sum(composition.values()))
    fractions = {el: amt / total_atoms for el, amt in composition.items()}

    amounts = np.array(list(composition.values()), dtype=float)
    fracs = np.array(list(fractions.values()), dtype=float)
    atomic_numbers = np.array([SYMBOL_TO_Z[e] for e in composition], dtype=float)
    groups = np.array([GROUP_MAP[e] for e in composition], dtype=float)
    periods = np.array([PERIOD_MAP[SYMBOL_TO_Z[e]] for e in composition], dtype=float)

    features: Dict[str, float] = {}

    # 118维元素分数
    for symbol in SYMBOLS:
        features[f"frac_{symbol}"] = fractions.get(symbol, 0.0)

    weighted_z_mean = float(np.dot(fracs, atomic_numbers))

    # 17维组成/周期表统计特征，总维度 118 + 17 = 135
    features.update({
        "n_elements": float(len(composition)),
        "total_atoms": total_atoms,
        "max_amount": float(amounts.max()),
        "min_amount": float(amounts.min()),
        "mean_amount": float(amounts.mean()),
        "std_amount": float(amounts.std()),
        "max_frac": float(fracs.max()),
        "min_frac": float(fracs.min()),
        "std_frac": float(fracs.std()),
        "entropy": float(-(fracs * np.log(fracs + 1e-12)).sum()),
        "weighted_Z_mean": weighted_z_mean,
        "weighted_Z_std": float(np.sqrt(np.dot(fracs, (atomic_numbers - weighted_z_mean) ** 2))),
        "weighted_group_mean": float(np.dot(fracs, groups)),
        "weighted_period_mean": float(np.dot(fracs, periods)),
        "max_Z": float(atomic_numbers.max()),
        "min_Z": float(atomic_numbers.min()),
        "Z_range": float(atomic_numbers.max() - atomic_numbers.min()),
    })
    return features


def featurize_formula(formula: str) -> Dict[str, float]:
    return composition_to_features(parse_formula(formula))


def featurize_dataframe(df: pd.DataFrame, formula_col: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    records = []
    bad_rows = []
    for idx, formula in enumerate(df[formula_col].astype(str)):
        try:
            records.append(featurize_formula(formula))
        except Exception as e:
            bad_rows.append({"row": idx, "formula": formula, "error": str(e)})
            records.append({})

    feat_df = pd.DataFrame(records)
    out = pd.concat([df.reset_index(drop=True), feat_df], axis=1)
    feature_cols = list(feat_df.columns)
    if feature_cols:
        out = out.dropna(subset=feature_cols).reset_index(drop=True)
    else:
        out = out.iloc[0:0].copy()
    return out, pd.DataFrame(bad_rows)


# ==========================================================
# 5. 模型训练与评估
# ==========================================================
def regression_metrics(y_true, y_pred) -> Dict[str, float]:
    mse = mean_squared_error(y_true, y_pred)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mse": float(mse),
        "rmse": float(math.sqrt(mse)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def build_candidate_models(random_state: int = RANDOM_STATE) -> Dict[str, object]:
    return {
        "extra_trees": ExtraTreesRegressor(
            n_estimators=300,
            max_features="sqrt",
            min_samples_leaf=1,
            n_jobs=-1,
            random_state=random_state,
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=300,
            max_features="sqrt",
            min_samples_leaf=1,
            n_jobs=-1,
            random_state=random_state,
        ),
        "hist_gbrt": HistGradientBoostingRegressor(
            learning_rate=0.05,
            max_iter=300,
            random_state=random_state,
        ),
    }


def train_and_select_model(X_train, y_train, X_valid, y_valid, fixed_model: Optional[str] = None):
    models = build_candidate_models()
    if fixed_model is not None:
        models = {fixed_model: models[fixed_model]}

    valid_results = {}
    best_name = None
    best_model = None
    best_r2 = -np.inf

    for name, model in models.items():
        print(f"\n[Training] {name} ...")
        model.fit(X_train, y_train)
        pred = model.predict(X_valid)
        metrics = regression_metrics(y_valid, pred)
        valid_results[name] = metrics
        print(f"Validation {name}:")
        for k, v in metrics.items():
            print(f"  {k}: {v:.6f}")
        if metrics["r2"] > best_r2:
            best_r2 = metrics["r2"]
            best_name = name
            best_model = model

    return best_name, best_model, valid_results


# ==========================================================
# 6. 预测、外部验证、特征重要性
# ==========================================================
def predict_formulas(model, feature_columns: List[str], formulas: List[str]) -> pd.DataFrame:
    rows = []
    for formula in formulas:
        try:
            feats = featurize_formula(formula)
            X = pd.DataFrame([feats]).reindex(columns=feature_columns, fill_value=0).to_numpy(dtype=float)
            pred = float(model.predict(X)[0])
            rows.append({"formula": formula, "predicted_Tc_K": round(max(pred, 0.0), 4), "status": "ok"})
        except Exception as e:
            rows.append({"formula": formula, "predicted_Tc_K": np.nan, "status": f"failed: {e}"})
    return pd.DataFrame(rows)


def save_feature_importance(model, feature_columns: List[str], out_path: Path):
    if not hasattr(model, "feature_importances_"):
        pd.DataFrame({"message": ["model has no feature_importances_"]}).to_csv(out_path, index=False)
        return
    imp = pd.DataFrame({"feature": feature_columns, "importance": model.feature_importances_})
    imp = imp.sort_values("importance", ascending=False)
    imp.to_csv(out_path, index=False, encoding="utf-8-sig")


def detect_validation_columns(df: pd.DataFrame) -> Tuple[str, str]:
    formula_candidates = ["formula", "name", "material", "composition", "compound"]
    target_candidates = ["Tc_best_K", "Tc_literature_best_K", "Tc", "tc", "Tc_K", "critical_temp", "target", "y"]
    formula_col = next((c for c in formula_candidates if c in df.columns), None)
    target_col = next((c for c in target_candidates if c in df.columns), None)
    if formula_col is None or target_col is None:
        raise ValueError(f"外部验证集列名无法识别：{list(df.columns)}")
    return formula_col, target_col


def run_external_validation(model, feature_columns: List[str], validation_path: str, out_path: Path):
    val = pd.read_csv(validation_path)
    formula_col, target_col = detect_validation_columns(val)
    pred = predict_formulas(model, feature_columns, val[formula_col].astype(str).tolist())

    out = val.copy()
    out["formula_for_prediction"] = val[formula_col].astype(str)
    out["predicted_Tc_K"] = pred["predicted_Tc_K"]
    out["prediction_status"] = pred["status"]

    y_true = pd.to_numeric(out[target_col], errors="coerce")
    y_pred = pd.to_numeric(out["predicted_Tc_K"], errors="coerce")
    mask = y_true.notna() & y_pred.notna()

    out["error_K"] = y_pred - y_true
    out["abs_error_K"] = out["error_K"].abs()
    out.to_csv(out_path, index=False, encoding="utf-8-sig")

    if mask.sum() >= 2:
        metrics = regression_metrics(y_true[mask].to_numpy(float), y_pred[mask].to_numpy(float))
    else:
        metrics = {"mae": np.nan, "mse": np.nan, "rmse": np.nan, "r2": np.nan}
    return out, metrics


# ==========================================================
# 7. 可选绘图：生成论文图的数据支撑图，不强制使用
# ==========================================================
def make_plots(out_dir: Path, y_test, y_pred_test, feature_importance_path: Path, candidate_pred_df: pd.DataFrame):
    import matplotlib.pyplot as plt

    # test parity plot
    fig, ax = plt.subplots(figsize=(4.5, 4), dpi=300)
    ax.scatter(y_test, y_pred_test, s=8, alpha=0.55)
    lim_max = max(float(np.nanmax(y_test)), float(np.nanmax(y_pred_test))) * 1.05
    ax.plot([0, lim_max], [0, lim_max], linestyle="--", linewidth=1)
    ax.set_xlim(0, lim_max)
    ax.set_ylim(0, lim_max)
    ax.set_xlabel("Experimental $T_c$ (K)")
    ax.set_ylabel("Predicted $T_c$ (K)")
    ax.set_title("Test-set parity plot")
    fig.tight_layout()
    fig.savefig(out_dir / "parity_test.png", bbox_inches="tight")
    plt.close(fig)

    # residuals
    fig, ax = plt.subplots(figsize=(4.5, 4), dpi=300)
    ax.scatter(y_test, y_pred_test - y_test, s=8, alpha=0.55)
    ax.axhline(0, linestyle="--", linewidth=1)
    ax.set_xlabel("Experimental $T_c$ (K)")
    ax.set_ylabel("Residuals (K)")
    ax.set_title("Test-set residuals")
    fig.tight_layout()
    fig.savefig(out_dir / "residuals_test.png", bbox_inches="tight")
    plt.close(fig)

    # feature importance top20
    if feature_importance_path.exists():
        imp = pd.read_csv(feature_importance_path)
        if {"feature", "importance"}.issubset(imp.columns):
            top = imp.head(20).iloc[::-1]
            fig, ax = plt.subplots(figsize=(5, 5), dpi=300)
            ax.barh(top["feature"], top["importance"])
            ax.set_xlabel("Importance")
            ax.set_title("Top 20 feature importances")
            fig.tight_layout()
            fig.savefig(out_dir / "feature_importance_top20.png", bbox_inches="tight")
            plt.close(fig)

    # candidate bar
    ok = candidate_pred_df[candidate_pred_df["status"].eq("ok")].copy()
    if len(ok) > 0:
        ok = ok.sort_values("predicted_Tc_K", ascending=True)
        fig, ax = plt.subplots(figsize=(4.8, 3.2), dpi=300)
        ax.barh(ok["formula"], ok["predicted_Tc_K"])
        ax.set_xlabel("Predicted $T_c$ (K)")
        ax.set_title("Candidate predictions")
        for i, v in enumerate(ok["predicted_Tc_K"]):
            ax.text(v, i, f" {v:.2f} K", va="center", fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "candidate_predictions.png", bbox_inches="tight")
        plt.close(fig)


# ==========================================================
# 8. 主流程
# ==========================================================
def main():
    parser = argparse.ArgumentParser(description="V1 Tc model: train, evaluate, validate, predict candidates.")
    parser.add_argument("--data", default="cu_fe_ni_max_tc_plus_recent_nickelates.csv", help="训练数据 CSV。")
    parser.add_argument("--out_dir", default="v1_all_outputs", help="输出目录。")
    parser.add_argument("--model_out", default=DEFAULT_MODEL_PATH, help="模型 joblib 输出路径。")
    parser.add_argument("--tc_max", type=float, default=None, help="可选：过滤过高 Tc，例如 200；默认不过滤。")
    parser.add_argument("--fixed_model", default=None, choices=["extra_trees", "random_forest", "hist_gbrt"], help="可选：固定模型；默认按验证集 R2 自动选择。")
    parser.add_argument("--validation", default=None, help="可选：外部验证集 CSV。")
    parser.add_argument("--candidates", nargs="*", default=["La10Ni8O26", "La9PrNi8O26", "La9SmNi8O26"], help="候选材料公式。")
    parser.add_argument("--candidate_file", default=None, help="可选：候选材料 CSV，列名可为 formula/name/material 等。")
    parser.add_argument("--make_plots", action="store_true", help="是否输出基础图像。")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n========== Step 1. 读取并清洗训练数据 ==========")
    df, formula_col, target_col = load_training_data(args.data, args.tc_max)
    print(f"清洗后公式级样本数: {len(df)}")
    print(df.head().to_string(index=False))

    print("\n========== Step 2. V1 组分特征工程 ==========")
    df_feat, bad_df = featurize_dataframe(df, formula_col)
    feature_columns = [c for c in df_feat.columns if c not in [formula_col, target_col]]
    X = df_feat[feature_columns].to_numpy(dtype=float)
    y = df_feat[target_col].to_numpy(dtype=float)
    formulas = df_feat[formula_col].astype(str).to_numpy()
    print(f"成功特征化样本数: {len(df_feat)}")
    print(f"解析失败样本数: {len(bad_df)}")
    print(f"特征维度: {len(feature_columns)}")

    df_feat[[formula_col, target_col]].to_csv(out_dir / "training_data_used.csv", index=False, encoding="utf-8-sig")
    bad_df.to_csv(out_dir / "parse_failures.csv", index=False, encoding="utf-8-sig")

    print("\n========== Step 3. 划分 train / valid / test ==========")
    X_train_valid, X_test, y_train_valid, y_test, f_train_valid, f_test = train_test_split(
        X, y, formulas, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    X_train, X_valid, y_train, y_valid, f_train, f_valid = train_test_split(
        X_train_valid, y_train_valid, f_train_valid, test_size=VALID_SIZE, random_state=RANDOM_STATE
    )
    print(f"Train: {len(X_train)} | Valid: {len(X_valid)} | Test: {len(X_test)}")

    print("\n========== Step 4. 训练候选模型并选择最优模型 ==========")
    best_name, _, valid_results = train_and_select_model(X_train, y_train, X_valid, y_valid, args.fixed_model)
    print(f"\n[Best Model] {best_name}")

    print("\n========== Step 5. 用 train + valid 重新训练最终模型 ==========")
    final_model = build_candidate_models()[best_name]
    final_model.fit(X_train_valid, y_train_valid)

    print("\n========== Step 6. 测试集评估 ==========")
    y_pred_test = final_model.predict(X_test)
    test_metrics = regression_metrics(y_test, y_pred_test)
    for k, v in test_metrics.items():
        print(f"{k}: {v:.6f}")

    test_pred_df = pd.DataFrame({
        "formula": f_test,
        "true_Tc_K": y_test,
        "predicted_Tc_K": y_pred_test,
        "error_K": y_pred_test - y_test,
        "abs_error_K": np.abs(y_test - y_pred_test),
    })
    test_pred_df.to_csv(out_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")

    print("\n========== Step 7. 保存模型、指标、特征重要性 ==========")
    bundle = {
        "model_version": MODEL_VERSION,
        "model_name": best_name,
        "model": final_model,
        "feature_columns": feature_columns,
        "formula_column": formula_col,
        "target_column": target_col,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "valid_size": VALID_SIZE,
        "tc_max_filter": args.tc_max,
        "n_raw_after_groupby": int(len(df)),
        "n_featurized": int(len(df_feat)),
        "n_parse_failed": int(len(bad_df)),
        "n_features": int(len(feature_columns)),
        "valid_results": valid_results,
        "test_metrics": test_metrics,
        "X_test": X_test,
        "y_test": y_test,
        "test_formulas": f_test,
        "y_pred_test": y_pred_test,
    }
    joblib.dump(bundle, args.model_out)

    metrics_out = {
        "model_version": MODEL_VERSION,
        "model_name": best_name,
        "n_raw_after_groupby": int(len(df)),
        "n_featurized": int(len(df_feat)),
        "n_parse_failed": int(len(bad_df)),
        "n_features": int(len(feature_columns)),
        "tc_max_filter": args.tc_max,
        "valid_results": valid_results,
        "test_metrics": test_metrics,
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_out, f, indent=2, ensure_ascii=False)

    feature_importance_path = out_dir / "feature_importance.csv"
    save_feature_importance(final_model, feature_columns, feature_importance_path)

    print(f"模型已保存: {args.model_out}")
    print(f"指标已保存: {out_dir / 'metrics.json'}")
    print(f"特征重要性已保存: {feature_importance_path}")

    print("\n========== Step 8. 候选镍酸盐预测 ==========")
    candidate_formulas = list(args.candidates)
    if args.candidate_file is not None:
        cand_df = pd.read_csv(args.candidate_file)
        cand_col = next((c for c in ["formula", "name", "material", "composition", "compound"] if c in cand_df.columns), None)
        if cand_col is None:
            raise ValueError(f"候选材料文件无法识别公式列。当前列名: {list(cand_df.columns)}")
        candidate_formulas += cand_df[cand_col].astype(str).tolist()

    # 去重并保持顺序
    seen = set()
    candidate_formulas = [x for x in candidate_formulas if not (x in seen or seen.add(x))]

    candidate_pred_df = predict_formulas(final_model, feature_columns, candidate_formulas)
    candidate_pred_df.to_csv(out_dir / "candidate_predictions.csv", index=False, encoding="utf-8-sig")
    print(candidate_pred_df.to_string(index=False))

    print("\n========== Step 9. 可选外部验证 ==========")
    if args.validation is not None:
        val_out = out_dir / "external_validation_predictions.csv"
        _, validation_metrics = run_external_validation(final_model, feature_columns, args.validation, val_out)
        print("外部验证指标:")
        for k, v in validation_metrics.items():
            print(f"{k}: {v:.6f}" if pd.notna(v) else f"{k}: NaN")
        print(f"外部验证结果已保存: {val_out}")

    print("\n========== Step 10. 可选绘图 ==========")
    if args.make_plots:
        make_plots(out_dir, y_test, y_pred_test, feature_importance_path, candidate_pred_df)
        print(f"图像已保存到: {out_dir.resolve()}")

    print("\n========== 全流程完成 ==========")
    print(f"输出目录: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
