# -*- coding: utf-8 -*-
"""
train_v1_early_consistent.py

给预测 notebook 使用的 V1 特征工程文件。
只包含 featurize_formula，不会训练模型。
把这个文件放到当前工作目录，与 .ipynb 和 joblib 模型放在同一文件夹即可。
"""

import re
from typing import Dict, List, Optional

import numpy as np


SYMBOLS: List[str] = [
    'H','He','Li','Be','B','C','N','O','F','Ne',
    'Na','Mg','Al','Si','P','S','Cl','Ar','K','Ca',
    'Sc','Ti','V','Cr','Mn','Fe','Co','Ni','Cu','Zn',
    'Ga','Ge','As','Se','Br','Kr','Rb','Sr','Y','Zr',
    'Nb','Mo','Tc','Ru','Rh','Pd','Ag','Cd','In','Sn',
    'Sb','Te','I','Xe','Cs','Ba','La','Ce','Pr','Nd',
    'Pm','Sm','Eu','Gd','Tb','Dy','Ho','Er','Tm','Yb',
    'Lu','Hf','Ta','W','Re','Os','Ir','Pt','Au','Hg',
    'Tl','Pb','Bi','Po','At','Rn','Fr','Ra','Ac','Th',
    'Pa','U','Np','Pu','Am','Cm','Bk','Cf','Es','Fm',
    'Md','No','Lr','Rf','Db','Sg','Bh','Hs','Mt','Ds',
    'Rg','Cn','Nh','Fl','Mc','Lv','Ts','Og'
]
SYMBOL_TO_Z = {s: i + 1 for i, s in enumerate(SYMBOLS)}

PERIOD_MAP = {}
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

GROUP_MAP = {
    'H':1,'He':18,'Li':1,'Be':2,'B':13,'C':14,'N':15,'O':16,'F':17,'Ne':18,
    'Na':1,'Mg':2,'Al':13,'Si':14,'P':15,'S':16,'Cl':17,'Ar':18,'K':1,'Ca':2,
    'Sc':3,'Ti':4,'V':5,'Cr':6,'Mn':7,'Fe':8,'Co':9,'Ni':10,'Cu':11,'Zn':12,
    'Ga':13,'Ge':14,'As':15,'Se':16,'Br':17,'Kr':18,'Rb':1,'Sr':2,'Y':3,'Zr':4,
    'Nb':5,'Mo':6,'Tc':7,'Ru':8,'Rh':9,'Pd':10,'Ag':11,'Cd':12,'In':13,'Sn':14,
    'Sb':15,'Te':16,'I':17,'Xe':18,'Cs':1,'Ba':2,'La':3,'Ce':3,'Pr':3,'Nd':3,
    'Pm':3,'Sm':3,'Eu':3,'Gd':3,'Tb':3,'Dy':3,'Ho':3,'Er':3,'Tm':3,'Yb':3,
    'Lu':3,'Hf':4,'Ta':5,'W':6,'Re':7,'Os':8,'Ir':9,'Pt':10,'Au':11,'Hg':12,
    'Tl':13,'Pb':14,'Bi':15,'Po':16,'At':17,'Rn':18,'Fr':1,'Ra':2,'Ac':3,'Th':3,
    'Pa':3,'U':3,'Np':3,'Pu':3,'Am':3,'Cm':3,'Bk':3,'Cf':3,'Es':3,'Fm':3,
    'Md':3,'No':3,'Lr':3,'Rf':4,'Db':5,'Sg':6,'Bh':7,'Hs':8,'Mt':9,'Ds':10,
    'Rg':11,'Cn':12,'Nh':13,'Fl':14,'Mc':15,'Lv':16,'Ts':17,'Og':18
}


def normalize_formula(formula: str) -> str:
    formula = str(formula).strip()
    subscript_map = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
    formula = formula.translate(subscript_map)
    formula = formula.replace("−", "-").replace("–", "-").replace("—", "-")
    formula = formula.replace("δ", "").replace("Delta", "").replace("delta", "")
    formula = formula.replace(" ", "").replace("_", "").replace("·", "")
    formula = re.sub(r'([A-Z][a-z]?)(\d*\.?\d*)[+\-][A-Za-z]+', r'\1\2', formula)
    formula = formula.replace(",", "")
    return formula


def parse_formula_recursive(formula: str, start: int = 0, end: Optional[int] = None) -> Dict[str, float]:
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

            inner_comp = parse_formula_recursive(formula, i + 1, j - 1)

            k = j
            num = ""
            while k < end and (formula[k].isdigit() or formula[k] == "."):
                num += formula[k]
                k += 1

            multiplier = float(num) if num else 1.0
            for el, amt in inner_comp.items():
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

            amount = float(num) if num else 1.0
            if amount <= 0:
                raise ValueError(f"元素计量数异常: {formula}")

            composition[el] = composition.get(el, 0.0) + amount

        else:
            i += 1

    return composition


def parse_formula(formula: str) -> Dict[str, float]:
    formula = normalize_formula(formula)
    composition = parse_formula_recursive(formula)

    if not composition:
        raise ValueError(f"无法解析化学式: {formula}")

    if sum(composition.values()) <= 0:
        raise ValueError(f"化学式总原子数异常: {formula}")

    return composition


def composition_to_features(composition: Dict[str, float]) -> Dict[str, float]:
    total_atoms = float(sum(composition.values()))
    fractions = {el: amt / total_atoms for el, amt in composition.items()}

    amounts = np.array(list(composition.values()), dtype=float)
    fracs = np.array(list(fractions.values()), dtype=float)

    atomic_numbers = np.array([SYMBOL_TO_Z[e] for e in composition], dtype=float)
    groups = np.array([GROUP_MAP[e] for e in composition], dtype=float)
    periods = np.array([PERIOD_MAP[SYMBOL_TO_Z[e]] for e in composition], dtype=float)

    features: Dict[str, float] = {}

    for symbol in SYMBOLS:
        features[f"frac_{symbol}"] = fractions.get(symbol, 0.0)

    weighted_z_mean = float(np.dot(fracs, atomic_numbers))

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
