"""Inspect V1 features or predict using a trusted local regression bundle."""
import argparse
import csv
import hashlib
import re
import sys
from pathlib import Path

import numpy as np

from v1_features import featurize_formula


def features(formulas):
    """Validate concrete input before calling the original feature function."""
    rows = []
    columns = None
    for formula in formulas:
        if not re.fullmatch(r"[A-Za-z0-9₀-₉.()]+", formula):
            raise ValueError(f"Use an explicit chemical formula with numeric counts: {formula}")
        values = featurize_formula(formula)
        if columns is None:
            columns = list(values)
        if list(values) != columns or len(columns) != 135:
            raise ValueError("Unexpected V1 feature names or order")
        rows.append(list(values.values()))
    if not rows:
        raise ValueError("At least one formula is required")
    matrix = np.asarray(rows, dtype=float)
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite composition features")
    return columns, matrix


def predict(bundle, columns, matrix):
    """Check the feature contract and reproduce the bundle's own test outputs."""
    model = bundle["model"]
    if list(bundle["feature_columns"]) != columns or model.n_features_in_ != 135:
        raise ValueError("Incompatible V1 feature schema")
    test = np.asarray(bundle["X_test"], dtype=float)
    saved = np.asarray(bundle["y_pred_test"], dtype=float)
    if (test.ndim != 2 or test.shape[1] != 135 or len(test) == 0 or
            saved.shape != (len(test),) or not np.isfinite(saved).all()):
        raise ValueError("Invalid reference arrays")
    check = np.asarray(model.predict(test))
    if check.shape != saved.shape or not np.allclose(check, saved, rtol=0, atol=1e-8):
        raise ValueError("Could not reproduce this bundle's own reference predictions")
    result = np.asarray(model.predict(matrix))
    if result.shape != (len(matrix),) or not np.isfinite(result).all():
        raise ValueError("Invalid model output")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--features-only", action="store_true", help="No model required")
    mode.add_argument("--trusted-model", type=Path,
                      help="Local joblib file you trust. Loading it can run code.")
    parser.add_argument("--sha256", help="Optional expected digest of the local model")
    parser.add_argument("formulas", nargs="+", help="For example, La5Ni4O13 La2.1Sm2.9Ni4O13")
    args = parser.parse_args()
    if args.sha256 is not None and (args.features_only or
                                   not re.fullmatch(r"[a-fA-F0-9]{64}", args.sha256)):
        parser.error("--sha256 requires --trusted-model and a 64-digit hex digest")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    try:
        columns, matrix = features(args.formulas)
        if args.features_only:
            writer.writerow(["formula", "n_features", "n_elements", "total_atoms"])
            for formula, row in zip(args.formulas, matrix, strict=True):
                writer.writerow([formula, len(columns), int(row[columns.index("n_elements")]),
                                 row[columns.index("total_atoms")]])
            return
        import joblib
        with args.trusted_model.open("rb") as stream:
            if args.sha256 is not None:
                if hashlib.file_digest(stream, "sha256").hexdigest() != args.sha256.lower():
                    raise ValueError("The local model SHA-256 does not match")
                stream.seek(0)
            bundle = joblib.load(stream)
        result = predict(bundle, columns, matrix)
    except (OSError, ValueError, KeyError, AttributeError, TypeError) as exc:
        parser.error(str(exc))
    writer.writerow(["formula", "V1_predicted_Tc_K"])
    writer.writerows(zip(args.formulas, result, strict=True))


if __name__ == "__main__":
    main()
