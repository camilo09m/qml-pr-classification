"""Validación del dataset y preprocesamiento ajustado solo en entrenamiento."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler

FAMILIES = {
    "F1": "CI/CD y validación automática",
    "F2": "Riesgo, gobernanza y operación",
    "F3": "Revisión, integración y evolución",
    "F4": "Adecuación técnica y alcance del cambio",
    "F5": "Cierre sin causa verificable o experimental",
}
CODE_TO_FAMILY = {
    **dict.fromkeys(["C04", "C16"], "F1"),
    **dict.fromkeys(["C12", "C13", "C14", "C15"], "F2"),
    **dict.fromkeys(["C05", "C06", "C07", "C08", "C09", "C19"], "F3"),
    **dict.fromkeys(["C10", "C11", "C17"], "F4"),
    **dict.fromkeys(["C01", "C02", "C03", "C18"], "F5"),
}
TEXT_FIELDS = ["title", "body", "ci_filenames", "ci_patches", "ci_commit_messages"]


def read_raw(path):
    frame = pd.read_csv(path, dtype={"pr_id": "string"})
    required = ["pr_id", *TEXT_FIELDS]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"Faltan columnas del dataset: {sorted(missing)}")
    if frame.pr_id.isna().any() or frame.pr_id.duplicated().any():
        raise ValueError("pr_id debe existir y ser único; no se deduplican casos silenciosamente.")
    if "state" in frame and not frame.state.eq("closed").all():
        raise ValueError("El escenario del informe exige PRs cerrados.")
    if "merged_at" in frame and frame.merged_at.notna().any():
        raise ValueError("El escenario del informe exige PRs sin merge.")
    if "ci_n_files" in frame and not frame.ci_n_files.eq(1).all():
        raise ValueError("El escenario del informe exige exactamente un archivo CI/CD por PR.")
    return frame


def counts_from_codebook(path):
    book = pd.read_csv(path)
    if set(book["Código"]) != set(CODE_TO_FAMILY):
        raise ValueError("El codebook debe contener C01–C19 una vez cada uno.")
    if book["Código"].duplicated().any():
        raise ValueError("Códigos repetidos en el codebook.")
    values = book["Notas de codificación"].str.extract(r"Frecuencia final:\s*(\d+)")[0]
    if values.isna().any():
        raise ValueError("Falta la frecuencia final de alguna categoría.")
    book["frequency"] = values.astype(int)
    book["family"] = book["Código"].map(CODE_TO_FAMILY)
    return book, book.groupby("family").frequency.sum().reindex(FAMILIES)


def attach_final_labels(raw, labels_path):
    labels = pd.read_csv(labels_path, dtype="string")
    if not {"pr_id", "label"}.issubset(labels.columns):
        raise ValueError("El CSV de consenso debe tener columnas pr_id,label (C01–C19 o F1–F5).")
    if labels.pr_id.isna().any() or labels.pr_id.duplicated().any():
        raise ValueError("IDs faltantes o duplicados en las etiquetas finales.")
    if labels.label.isna().any():
        raise ValueError("Hay etiquetas finales vacías; completa el consenso antes de entrenar.")
    normalized = labels.label.str.strip().str.upper()
    families = normalized.map(CODE_TO_FAMILY).fillna(normalized)
    if not families.isin(FAMILIES).all():
        raise ValueError(f"Etiquetas no reconocidas: {sorted(set(normalized[~families.isin(FAMILIES)]))}")
    if set(labels.pr_id) != set(raw.pr_id):
        raise ValueError("Los IDs de las etiquetas deben coincidir exactamente con los PRs originales.")
    labels = labels.assign(label=families)[["pr_id", "label"]]
    return raw.merge(labels, on="pr_id", how="left", validate="one_to_one")


def demo_dataset(counts, seed=42):
    """Datos inventados: nunca asigna etiquetas sintéticas a los PRs reales."""
    rng = np.random.default_rng(seed)
    vocabulary = {
        "F1": ["pipeline", "tests", "lint", "build", "checks", "validation"],
        "F2": ["permissions", "secrets", "policy", "release", "package", "dependency"],
        "F3": ["branch", "rebase", "replace", "duplicate", "review", "iteration"],
        "F4": ["design", "scope", "architecture", "solution", "diagnosis", "feature"],
        "F5": ["experiment", "trial", "prototype", "draft", "silent", "unknown"],
    }
    rows = []
    all_words = sum(vocabulary.values(), [])
    for family, count in counts.items():
        for _ in range(count):
            words = rng.choice(vocabulary[family], size=3).tolist()
            words += rng.choice(all_words, size=3).tolist()
            rng.shuffle(words)
            rows.append({"pr_id": f"DEMO_{len(rows):04d}", "title": "update " + " ".join(words[:3]),
                         "body": "synthetic change " + " ".join(words[3:]),
                         "ci_filenames": ".github/workflows/demo.yml",
                         "ci_patches": "update workflow configuration " + " ".join(words),
                         "ci_commit_messages": "update configuration", "label": family})
    return pd.DataFrame(rows)


def load_experiment_data(root, config, mode="auto", labels_path=None):
    root = Path(root)
    labels_path = Path(labels_path) if labels_path else root / "data/raw/etiquetas_finales.csv"
    if mode not in {"auto", "real", "demo"}:
        raise ValueError("mode debe ser auto, real o demo.")
    if mode == "real" or (mode == "auto" and labels_path.exists()):
        raw = read_raw(root / "data/raw/ci_cd_pr_filtered.csv")
        data = attach_final_labels(raw, labels_path)
        observed = data.label.value_counts().reindex(FAMILIES, fill_value=0).to_dict()
        if observed != config["expected_counts"]:
            raise ValueError(f"La distribución de consenso difiere del informe: {observed}")
        return data, "real"
    return demo_dataset(config["expected_counts"], config["seed"]), "demo_sintetico"


def input_text(frame):
    # Lista cerrada: las justificaciones, reviews y eventos nunca entran como predictores.
    return frame[TEXT_FIELDS].fillna("").astype(str).agg("\n".join, axis=1).to_numpy()


def fixed_split(frame, config):
    train, test = train_test_split(np.arange(len(frame)), test_size=config["test_size"],
                                   stratify=frame.label, random_state=config["seed"])
    if set(train) & set(test) or len(train) + len(test) != len(frame):
        raise AssertionError("La partición no es disjunta y exhaustiva.")
    observed = frame.iloc[test].label.value_counts().reindex(FAMILIES, fill_value=0).to_dict()
    if observed != config["expected_test_counts"]:
        raise AssertionError(f"La partición de evaluación difiere del informe: {observed}")
    return train, test


def make_preprocessor(config):
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=config["max_features"],
                                  sublinear_tf=True, min_df=1)),
        ("svd", TruncatedSVD(n_components=config["n_components"], random_state=config["seed"])),
        ("angles", MinMaxScaler(feature_range=(-np.pi, np.pi), clip=True)),
    ])


def preprocess(frame, train, test, config):
    texts = input_text(frame)
    processor = make_preprocessor(config)
    x_train = processor.fit_transform(texts[train]).astype(np.float32)
    x_test = processor.transform(texts[test]).astype(np.float32)
    class_index = {name: index for index, name in enumerate(FAMILIES)}
    targets = frame.label.map(class_index).to_numpy(dtype=np.int64)
    if x_train.shape != (len(train), 4) or x_test.shape != (len(test), 4):
        raise AssertionError("Los dos modelos necesitan exactamente cuatro entradas.")
    if not np.isfinite(x_train).all() or not np.isfinite(x_test).all():
        raise AssertionError("El preprocesamiento produjo valores no finitos.")
    return processor, x_train, x_test, targets[train], targets[test]
