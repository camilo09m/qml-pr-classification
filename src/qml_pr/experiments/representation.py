"""Provenance and descriptive representations of retrospective PR snapshots."""
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity

from ..common import read_json, sha256, write_json
from ..data import CODE_TO_FAMILY, counts_from_codebook, make_preprocessor, read_raw
from .core import figure

TITLE_BODY = ["title", "body"]
DIMENSIONS = (2, 4, 8, 16, 32, 64)
STUDY_PATH = Path.home() / "UFRO/2026-1/Mineria de Repositorio de Software/msr-cicd-study"


def texts(frame, fields=TITLE_BODY):
    return frame[fields].fillna("").agg("\n".join, axis=1).to_numpy()


RESOLUTION = {"Desacuerdo mayor — resuelto con Camilo": "code_camilo",
              "Desacuerdo mayor — resuelto con Gonzalo": "code_gonzalo"}
STUDY_REVISION = "8c3ad5052edb47cfa04878b48f0c2e18bf18e1a9"


def verify_resolution(discussion, raw, book):
    if discussion.pr_id.isna().any() or discussion.pr_id.duplicated().any():
        raise ValueError("IDs de discusión ausentes o duplicados.")
    if not discussion.pr_id.isin(raw.pr_id).all():
        raise ValueError("Hay IDs de discusión fuera del corpus.")
    decisions = discussion.tipo_desacuerdo.map(RESOLUTION)
    if decisions.isna().any():
        raise ValueError("Hay decisiones de consenso sin regla de recuperación.")
    category = pd.Series([discussion.at[i, column] for i, column in decisions.items()], index=discussion.index)
    return validate_provenance(pd.DataFrame({"pr_id": discussion.pr_id, "category": category,
                                             "decision": decisions}), raw, book)


def validate_provenance(resolutions, raw, book):
    if resolutions.pr_id.isna().any() or resolutions.pr_id.duplicated().any():
        raise ValueError("IDs de consenso ausentes o duplicados.")
    identity = raw[["pr_id", "html_url"]].merge(resolutions, on="pr_id", validate="one_to_one")
    if len(identity) != len(resolutions) or not resolutions.category.isin(CODE_TO_FAMILY).all():
        raise ValueError("Consenso con IDs o categorías desconocidas.")
    cap = book.set_index("Código").frequency
    if resolutions.category.value_counts().reindex(cap.index, fill_value=0).gt(cap).any():
        raise ValueError("Frecuencias del piloto incompatibles con el codebook.")
    return resolutions


def pilot_frame(root, raw=None, mapping=None):
    if raw is None:
        raw = read_raw(root / "data/raw/ci_cd_pr_filtered.csv")
    if mapping is None:
        mapping = pd.read_csv(root / "data/raw/pr_consensus_documented.csv", dtype={"pr_id": "string"})
        book, _ = counts_from_codebook(root / "data/raw/codebook.csv")
        validate_provenance(mapping, raw, book)
    labeled = raw[["pr_id", "repo_url", *TITLE_BODY]].merge(mapping, on="pr_id", validate="one_to_one")
    labeled["family"] = labeled.category.map(CODE_TO_FAMILY)
    labeled["label"] = labeled.family
    labeled["label_source"] = f"msr-cicd-study@{STUDY_REVISION}:data/discusion_pr.csv#" + labeled.pop("decision")
    return labeled.rename(columns={"repo_url": "repository"})


def audit_labels(root, out, config):
    source = Path(os.environ.get("QML_STUDY_ROOT", STUDY_PATH))
    raw_path = root / "data/raw/ci_cd_pr_filtered.csv"
    raw = read_raw(raw_path)
    book, counts = counts_from_codebook(root / "data/raw/codebook.csv")
    report = {
        "source": read_json(root / "data/raw/provenance.json"),
        "sha256": sha256(raw_path), "real_prs": len(raw), "repositories": raw.repo_url.nunique(),
        "missing": raw[["title", "body", "ci_patches"]].isna().sum().to_dict(),
        "category_count": len(book), "aggregate_consensus": counts.to_dict(),
        "initial_agreements_reported": 40, "final_labels_verified": 0, "files": {},
    }
    for name in ("Categorizacion PR's - Categorizacion Camilo.csv",
                 "Categorizacion PR's - Caracterizacion Gonzalo.csv", "discusion_pr.csv"):
        file = source / "data" / name
        if not file.is_file():
            continue
        table = pd.read_csv(file, dtype={"pr_id": "string"})
        report["files"][name] = {
            "sha256": sha256(file), "rows": len(table), "unique_ids": table.pr_id.nunique(),
            "ids_in_corpus": int(table.pr_id.isin(raw.pr_id).sum()),
            "fields": list(table.columns),
        }
    discussion_file = source / "data/discusion_pr.csv"
    mapping_path = root / "data/raw/pr_consensus_documented.csv"
    archived = pd.read_csv(mapping_path, dtype={"pr_id": "string"})
    if discussion_file.is_file():
        discussion = pd.read_csv(discussion_file, dtype={"pr_id": "string"})
        mapping = verify_resolution(discussion, raw, book)
        raw_urls = raw.set_index("pr_id").html_url
        if not discussion.html_url.eq(discussion.pr_id.map(raw_urls)).all():
            raise ValueError("URL del corpus difiere de la URL en la discusión.")
        pd.testing.assert_frame_equal(mapping.reset_index(drop=True), archived.reset_index(drop=True),
                                      check_dtype=False)
    else:
        mapping = validate_provenance(archived, raw, book)
    labeled = pilot_frame(root, raw, mapping)
    labeled.to_csv(out / "pr_dataset_labeled.csv", index=False)
    report.update(final_labels_verified=len(labeled), unresolved_in_public_matrix=len(raw) - len(labeled),
                  pilot_family_counts=labeled.family.value_counts().to_dict(),
                  pilot_category_counts=labeled.category.value_counts().to_dict(),
                  pilot_repositories=labeled.repository.nunique(), mapping_sha256=sha256(mapping_path),
                  agreement_identities_verified=0)
    write_json(out / "quality.json", report)
    ax, save = figure(out, "aggregate_classes", "Familia del codebook", "PR")
    ax.bar(counts.index, counts.values, color="#707782")
    save()
    return pd.DataFrame({"frecuencia agregada de consenso": counts, "piloto con decisión documentada": labeled.family.value_counts()})


def reduction(root, out, config):
    raw_path = root / "data/raw/ci_cd_pr_filtered.csv"
    raw = read_raw(raw_path)
    settings = read_json(root / "configs/experimento.json")
    rows, components = [], []
    write_json(out / "dataset.json", {"kind": "real_unlabeled", "sha256": sha256(raw_path),
                                     "task": "closed_pr_retrospective"})
    for source, fields in (("title_body", TITLE_BODY), ("title_body_patch", TITLE_BODY + ["ci_patches"])):
        vectorizer = make_preprocessor(settings)["tfidf"]
        start = perf_counter()
        sparse = vectorizer.fit_transform(texts(raw, fields))
        tfidf_seconds = perf_counter() - start
        pair = np.triu_indices(len(raw), 1)
        reference = cosine_similarity(sparse)[pair]
        csr_bytes = sum(part.nbytes for part in (sparse.data, sparse.indices, sparse.indptr))
        stable = dict(source=source, documents=len(raw), vocabulary=sparse.shape[1],
                      tfidf_density=sparse.nnz / np.prod(sparse.shape), tfidf_seconds=tfidf_seconds)
        rows.append(dict(stable, representation="TF-IDF", dimensions=sparse.shape[1], variance=1.,
                         similarity=1., svd_seconds=0., representation_bytes=csr_bytes))
        for dimensions in DIMENSIONS:
            if dimensions >= min(sparse.shape):
                continue
            start = perf_counter()
            svd = TruncatedSVD(n_components=dimensions, random_state=42)
            projected = svd.fit_transform(sparse)
            elapsed = perf_counter() - start
            variance = svd.explained_variance_ratio_
            components.extend((source, dimensions, k, v, total) for k, (v, total) in
                              enumerate(zip(variance, np.cumsum(variance)), 1))
            rows.append(dict(stable, representation="SVD", dimensions=dimensions, variance=variance.sum(),
                             similarity=spearmanr(reference, cosine_similarity(projected)[pair]).statistic,
                             svd_seconds=elapsed, representation_bytes=projected.nbytes))
            if dimensions == 2:
                pd.DataFrame({"pr_id": raw.pr_id, "svd1": projected[:, 0], "svd2": projected[:, 1]}).to_csv(
                    out / f"projection_{source}.csv", index=False)
    table = pd.DataFrame(rows)
    table.to_csv(out / "representation.csv", index=False)
    pd.DataFrame(components, columns=["source", "dimensions", "component", "variance", "cumulative"]).to_csv(
        out / "components.csv", index=False)
    for column, label in (("variance", "Varianza explicada acumulada"),
                          ("similarity", "Spearman entre similitudes coseno"), ("svd_seconds", "Tiempo SVD (s)")):
        ax, save = figure(out, column, "Componentes SVD", label)
        for name, group in pd.read_csv(out / "representation.csv").query("representation == 'SVD'").groupby("source"):
            ax.plot(group.dimensions, group[column], marker="o", label=name)
        ax.legend()
        save()
    xy = pd.read_csv(out / "projection_title_body.csv")
    ax, save = figure(out, "projection", "Componente 1", "Componente 2")
    ax.scatter(xy.svd1, xy.svd2, s=13, alpha=.65)
    save()
    _predictive_reduction(root, out, settings)
    return table


def _predictive_reduction(root, out, settings):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import Pipeline

    frame = pilot_frame(root)
    documents = texts(frame)
    labels = frame.label
    repos = frame.repository
    topology = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    development, _ = next((dev, test) for dev, test in topology.split(frame, labels, repos)
                          if labels.iloc[dev].nunique() == 5 and labels.iloc[test].nunique() == 5)
    topology = StratifiedGroupKFold(3, shuffle=True, random_state=42)
    rows = []
    for fold, (fit, val) in enumerate(topology.split(development, labels.iloc[development], repos.iloc[development]), 1):
        training, validation = development[fit], development[val]
        for d in (*DIMENSIONS, None):
            vector = make_preprocessor({**settings, "n_components": d or 4})
            steps = vector.steps if d else vector.steps[:1]
            pipeline = Pipeline([*steps, ("logistic", LogisticRegression(max_iter=1000, class_weight="balanced"))])
            pipeline.fit(documents[training], labels.iloc[training])
            pred = pipeline.predict(documents[validation])
            rows.append((fold, str(d) if d else "TF-IDF", f1_score(labels.iloc[validation], pred,
                        labels=["F1", "F2", "F3", "F4", "F5"],
                        average="macro", zero_division=0)))
    table = pd.DataFrame(rows, columns=["fold", "representation", "macro_f1"])
    table.to_csv(out / "pilot_cv_logistic.csv", index=False)
    ax, save = figure(out, "pilot_macro_f1", "Representación", "Macro-F1 de validación")
    summary = table.groupby("representation").macro_f1.agg(["mean", "std"]).reindex([*map(str, DIMENSIONS), "TF-IDF"])
    ax.errorbar(summary.index, summary["mean"], yerr=summary["std"], marker="o")
    save()
