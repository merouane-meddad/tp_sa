"""Train and evaluate topic-aware sentiment classifiers."""

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from nltk.corpus import wordnet
from sklearn.metrics import precision_recall_fscore_support

from tweet_sentiment.config import TABLES, FIGURES, MODELS, ensure_output_dirs
from tweet_sentiment.data import load_model_data
from tweet_sentiment.evaluation import scores, plot_confusions
from tweet_sentiment.features import DeltaTfidfVectorizer
from tweet_sentiment.models import PREPROCESSING_VARIANTS, linear_svm, tfidf
from tweet_sentiment.topic_features import LDATopicFeatures, combine_features, dominant_topics
from tweet_sentiment.topic_modeling import extract_topics

TOPIC_WEIGHTS = [0.1, 0.25, 0.5, 1.0, 2.0, 5.0]
COLORS = {"baseline": "#4A7FF7", "topic_only": "#AE8DF5", "fusion": "#14B8A6"}
LABELS = [-1, 0, 1]
BASELINES = {"tfidf": "SVM (TF-IDF)", "delta": "SVM (Delta TF-IDF)"}
ERROR_MODELS = [BASELINES["tfidf"], "SVM (TF-IDF + LDA V2)", BASELINES["delta"], "SVM (Delta TF-IDF + LDA V2)"]


def load_parameters():
    params = {"preprocessing": "lemma (stop words kept)", "svm_C": 0.3,
              "delta_svm_C": 0.1, "delta_scheme": "ovr"}
    path = TABLES / "task2_best_params.json"
    if path.exists():
        params.update(json.loads(path.read_text(encoding="utf-8")))
    return params


def check_nltk_resources():
    try:
        wordnet.ensure_loaded()
    except LookupError as exc:
        raise RuntimeError("WordNet is required. Run: python -m nltk.downloader wordnet omw-1.4") from exc


def transform_splits(vectorizer, train, val):
    start = time.perf_counter()
    train_matrix = vectorizer.fit_transform(train["text"], train["polarity"])
    elapsed = time.perf_counter() - start
    return {"train": train_matrix, "val": vectorizer.transform(val["text"])}, elapsed


def get_matrix(lexical, topics, split, lexical_name=None, version=None, weight=1.0):
    if lexical_name is None:
        return topics[version][split]
    if version is None:
        return lexical[lexical_name][split]
    return combine_features(lexical[lexical_name][split], topics[version][split], weight)


def model_path(name):
    safe = "".join(c.lower() if c.isalnum() else "_" for c in name).strip("_")
    return MODELS / f"task2_topic_{safe}.joblib"


def analyze_errors_by_topic(dataset, distributions, predictions):
    frame = dataset[["idf", "polarity"]].copy()
    frame["topic_id"] = dominant_topics(distributions)
    frame["prediction"] = np.asarray(predictions)
    return summarize_topic_errors(frame)


def summarize_topic_errors(frame):
    """Keep undefined metrics missing; retain genuine zero scores."""
    rows = []
    for topic_id, group in frame.groupby("topic_id", sort=True):
        y = group["polarity"].to_numpy()
        p = group["prediction"].to_numpy()
        precision, recall, f1, support = precision_recall_fscore_support(
            y, p, labels=LABELS, zero_division=0)
        predicted = np.array([(p == label).sum() for label in LABELS])
        precision = np.where(predicted > 0, precision, np.nan)
        recall = np.where(support > 0, recall, np.nan)
        f1 = np.where(support + predicted > 0, f1, np.nan)
        present = bool(np.all(support > 0))
        n = len(group)
        errors = int(np.sum(y != p))
        row = dict(topic_id=int(topic_id), topic_status="unassigned" if topic_id == -1 else "assigned",
                   tweet_count=n, correct_count=n-errors, error_count=errors,
                   error_rate=errors/n, accuracy=(n-errors)/n,
                   macro_f1=float(np.mean(f1)) if present else np.nan,
                   macro_recall=float(np.mean(recall)) if present else np.nan,
                   f1_pn=float(np.mean(f1[[0, 2]])) if support[0] and support[2] else np.nan,
                   all_classes_present=present, small_group=n < 30)
        for i, name in enumerate(["neg", "neu", "pos"]):
            row.update({f"support_{name}": int(support[i]), f"predicted_{name}": int(predicted[i]),
                        f"precision_{name}": precision[i], f"recall_{name}": recall[i], f"f1_{name}": f1[i]})
        rows.append(row)
    return pd.DataFrame(rows)


def save_errors(dataset, distributions, predictions, split):
    tables = []
    for name in ERROR_MODELS:
        errors = analyze_errors_by_topic(dataset, distributions, predictions[name])
        errors.insert(0, "model", name)
        errors.insert(0, "split", split)
        tables.append(errors)
    return tables


def plot_comparison(results):
    data = results.sort_values("test_macro_f1")
    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.barh(data["model"], data["test_macro_f1"] * 100,
                   color=[COLORS[g] for g in data["group"]])
    ax.bar_label(bars, fmt="%.2f%%", padding=5)
    ax.set(xlim=(0, 105), xlabel="Test Macro-F1 (%)", title="Topic-aware sentiment classification")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=.15)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIGURES / "task2_topic_models_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_weight_search(search):
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, group in search.groupby("model"):
        group = group.sort_values("topic_weight")
        ax.plot(group["topic_weight"], group["val_macro_f1"] * 100, marker="o", label=name)
    ax.set(xscale="log", xlabel="Topic feature weight", ylabel="Validation Macro-F1 (%)",
           title="Sensitivity to topic feature weighting")
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(FIGURES / "task2_topic_weight_search.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def refresh_reports(val, test):
    """Rebuild topic error tables from saved classifiers without fitting."""
    result_path = TABLES / "task2_topic_models_comparison.csv"
    search_path = TABLES / "task2_topic_weight_search.csv"
    prediction_path = TABLES / "task2_topic_test_predictions.csv"
    results = pd.read_csv(result_path)
    search = pd.read_csv(search_path)
    saved = pd.read_csv(prediction_path)
    if not np.array_equal(saved["idf"].astype(str), test["idf"].astype(str)) or not np.array_equal(saved["polarity"], test["polarity"]):
        raise ValueError("Saved test predictions do not match the current test partition.")
    bundles = {name: joblib.load(model_path(name)) for name in ERROR_MODELS}
    topic = bundles[ERROR_MODELS[1]]["topic_extractor"]
    distributions = topic.transform(val["text"])
    val_predictions = {}
    for name, bundle in bundles.items():
        X = bundle["lexical_vectorizer"].transform(val["text"])
        if bundle["topic_extractor"] is not None:
            X = combine_features(X, distributions, bundle["topic_weight"])
        val_predictions[name] = bundle["classifier"].predict(X)
        expected = results.loc[results["model"] == name, "val_macro_f1"].iloc[0]
        if not np.isclose(scores(val["polarity"], val_predictions[name])["macro_f1"], expected):
            raise ValueError(f"Validation score mismatch for {name}; check saved models and data.")
    tables = save_errors(val, distributions, val_predictions, "val")
    for name in ERROR_MODELS:
        frame = saved[["polarity", "topic_id_v2", name]].rename(columns={"topic_id_v2": "topic_id", name: "prediction"})
        errors = summarize_topic_errors(frame)
        errors.insert(0, "model", name)
        errors.insert(0, "split", "test")
        tables.append(errors)
    pd.concat(tables, ignore_index=True).to_csv(TABLES / "task2_errors_by_topic.csv", index=False)
    for path, frame in [(result_path, results), (search_path, search)]:
        frame.loc[frame["group"] == "baseline", "topic_weight"] = 0.0
        frame.to_csv(path, index=False)
    print("Reports refreshed without training. Original scores and timings retained.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-topics", type=int, default=10)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--max-iter", type=int, default=20)
    parser.add_argument("--refresh-reports", action="store_true")
    args = parser.parse_args()
    ensure_output_dirs()
    params = load_parameters()
    if "lemma" in params["preprocessing"] or args.refresh_reports:
        check_nltk_resources()
    train, val, test = load_model_data()
    print(f"Train: {len(train):,} | Validation: {len(val):,} | Test: {len(test):,}")
    if args.refresh_reports:
        refresh_reports(val, test)
        return
    normalizer = PREPROCESSING_VARIANTS[params["preprocessing"]]
    y_train, y_val, y_test = (d["polarity"] for d in (train, val, test))
    lexical_vectorizers = {"tfidf": tfidf(normalizer), "delta": DeltaTfidfVectorizer(tokenizer=normalizer, scheme=params["delta_scheme"])}
    lexical, lexical_times, topics, topic_times, extractors = {}, {}, {}, {}, {}
    print("1. Training lexical representations")
    for name, vec in lexical_vectorizers.items():
        print(f"   Fitting {name}...", flush=True)
        lexical[name], lexical_times[name] = transform_splits(vec, train, val)
    print("2. Training topic representations")
    for version in ["v1", "v2"]:
        print(f"   Training LDA {version}...", flush=True)
        extractor = LDATopicFeatures(version=version, n_topics=args.n_topics, max_iter=args.max_iter, n_jobs=args.n_jobs)
        topics[version], topic_times[version] = transform_splits(extractor, train, val)
        extractors[version] = extractor
        extract_topics(extractor.lda_, extractor.vectorizer_).to_csv(TABLES / f"task2_lda_{version}_keywords.csv", index=False)
    c, dc = params["svm_C"], params["delta_svm_C"]
    experiments = [
        (BASELINES["tfidf"], "baseline", "tfidf", None, c),
        (BASELINES["delta"], "baseline", "delta", None, dc),
        ("SVM (LDA V1 only)", "topic_only", None, "v1", c),
        ("SVM (LDA V2 only)", "topic_only", None, "v2", c),
        ("SVM (TF-IDF + LDA V1)", "fusion", "tfidf", "v1", c),
        ("SVM (TF-IDF + LDA V2)", "fusion", "tfidf", "v2", c),
        ("SVM (Delta TF-IDF + LDA V2)", "fusion", "delta", "v2", dc),
    ]
    selected, search_rows = {}, []
    print("3. Validation experiments")
    for name, group, lex, version, C in experiments:
        weights = TOPIC_WEIGHTS if group == "fusion" else [0.0 if group == "baseline" else 1.0]
        best = None
        for weight in weights:
            X = get_matrix(lexical, topics, "train", lex, version, weight)
            V = get_matrix(lexical, topics, "val", lex, version, weight)
            clf = linear_svm(C=C)
            start = time.perf_counter()
            clf.fit(X, y_train)
            elapsed = time.perf_counter() - start
            metrics = scores(y_val, clf.predict(V))
            row = dict(model=name, group=group, lexical=lex, version=version, C=C,
                       topic_weight=weight, n_features=X.shape[1], classifier_fit_seconds=elapsed,
                       **{f"val_{k}": v for k, v in metrics.items()})
            search_rows.append(row)
            print(f"   {name} | weight={weight} | Macro-F1={metrics['macro_f1']:.4f}", flush=True)
            if best is None or row["val_macro_f1"] > best["val_macro_f1"]:
                best = dict(row, classifier=clf)
        selected[name] = best
    search = pd.DataFrame(search_rows)
    search.to_csv(TABLES / "task2_topic_weight_search.csv", index=False)
    winner = max(selected, key=lambda n: selected[n]["val_macro_f1"])
    print(f"4. Validation winner: {winner}")
    print("5. Final test evaluation")
    for name, vec in lexical_vectorizers.items():
        lexical[name]["test"] = vec.transform(test["text"])
    for version, extractor in extractors.items():
        topics[version]["test"] = extractor.transform(test["text"])
    rows, val_predictions, test_predictions = [], {}, {}
    for name, item in selected.items():
        lex, version, weight, clf = (item[k] for k in ("lexical", "version", "topic_weight", "classifier"))
        val_predictions[name] = clf.predict(get_matrix(lexical, topics, "val", lex, version, weight))
        pred = clf.predict(get_matrix(lexical, topics, "test", lex, version, weight))
        test_predictions[name] = pred
        feature_time = lexical_times.get(lex, 0) + topic_times.get(version, 0)
        row = {k: v for k, v in item.items() if k != "classifier"}
        row.update(feature_fit_seconds=feature_time, fit_seconds=feature_time + item["classifier_fit_seconds"],
                   selected_on_validation=name == winner, **{f"test_{k}": v for k, v in scores(y_test, pred).items()})
        rows.append(row)
        joblib.dump(dict(classifier=clf, lexical_vectorizer=lexical_vectorizers.get(lex),
                         topic_extractor=extractors.get(version), topic_weight=weight), model_path(name))
    results = pd.DataFrame(rows)
    baseline_scores = results.set_index("model")["test_macro_f1"].to_dict()
    results["test_delta_macro_f1_pp"] = results.apply(lambda r: 100*(r["test_macro_f1"]-baseline_scores[BASELINES[r["lexical"]]]) if r["lexical"] in BASELINES else np.nan, axis=1)
    results.to_csv(TABLES / "task2_topic_models_comparison.csv", index=False)
    print("6. Error analysis by topic")
    tables = save_errors(val, topics["v2"]["val"], val_predictions, "val") + save_errors(test, topics["v2"]["test"], test_predictions, "test")
    pd.concat(tables, ignore_index=True).to_csv(TABLES / "task2_errors_by_topic.csv", index=False)
    predictions = test[["idf", "polarity"]].copy()
    predictions["topic_id_v2"] = dominant_topics(topics["v2"]["test"])
    for name, pred in test_predictions.items():
        predictions[name] = pred
    predictions.to_csv(TABLES / "task2_topic_test_predictions.csv", index=False)
    print("7. Generating figures")
    plot_comparison(results)
    plot_weight_search(search[search["group"] == "fusion"])
    plot_confusions(test_predictions, y_test, FIGURES / "task2_topic_models_confusions.png")
    print(results[["model", "topic_weight", "val_macro_f1", "test_macro_f1", "test_accuracy", "test_delta_macro_f1_pp"]].sort_values("val_macro_f1", ascending=False).round(4).to_string(index=False))
    print(f"Selected on validation: {winner}\nTopic-aware experiments completed.")


if __name__ == "__main__":
    main()
