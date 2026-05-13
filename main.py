# =============================================================================
# AI4EAC-Team TUM — V6 FINAL (ECC + TRUE STRATIFICATION + RARE LABEL SAFE)
# =============================================================================

import numpy as np
import pandas as pd
import warnings

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.multioutput import ClassifierChain

from skmultilearn.model_selection import IterativeStratification
from scipy.sparse import hstack

warnings.filterwarnings("ignore")

# =============================================================================
# CONFIG
# =============================================================================
RANDOM_SEED = 42
TOP_K = 5
N_FOLDS = 5

TFIDF_MAX_FEAT = 25_000
TFIDF_NGRAM = (1, 3)

SGD_ALPHA = 6e-4
SGD_MAX_ITER = 400

# Ensemble Classifier Chains
N_CHAINS = 3
CHAIN_SEEDS = [42, 52, 62]

OUTPUT_FILE = "submission.csv"

np.random.seed(RANDOM_SEED)

# =============================================================================
# 1. DATA
# =============================================================================

def load_data():
    skills = pd.read_csv("Skills.csv")
    train  = pd.read_csv("Train.csv")
    test   = pd.read_csv("Test.csv")
    return skills, train, test

# =============================================================================
# 2. FEATURES
# =============================================================================

def normalize(text):
    return str(text).lower().replace("_", " ").strip()

def build_skill_lookup(skills_df):
    label_lookup = {}
    type_lookup  = {}

    for _, row in skills_df.iterrows():
        sid = str(row["ID"])
        parts = [normalize(row[c]) for c in ["NAME","SUBCATEGORY_NAME","CATEGORY_NAME"] 
                 if c in row and pd.notna(row[c])]
        label_lookup[sid] = " ".join(parts)

        tags = []
        if "TYPE" in row and pd.notna(row["TYPE"]):
            tags.append(normalize(row["TYPE"]))
        if row.get("IS_SOFTWARE") in [True,1]:
            tags.append("software_skill")
        if row.get("IS_LANGUAGE") in [True,1]:
            tags.append("language_skill")
        type_lookup[sid] = " ".join(tags)

    return label_lookup, type_lookup

def encode_skills(df, label_lookup, type_lookup):
    skill_cols = ["skill_1","skill_2","skill_3","skill_4","skill_5"]
    rows = []
    for _, r in df.iterrows():
        tokens = []
        for col in skill_cols:
            if pd.notna(r[col]):
                sid = str(r[col])
                tokens.append(f"id_{sid}")
                tokens.append(label_lookup.get(sid,sid))
                tag = type_lookup.get(sid,"")
                if tag:
                    tokens.append(tag)
        rows.append(" ".join(tokens))
    return np.array(rows)

def encode_labels(df):
    occ_cols = ["occ_1","occ_2","occ_3","occ_4","occ_5"]
    return [[str(row[c]) for c in occ_cols if pd.notna(row[c])] 
            for _, row in df.iterrows()]

def skill_stats(df):
    return np.array([[sum(pd.notna(row[f"skill_{i}"]) for i in range(1,6))] 
                     for _, row in df.iterrows()])

# =============================================================================
# 3. MODEL
# =============================================================================

def make_vectorizer():
    return TfidfVectorizer(
        analyzer="word",
        ngram_range=TFIDF_NGRAM,
        max_features=TFIDF_MAX_FEAT,
        sublinear_tf=True,
        max_df=0.95,
        norm="l2"
    )

def build_chain(seed):
    base = SGDClassifier(
        loss="modified_huber",
        alpha=SGD_ALPHA,
        max_iter=SGD_MAX_ITER,
        class_weight="balanced",
        random_state=seed
    )
    calibrated = CalibratedClassifierCV(base, method="sigmoid", cv="prefit")
    return ClassifierChain(base, order="random", random_state=seed)

# =============================================================================
# 4. METRIC
# =============================================================================

def precision_at_k(y_true, y_prob, k=TOP_K):
    scores = []
    for i in range(len(y_true)):
        top_k = np.argsort(y_prob[i])[::-1][:k]
        scores.append(y_true[i, top_k].sum() / k)
    return float(np.mean(scores))

# =============================================================================
# 5. TRAIN
# =============================================================================

def train_kfold(X_text, Y, train_df):
    stratifier = IterativeStratification(n_splits=N_FOLDS, order=1)
    scores = []

    for fold, (tr, vl) in enumerate(stratifier.split(X_text, Y),1):
        print(f"\n── Fold {fold}/{N_FOLDS}")

        vec = make_vectorizer()
        X_tr = vec.fit_transform(X_text[tr])
        X_vl = vec.transform(X_text[vl])
        X_tr = hstack([X_tr, skill_stats(train_df.iloc[tr])])
        X_vl = hstack([X_vl, skill_stats(train_df.iloc[vl])])

        probs_all = []

        for seed in CHAIN_SEEDS:
            chain = ClassifierChain(
                SGDClassifier(loss="modified_huber", alpha=SGD_ALPHA, max_iter=SGD_MAX_ITER, class_weight="balanced", random_state=seed),
                order="random", random_state=seed
            )

            # Filter labels with at least one positive sample
            valid_labels = np.where(Y[tr].sum(axis=0) > 0)[0]
            Y_tr = Y[tr][:, valid_labels]

            # Fit only on valid labels
            chain.fit(X_tr, Y_tr)

            # Predict full label set, fill skipped labels with zeros
            probs_chain = np.zeros((X_vl.shape[0], Y.shape[1]))
            probs_chain[:, valid_labels] = chain.predict_proba(X_vl)
            probs_all.append(probs_chain)

        probs = np.mean(probs_all, axis=0)
        p5 = precision_at_k(Y[vl], probs)
        print(f"  Precision@5: {p5:.4f}")
        scores.append(p5)

    print(f"\nMean P@5: {np.mean(scores):.4f} ± {np.std(scores):.4f}")

    # Train full model
    vec = make_vectorizer()
    X_full = vec.fit_transform(X_text)
    X_full = hstack([X_full, skill_stats(train_df)])

    chains = []
    for seed in CHAIN_SEEDS:
        chain = ClassifierChain(
            SGDClassifier(loss="modified_huber", alpha=SGD_ALPHA, max_iter=SGD_MAX_ITER, class_weight="balanced", random_state=seed),
            order="random", random_state=seed
        )

        valid_labels = np.where(Y.sum(axis=0) > 0)[0]
        Y_full = Y[:, valid_labels]
        chain.fit(X_full, Y_full)

        # store chain + valid labels
        chains.append((chain, valid_labels))

    return vec, chains

# =============================================================================
# 6. PREDICT
# =============================================================================

def predict_top_k(chains, mlb, X_vec):
    probs = np.zeros((X_vec.shape[0], len(mlb.classes_)))

    for chain, valid_labels in chains:
        probs[:, valid_labels] += chain.predict_proba(X_vec)

    probs /= len(chains)
    classes = np.array(mlb.classes_)

    return [list(classes[np.argsort(row)[::-1][:TOP_K]]) for row in probs]

# =============================================================================
# 7. MAIN
# =============================================================================

def main():
    skills, train, test = load_data()
    label_lookup, type_lookup = build_skill_lookup(skills)
    X_text = encode_skills(train, label_lookup, type_lookup)
    X_test = encode_skills(test, label_lookup, type_lookup)
    mlb = MultiLabelBinarizer()
    Y = mlb.fit_transform(encode_labels(train))

    vec, chains = train_kfold(X_text, Y, train)

    X_test_vec = vec.transform(X_test)
    X_test_vec = hstack([X_test_vec, skill_stats(test)])

    preds = predict_top_k(chains, mlb, X_test_vec)

    submission = pd.DataFrame({
        "ID": test["ID"],
        "occ_1": [p[0] for p in preds],
        "occ_2": [p[1] for p in preds],
        "occ_3": [p[2] for p in preds],
        "occ_4": [p[3] for p in preds],
        "occ_5": [p[4] for p in preds],
    })

    submission.to_csv(OUTPUT_FILE, index=False)
    print("\nSaved:", OUTPUT_FILE)

if __name__ == "__main__":
    main()