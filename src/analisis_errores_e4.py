"""Análisis de errores de E4: ¿la SVM de E3 y ModernBERT fallan en los mismos tickets? ¿Por qué?

Reproduce la mejor SVM de E3 (mismos datos, partición y TF-IDF), la compara con las predicciones de
ModernBERT guardadas en artifacts/e4_ejecuciones.json y mide, para cada ticket de test, lo parecido
que es a su vecino más cercano de train (coseno sobre TF-IDF). Así se ve que el dataset sintético
contiene familias de paráfrasis con las mismas etiquetas repartidas entre train y test.

Uso (desde la raíz del repo):
    python src/analisis_errores_e4.py . artifacts/e4_ejecuciones.json artifacts/analisis_errores_e4.json
"""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score
from sklearn.preprocessing import normalize

ROOT = Path(sys.argv[1]); CACHE = Path(sys.argv[2]); OUT = Path(sys.argv[3])
SEED = 42
raw = pd.read_csv(ROOT / "data/tickets/raw/dataraw.csv")
df = raw[raw["language"] != "de"].copy()
df = df[df["body"].fillna("").str.strip() != ""].reset_index(drop=True)
_SENT = re.compile(r"(?<=[.!?])\s+|\n+")
_TOKEN = re.compile(r"<[a-z_]+>|[^\W_]+(?:'[^\W_]+)*|[^\w\s]|_")
arr = lambda t: t.replace("\\n", "\n").replace("’", "'")
df["texto"] = [arr(a + "\n" + c).strip() for a, c in zip(df["subject"].fillna(""), df["body"])]
df["tokens"] = df["texto"].map(lambda t: [x for o in _SENT.split(t) if o.strip() for x in _TOKEN.findall(o.lower())])
df["clave"] = df["texto"].map(lambda t: re.sub(r"[^a-z0-9]+", " ", t.lower()).strip())
df = df.drop_duplicates("clave").reset_index(drop=True)
df = df[df["tokens"].str.len() > 0].reset_index(drop=True)
TAREAS = {"queue": sorted(df["queue"].unique()), "priority": ["low", "medium", "high"], "type": sorted(df["type"].unique())}
for t, c in TAREAS.items():
    df[f"y_{t}"] = df[t].map({x: i for i, x in enumerate(c)}).astype(int)
itr, ires = train_test_split(df.index, test_size=0.30, stratify=df["queue"], random_state=SEED)
iva, ite = train_test_split(ires, test_size=0.50, stratify=df.loc[ires, "queue"], random_state=SEED)
df["split"] = "train"; df.loc[iva, "split"] = "val"; df.loc[ite, "split"] = "test"
IDX = {s: np.flatnonzero((df["split"] == s).to_numpy()) for s in ("train", "val", "test")}
txt = df["tokens"].map(lambda ts: " ".join(t for t in ts if t[0].isalnum() or (len(t) > 1 and t[0] == "<"))).to_numpy()
vec = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False, min_df=2, sublinear_tf=True,
                      ngram_range=(1, 2), stop_words=list(ENGLISH_STOP_WORDS))
Xtr = vec.fit_transform(txt[IDX["train"]]); Xte = vec.transform(txt[IDX["test"]])
C = {"queue": (10.0, "balanced"), "priority": (30.0, None), "type": (3.0, None)}  # mejores de E3

cache = json.loads(CACHE.read_text(encoding="utf-8"))["ejecuciones"]
# Vecino más cercano de cada ticket de test en train (coseno sobre TF-IDF): detecta casi-duplicados.
sim = (normalize(Xte) @ normalize(Xtr).T).tocsr()
vecino = np.asarray(sim.argmax(axis=1)).ravel(); cos = np.asarray(sim.max(axis=1).todense()).ravel()

filas, ejemplos = [], []
for tarea, (c, w) in C.items():
    ytr, yte = df[f"y_{tarea}"].to_numpy()[IDX["train"]], df[f"y_{tarea}"].to_numpy()[IDX["test"]]
    p_svm = LinearSVC(C=c, class_weight=w, max_iter=5000).fit(Xtr, ytr).predict(Xte)
    runs = [v for k, v in cache.items() if k.startswith(f"{tarea}|8e-05|")]
    if not runs:
        print("sin ModernBERT para", tarea); continue
    P = np.array([r["pred_test"] for r in runs])
    mejor = P[int(np.argmax([r["f1_val"] for r in runs]))]
    e_s, e_b = p_svm != yte, mejor != yte
    todos_mal = e_s & (P != yte).all(0)
    ind = e_s.mean() * e_b.mean()
    vecino_y = ytr[vecino]
    casi = cos >= 0.8
    filas.append({
        "tarea": tarea, "f1_svm": f1_score(yte, p_svm, average="macro"), "f1_bert": f1_score(yte, mejor, average="macro"),
        "err_svm": e_s.mean(), "err_bert": e_b.mean(),
        "ambos_fallan": (e_s & e_b).mean(), "ambos_si_indep": ind,
        "P(svm falla | bert falla)": (e_s & e_b).sum() / e_b.sum(),
        "mismo_error": ((p_svm == mejor) & e_s).sum() / (e_s & e_b).sum(),
        "fallan_svm_y_3_semillas": todos_mal.mean(),
        "test_con_casi_dup_en_train": casi.mean(),
        "casi_dup_con_etiqueta_distinta": (casi & (vecino_y != yte)).sum() / max(casi.sum(), 1),
        "de_los_errores_comunes_casi_dup_distinta": (todos_mal & casi & (vecino_y != yte)).sum() / max(todos_mal.sum(), 1),
    })
    clases = TAREAS[tarea]
    orden = np.argsort(-cos * todos_mal)[:6]
    for i in orden:
        if not todos_mal[i]: continue
        ejemplos.append({"tarea": tarea, "cos_vecino": round(float(cos[i]), 3),
                         "real": clases[yte[i]], "svm": clases[p_svm[i]], "bert": clases[mejor[i]],
                         "etiqueta_vecino_train": clases[vecino_y[i]],
                         "ticket": df["texto"].iloc[IDX["test"][i]][:300],
                         "vecino": df["texto"].iloc[IDX["train"][vecino[i]]][:300]})

R = pd.DataFrame(filas)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(R.round(3).T.to_string())
OUT.write_text(json.dumps({"resumen": R.to_dict("records"), "ejemplos": ejemplos}, indent=2, ensure_ascii=False), encoding="utf-8")
for e in ejemplos[:12]:
    print("\n---", e["tarea"], "cos", e["cos_vecino"], "| real", e["real"], "| svm", e["svm"], "| bert", e["bert"], "| vecino", e["etiqueta_vecino_train"])
    print("TEST :", e["ticket"][:220].replace("\n", " / "))
    print("TRAIN:", e["vecino"][:220].replace("\n", " / "))

# Desacuerdo de etiqueta entre un ticket de test y su vecino más parecido de train, por tramos de similitud.
tramos = [0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.01]
corte = pd.cut(cos, tramos, right=False)
filas2 = []
for tarea in TAREAS:
    ytr, yte = df[f"y_{tarea}"].to_numpy()[IDX["train"]], df[f"y_{tarea}"].to_numpy()[IDX["test"]]
    distinta = ytr[vecino] != yte
    azar = 1 - sum((np.bincount(ytr, minlength=len(TAREAS[tarea])) / len(ytr)) ** 2)  # dos tickets al azar
    g = pd.Series(distinta).groupby(corte, observed=False).agg(["mean", "size"])
    for iv, r in g.iterrows():
        filas2.append({"tarea": tarea, "similitud": str(iv), "tickets": int(r["size"]),
                       "etiqueta_distinta": r["mean"], "azar": azar})
T = pd.DataFrame(filas2)
print("\n", T.pivot(index="similitud", columns="tarea", values="etiqueta_distinta").round(3).to_string())
print(T.groupby("tarea")["azar"].first().round(3).to_string())
print(T[T.tarea == "queue"][["similitud", "tickets"]].to_string(index=False))
d = json.loads(OUT.read_text(encoding="utf-8")); d["desacuerdo_por_similitud"] = T.to_dict("records")
OUT.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")

# Acierto de cada modelo según lo parecido que sea el ticket a algo visto en train, y un 1-NN de referencia.
filas3 = []
for tarea, (c, w) in C.items():
    ytr, yte = df[f"y_{tarea}"].to_numpy()[IDX["train"]], df[f"y_{tarea}"].to_numpy()[IDX["test"]]
    p_svm = LinearSVC(C=c, class_weight=w, max_iter=5000).fit(Xtr, ytr).predict(Xte)
    runs = [v for k, v in cache.items() if k.startswith(f"{tarea}|8e-05|")]
    P = np.array([r["pred_test"] for r in runs]); mejor = P[int(np.argmax([r["f1_val"] for r in runs]))]
    p_nn = ytr[vecino]
    print(f"\n{tarea}: F1 macro 1-NN={f1_score(yte, p_nn, average='macro'):.3f} svm={f1_score(yte, p_svm, average='macro'):.3f} bert={f1_score(yte, mejor, average='macro'):.3f}")
    for b in (False, True):
        m = (cos >= 0.6) == b
        filas3.append({"tarea": tarea, "tiene_parafrasis_en_train(cos>=0.6)": b, "tickets": int(m.sum()),
                       "acc_svm": (p_svm[m] == yte[m]).mean(), "acc_bert": (mejor[m] == yte[m]).mean(),
                       "acc_1nn": (p_nn[m] == yte[m]).mean()})
    filas3.append({"tarea": tarea, "tiene_parafrasis_en_train(cos>=0.6)": "1nn_f1", "acc_1nn": f1_score(yte, p_nn, average="macro")})
U = pd.DataFrame(filas3); print(U.round(3).to_string(index=False))
d = json.loads(OUT.read_text(encoding="utf-8")); d["acierto_por_parafrasis"] = U.to_dict("records")
OUT.write_text(json.dumps(d, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
