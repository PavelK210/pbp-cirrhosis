# %% [markdown]
# # 03 · Прогноз события в течение двух лет при циррозе
#
# Можно ли улучшить ранжирование редких событий по сравнению с логистической регрессией? Сравним её с деревом, лесом, двумя видами бустинга и стекингом. Проверим, сколько исходных измерений действительно нужно модели и сколько ошибок дают разные пороги.
#
# **До запуска.** Используйте Python 3.12 и окружение из [requirements.txt](./requirements.txt). В локальное окружение предыдущей работы добавлен **CatBoost 1.2.10**. Запустите ячейки по порядку из папки с CSV. Результаты и модель появятся в `results/`. Запускать ноутбуки 01 и 02 предварительно не нужно.
#
# **Что изменилось после аудита**
#
# - Сохранены `raw`, `data`, `y`, `numeric_base`, `categorical`, `X_dev`, `y_dev`, `groups_dev` и исходное разбиение 80/20. Тестовые профили исключены также из сравнения горизонтов.
# - Для scikit-learn 1.6.1 явно указан штраф `penalty`. При значении по умолчанию L2 один только `l1_ratio` не переключал вид регуляризации. Порядок категорий задан явно. Масштабируются и закодированные столбцы.
# - Подбор параметров, отбор и ранняя остановка перенесены внутрь обучающих частей внешних фолдов. Тестовые прогнозы строятся в конце, когда уже зафиксированы модель и пороги. В прежней работе результаты этого holdout публиковались, поэтому это повторная внутренняя проверка.

# %% [markdown]
# ## 1. Событие и границы прогноза
#
# Когорта взята из [Kaggle Playground S3E26](https://www.kaggle.com/competitions/playground-series-s3e26/data). Это синтетические наблюдения. Значения полей сверены со [словарём UCI](https://doi.org/10.24432/C5R02G).
#
# - Исход `D` (смерть) или `CL` (трансплантация) в день 730 или раньше даёт метку **1**.
# - Более позднее событие либо наблюдение `C` длительностью от 730 дней даёт **0**.
# - Если наблюдение `C` закончилось раньше, двухлетний исход неизвестен. Исключаем такие строки.
#
# В момент прогноза доступны 16 полей. `id`, будущая длительность `N_Days` и исход `Status` запрещены. `Drug` проверяем только как отдельную гипотезу из предыдущей работы. При выборе модели предполагаем, что терапия ещё не назначена.
#
# В репозитории уже есть исходный CSV. Тестом в этой работе называем отложенную часть размеченной когорты. В соревновании Kaggle ответы на отдельный test.csv скрыты.

# %%
from pathlib import Path
from time import perf_counter
from dataclasses import dataclass
import json
import warnings

import catboost as cb
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from IPython.display import Markdown, display
from scipy.special import expit
from scipy.stats import chi2_contingency
from threadpoolctl import threadpool_limits

from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, StackingClassifier
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.feature_selection import RFE, RFECV
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, confusion_matrix, f1_score,
    log_loss, make_scorer, precision_recall_curve, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV, GroupShuffleSplit, HalvingGridSearchCV, ParameterGrid,
    StratifiedGroupKFold, cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
HORIZON_DAYS = 730
scoring = "average_precision"
ap_scorer = make_scorer(average_precision_score, response_method="predict_proba")
sns.set_theme(style="whitegrid", context="notebook", font_scale=.92)
teal, coral = "#16766f", "#c45b39"
print(f"scikit-learn {sklearn.__version__} · CatBoost {cb.__version__} · pandas {pd.__version__}")

# %%
raw = pd.read_csv("cirrhosis_train_cohort.csv")
assert raw.Status.isin(["C", "CL", "D"]).all() and raw.N_Days.notna().all()

def make_target(frame, days):
    event = frame.Status.isin(["D", "CL"]) & frame.N_Days.le(days)
    censored = frame.Status.eq("C") & frame.N_Days.lt(days)
    return event.astype("Int64").mask(censored)

target = make_target(raw, HORIZON_DAYS)
known = target.notna()
data = raw.loc[known].reset_index(drop=True)
y = target[known].astype(int).reset_index(drop=True).rename("event_within_2y")

numeric_base = ["Age", "Bilirubin", "Cholesterol", "Albumin", "Copper", "Alk_Phos",
                "SGOT", "Tryglicerides", "Platelets", "Prothrombin"]
categorical = ["Sex", "Ascites", "Hepatomegaly", "Spiders", "Edema", "Stage"]
inputs = numeric_base + categorical
assert len(inputs) == 16 and not set(inputs) & {"id", "Status", "N_Days", "Drug"}
print(f"Из {len(raw)} наблюдений известен исход для {len(data)}. Исключено {target.isna().sum()}.")

# %% [markdown]
# ## 2. Какие наблюдения можно сравнивать
#
# У нескольких строк полностью совпадают 16 доступных характеристик. Используем **StratifiedGroupKFold** вместо обычного StratifiedKFold. Стратификация приближает доли событий в фолдах, группировка удерживает одинаковые профили вместе. Группу определяем до добавления отношений и до любых исключений признаков. Совпадение профилей само по себе не устанавливает личность пациента.
#
# Внешние пять фолдов измеряют качество. В каждом из них для настройки доступны ещё три групповых фолда. После внешней проверки повторяем тот же подбор на всей development-части для обучения экземпляра, который можно сохранить. Тест остаётся за пределами всех этих операций.

# %%
# Идентификаторы строим по всей таблице, чтобы исключить те же группы при любом горизонте.
all_groups = pd.MultiIndex.from_frame(raw[inputs]).factorize(sort=False)[0]
profile_groups = all_groups[known.to_numpy()]
splitter = GroupShuffleSplit(n_splits=1, test_size=.20, random_state=RANDOM_STATE)
dev_idx, holdout_idx = next(splitter.split(data, groups=profile_groups))
groups_dev, groups_holdout = profile_groups[dev_idx], profile_groups[holdout_idx]
assert not np.intersect1d(groups_dev, groups_holdout).size

X17_dev = data.iloc[dev_idx][inputs + ["Drug"]].reset_index(drop=True)
X_dev = X17_dev[inputs].copy()
y_dev = y.iloc[dev_idx].reset_index(drop=True)
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

def checked_splits(X, labels, groups, splitter):
    pairs = list(splitter.split(X, labels, groups))
    assert np.array_equal(np.sort(np.concatenate([v for _, v in pairs])), np.arange(len(X)))
    for tr, va in pairs:
        assert not np.intersect1d(groups[tr], groups[va]).size
        assert labels.iloc[tr].nunique() == labels.iloc[va].nunique() == 2
    return pairs

folds = checked_splits(X_dev, y_dev, groups_dev, cv)
print(f"Development {len(y_dev)} строк, {y_dev.sum()} событий ({y_dev.mean():.2%}). "
      f"Отложено {len(holdout_idx)} строк. Пересечений по профилям нет.")
for columns in [inputs, inputs + ["Drug"]]:
    counts = data.groupby(columns, dropna=False).size()
    print(f"{len(columns)} полей · {(counts > 1).sum()} групп с повторами, {len(data)-len(counts)} лишних копий профиля.")
display(pd.DataFrame([{"фолд": i, "обучение": len(t), "валидация": len(v),
                       "события": y_dev.iloc[v].sum(), "частота": y_dev.iloc[v].mean()}
                      for i, (t, v) in enumerate(folds, 1)]).set_index("фолд").round(4))

# %% [markdown]
# ## 3. Признаки и пропуски
#
# **Числа.** Возраст в днях, счётчики и показатели, записанные целыми числами, заполняем медианой или модой. Для непрерывных величин сравниваем среднее и медиану. При равном AP оставляем медиану. В текущем CSV пропусков нет, поэтому различий от импутации ожидать не стоит.
#
# **Категории.** По [описанию полей](https://doi.org/10.24432/C5R02G) стадии упорядочены от 1 до 4. Для Edema принимаем порядок N → S → Y. В линейной модели это допущение о равном шаге между соседними уровнями. Для номинальных полей оставляем по одному индикатору на каждую небазовую категорию. Новая категория даёт нули в соответствующих индикаторах.
#
# **Производные признаки.** Отношения и взаимодействие вычисляются построчно в первом шаге пайплайна. Нулевой знаменатель даёт пропуск. Стандартизация предшествует полиному и повторяется для всей матрицы перед линейной моделью или RFE. Для деревьев масштаб не меняем.

# %%
rounded = ["Age", "Cholesterol", "Copper", "Tryglicerides", "Platelets"]
continuous = [c for c in numeric_base if c not in rounded]
orders = {"Stage": [1., 2., 3., 4.], "Edema": ["N", "S", "Y"]}
ratio_definitions = {
    "Bilirubin_Albumin_ratio": ("Bilirubin", "Albumin"),
    "Platelets_Prothrombin_ratio": ("Platelets", "Prothrombin"),
    "SGOT_AlkPhos_ratio": ("SGOT", "Alk_Phos"),
    "Cholesterol_Tryglicerides_ratio": ("Cholesterol", "Tryglicerides"),
}
ratio_columns = list(ratio_definitions)
interaction = "Bilirubin_x_Hepatomegaly"

def add_columns(X, extra):
    out = X.copy()
    for col in extra:
        if col == interaction:
            flag = X.Hepatomegaly.map({"N": 0., "Y": 1.})
            out[col] = X.Bilirubin * flag
        else:
            a, b = ratio_definitions[col]
            out[col] = X[a] / X[b].replace(0, np.nan)
    return out

def preprocess(columns, extra=(), polynomial=False, strategies=("median", "median")):
    real = [c for c in continuous if c in columns] + list(extra)
    integers = [c for c in rounded if c in columns]
    quant = ColumnTransformer([
        ("real", SimpleImputer(strategy=strategies[0]), real),
        ("integer", SimpleImputer(strategy=strategies[1]), integers),
    ], verbose_feature_names_out=False, sparse_threshold=0)
    numbers = [("impute", quant)]
    if polynomial:
        numbers += [("scale", StandardScaler()), ("poly", PolynomialFeatures(2, include_bias=False))]

    parts = [("numbers", Pipeline(numbers), real + integers)]
    # Два разных типа данных для Stage и Edema требуют отдельных импутаторов.
    for col, levels in orders.items():
        if col in columns:
            parts.append((col, Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("order", OrdinalEncoder(categories=[levels], handle_unknown="use_encoded_value",
                                         unknown_value=-1)),
            ]), [col]))
    nominal = [c for c in categorical + ["Drug"] if c in columns and c not in orders]
    if nominal:
        parts.append(("nominal", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
        ]), nominal))
    return ColumnTransformer(parts, verbose_feature_names_out=False, sparse_threshold=0)

def pipeline(model, columns=inputs, extra=(), polynomial=False, strategies=("median", "median"),
             selector=None):
    steps = []
    if extra:
        steps.append(("derive", FunctionTransformer(add_columns, kw_args={"extra": extra})))
    steps.append(("preprocess", preprocess(columns, extra, polynomial, strategies)))
    if isinstance(model, LogisticRegression):
        steps.append(("scale", StandardScaler()))
    if selector is not None:
        steps.append(("select", selector))
    return Pipeline(steps + [("model", model)])

def logistic(**options):
    return LogisticRegression(solver="liblinear", max_iter=3000, random_state=RANDOM_STATE, **options)

print("Пропуски в development, включая отношения и взаимодействие:",
      add_columns(X_dev, ratio_columns + [interaction]).isna().sum().sum())

# %% [markdown]
# ## 4. Почему 730 дней
#
# Срок зафиксирован в постановке этой ветки. Для сопоставления со старой работой сравним год, два и три года одной логистической моделью L2 с C = 1. Исключим все отложенные профили **до** расчёта меток каждого горизонта. Группы для доступных строк пересобираем, так как меняется цензурирование.
#
# **Average Precision (AP)** суммирует точность по приростам полноты при снижении порога. Случайный порядок в среднем даёт AP около частоты события. Поэтому сравниваем с частотной моделью и смотрим также ROC-AUC. Для вероятностей дополнительно измерим log loss и Brier, где ниже означает лучше. Одна accuracy мало говорит о поиске редкого класса.

# %%
horizon_dev = ~np.isin(all_groups, groups_holdout)
horizon_rows = []
with threadpool_limits(limits=1):
    for days in [365, 730, 1095]:
        labels = make_target(raw, days)
        use = horizon_dev & labels.notna().to_numpy()
        X_h = raw.loc[use, inputs].reset_index(drop=True)
        y_h = labels[use].astype(int).reset_index(drop=True)
        splits_h = checked_splits(X_h, y_h, all_groups[use], cv)
        if days == HORIZON_DAYS:
            assert X_h.equals(X_dev) and np.array_equal(y_h, y_dev)
        score_h = cross_validate(pipeline(logistic(penalty="l2")), X_h, y_h, cv=splits_h,
                                 scoring={"AP": ap_scorer, "ROC": "roc_auc"}, error_score="raise")
        horizon_rows.append({"дни": days, "известно": len(y_h), "исключено": horizon_dev.sum()-len(y_h),
                             "события": y_h.sum(), "частота": y_h.mean(),
                             "D": (use & labels.eq(1) & raw.Status.eq("D")).sum(),
                             "CL": (use & labels.eq(1) & raw.Status.eq("CL")).sum(),
                             "AP": score_h["test_AP"].mean(), "AP / частота": score_h["test_AP"].mean()/y_h.mean(),
                             "ROC-AUC": score_h["test_ROC"].mean()})
horizon_table = pd.DataFrame(horizon_rows).set_index("дни")
display(horizon_table.round(4))
horizon_table[["события", "исключено"]].plot.bar(
    stacked=True, rot=0, figsize=(7.5, 3.3), color=[teal, "#e9b359"],
    title="События и неизвестные исходы в development", ylabel="Число строк")
plt.show()
display(Markdown(f"При переходе от года к двум получаем ещё **{horizon_table.loc[730,'события']-horizon_table.loc[365,'события']}** "
                 "событий. К третьему году растут и доля положительного класса, и число неизвестных исходов. "
                 "Один только рост AP при другой частоте событий не определяет оптимальный срок."))

# %% [markdown]
# ## 5. Общая проверка моделей
#
# Для каждой модели сохраним по одной вероятности на каждую строку development. Прогноз **OOF** (out of fold) даёт модель, у которой весь профиль был за пределами обучения. Усредняем AP **по фолдам**, а объединённый вектор OOF используем для выбора порогов. Разброс между пятью фолдами показываем как выборочное стандартное отклонение.
#
# У каждого варианта будет шесть наборов настроек. Первые пять принадлежат внешним фолдам, шестой получен на всей development-части для финальной подгонки. Время fit измеряем после подбора. Это стоимость одного обучения с выбранными параметрами без поиска по сетке.

# %%
@dataclass
class Split:
    train: np.ndarray
    valid: np.ndarray
    inner: list

    @property
    def X(self):
        return X_dev.iloc[self.train]

    @property
    def y(self):
        return y_dev.iloc[self.train]

cases = []
inner_cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
for train, valid in folds + [(np.arange(len(X_dev)), np.array([], dtype=int))]:
    inner = checked_splits(X_dev.iloc[train], y_dev.iloc[train], groups_dev[train], inner_cv)
    cases.append(Split(train, valid, inner))

def grid(model, parameters, case):
    search = GridSearchCV(model, parameters, scoring=ap_scorer, cv=case.inner,
                          refit=False, n_jobs=1, error_score="raise")
    with threadpool_limits(limits=1):
        return search.fit(case.X, case.y)

def score_rows(search):
    table = pd.DataFrame(search.cv_results_["params"])
    table.columns = [key.split("__")[-1] for key in table]
    return table.assign(AP=search.cv_results_["mean_test_score"],
                        SD=search.cv_results_["std_test_score"]).sort_values("AP", ascending=False)

def cat_pool(X, labels=None):
    # Ни категория «пропуск», ни формат Stage не зависят от других наблюдений.
    frame = X.copy()
    cats = [c for c in categorical if c in frame]
    for col in cats:
        s = frame[col].astype("Int64") if col == "Stage" else frame[col]
        frame[col] = s.astype("string").fillna("__missing__").astype(str)
    return cb.Pool(frame, label=labels, cat_features=cats, thread_count=2)

def probabilities(model, X):
    if isinstance(model, cb.CatBoostClassifier):
        return model.predict_proba(cat_pool(X[model.feature_names_]), thread_count=2)[:, 1]
    return model.predict_proba(X)[:, 1]

# %%
fitted, oof, fold_scores, fit_columns = {}, {}, {}, {}

def evaluate(name, specs, X=X_dev):
    """Каждая спецификация выбиралась только на train соответствующего разбиения."""
    models, rows = [], []
    predictions = np.full(len(y_dev), np.nan)
    with threadpool_limits(limits=1):
        for case, spec in zip(cases, specs, strict=True):
            train_X = X.iloc[case.train]
            model = clone(spec)
            start = perf_counter()
            if isinstance(model, cb.CatBoostClassifier):
                model.fit(cat_pool(train_X, case.y))
            else:
                model.fit(train_X, case.y)
            elapsed = perf_counter() - start
            models.append(model)
            if case.valid.size:
                va = case.valid
                labels = y_dev.iloc[va]
                p = probabilities(model, X.iloc[va])
                predictions[va] = p
                rows.append({"AP": average_precision_score(labels, p), "ROC-AUC": roc_auc_score(labels, p),
                             "log loss": log_loss(labels, p), "fit, с": elapsed})
    assert np.isfinite(predictions).all() and len(rows) == len(folds)
    fitted[name], oof[name], fit_columns[name] = models, predictions, X.columns.tolist()
    fold_scores[name] = pd.DataFrame(rows)

def comparison(names):
    rows = {}
    for name in names:
        scores = fold_scores[name]
        rows[name] = {"CV AP": scores.AP.mean(), "± SD": scores.AP.std(),
                      "CV ROC-AUC": scores["ROC-AUC"].mean(), "CV log loss": scores["log loss"].mean(),
                      "fit, с": scores["fit, с"].mean()}
    return pd.DataFrame.from_dict(rows, orient="index").sort_values("CV AP", ascending=False)

# %% [markdown]
# ## 6. Частотная и линейные модели
#
# Частотная модель выдаёт всем одну вероятность. Для логистической регрессии сравним четыре сочетания импутации, затем 20 комбинаций штрафа, C и весов классов. Каждый поиск начинается заново внутри соответствующего разбиения. Сохраним лучшие L1 и L2 без весов по отдельности, а также лучшую взвешенную регрессию. Для проверок гипотез возьмём лучший невзвешенный вариант внутри каждого обучающего фолда.
#
# **Как читать следующие таблицы.** Первые две относятся к внутреннему подбору на всей development-части. Для честного сравнения вариантов смотрим на третью таблицу с внешним CV AP. В строке «Логит без весов» далее будет сравниваться сама процедура выбора между L1 и L2. На отдельных фолдах она может совпасть с одной из этих моделей.

# %%
prior, l1, l2, balanced = "Частотный baseline", "Логит L1", "Логит L2", "Логит balanced"
evaluate(prior, [DummyClassifier(strategy="prior")] * len(cases))

imputation_grid = {
    "preprocess__numbers__impute__real__strategy": ["median", "mean"],
    "preprocess__numbers__impute__integer__strategy": ["median", "most_frequent"],
}
regularization_grid = {"model__penalty": ["l1", "l2"], "model__C": [.01, .1, 1., 10., 100.],
                       "model__class_weight": [None, "balanced"]}
strategies, base_models = [], []
linear_specs = {l1: [], l2: [], balanced: []}
for case in cases:
    imp = grid(pipeline(logistic()), imputation_grid, case)
    strategy = tuple(imp.best_params_[key] for key in imputation_grid)
    strategies.append(strategy)
    template = pipeline(logistic(), strategies=strategy)
    linear_search = grid(template, regularization_grid, case)
    scores = score_rows(linear_search)
    no_weight = scores[scores.class_weight.isna()]

    def candidate(row):
        return pipeline(logistic(C=row.C, penalty=row.penalty, class_weight=row.class_weight),
                        strategies=strategy)

    base_models.append(candidate(no_weight.iloc[0]))
    linear_specs[l1].append(candidate(no_weight[no_weight.penalty.eq("l1")].iloc[0]))
    linear_specs[l2].append(candidate(no_weight[no_weight.penalty.eq("l2")].iloc[0]))
    linear_specs[balanced].append(candidate(scores[scores.class_weight.eq("balanced")].iloc[0]))

for name, specs in linear_specs.items():
    evaluate(name, specs)
imputation_results = pd.DataFrame(imp.cv_results_["params"]).rename(
    columns=dict(zip(imputation_grid, ["непрерывные", "целочисленные"])))
display(imputation_results.assign(AP=imp.cv_results_["mean_test_score"]).round(5))
baseline_regularization_cv = scores.reset_index(drop=True)
display(baseline_regularization_cv.fillna({"class_weight": "без весов"}).round(4))
display(comparison([prior, l1, l2, balanced]).round(4))
display(Markdown(f"Для полной development-части выбран штраф **{no_weight.iloc[0].penalty.upper()}**, "
                 f"C = {no_weight.iloc[0].C:g}. Разница AP между вариантами импутации равна "
                 f"{np.ptp(imp.cv_results_['mean_test_score']):.5f}. Веса меняют и вероятности, "
                 "поэтому их эффект на полноту проверим отдельно."))

# %% [markdown]
# ## 7. Отношения, взаимодействие и исключение по одному признаку
#
# Как и в предыдущем анализе, отдельно добавим каждое из четырёх отношений и все сразу, затем проверим произведение Bilirubin на индикатор Hepatomegaly и добавление Drug. При исключении одного признака фиксируем параметры базовой регрессии этого фолда. Так проще отделить эффект изменения входа от перенастройки штрафа.

# %%
base = "Логит без весов"
ratios, cross, drug = "Логит · 4 отношения", "Логит · взаимодействие", "Логит + Drug"
evaluate(base, base_models)

def variant(columns=inputs, extra=()):
    return [pipeline(clone(m["model"]), columns=columns, extra=extra, strategies=s)
            for m, s in zip(base_models, strategies)]

evaluate(ratios, variant(extra=ratio_columns))
evaluate(cross, variant(extra=[interaction]))
evaluate(drug, variant(columns=inputs + ["Drug"]), X17_dev)

def paired_check(trials):
    # Разброс парных разностей учитывает, что в каждой паре совпадают профили.
    rows = []
    for name in trials:
        delta = fold_scores[name].AP - fold_scores[base].AP
        rows.append({"вариант": name, "AP": fold_scores[name].AP.mean(),
                     "Δ AP": delta.mean(), "SD разности": delta.std()})
    return pd.DataFrame(rows).set_index("вариант").sort_values("Δ AP")

for col in ratio_columns:
    evaluate(col, variant(extra=[col]))
for col in inputs:
    evaluate("Без " + col, variant(columns=[c for c in inputs if c != col]))
ratio_cv = paired_check([base, *ratio_columns, ratios])
ablation_cv = paired_check([base, cross, drug] + ["Без " + c for c in inputs])
display(ratio_cv.round(4))
display(ablation_cv.round(4))

fig, axes = plt.subplots(1, 2, figsize=(13.2, 6), layout="constrained")
for ax, table, title in zip(axes, [ratio_cv, ablation_cv], ["Отношения", "Исключения и дополнения"]):
    ax.axvline(0, color="#999", ls="--")
    ax.errorbar(table["Δ AP"], table.index, xerr=table["SD разности"], fmt="o", capsize=3, color=teal)
    ax.set(title=title, xlabel="Разница с базовой регрессией по AP ± SD")
plt.show()
ascites_edema = pd.crosstab(X_dev.Ascites, X_dev.Edema)
cramers_v = np.sqrt(chi2_contingency(ascites_edema, correction=False)[0] / ascites_edema.values.sum())
display(ascites_edema)
display(Markdown(f"Связь Ascites и Edema по V Крамера равна **{cramers_v:.3f}**. "
                 f"При исключении Ascites AP меняется на {ablation_cv.loc['Без Ascites','Δ AP']:+.4f}, "
                 f"Edema на {ablation_cv.loc['Без Edema','Δ AP']:+.4f}. "
                 f"Все четыре отношения вместе дают Δ AP = {ratio_cv.loc[ratios,'Δ AP']:+.4f}. "
                 "Различия меньше разброса между фолдами следует интерпретировать осторожно."))

# %% [markdown]
# ## 8. Полином второй степени и Elastic Net
#
# Полином расширяет 14 числовых столбцов, включая отношения. Индикаторы и порядковые признаки добавляются отдельно. SAGA поддерживает смешанный штраф. Значения `l1_ratio` 0, 0.5 и 1 отвечают L2, их смеси и L1 соответственно.
#
# Сохраняем последовательное сокращение сетки из 24 комбинаций. На первом шаге используем подвыборку внутри каждого внутреннего фолда, затем увеличиваем число строк у прошедших кандидатов. Результат поиска на ограниченном ресурсе в итоговое сравнение не попадает. Там оценивается переобученная на всей обучающей части модель.
#
# Название строки «Полином · Elastic Net» обозначает семейство моделей. В этом запуске на всей development-части выиграл крайний случай со штрафом L2. Все 125 столбцов получаются из 16 исходных полей.

# %%
poly = "Полином · Elastic Net"
poly_specs = []
poly_grid = {"model__C": [.01, .1, 1., 10.], "model__l1_ratio": [0., .5, 1.],
             "model__class_weight": [None, "balanced"]}
with threadpool_limits(limits=1), joblib.parallel_backend("threading"):
    for case, strategy in zip(cases, strategies):
        elastic = LogisticRegression(solver="saga", penalty="elasticnet", l1_ratio=.5,
                                     max_iter=12000, tol=2e-3, random_state=RANDOM_STATE)
        template = pipeline(elastic, extra=ratio_columns, polynomial=True, strategies=strategy)
        search = HalvingGridSearchCV(
            template, poly_grid, factor=3, resource="n_samples", min_resources=1000,
            scoring=ap_scorer, cv=case.inner, refit=False, error_score="raise",
            random_state=RANDOM_STATE, n_jobs=3,
        ).fit(case.X, case.y)
        poly_specs.append(template.set_params(**search.best_params_))
evaluate(poly, poly_specs)
display(pd.DataFrame(search.cv_results_).groupby(["iter", "n_resources"])["mean_test_score"]
        .agg(кандидатов="size", лучший_AP="max").round(4))
print("Параметры полинома для полной development-части", search.best_params_)
display(comparison([base, ratios, cross, drug, poly]).round(4))
display(Markdown(f"Полином изменил внешний AP относительно регрессии без весов на "
                 f"**{(fold_scores[poly].AP-fold_scores[base].AP).mean():+.4f}**. "
                 "Цена расширения видна по среднему времени обучения на одном фолде."))

# %% [markdown]
# ## 9. Дерево решений и случайный лес
#
# Глубина ограничивает число последовательных условий в дереве. Минимальный размер листа защищает от правил на нескольких наблюдениях. Для одиночного дерева проверим также сбалансированные веса.
#
# У леса случайность вносится и в выбор строк, и в выбор признаков. Возьмём четыре сочетания глубины, размера листа и доли доступных признаков. Для каждого проверим 64, 128 и 256 деревьев. При близких значениях AP предпочтём самый маленький лес, который уступает максимуму внутреннего AP не более 0,001. Допуск задан до проверки на внешнем фолде.

# %%
tree, forest = "DecisionTree", "RandomForest"
tree_grid = {"model__max_depth": [3, 5, 8, None], "model__min_samples_leaf": [8, 25, 60],
             "model__class_weight": [None, "balanced"]}
forest_grid = [
    {"model__max_depth": [depth], "model__min_samples_leaf": [leaf],
     "model__max_features": [features], "model__n_estimators": [64, 128, 256]}
    for depth, leaf, features in [(7, 5, "sqrt"), (12, 2, .6), (None, 5, .6), (None, 2, "sqrt")]
]
tree_specs, forest_specs = [], []
for case, strategy in zip(cases, strategies):
    dt = pipeline(DecisionTreeClassifier(random_state=RANDOM_STATE), strategies=strategy)
    dt_search = grid(dt, tree_grid, case)
    tree_specs.append(dt.set_params(**dt_search.best_params_))

    rf = pipeline(RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=2), strategies=strategy)
    rf_search = grid(rf, forest_grid, case)
    table = score_rows(rf_search)
    close = table[table.AP >= table.AP.max() - .001]
    chosen = close.sort_values(["n_estimators", "AP"], ascending=[True, False]).index[0]
    forest_specs.append(rf.set_params(**rf_search.cv_results_["params"][chosen]))

evaluate(tree, tree_specs)
evaluate(forest, forest_specs)
print("Дерево", dt_search.best_params_)
print("Лес", rf_search.cv_results_["params"][chosen])
display(comparison([base, tree, forest]).round(4))

# %%
fig, ax = plt.subplots(figsize=(8.2, 4), layout="constrained")
for (depth, leaf, fraction), part in table.fillna({"max_depth": "∞"}).groupby(
        ["max_depth", "min_samples_leaf", "max_features"], sort=False):
    part = part.sort_values("n_estimators")
    ax.plot(part.n_estimators, part.AP, "o-", label=f"Глубина {depth}, лист {leaf}, признаки {fraction}")
ax.scatter(table.loc[chosen, "n_estimators"], table.loc[chosen, "AP"], s=115, color=coral, zorder=5)
ax.set(xticks=[64, 128, 256], xlabel="Число деревьев", ylabel="Средний AP",
       title="Подбор леса на внутренних фолдах всей development-части")
ax.legend(fontsize=8)
plt.show()
display(Markdown(f"Из проверенных вариантов выбран лес из **{table.loc[chosen,'n_estimators']}** деревьев. "
                 f"Отставание от максимума внутреннего AP равно {table.AP.max()-table.loc[chosen,'AP']:.4f}. "
                 f"На внешних фолдах разница AP леса и одиночного дерева составила "
                 f"**{(fold_scores[forest].AP-fold_scores[tree].AP).mean():+.4f}**."))

# %% [markdown]
# На графике выигрыш верхней кривой при росте леса со 128 до 256 деревьев меньше, чем при переходе с 64 до 128. В пределах этой сетки прирост ещё превышает заданный допуск. Полного выхода на плато утверждать нельзя.
#
# ## 10. Два вида градиентного бустинга
#
# ### 10.1. CatBoost с исходными категориями
#
# Передаём шесть категориальных полей в `Pool`. Категориальный пропуск превращается в отдельное строковое значение, числовой NaN обрабатывает сам алгоритм. Кодирование категорий выполняет CatBoost.
#
# Используем `catboost.cv` на тех же внутренних индексах, что в GridSearchCV. Встроенный PRAUC и Average Precision по-разному интегрируют кривую. Передадим собственную метрику AP из scikit-learn. Внутри неё функция expit превращает сырые значения CatBoost в вероятности. После 50 раундов без улучшения поиск прекращается. Из кривой берём лучшую итерацию плюс единицу, затем учим модель ровно столько раундов без передачи внешней валидации.

# %%
class AveragePrecision:
    def is_max_optimal(self):
        return True

    def evaluate(self, approxes, target, weight):
        p = expit(np.asarray(approxes[0]))
        return average_precision_score(np.asarray(target), p), 1.

    def get_final_error(self, error, weight):
        return error / weight

cat = "CatBoost"
cat_options = dict(loss_function="Logloss", random_seed=RANDOM_STATE, thread_count=2,
                   allow_writing_files=False, logging_level="Silent")
cat_grid = ParameterGrid({"learning_rate": [.04, .09], "depth": [4, 6], "l2_leaf_reg": [3, 10]})

def tune_cat(case):
    pool = cat_pool(case.X, case.y)
    trials = []
    for params in cat_grid:
        options = dict(cat_options, **params, iterations=400, eval_metric=AveragePrecision())
        # Без необязательного numba пользовательская метрика вычисляется обычным Python.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Failed to import numba for optimizing custom metrics.*")
            curve = cb.cv(pool, params=options, folds=case.inner, early_stopping_rounds=50)
        best = curve.loc[curve["test-AveragePrecision-mean"].idxmax()]
        trials.append({**params, "iterations": int(best.iterations) + 1,
                       "AP": best["test-AveragePrecision-mean"], "проверено": len(curve)})
    trials = pd.DataFrame(trials).sort_values("AP", ascending=False)
    best_params = trials.drop(columns=["AP", "проверено"]).to_dict("records")[0]
    return cb.CatBoostClassifier(**cat_options, **best_params), trials

cat_specs = []
for case in cases:
    spec, cat_trials = tune_cat(case)
    cat_specs.append(spec)
evaluate(cat, cat_specs)
display(cat_trials.round(5))
print("Выбрано деревьев по внешним фолдам и для полного обучения",
      [model.tree_count_ for model in fitted[cat]])

# %% [markdown]
# В этом запуске CatBoost выбрал от 41 до 277 итераций на разных внешних фолдах. Разброс показывает, почему фиксировать число деревьев по одному разбиению рискованно.
#
# ### 10.2. HistGradientBoosting
#
# Числовые столбцы передаются с пропусками. Stage и Edema сохраняют порядок. Для четырёх номинальных полей код означает категорию, поэтому явно указываем их позиции в `categorical_features`. Неизвестный уровень получает NaN. Встроенное случайное разбиение для ранней остановки выключено, число итераций определяет групповая CV.

# %%
hist = "HistGradientBoosting"
def hist_pipeline():
    nominal = [c for c in categorical if c not in orders]
    preprocess_hist = ColumnTransformer([
        ("numeric", "passthrough", numeric_base),
        ("stage", OrdinalEncoder(categories=[orders["Stage"]], handle_unknown="use_encoded_value",
                                 unknown_value=np.nan), ["Stage"]),
        ("edema", OrdinalEncoder(categories=[orders["Edema"]], handle_unknown="use_encoded_value",
                                 unknown_value=np.nan), ["Edema"]),
        ("nominal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan), nominal),
    ], verbose_feature_names_out=False, sparse_threshold=0)
    cat_indices = list(range(len(numeric_base) + len(orders), len(inputs)))
    model = HistGradientBoostingClassifier(categorical_features=cat_indices, early_stopping=False,
                                           min_samples_leaf=25, random_state=RANDOM_STATE)
    return Pipeline([("preprocess", preprocess_hist), ("model", model)])

hist_grid = {"model__learning_rate": [.05, .1], "model__max_leaf_nodes": [7, 15],
             "model__max_iter": [80, 160], "model__l2_regularization": [2., 10.]}
hist_specs = []
for case in cases:
    hist_search = grid(hist_pipeline(), hist_grid, case)
    hist_specs.append(hist_pipeline().set_params(**hist_search.best_params_))
evaluate(hist, hist_specs)
print("Параметры гистограммного бустинга", hist_search.best_params_)
boosting = comparison([forest, cat, hist])
display(boosting.round(4))
display(Markdown(f"Разница AP (CatBoost минус HistGradientBoosting) равна "
                 f"**{boosting.loc[cat,'CV AP']-boosting.loc[hist,'CV AP']:+.4f}**. "
                 f"Среднее время fit составляет {boosting.loc[cat,'fit, с']:.3f} и "
                 f"{boosting.loc[hist,'fit, с']:.3f} с соответственно. Время зависит от машины "
                 "и числа потоков. Для CatBoost и леса разрешено два потока, для BLAS и OpenMP один."))

# %% [markdown]
# ## 11. Стекинг трёх моделей
#
# На каждом внешнем фолде берём уже подобранные на его обучающей части регрессию, случайный лес и гистограммный бустинг. У логистической метамодели три входа. Это вероятности события, полученные внутренней групповой проверкой. При настройке базовых алгоритмов и формировании этих входов используются одни и те же внутренние группы. Независимую оценку комбинации даёт внешний фолд.
#
# Для анализа разнообразия применяем `.transform()` только к внешним валидационным строкам. Веса метамодели показываем для варианта, обученного на всей development-части.

# %%
stack = "Стэкинг"
stack_specs = []
for case, lr, rf, hgb in zip(cases, base_models, forest_specs, hist_specs):
    stack_specs.append(StackingClassifier(
        estimators=[("LR", lr), ("RF", rf), ("HistGB", hgb)],
        final_estimator=LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        stack_method="predict_proba", cv=case.inner, passthrough=False, n_jobs=1,
    ))
evaluate(stack, stack_specs)
meta_columns = list(fitted[stack][-1].named_estimators_)
meta_X = pd.DataFrame(index=X_dev.index, columns=meta_columns, dtype=float)
with threadpool_limits(limits=1):
    for model, (_, va) in zip(fitted[stack][:-1], folds):
        meta_X.iloc[va] = model.transform(X_dev.iloc[va])
assert meta_X.notna().all().all()
weights = pd.Series(fitted[stack][-1].final_estimator_.coef_[0], index=meta_columns)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
sns.heatmap(meta_X.corr(), annot=True, fmt=".3f", cmap="crest", vmin=0, vmax=1,
            square=True, ax=axes[0])
axes[0].set_title("Корреляция внешних OOF-вероятностей")
axes[1].barh(weights.index, weights, color=[teal if w >= 0 else coral for w in weights])
axes[1].axvline(0, color="#666", lw=1)
axes[1].set(title="Веса логистической метамодели", xlabel="Коэффициент при вероятности")
plt.show()
meta_corr = meta_X.corr().to_numpy()[np.triu_indices(3, k=1)]
display(comparison([base, forest, hist, stack]).round(4))
display(Markdown(f"Корреляции составляют **{meta_corr.min():.3f}–{meta_corr.max():.3f}**. "
                 f"Самый большой по модулю вес получил **{weights.abs().idxmax()}**. "
                 "Коррелированные вероятности частично заменяют друг друга. Вес не равен доле вклада в AP."))

# %% [markdown]
# ## 12. Как оценить вклад признаков
#
# ### 12.1. Фильтр по ранговой связи
#
# Проверим матрицу Спирмена только на development. Для диагностических расчётов зададим постоянные коды из словаря данных. Здесь нет оценки медиан, частот или параметров масштаба. Для бинарного признака знак зависит от того, какой уровень обозначен единицей.

# %%
codebook = {"Sex": {"F": 0, "M": 1}, "Edema": {"N": 0, "S": 1, "Y": 2},
            **{c: {"N": 0, "Y": 1} for c in ["Ascites", "Hepatomegaly", "Spiders"]}}

def numeric_view(X):
    result = X[inputs].copy()
    for col, mapping in codebook.items():
        result[col] = X[col].map(mapping)
    return result.astype(float)

rank_data = numeric_view(X_dev)
correlation = rank_data.assign(event=y_dev).corr(method="spearman")
rho = correlation.loc[inputs, inputs]
pairs = rho.where(np.triu(np.ones(rho.shape, dtype=bool), k=1)).stack()
target_corr = correlation.loc[inputs, "event"].sort_values()
fig, axes = plt.subplots(1, 2, figsize=(13, 6.5), layout="constrained", width_ratios=[1.6, 1])
sns.heatmap(rho, mask=np.triu(np.ones_like(rho, dtype=bool), k=1), cmap="vlag", center=0,
            vmin=-1, vmax=1, square=True, ax=axes[0], cbar_kws={"shrink": .7})
axes[0].set_title("Ранговая связь между признаками")
axes[1].barh(target_corr.index, target_corr, color=np.where(target_corr >= 0, teal, coral))
axes[1].set(title="Связь с событием", xlabel="Коэффициент Спирмена")
plt.show()
i, j = pairs.abs().idxmax()
display(Markdown(f"Самая сильная парная связь у **{i} и {j}** (ρ = {rho.loc[i,j]:.3f}). "
                 f"Число пар с |ρ| ≥ 0,8 равно **{(pairs.abs() >= .8).sum()}**. "
                 f"С исходом сильнее всего связан **{target_corr.abs().idxmax()}**. "
                 "Парная проверка может пропустить зависимости между несколькими столбцами. "
                 "Слабый сам по себе признак бывает полезен в сочетании с другим."))

# %% [markdown]
# ### 12.2. Обёртка RFECV и проверка RFE
#
# RFECV удаляет по одному столбцу. В качестве оценщика он получает целый пайплайн с медианой, StandardScaler и фиксированной L2-регрессией. Это позволяет заново обучить импутатор и масштабирование внутри каждого фолда и на каждом шаге. Фиксированные коды нужны потому, что RFECV при исключении столбцов работает с числовой матрицей без имён.
#
# Для итогового кандидата **независимо** переберём все размеры от 1 до 16 с помощью GridSearchCV. Внутри него пайплайн заново обучит и кодирование, и RFE, и регрессию. График RFECV служит для объяснения процедуры. Его максимум не используется как готовый размер во внешней проверке.

# %%
ranker = logistic(penalty="l2", C=.1)
diagnostic = Pipeline([("impute", SimpleImputer(strategy="median")),
                       ("scale", StandardScaler()), ("model", clone(ranker))])
rfecv = RFECV(diagnostic, step=1, min_features_to_select=1, cv=folds,
              scoring=ap_scorer, importance_getter="named_steps.model.coef_", n_jobs=1)
with threadpool_limits(limits=1):
    rfecv.fit(rank_data, y_dev)
curve = pd.DataFrame(rfecv.cv_results_)
optimum = curve.loc[curve.n_features.eq(rfecv.n_features_)].iloc[0]
fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
ax.errorbar(curve.n_features, curve.mean_test_score, yerr=curve.std_test_score,
            capsize=3, fmt="o-", color=teal)
ax.scatter(optimum.n_features, optimum.mean_test_score, s=110, color=coral, zorder=5,
           label=f"Максимум при {rfecv.n_features_} признаках")
ax.set(xticks=curve.n_features, ylabel="Средний AP ± SD", xlabel="Число исходных признаков",
       title="RFECV с шагом в один признак")
ax.legend()
plt.show()
print("Оставлены RFECV", ", ".join(rank_data.columns[rfecv.support_]))

# %%
rfe = "Логит L2 · RFE"
rfe_specs = []
for case, strategy in zip(cases, strategies):
    template = pipeline(clone(ranker), strategies=strategy, selector=RFE(clone(ranker), step=1))
    search_rfe = grid(template, {"select__n_features_to_select": list(range(1, 17))}, case)
    rfe_specs.append(template.set_params(**search_rfe.best_params_))
evaluate(rfe, rfe_specs)

def encoded_names(model):
    names = model["preprocess"].get_feature_names_out()
    if "select" in model.named_steps:
        names = model["select"].get_feature_names_out(names)
    return names

sizes = [len(encoded_names(m)) for m in fitted[rfe]]
print("Выбрано в пяти фолдах и на всей development-части", sizes)
print("Оставлены RFE", ", ".join(encoded_names(fitted[rfe][-1])))
display(comparison([l2, rfe]).round(4))
display(Markdown(f"RFECV выделил **{rfecv.n_features_}** полей. В независимых подборах RFE "
                 f"размер менялся от **{min(sizes[:-1])}** до **{max(sizes[:-1])}**. "
                 "Изменчивость состава важна при решении, какие измерения исключить."))

# %% [markdown]
# ### 12.3. Какие признаки можно исключить
#
# Проверим, можно ли упростить лес без заметного снижения AP. Все сигналы для исключения собираем **внутри обучающей части каждого внешнего фолда**. Для перестановок используем три внутренние валидации и предварительно заданный небольшой CatBoost. На каждой из них измерим падение AP после 15 перестановок исходного столбца. Фиксированные настройки этой вспомогательной модели исключают подгонку к проверяемым строкам.
#
# Заранее ограничим сокращение четырьмя полями. Для исключения требуем два условия.
#
# 1. Среднее падение AP не превышает 0,003 и как минимум на двух внутренних фолдах падение не выше этой границы.
# 2. Ещё минимум два сигнала указывают на слабый вклад. Смотрим на нижнюю половину по модулю корреляции, коэффициентам L1, MDI леса и важности CatBoost, а также на исключение методом RFE.
#
# Это исследовательский критерий, его пороги условны. Список полей в очередном разбиении фиксирует ColumnTransformer внутри обучаемого пайплайна. У леса сохраняем настройки полного варианта, чтобы проверить именно сокращение входа.

# %%
def embedded_vector(model):
    """Имена и значения в той системе координат, в которой обучена модель."""
    if isinstance(model, cb.CatBoostClassifier):
        return pd.Series(model.get_feature_importance(thread_count=2), index=model.feature_names_)
    if isinstance(model, StackingClassifier):
        return pd.Series(model.final_estimator_.coef_[0], index=list(model.named_estimators_))
    if isinstance(model, DummyClassifier):
        return pd.Series(dtype=float)
    estimator = model["model"]
    if isinstance(estimator, HistGradientBoostingClassifier):
        return pd.Series(dtype=float)
    values = estimator.coef_[0] if hasattr(estimator, "coef_") else estimator.feature_importances_
    return pd.Series(values, index=encoded_names(model))

def original_field(col):
    # В исходном наборе все номинальные признаки бинарны, после OHE остаётся один индикатор.
    for field in categorical + ["Drug"]:
        if col.startswith(field + "_"):
            return field
    return col

def raw_signal(model):
    return embedded_vector(model).abs().groupby(original_field).sum()

def probability_ap(model, X, labels):
    return average_precision_score(labels, probabilities(model, X))

def permute(model, X_valid, y_valid, seed):
    result = permutation_importance(model, X_valid, y_valid, scoring=probability_ap,
                                    n_repeats=15, random_state=seed, n_jobs=1)
    return pd.DataFrame(result.importances, index=X_valid.columns)

def inner_permutation(case):
    per_fold = []
    for k, (tr, va) in enumerate(case.inner):
        reference = cb.CatBoostClassifier(**cat_options, iterations=120, learning_rate=.07, depth=5)
        reference.fit(cat_pool(case.X.iloc[tr], case.y.iloc[tr]))
        drops = permute(reference, case.X.iloc[va], case.y.iloc[va], RANDOM_STATE + k)
        per_fold.append(drops.mean(axis=1))
    return pd.concat(per_fold, axis=1)

# %%
compact = "RandomForest · отбор"
compact_specs, selection_tables = [], []
for k, case in enumerate(cases):
    drops = inner_permutation(case)
    signals = pd.DataFrame({
        "|ρ|": numeric_view(case.X).corrwith(case.y, method="spearman").abs(),
        "|L1|": raw_signal(fitted[l1][k]),
        "MDI": raw_signal(fitted[forest][k]),
        "CatBoost": raw_signal(fitted[cat][k]),
    })
    votes = signals.rank(pct=True).le(.5).sum(axis=1)
    signals["вне RFE"] = ~signals.index.isin(raw_signal(fitted[rfe][k]).index)
    signals["голосов"] = votes + signals["вне RFE"]
    signals["PI"] = drops.mean(axis=1)
    weak = (signals.PI <= .003) & (drops.le(.003).sum(axis=1) >= 2) & (signals["голосов"] >= 2)
    remove = signals[weak].nsmallest(4, "PI").index
    signals["исключён"] = signals.index.isin(remove)
    selection_tables.append(signals)
    keep = [col for col in inputs if col not in remove]
    compact_specs.append(pipeline(clone(forest_specs[k]["model"]), columns=keep, strategies=strategies[k]))

evaluate(compact, compact_specs)
selection_summary = selection_tables[-1].copy()
selection_summary["исключён в фолдах"] = sum(t["исключён"].astype(int) for t in selection_tables[:-1])
display(selection_summary.sort_values("PI").round(4))
reduction = comparison([forest, compact])
display(reduction.round(4))
delta = fold_scores[compact].AP - fold_scores[forest].AP
time_ratio = reduction.loc[compact, "fit, с"] / reduction.loc[forest, "fit, с"]
omitted = selection_summary.index[selection_summary["исключён"]].tolist()
stable = selection_summary.index[selection_summary["исключён в фолдах"].ge(4)].tolist()
# Состав итогового набора зависит от обучающей части. Считаем, как часто поле исключалось.
stable_note = ("В четырёх или пяти фолдах исключались " + ", ".join(stable) + "."
               if stable else "Ни одно поле не исключалось хотя бы в четырёх из пяти фолдов.")
display(Markdown(f"При обучении на всей development-части исключены **{', '.join(omitted) or 'нет'}**. "
                 f"{stable_note} Изменение внешнего AP равно **{delta.mean():+.4f} ± {delta.std():.4f}**. "
                 f"Время fit изменилось на **{time_ratio-1:+.1%}**. В это время не входит разовый поиск набора. "
                 "Пять сравнений не доказывают эквивалентность моделей."))

# %% [markdown]
# ### 12.4. Встроенные оценки всех кандидатов
#
# У линейной модели знак показывает направление изменения логарифма шансов при прочих равных. Сравниваем коэффициенты на стандартизованной шкале. L1 может обнулить коэффициенты части взаимозаменяемых признаков, L2 обычно распределяет вес между ними. У полинома важны также произведения и квадраты.
#
# У дерева и леса MDI суммирует взвешенное уменьшение неоднородности Джини. Много возможных порогов даёт преимущество непрерывным полям и признакам с большим числом значений. CatBoost возвращает PredictionValuesChange. Сравнивать абсолютные величины этих шкал между собой нельзя.
#
# У частотного прогноза вклад признаков отсутствует. У HistGradientBoosting нет встроенного вектора важности, его рассмотрим через перестановки. Для стекинга объясняем веса трёх входящих вероятностей. Для читаемости показываем до 12 крупнейших эффектов на панель. Полные векторы, включая нули, сохраняются в CSV.

# %%
candidates = [prior, base, l1, l2, balanced, ratios, cross, drug, poly, tree, forest, cat, hist, stack, rfe, compact]
embedded = {name: embedded_vector(fitted[name][-1]) for name in candidates}
embedded_long = pd.concat({name: s for name, s in embedded.items() if len(s)},
                          names=["модель", "признак"]).rename("значение").reset_index()

def draw_importance(names, ncols=2):
    nrows = (len(names) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(7*ncols, 3.6*nrows), squeeze=False, layout="constrained")
    for ax, name in zip(axes.flat, names):
        values = embedded[name]
        shown = values.loc[values.abs().nlargest(12).index][::-1]
        ax.barh(shown.index, shown, color=np.where(shown >= 0, teal, coral))
        ax.axvline(0, color="#666", lw=.8)
        ax.tick_params(axis="y", labelsize=8)
        unit = "MDI" if name in [tree, forest, compact] else "изменение прогнозов, %" if name == cat else "коэффициент"
        ax.set(title=name, xlabel=unit)
    for ax in list(axes.flat)[len(names):]:
        ax.set_visible(False)
    plt.show()

draw_importance([base, balanced, l1, l2])
draw_importance([ratios, cross, drug, poly])
draw_importance([tree, forest, cat, compact])
draw_importance([rfe, stack])
display(Markdown(f"Число практически нулевых коэффициентов (модуль < 10⁻⁶) у L1 равно "
                 f"**{(embedded[l1].abs()<1e-6).sum()}**, у L2 **{(embedded[l2].abs()<1e-6).sum()}**. "
                 f"По MDI леса лидирует **{embedded[forest].idxmax()}**, "
                 f"по встроенной оценке CatBoost — **{embedded[cat].idxmax()}**. "
                 "Проверим устойчивость этих выводов на невидимых моделям строках."))

# %% [markdown]
# ## 13. Сравнение на внешней CV и фиксация победителя
#
# Берём максимальный средний AP среди моделей, применимых до назначения терапии. Если оценки совпадут, используем меньший log loss. Частотный прогноз и проверка с Drug служат ориентирами. Одиночные удаления и добавления отношений из раздела 7 остаются диагностическими проверками одной модели.
#
# Число входов отражает исходные поля, число столбцов показывает размерность непосредственно перед классификатором. Например, RFE читает исходную таблицу и затем отбирает столбцы. У стекинга три вероятности поступают в метамодель. Для сокращённого леса считаются только поля, которые использует ColumnTransformer. Все размеры приведены для экземпляров, подогнанных на полной development-части.

# %%
def dimensions(name):
    model = fitted[name][-1]
    if name == prior:
        return 0, 0
    if name == stack:
        return len(inputs), len(model.estimators_)
    if name == cat:
        return len(inputs), len(model.feature_names_)
    width = len(encoded_names(model))
    return (width if name == compact else len(fit_columns[name])), width

model_cv = comparison(candidates)
model_cv[["входов", "столбцов"]] = [dimensions(name) for name in model_cv.index]
model_cv = model_cv.sort_values(["CV AP", "CV log loss"], ascending=[False, True])
selected_name = model_cv.drop(index=[prior, drug]).index[0]
selected_model = fitted[selected_name][-1]
best_ap, best_sd = model_cv.loc[selected_name, ["CV AP", "± SD"]]
display(model_cv.round(4))
ordered = model_cv.drop(index=prior).iloc[::-1]
fig, ax = plt.subplots(figsize=(10, 6.4), layout="constrained")
for name, row in ordered.iterrows():
    ax.errorbar(row["CV AP"], name, xerr=row["± SD"], fmt="o", capsize=3,
                color=coral if name == selected_name else teal)
ax.set(title="Ранжирование событий на пяти внешних фолдах",
       xlabel="Средний AP ± одно стандартное отклонение")
plt.show()
display(Markdown(f"По правилу выбора зафиксирована модель **{selected_name}** с AP "
                 f"**{best_ap:.4f} ± {best_sd:.4f}**. Прирост относительно логистической регрессии "
                 f"без весов равен **{best_ap-model_cv.loc[base,'CV AP']:+.4f}**. "
                 "Разброс по фолдам не является доверительным интервалом. Максимум по нескольким "
                 "кандидатам может быть оптимистичным."))

# %% [markdown]
# ## 14. Проверка важности перестановками
#
# Для каждого внешнего фолда берём уже обученную без него модель и перемешиваем **исходный** столбец в валидационной части 15 раз. Последующие преобразования выполняет весь пайплайн. На графиках показано среднее падение AP и стандартное отклонение по 75 значениям. Сохраняем и прежнюю проверку 17 полей с Drug.
#
# Для стекинга коэффициенты относятся к трём моделям. Их нельзя приписать отдельным медицинским полям. В общей таблице для таких полей показываем перестановки всего ансамбля, а встроенные оценки берём у отдельных алгоритмов.

# %%
def validation_importance(name):
    frame = X17_dev[fit_columns[name]]
    parts = []
    for k, (model, (_, va)) in enumerate(zip(fitted[name][:-1], folds)):
        # Для каждого повтора пропускаем сырые наблюдения через обученный экземпляр.
        result = permute(model, frame.iloc[va], y_dev.iloc[va], RANDOM_STATE + k)
        parts.append(result)
    drops = pd.concat(parts, axis=1, ignore_index=True)
    assert drops.shape[1] == 15 * len(folds)
    return pd.DataFrame({"Δ AP": drops.mean(axis=1), "SD": drops.std(axis=1)})

pi_names = list(dict.fromkeys([selected_name, hist, cat, forest, drug]))
with threadpool_limits(limits=1):
    permutation = {name: validation_importance(name) for name in pi_names}

def plot_permutation(names):
    fig, axes = plt.subplots(1, len(names), figsize=(6.5*len(names), 5.2), layout="constrained")
    for name, ax in zip(names, np.atleast_1d(axes)):
        p = permutation[name].sort_values("Δ AP")
        ax.barh(p.index, p["Δ AP"], xerr=p.SD, capsize=2, ecolor="#455565",
                color=np.where(p["Δ AP"] >= 0, teal, coral), alpha=.85)
        ax.axvline(0, color="#666", lw=.8)
        ax.set(title=name, xlabel="Падение AP после перестановки ± SD")
    plt.show()

for start in range(0, len(pi_names), 2):
    plot_permutation(pi_names[start:start+2])

# %%
# В одной строке сопоставляем только значения, относящиеся к одному исходному полю.
importance_comparison = pd.DataFrame({
    "|β| L1": raw_signal(fitted[l1][-1]),
    "|β| L2": raw_signal(fitted[l2][-1]),
    "MDI дерева": raw_signal(fitted[tree][-1]),
    "MDI леса": raw_signal(fitted[forest][-1]),
    "CatBoost PVC": raw_signal(fitted[cat][-1]),
    "MDI после отбора": raw_signal(fitted[compact][-1]),
    "|β| с Drug": raw_signal(fitted[drug][-1]),
    **{f"PI {name}": p["Δ AP"] for name, p in permutation.items()},
}).sort_values("PI " + selected_name, ascending=False)
display(importance_comparison.round(4).fillna("—"))
top_fields = permutation[selected_name]["Δ AP"].nlargest(3)
display(Markdown(f"Для **{selected_name}** сильнее всего снижают AP перестановки "
                 + ", ".join(f"**{field}** ({effect:.3f})" for field, effect in top_fields.items())
                 + ". Прочерк означает, что поле не поступало в модель. Похожие признаки могут "
                   "заменять друг друга, а полезный для редкой подгруппы индикатор может иметь малый "
                   "средний вклад. Отрицательная оценка на нескольких перестановках возможна из-за "
                   "шума. Эти оценки нельзя интерпретировать как причинный эффект."))

# Сопоставляем выводы отбора с внешней проверкой. Состав модели уже зафиксирован.
check_models = list(dict.fromkeys([selected_name, hist, cat, forest]))
outer_pi = importance_comparison.loc[inputs, ["PI " + m for m in check_models]]
weak_across = outer_pi.index[outer_pi.max(axis=1).le(.003)].tolist()
if weak_across:
    display(Markdown(f"При одной и той же границе 0,003 AP малый средний вклад во всех "
                     f"четырёх проверках показали **{', '.join(weak_across)}**. "
                     "Это наблюдение получено после сравнения. Список для обучения по нему не меняем."))
if omitted:
    display(outer_pi.loc[omitted].round(4))

# %% [markdown]
# ## 15. Пороги по прогнозам OOF
#
# Чтобы не подбирать решения по тестовым ошибкам, заранее фиксируем три правила. Сравним порог 0,5, максимум F1 и максимум precision среди порогов с recall не ниже 80%. Перебираем все уникальные вероятности, включая минимум. При равном значении критерия выбираем большую точность, затем больший порог.
#
# **Recall** отвечает на вопрос, какая часть событий найдена. **Precision** показывает долю событий среди отмеченных строк. Чем больше строк отмечено, тем выше нагрузка на дополнительную проверку. Порог 80% иллюстрирует учебный сценарий. На новых профилях целевая полнота может не сохраниться.

# %%
f1_rule, sensitive = "Максимум F1 по OOF", "OOF recall ≥ 80%"

def choose_thresholds(p):
    precision, recall, cutoffs = precision_recall_curve(y_dev, p)
    table = pd.DataFrame({"порог": cutoffs, "precision": precision[:-1], "recall": recall[:-1]})
    table["F1"] = 2*table.precision*table.recall / (table.precision + table.recall).clip(lower=1e-15)
    f1_row = table.sort_values(["F1", "precision", "порог"], ascending=False).iloc[0]
    high = table[table.recall >= .80].sort_values(["precision", "порог"], ascending=False).iloc[0]
    return {"Стандартный 0.50": .50, f1_rule: float(f1_row.порог), sensitive: float(high.порог)}

all_thresholds = {name: choose_thresholds(oof[name]) for name in model_cv.index if name != prior}
thresholds = all_thresholds[selected_name]
oof_p = oof[selected_name]

def at_threshold(labels, p, cutoff):
    pred = (p >= cutoff).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
    return {"порог": cutoff, "отмечено": int(pred.sum()), "доля": pred.mean(),
            "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision": precision_score(labels, pred, zero_division=0),
            "recall": recall_score(labels, pred), "F1": f1_score(labels, pred, zero_division=0)}

def threshold_table(labels, p):
    return pd.DataFrame({label: at_threshold(labels, p, t) for label, t in thresholds.items()}).T

high_oof = pd.DataFrame({name: at_threshold(y_dev, oof[name], rules[sensitive])
                         for name, rules in all_thresholds.items()}).T.sort_values("precision", ascending=False)
assert high_oof.recall.ge(.8).all()
display(threshold_table(y_dev, oof_p).round(4))
display(high_oof[["порог", "отмечено", "precision", "recall", "F1"]].round(4))
display(Markdown(f"Для **{selected_name}** исходя из OOF выбраны пороги **{thresholds[f1_rule]:.4f}** "
                 f"для максимума F1 и **{thresholds[sensitive]:.4f}** для высокой чувствительности. "
                 "Эти OOF-оценки участвовали в выборе порогов, поэтому фактический результат проверим отдельно."))

# %% [markdown]
# ## 16. Сохранение модели и единственная проверка на тесте
#
# ### 16.1. Что сохраняем
#
# Для sklearn записываем весь обученный объект с преобразованиями и базовыми моделями. Если победит CatBoost, сохраняем его нативный файл и применяем ту же функцию формирования Pool. В JSON оставляем порядок входных полей, определение положительного класса, версии библиотек и пороги. Файл модели загружаем в новую переменную до обращения к тестовым строкам.

# %%
output = Path("results")
output.mkdir(exist_ok=True)
if selected_name == cat:
    model_path = output / "best_model.cbm"
    selected_model.save_model(str(model_path))
    loaded_model = cb.CatBoostClassifier()
    loaded_model.load_model(str(model_path))
else:
    model_path = output / "best_model.joblib"
    joblib.dump(selected_model, model_path, compress=3)
    loaded_model = joblib.load(model_path)

model_info = {
    "model": selected_name, "file": model_path.name, "columns": fit_columns[selected_name],
    "positive_class": 1, "event": ["D", "CL"], "days": HORIZON_DAYS,
    "scoring": scoring, "cv_ap": float(best_ap), "thresholds": thresholds,
    "scikit_learn": sklearn.__version__, "catboost": cb.__version__, "joblib": joblib.__version__,
}
metadata_path = output / "model_info.json"
metadata_path.write_text(json.dumps(model_info, indent=2, ensure_ascii=False), encoding="utf-8")
saved_info = json.loads(metadata_path.read_text(encoding="utf-8"))
assert saved_info["thresholds"] == thresholds and list(loaded_model.classes_) == [0, 1]
print(f"{model_path} · {model_path.stat().st_size / 1024**2:.2f} МиБ")
print(metadata_path)

# %% [markdown]
# ### 16.2. Общая таблица и воспроизводимость прогноза
#
# Теперь раскрываем test. Проверяем совпадение вероятностей до и после сохранения с абсолютным допуском 10⁻¹² и совпадение классов для всех трёх порогов. Для итоговых метрик победителя используем именно загруженную модель. Далее все расчёты, включая калибровку и интервалы, используют этот единственный набор прогнозов.

# %%
X17_test = data.iloc[holdout_idx][inputs + ["Drug"]].reset_index(drop=True)
X_test = X17_test[saved_info["columns"]]
y_test = y.iloc[holdout_idx].reset_index(drop=True)
assert len(y_test) + len(y_dev) == len(data)
assert not set(X_test) & {"id", "Drug", "Status", "N_Days"}

with threadpool_limits(limits=1):
    holdout_probabilities = {
        name: probabilities(fitted[name][-1], X17_test[fit_columns[name]])
        for name in model_cv.index
    }
    selected_p = probabilities(loaded_model, X_test)

before_save = holdout_probabilities[selected_name]
np.testing.assert_allclose(before_save, selected_p, atol=1e-12, rtol=0)
for cutoff in saved_info["thresholds"].values():
    np.testing.assert_array_equal(before_save >= cutoff, selected_p >= cutoff)
holdout_probabilities[selected_name] = selected_p
print(f"Размер теста — {len(y_test)} строк. Число событий — {y_test.sum()} ({y_test.mean():.2%}).")
print(f"После загрузки max |Δp| = {np.max(np.abs(before_save - selected_p)):.2e}. "
      "Классы совпали для всех трёх порогов.")

def test_scores(p):
    metrics = at_threshold(y_test, p, .5)
    return {"test AP": average_precision_score(y_test, p), "test ROC-AUC": roc_auc_score(y_test, p),
            "test log loss": log_loss(y_test, p), "Brier": brier_score_loss(y_test, p),
            "accuracy": accuracy_score(y_test, p >= .5),
            **{key: metrics[key] for key in ["precision", "recall", "F1"]}}

test_table = pd.DataFrame({name: test_scores(p) for name, p in holdout_probabilities.items()}).T
results_summary = model_cv.join(test_table).rename_axis("модель")
results_summary.insert(0, "выбрана", results_summary.index == selected_name)
assert len(results_summary) == len(candidates) and not results_summary.isna().any().any()
results_summary.to_csv(output / "results_summary.csv", encoding="utf-8-sig")
display(Markdown("**Порядок строк задан по CV.** Последние четыре метрики рассчитаны при пороге 0,5."))
display(results_summary.round(4))
final = results_summary.loc[selected_name]
display(Markdown(f"У сохранённой модели **{selected_name}** на тесте AP = **{final['test AP']:.4f}**, "
                 f"ROC-AUC = **{final['test ROC-AUC']:.4f}**, log loss = **{final['test log loss']:.4f}**. "
                 f"При 0,5 полнота равна **{final.recall:.1%}**, точность среди отмеченных **{final.precision:.1%}**. "
                 "Сравнение на тесте не меняет выбор модели."))

# %% [markdown]
# ### 16.3. Пороги и ошибки
#
# Сопоставим три правила для выбранной модели и отдельно все обученные варианты при заранее выбранной высокой чувствительности. Сортировка во второй таблице следует за precision на OOF. TP и FP показывают, сколько из отмеченных строк соответствуют событию и сколько дают ложное срабатывание. FN — число пропущенных событий.

# %%
threshold_results = threshold_table(y_test, selected_p)
test_high = pd.DataFrame({name: at_threshold(y_test, holdout_probabilities[name], rules[sensitive])
                          for name, rules in all_thresholds.items()}).T
high_recall_comparison = high_oof[["precision", "recall"]].add_prefix("OOF ").join(test_high)
display(threshold_results.round(4))
display(high_recall_comparison[["порог", "OOF precision", "OOF recall", "precision", "recall",
                                "отмечено", "FP", "FN"]].round(4))

fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.3), layout="constrained")
prec, rec, _ = precision_recall_curve(y_test, selected_p)
axes[0].step(rec, prec, where="post", lw=1.8, color=teal)
axes[0].axhline(y_test.mean(), color="#888", ls="--", label="Частота событий")
for rule, row in threshold_results.iterrows():
    axes[0].scatter(row.recall, row.precision, s=50, label=rule, zorder=3)
axes[0].set(xlabel="Полнота", ylabel="Точность среди отмеченных",
            title="Precision–Recall на тесте", xlim=(0, 1.01), ylim=(0, 1.02))
axes[0].legend(fontsize=8)
cm = confusion_matrix(y_test, selected_p >= thresholds[f1_rule], labels=[0, 1])
ticks = ["Нет события", "Событие"]
sns.heatmap(cm, annot=True, fmt="d", cmap="crest", xticklabels=ticks, yticklabels=ticks,
            ax=axes[1], cbar=False, square=True)
axes[1].set(xlabel="Предсказано", ylabel="Фактически", title="Матрица ошибок при пороге max-F1")
plt.show()
maxf1, rec80 = threshold_results.loc[f1_rule], threshold_results.loc[sensitive]
display(Markdown(f"При переходе от максимума F1 к высокой чувствительности число отмеченных строк "
                 f"меняется с **{maxf1['отмечено']:.0f}** до **{rec80['отмечено']:.0f}**, "
                 f"а число пропусков с **{maxf1.FN:.0f}** до **{rec80.FN:.0f}**. "
                 f"Фактическая полнота второго правила на тесте равна **{rec80.recall:.1%}**."))

# %% [markdown]
# ### 16.4. Калибровка и неопределённость
#
# Сгруппируем прогнозы по восьми квантилям и сравним средние вероятности с наблюдаемыми частотами. Интервалы для фиксированной модели и порога максимума F1 получим групповым бутстрэпом. С возвращением выбираем целые профили, поэтому повторы одного профиля не разделяются. Интервал отражает вариацию состава одного теста. Неопределённость настройки и повторного обучения в него не входит.

# %%
observed, predicted = calibration_curve(y_test, selected_p, n_bins=8, strategy="quantile")
fig, ax = plt.subplots(figsize=(6.2, 4.4), layout="constrained")
ax.plot([0, 1], [0, 1], "--", color="#888", label="Идеальное соответствие")
ax.plot(predicted, observed, "o-", color=teal, label="8 групп по вероятности")
limit = max(observed.max(), predicted.max()) * 1.12
ax.set(xlabel="Средняя предсказанная вероятность", ylabel="Наблюдаемая частота",
       title="Калибровка на тесте", xlim=(0, limit), ylim=(0, limit))
ax.legend()
plt.show()

rng = np.random.default_rng(RANDOM_STATE)
members = [np.flatnonzero(groups_holdout == g) for g in np.unique(groups_holdout)]
boot = []
for _ in range(1000):
    sampled = rng.integers(0, len(members), size=len(members))
    idx = np.concatenate([members[i] for i in sampled])
    y_b, p_b = y_test.to_numpy()[idx], selected_p[idx]
    if np.unique(y_b).size < 2:
        continue
    pred_b = p_b >= thresholds[f1_rule]
    boot.append({"AP": average_precision_score(y_b, p_b), "log loss": log_loss(y_b, p_b),
                 "precision": precision_score(y_b, pred_b, zero_division=0), "recall": recall_score(y_b, pred_b)})
boot = pd.DataFrame(boot)
point = pd.Series({"AP": final["test AP"], "log loss": final["test log loss"],
                   "precision": maxf1.precision, "recall": maxf1.recall})
bootstrap_ci = pd.DataFrame({"оценка": point, "2,5%": boot.quantile(.025), "97,5%": boot.quantile(.975)})
display(bootstrap_ci.round(4))
display(Markdown(f"Наибольшая абсолютная разница частоты и прогноза среди восьми групп равна "
                 f"**{np.abs(observed-predicted).max():.1%}**. При {len(boot)} повторениях "
                 f"границы 95%-го бутстрэп-интервала AP составили "
                 f"**{bootstrap_ci.loc['AP','2,5%']:.3f}–{bootstrap_ci.loc['AP','97,5%']:.3f}**."))

# %% [markdown]
# ### 16.5. Нагрузка на дополнительную проверку
#
# Как в прежнем исследовании, считаем условные единицы (УЕ). Одна проверка стоит 1, 5 или 10 УЕ в разных сценариях. Отмеченные строки создают нагрузку вне зависимости от фактического исхода. Пропущенные события показываем отдельно. Денежная стоимость и предотвратимость событий в этих данных не измеряются.

# %%
economic_comparison = threshold_results.copy()
economic_comparison.insert(0, "модель", selected_name)
economic_comparison.loc["Регрессия · OOF recall ≥ 80%"] = {
    "модель": balanced, **test_high.loc[balanced].to_dict()
}
for units in [1, 5, 10]:
    economic_comparison[f"{units} УЕ за проверку"] = economic_comparison["отмечено"].astype(int) * units
display(economic_comparison.drop(columns=["TN", "TP", "F1", "доля"]).round(4))
balanced80 = test_high.loc[balanced]
display(Markdown(f"В режиме высокой чувствительности для модели **{selected_name}** число проверок равно "
                 f"**{rec80['отмечено']:.0f}**, число пропущенных событий — **{rec80.FN:.0f}**. "
                 f"Для регрессии с весами эти значения равны **{balanced80['отмечено']:.0f}** и "
                 f"**{balanced80.FN:.0f}** соответственно. Одна и та же цель по полноте на development "
                 "не гарантирует одинаковую нагрузку."))

# %% [markdown]
# ## 17. Итоги, ограничения и файлы
#
# Для сверки эксперимента выгружаем общую таблицу, оценки на каждом внешнем фолде, важность, результаты отбора и сравнение порогов. Для повторного прогноза достаточно файла модели, описания полей и совместимого окружения.

# %%
fold_table = pd.concat({name: fold_scores[name].set_axis(range(1, len(folds)+1)) for name in candidates},
                       names=["модель", "фолд"])
exports = {
    "cv_folds": fold_table, "feature_importance": importance_comparison,
    "permutation_importance": pd.concat(permutation, names=["модель", "поле"]),
    "feature_selection": selection_summary, "thresholds": threshold_results,
    "high_recall": high_recall_comparison, "review_costs": economic_comparison, "bootstrap": bootstrap_ci,
}
for filename, frame in exports.items():
    frame.to_csv(output / f"{filename}.csv", encoding="utf-8-sig")
embedded_long.to_csv(output / "embedded.csv", index=False, encoding="utf-8-sig")

diff_ap = fold_scores[stack].AP - fold_scores[forest].AP
ratio_time = model_cv.loc[stack, "fit, с"] / model_cv.loc[forest, "fit, с"]
display(Markdown(f"""
**Ранжирование.** Выбрана модель **{selected_name}**. Средний AP на пяти внешних фолдах равен **{best_ap:.4f} ± {best_sd:.4f}**. На {len(y_test)} отложенных наблюдениях загруженная модель получила **AP {final['test AP']:.4f}**, **ROC-AUC {final['test ROC-AUC']:.4f}** и **Brier {final.Brier:.4f}**. Частотный ориентир на этой части равен {y_test.mean():.4f} AP.

**Затраты и интерпретация.** Стекинг меняет средний AP леса на **{diff_ap.mean():+.4f}** при разбросе парных разностей {diff_ap.std():.4f}. Он выигрывает на {int((diff_ap>0).sum())} из {len(folds)} фолдов и обучается в **{ratio_time:.1f} раза** дольше. У леса CV log loss равен {model_cv.loc[forest,'CV log loss']:.4f}, у стекинга {model_cv.loc[stack,'CV log loss']:.4f}. При жёстком ограничении времени лес остаётся близким вариантом. Регрессию проще объяснить по знакам коэффициентов, её AP составляет {model_cv.loc[base,'CV AP']:.4f}.

**Упрощение.** У сокращённого леса {dimensions(compact)[0]} входов при обучении на всей development-части. Изменение среднего AP равно **{delta.mean():+.4f}**, времени fit **{time_ratio-1:+.1%}**. Важность и состав исключений зависели от разбиения. Измерения с малым средним вкладом не следует объявлять бесполезными для всех наблюдений.

**Порог.** При максимуме F1 по OOF получены precision **{maxf1.precision:.1%}** и recall **{maxf1.recall:.1%}** на тесте. При правиле высокой чувствительности это **{rec80.precision:.1%}** и **{rec80.recall:.1%}**. Выбор рабочего режима зависит от допустимого числа пропусков и объёма дополнительной проверки.

**Переносимость.** Сохранены `{model_path}` и `{metadata_path}`. Прогнозы до и после загрузки совпали с заданной точностью.
"""))

# %% [markdown]
# ### Границы интерпретации
#
# - Разбор относится к синтетической когорте. Смерть и трансплантация объединены, хотя это разные исходы. Раннее цензурирование исключено, что может изменить состав выборки. По метке 0 нельзя заключить, что пациент здоров.
# - Полные совпадения 16 полей удерживаются в одной группе. Похожесть неполных профилей и повторные наблюдения без надёжного идентификатора могут остаться незамеченными.
# - Внешняя CV оценивает настройку каждого кандидата. Выбор среди кандидатов и порогов опирается на те же данные development. Тест здесь использован в одном финальном блоке, а эта же часть когорты уже рассматривалась в ноутбуке 02.
# - Для проверки переноса на другую популяцию нужна независимая когорта. Работа носит учебный характер и не обосновывает назначение лечения.
