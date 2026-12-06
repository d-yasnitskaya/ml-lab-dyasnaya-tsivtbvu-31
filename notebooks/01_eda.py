import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    # Этап 2 — разведочный анализ (вопрос 10).
    # Открыть:      uv run marimo edit notebooks/01_eda.py
    # Как скрипт:   uv run python notebooks/01_eda.py   (сохранит графики в reports/figures)
    # Для Colab:    uv run marimo export ipynb notebooks/01_eda.py -o 01_eda.ipynb
    import matplotlib

    matplotlib.use("Agg")
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    from mlproject.config import load_config
    from mlproject.data import load_dataset, split

    return Path, load_config, load_dataset, mo, np, pd, plt, split


@app.cell
def _(Path, load_config, load_dataset, mo, split):
    cfg = load_config()
    df = load_dataset(cfg)
    target = cfg["data"]["target"]
    num_cols = [c for c in cfg["features"]["numeric"] if c in df]
    train_df = split(df, cfg)["train"]
    fig_dir = Path(cfg["_root"]) / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    mo.md(
        f"# EDA: {cfg['project']['variant']}\n\n"
        f"Источник: `{df.attrs.get('source')}`, {len(df)} строк, {df.shape[1]} колонок."
    )
    return cfg, df, fig_dir, num_cols, target, train_df


@app.cell
def _(df, pd):
    # Паспорт колонок: тип, пропуски, уникальные значения, пример
    _overview = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing_share": df.isna().mean().round(4),
        "n_unique": df.nunique(),
        "example": df.iloc[0],
    })
    _overview
    return


@app.cell
def _(train_df, fig_dir, mo, plt, target):
    # Баланс классов
    _fig, _ax = plt.subplots(figsize=(12, 4))
    train_df[target].value_counts().sort_index().plot.bar(ax=_ax)
    _ax.set_xlabel("Номер породы")
    _ax.set_ylabel("Количество изображений")
    _ax.set_title(f"Распределение {target}")
    _fig.tight_layout()
    _fig.savefig(fig_dir / "eda_target.png", dpi=120)
    mo.vstack([
        mo.md(f"Дубликатов строк: **{int(train_df.duplicated().sum())}**"),
        _fig
    ])
    return


@app.cell
def _(train_df, fig_dir, np, num_cols, plt):
    # Распределения первых шести числовых признаков
    _selected = num_cols[:6]
    _n = len(_selected)
    _cols = 3
    _rows = max(1, int(np.ceil(_n / _cols)))
    _fig, _axes = plt.subplots(
        _rows, _cols, figsize=(12, 3 * _rows), squeeze=False
    )
    for _ax, _col in zip(_axes.ravel(), _selected):
        _ax.hist(train_df[_col].dropna(), bins=30)
        _ax.set_title(_col)
    for _ax in _axes.ravel()[_n:]:
        _ax.axis("off")
    _fig.tight_layout()
    _fig.savefig(fig_dir / "eda_numeric.png", dpi=120)
    _fig
    return


@app.cell
def _(cfg, df, fig_dir, plt, split):
    # Количество изображений в каждой выборке
    _splits = split(df, cfg)
    _names = list(_splits.keys())
    _sizes = [len(_splits[name]) for name in _names]

    _fig, _ax = plt.subplots(figsize=(6, 4))
    _ax.bar(_names, _sizes)
    _ax.set_ylabel("Количество изображений")
    _ax.set_title("Распределение изображений по выборкам")
    _fig.tight_layout()
    _fig.savefig(fig_dir / "eda_splits.png", dpi=120)
    _fig
    return


@app.cell
def _(train_df, fig_dir, num_cols, plt):
    # Корреляции Спирмена между первыми десятью числовыми признаками
    corr = train_df[num_cols[:10]].corr(method="spearman")
    _fig, _ax = plt.subplots(figsize=(9, 7))
    _im = _ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    _ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    _ax.set_yticks(range(len(corr)), corr.columns)
    for _i in range(len(corr)):
        for _j in range(len(corr)):
            _ax.text(
                _j, _i, f"{corr.iloc[_i, _j]:.2f}",
                ha="center", va="center", fontsize=7
            )
    _fig.colorbar(_im)
    _ax.set_title("Корреляции Спирмена")
    _fig.tight_layout()
    _fig.savefig(fig_dir / "eda_correlation.png", dpi=120)
    _fig
    return


@app.cell
def _(df, train_df, num_cols, target, mo):
    # Основные характеристики датасета
    _counts = train_df[target].value_counts()

    _summary = (
        f"Количество изображений: {len(df)}\n\n"
        f"Количество классов: {df[target].nunique()}\n\n"
        f"Минимум изображений на класс в train: {_counts.min()}\n\n"
        f"Максимум изображений на класс в train: {_counts.max()}\n\n"
        f"Количество числовых признаков: {len(num_cols)}\n\n"
        f"Количество пропусков: {df.isna().sum().sum()}\n\n"
        f"Количество дубликатов: {df.duplicated().sum()}"
    )

    print(_summary)
    mo.md(_summary)
    return


if __name__ == "__main__":
    app.run()
