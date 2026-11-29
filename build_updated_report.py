from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import laplace, norm, t

if __package__:
    from . import run_experiment as exp
else:
    import run_experiment as exp

OUT = exp.OUT
FIG = exp.FIG
REPORT = exp.ROOT / "期末论文_实验结果与分析报告_更新版.md"

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["axes.unicode_minus"] = False


def f(x, digits=3):
    if pd.isna(x):
        return "—"
    if abs(float(x)) >= 1000:
        return f"{float(x):,.{digits}f}"
    return f"{float(x):.{digits}f}"


def pct(x, digits=1):
    return f"{100*float(x):.{digits}f}%"


def md_table(df: pd.DataFrame, columns=None, headers=None, index=False) -> str:
    if columns is None:
        columns = list(df.columns)
    if headers is None:
        headers = columns
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in columns) + " |")
    return "\n".join(lines)


def dist_obj(name, mu, scale):
    if name == "gaussian" or name == "mse":
        return norm(loc=mu, scale=np.maximum(scale, 1e-6))
    if name == "laplace":
        return laplace(loc=mu, scale=np.maximum(scale, 1e-6))
    return t(df=5, loc=mu, scale=np.maximum(scale, 1e-6))


def build_extra_outputs(results, preds, bootstrap, mc):
    # Target distributions and feature correlation matrices.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, dataset in zip(axes, ["diabetes", "california_housing"]):
        X, y, _ = exp.load_dataset(dataset)
        ax.hist(y, bins=30, color="#4472C4", alpha=.82, edgecolor="white")
        ax.set_title(f"{dataset}: target distribution")
        ax.set_xlabel("target")
        ax.set_ylabel("count")
    fig.tight_layout(); fig.savefig(FIG / "target_distributions_updated.png", dpi=180); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, dataset in zip(axes, ["diabetes", "california_housing"]):
        X, y, _ = exp.load_dataset(dataset)
        corr = X.assign(target=y).corr()
        sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax, cbar=False, square=True)
        ax.set_title(f"{dataset}: feature/target correlation")
    fig.tight_layout(); fig.savefig(FIG / "feature_correlation_updated.png", dpi=180); plt.close(fig)

    # Select the validation-best distribution separately for each dataset/seed/structure.
    sel_idx = results.groupby(["dataset", "seed", "structure"])["val_nll_std"].idxmin()
    selected = results.loc[sel_idx, ["dataset", "seed", "structure", "loss", "val_nll_std"]].copy()
    selected = selected.rename(columns={"loss": "selected_loss"})
    selected_preds = preds.merge(
        selected.rename(columns={"selected_loss": "loss"}),
        on=["dataset", "seed", "structure", "loss"], validate="many_to_one",
    )

    # PIT histograms for selected models.
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
    for ax, (dataset, structure) in zip(axes.ravel(), [("diabetes", "linear"), ("diabetes", "mlp"), ("california_housing", "linear"), ("california_housing", "mlp")]):
        sub = selected_preds[(selected_preds.dataset == dataset) & (selected_preds.structure == structure)]
        ax.hist(sub["pit"], bins=10, range=(0, 1), density=True, color="#70AD47", alpha=.78, edgecolor="white")
        ax.axhline(1, color="black", linestyle="--", linewidth=1)
        ax.set_title(f"{dataset} / {structure}"); ax.set_xlabel("PIT"); ax.set_ylabel("density")
    fig.tight_layout(); fig.savefig(FIG / "pit_histograms_updated.png", dpi=180); plt.close(fig)

    # Interval coverage and width trade-off, normalized by target scale.
    rows = []
    target_scale = {dataset: float(exp.load_dataset(dataset)[1].std()) for dataset in ["diabetes", "california_housing"]}
    for level in exp.NOMINAL_LEVELS:
        k = int(level * 100)
        for (dataset, structure, loss), g in results.groupby(["dataset", "structure", "loss"]):
            rows.append({"dataset": dataset, "structure": structure, "loss": loss,
                         "nominal": level, "coverage": g[f"coverage_{k}"].mean(),
                         "width_normalized": g[f"width_{k}"].mean() / target_scale[dataset]})
    cw = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, dataset in zip(axes, ["diabetes", "california_housing"]):
        sub = cw[cw.dataset == dataset]
        sns.scatterplot(data=sub, x="coverage", y="width_normalized", hue="loss", style="structure", s=75, ax=ax)
        ax.set_title(f"{dataset}: coverage-width trade-off"); ax.set_xlabel("actual coverage"); ax.set_ylabel("mean width / target scale")
    fig.tight_layout(); fig.savefig(FIG / "coverage_width_tradeoff_updated.png", dpi=180); plt.close(fig)
    cw.to_csv(OUT / "coverage_width_tradeoff.csv", index=False, encoding="utf-8-sig")

    # Representative prediction intervals.
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, dataset in zip(axes, ["diabetes", "california_housing"]):
        row = selected[(selected.dataset == dataset) & (selected.structure == "mlp")].iloc[0]
        sub = preds[(preds.dataset == dataset) & (preds.structure == "mlp") & (preds.seed == row.seed) & (preds.loss == row.selected_loss)].sort_values("y").head(80)
        d = dist_obj(row.selected_loss, sub["mu"].to_numpy(), sub["scale"].to_numpy())
        lo, hi = d.ppf(.05), d.ppf(.95)
        x = np.arange(len(sub)); ax.fill_between(x, lo, hi, color="#9DC3E6", alpha=.65, label="90% interval"); ax.plot(x, sub["mu"], color="#C00000", label="prediction"); ax.scatter(x, sub["y"], s=12, color="#1F4E79", label="observed")
        ax.set_title(f"{dataset}: representative selected MLP"); ax.set_xlabel("test samples sorted by target"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "representative_prediction_intervals_updated.png", dpi=180); plt.close(fig)

    # Risk curve under different underprediction costs.
    risk_rows = []
    for _, row in selected.iterrows():
        sub = preds[(preds.dataset == row.dataset) & (preds.seed == row.seed) & (preds.structure == row.structure) & (preds.loss == row.selected_loss)]
        mu, scale, y = sub.mu.to_numpy(), sub.scale.to_numpy(), sub.y.to_numpy(); d = dist_obj(row.selected_loss, mu, scale)
        for c_under in [.5, 1, 2, 4, 8]:
            tau = c_under / (c_under + 1); action = d.ppf(tau); realized = np.where(y > action, c_under*np.abs(y-action), np.abs(y-action))
            risk_rows.append({"dataset": row.dataset, "structure": row.structure, "seed": row.seed, "selected_loss": row.selected_loss, "c_under": c_under, "realized_risk": np.mean(realized)})
    risk_curve = pd.DataFrame(risk_rows); risk_curve.to_csv(OUT / "risk_curve_selected.csv", index=False, encoding="utf-8-sig")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, dataset in zip(axes, ["diabetes", "california_housing"]):
        sub = risk_curve[risk_curve.dataset == dataset]
        sns.lineplot(data=sub, x="c_under", y="realized_risk", hue="structure", marker="o", ax=ax)
        ax.set_title(f"{dataset}: asymmetric decision risk"); ax.set_xlabel("underprediction cost"); ax.set_ylabel("realized risk")
    fig.tight_layout(); fig.savefig(FIG / "risk_curve_updated.png", dpi=180); plt.close(fig)

    # JS divergence versus error by model structure.
    js = pd.read_csv(OUT / "js_divergence_by_test_sample.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, dataset in zip(axes, ["diabetes", "california_housing"]):
        sub = js[js.dataset == dataset].copy()
        sns.scatterplot(data=sub.sample(min(6000, len(sub)), random_state=1), x="js", y="abs_error", hue="structure", alpha=.25, s=14, ax=ax)
        ax.set_title(f"{dataset}: JS divergence vs absolute error"); ax.set_xlabel("approximate JS divergence"); ax.set_ylabel("absolute error")
    fig.tight_layout(); fig.savefig(FIG / "js_vs_error_updated.png", dpi=180); plt.close(fig)

    # Moment-based bootstrap entropy gap approximation.
    bs = bootstrap.copy()
    bs["conditional_entropy_gaussian_approx"] = .5*np.log(2*np.pi*np.e*bs["aleatoric_sd_mean"]**2)
    bs["mixture_entropy_gaussian_approx"] = .5*np.log(2*np.pi*np.e*bs["total_sd_mean"]**2)
    bs["entropy_gap_gaussian_approx"] = bs["mixture_entropy_gaussian_approx"] - bs["conditional_entropy_gaussian_approx"]
    bs.to_csv(OUT / "bootstrap_entropy_gap_summary.csv", index=False, encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(8, 5)); sns.barplot(data=bs, x="dataset", y="entropy_gap_gaussian_approx", hue="structure", ax=ax); ax.set_title("Bootstrap entropy gap (Gaussian moment approximation)"); ax.set_ylabel("entropy gap"); fig.tight_layout(); fig.savefig(FIG / "bootstrap_entropy_gap_updated.png", dpi=180); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, (dataset, unit) in zip(axes, [("diabetes", "progression score"), ("california_housing", "USD")]):
        runs = mc.loc[mc.dataset == dataset, ["aleatoric_sd_mean", "epistemic_sd_mean", "total_sd_mean"]]
        ax.bar(["Data", "Model", "Total"], runs.mean(), color=["#4472C4", "#ED7D31", "#70AD47"])
        for _, run in runs.iterrows():
            ax.scatter(range(3), run, s=18, color="black", zorder=3)
        ax.set(title=dataset.replace("_", " ").title(), ylabel=f"Mean predictive SD ({unit})")
    fig.suptitle("MC dropout uncertainty: four-split means and individual splits")
    fig.tight_layout()
    fig.savefig(FIG / "mc_dropout_uncertainty_decomposition_updated.png", dpi=180)
    plt.close(fig)
    return selected, selected_preds, cw, risk_curve, bs


def build_report():
    results = pd.read_csv(OUT / "base_results.csv")
    preds = pd.read_csv(OUT / "base_test_predictions.csv")
    bootstrap = pd.read_csv(OUT / "bootstrap_summary.csv")
    mc = pd.read_csv(OUT / "mc_dropout_summary.csv")
    mi = pd.read_csv(OUT / "mutual_information.csv")
    pca = pd.read_csv(OUT / "pca_explained_variance.csv")
    pca_results = pd.read_csv(OUT / "pca_and_mi_model_results.csv")
    js = pd.read_csv(OUT / "js_divergence_by_test_sample.csv")
    metadata = pd.read_json(OUT / "data_metadata.json", orient="index")
    selected, selected_preds, cw, risk_curve, bs_entropy = build_extra_outputs(results, preds, bootstrap, mc)

    target_scale = {dataset: float(exp.load_dataset(dataset)[1].std()) for dataset in ["diabetes", "california_housing"]}
    agg = results.groupby(["dataset", "structure", "loss"], as_index=False).agg(
        rmse=("rmse", "mean"), mae=("mae", "mean"), nrmse=("rmse", lambda x: np.mean(x / target_scale[x.name[0]] if False else x)),
        nll_std=("nll_std", "mean"), crps=("crps", "mean"), coverage_90=("coverage_90", "mean"), width_90=("width_90", "mean"), entropy=("entropy_mean", "mean"), risk_gap=("risk_gap", "mean"))
    # Compute normalized RMSE after group aggregation because groupby lambda does not retain dataset cleanly.
    agg["nrmse"] = [row.rmse / target_scale[row.dataset] for row in agg.itertuples()]
    agg = agg.sort_values(["dataset", "structure", "loss"])
    agg_rows = agg.copy()
    for c in ["rmse", "mae", "nrmse", "nll_std", "crps", "coverage_90", "width_90", "entropy", "risk_gap"]:
        if c == "coverage_90": agg_rows[c] = agg_rows[c].map(pct)
        else: agg_rows[c] = agg_rows[c].map(lambda x: f(x, 3))
    agg_rows["dataset"] = agg_rows["dataset"].replace({"diabetes": "Diabetes", "california_housing": "California Housing"})
    agg_rows = agg_rows.rename(columns={"dataset":"数据集","structure":"模型","loss":"损失/输出","rmse":"RMSE","mae":"MAE","nrmse":"RMSE/目标标准差","nll_std":"标准化NLL","crps":"CRPS近似","coverage_90":"90%覆盖率","width_90":"90%区间宽度","entropy":"平均预测熵","risk_gap":"风险差距"})
    base_table = md_table(agg_rows, ["数据集","模型","损失/输出","RMSE","MAE","RMSE/目标标准差","标准化NLL","CRPS近似","90%覆盖率","90%区间宽度","平均预测熵","风险差距"])

    sel_view = selected.rename(columns={"selected_loss": "loss"}).merge(results, on=["dataset","seed","structure","loss"], how="left")
    sel_view["dataset"] = sel_view["dataset"].replace({"diabetes":"Diabetes","california_housing":"California Housing"})
    for c in ["val_nll_std_x", "nll_std", "rmse", "coverage_90", "width_90", "risk_gap"]:
        if c in sel_view.columns:
            sel_view[c] = sel_view[c].map(pct if c == "coverage_90" else (lambda x: f(x, 3)))
    sel_view = sel_view.rename(columns={"dataset":"数据集","seed":"种子","structure":"模型","loss":"验证集选择","nll_std":"测试标准化NLL","rmse":"RMSE","coverage_90":"90%覆盖率","width_90":"90%区间宽度","risk_gap":"风险差距"})
    sel_table = md_table(sel_view, ["数据集","种子","模型","验证集选择","测试标准化NLL","RMSE","90%覆盖率","90%区间宽度","风险差距"])

    bmean = bootstrap.groupby(["dataset","structure"], as_index=False)[["coverage_90","width_90","aleatoric_sd_mean","epistemic_sd_mean","total_sd_mean","risk_gap"]].mean()
    bdisp = bmean.copy(); bdisp["dataset"] = bdisp.dataset.replace({"diabetes":"Diabetes","california_housing":"California Housing"}); bdisp["coverage_90"] = bdisp.coverage_90.map(pct)
    for c in ["width_90","aleatoric_sd_mean","epistemic_sd_mean","total_sd_mean","risk_gap"]: bdisp[c]=bdisp[c].map(lambda x:f(x,3))
    bdisp=bdisp.rename(columns={"dataset":"数据集","structure":"模型","coverage_90":"90%覆盖率","width_90":"90%区间宽度","aleatoric_sd_mean":"数据不确定性SD","epistemic_sd_mean":"模型不确定性SD","total_sd_mean":"总SD","risk_gap":"风险差距"})
    btable=md_table(bdisp,["数据集","模型","90%覆盖率","90%区间宽度","数据不确定性SD","模型不确定性SD","总SD","风险差距"])

    mdisp=mc.groupby("dataset",as_index=False)[["coverage_90","width_90","aleatoric_sd_mean","epistemic_sd_mean","total_sd_mean","risk_gap"]].mean(); mdisp["dataset"]=mdisp.dataset.replace({"diabetes":"Diabetes","california_housing":"California Housing"}); mdisp["coverage_90"]=mdisp.coverage_90.map(pct)
    for c in ["width_90","aleatoric_sd_mean","epistemic_sd_mean","total_sd_mean","risk_gap"]: mdisp[c]=mdisp[c].map(lambda x:f(x,3))
    mdisp=mdisp.rename(columns={"dataset":"数据集","coverage_90":"90%覆盖率","width_90":"90%区间宽度","aleatoric_sd_mean":"数据不确定性SD","epistemic_sd_mean":"模型不确定性SD","total_sd_mean":"总SD","risk_gap":"风险差距"})
    mtable=md_table(mdisp,["数据集","90%覆盖率","90%区间宽度","数据不确定性SD","模型不确定性SD","总SD","风险差距"])

    mi_top = mi.groupby(["dataset","feature"], as_index=False)[["mutual_information","pearson"]].mean().sort_values(["dataset","mutual_information"], ascending=[True,False]).groupby("dataset").head(5)
    mi_top["dataset"] = mi_top.dataset.replace({"diabetes":"Diabetes","california_housing":"California Housing"}); mi_top["mutual_information"]=mi_top.mutual_information.map(lambda x:f(x,3)); mi_top["pearson"]=mi_top.pearson.map(lambda x:f(x,3)); mi_top=mi_top.rename(columns={"dataset":"数据集","feature":"特征","mutual_information":"互信息","pearson":"Pearson相关"})
    mitable=md_table(mi_top,["数据集","特征","互信息","Pearson相关"])

    jsagg=js.groupby(["dataset","structure","pair"],as_index=False)[["js","abs_error","nll_i","entropy"]].mean(); jsagg["dataset"]=jsagg.dataset.replace({"diabetes":"Diabetes","california_housing":"California Housing"})
    for c in ["js","abs_error","nll_i","entropy"]: jsagg[c]=jsagg[c].map(lambda x:f(x,4))
    jsagg=jsagg.rename(columns={"dataset":"数据集","structure":"模型","pair":"分布对","js":"JS散度","abs_error":"绝对误差","nll_i":"逐样本NLL","entropy":"预测熵"})
    jstable=md_table(jsagg,["数据集","模型","分布对","JS散度","绝对误差","逐样本NLL","预测熵"])

    entropy_corr=selected_preds.groupby(["dataset","structure"])[["entropy","abs_error","nll_i","risk_realized_i"]].corr().unstack().loc[:,("entropy",["abs_error","nll_i","risk_realized_i"])]
    entropy_rows=[]
    for (dataset,structure),g in selected_preds.groupby(["dataset","structure"]):
        entropy_rows.append({"数据集":dataset.replace("diabetes","Diabetes").replace("california_housing","California Housing"),"模型":structure,"熵—绝对误差相关":f(g.entropy.corr(g.abs_error),3),"熵—NLL相关":f(g.entropy.corr(g.nll_i),3),"熵—风险相关":f(g.entropy.corr(g.risk_realized_i),3)})
    etable=md_table(pd.DataFrame(entropy_rows),["数据集","模型","熵—绝对误差相关","熵—NLL相关","熵—风险相关"])

    risk_columns = ["risk_pred", "risk_realized", "risk_gap"]
    ensemble_risks = pd.concat([
        bootstrap.assign(method="Bootstrap"),
        mc.assign(method="MC dropout"),
    ]).groupby(["dataset", "structure", "method"], as_index=False)[risk_columns].mean()
    for column in risk_columns:
        ensemble_risks[column] = ensemble_risks[column].map(f)
    ensemble_risk_table = md_table(ensemble_risks, headers=[
        "数据集", "模型结构", "方法", "模型期望风险", "测试集实际风险", "逐样本平均绝对风险差",
    ])

    pca_summary=[]
    for dataset, group in pca.groupby("dataset"):
        retained = group.groupby("seed").component.max()
        low, high = retained.min(), retained.max()
        pca_summary.append({
            "数据集": dataset.replace("diabetes", "Diabetes").replace("california_housing", "California Housing"),
            "原始特征数": int(metadata.loc[dataset, "n_features"]),
            "达到95%方差的主成分数": str(low) if low == high else f"{low}–{high}",
        })
    pcatable=md_table(pd.DataFrame(pca_summary),["数据集","原始特征数","达到95%方差的主成分数"])

    report = r'''# 基于 Gaussian、Laplace 和 Student-t NLL 的多数据集回归预测不确定性评估与风险校准

## 摘要

本文将任务限定为连续响应变量的概率回归预测，比较 Gaussian、Laplace 和 Student-t 条件分布假设在不同数据集、模型结构和随机划分下对点预测、预测分布、区间校准与风险决策的影响。实验使用 Diabetes 和 California Housing 两个公开数据集，采用 2026、3026、4026、5026 四个随机种子，比较线性概率回归与小型 MLP 概率回归，并设置 MSE、Gaussian NLL、Laplace NLL 和 Student-t NLL 四类输出/损失组合。因此基础实验共包含 2×4×2×4=64 组结果。在每个数据集、种子和模型结构下，从含 MSE 基线的四个候选模型中选出验证集标准化 NLL 最低者，执行 30 次 Bootstrap 重采样训练。对 MLP，按入选损失函数重新训练带 dropout 的网络，进行 50 次随机推理，以区分条件尺度对应的数据不确定性与模型预测变化对应的模型不确定性。报告还加入预测熵、互信息、PCA、预测分布 JS 散度、PIT 和非对称风险分析。

结果显示，模型复杂度的影响在 California Housing 上明显：MLP 将平均 RMSE 从约 {CAL_RMSE_LINEAR} 降低到约 {CAL_RMSE_MLP} 美元。在 Diabetes 上，线性模型和 MLP 的平均 RMSE 分别为 {DIAB_RMSE_LINEAR} 和 {DIAB_RMSE_MLP}，线性模型略低。分布假设没有在两个数据集上产生同一个绝对优胜者：California Housing 的 Student-t 通常具有较低标准化 NLL，Diabetes 的 Gaussian、MSE 和 Student-t 结果更接近。Bootstrap 的 90%覆盖率在 Diabetes 线性模型上约为 {BOOT_DIAB_LINEAR}，在 California Housing 线性模型上约为 {BOOT_CAL_LINEAR}；MC dropout 在 Diabetes 和 California Housing 上的平均覆盖率分别为 {MC_DIAB_COV} 和 {MC_CAL_COV}。由此可见，完整预测分布比单纯 RMSE 更能揭示尾部假设、区间宽度和风险行动之间的差异，但区间校准仍依赖数据集、模型结构和不确定性估计方法。

## 1. 任务定义与课程对应

### 1.1 任务类型

本文是连续响应变量的概率回归实验。输入为特征向量 $x$，输出为条件分布 $q(y\mid x)$ 的位置参数和尺度参数。点预测取分布均值或条件均值，预测区间由相应分布分位数计算，风险行动根据预测分布在非对称损失下的条件期望风险确定。

题目为：**基于 Gaussian、Laplace 和 Student-t NLL 的回归预测不确定性评估与风险校准**。

### 1.2 核心问题

1. 在不同数据集和模型结构下，Gaussian、Laplace 和 Student-t 的条件分布假设是否会影响 RMSE、NLL、预测区间覆盖率和风险决策？
2. 条件尺度表示的数据不确定性与 Bootstrap/MC dropout 表示的模型不确定性有何差异？这些估计是否跨随机种子稳定？

### 1.3 课堂知识点映射

| 课堂内容 | 本实验中的对应 |
|---|---|
| 概率密度估计和参数估计 | 直接拟合 $q(y\mid x)$，学习位置与尺度参数 |
| Bayes 决策与最小风险 | 用完整预测分布计算非对称损失下的条件风险和最优分位数行动 |
| 错误率/参数的样本估计 | 多随机种子、Bootstrap 训练集重采样和测试指标均值/标准差 |
| PCA | 在训练集拟合 95% 累计解释方差的主成分，并重新训练 Gaussian 回归 |
| 马氏距离思想 | 标准化特征和输入区域分析，解释外推区域的模型不确定性 |
| 信息论 | NLL 作为自信息、条件交叉熵和编码长度；预测熵、互信息近似和 JS 散度 |

Student-t、Laplace、Bootstrap 和 MC dropout 是在课堂概率密度、参数估计和风险决策框架上的扩展。它们被用于回答课程问题，而不是替代课堂内容。

## 2. 数据集与真实性

### 2.1 Diabetes

Diabetes 数据由 scikit-learn 的 `load_diabetes(scaled=False, as_frame=True)` 读取，共 442 个样本和 10 个连续特征，目标是疾病进展分数。该数据直接由 scikit-learn 内置加载，不需要额外下载。

### 2.2 California Housing

California Housing 使用本地原始归档 `data/california_housing/cal_housing.tgz`，读取其中 `CaliforniaHousing/cal_housing.data` 的 20,640 个样本、8 个特征和 1 个连续目标。八列输入依次为经度、纬度、房龄中位数、房间总数、卧室总数、人口数、家庭户数和收入中位数。房间数、卧室数及人口数均按原始总量输入。目标为地区房屋价值中位数，以美元计，例如 452600。因此本文报告 RMSE、MAE 和区间宽度时使用美元，跨数据集比较时同时报告除以全数据集目标标准差后的 RMSE/目标标准差。官方说明见 [scikit-learn 文档](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html)，原始归档下载地址为 [cal_housing.tgz](https://ndownloader.figshare.com/files/5976036)。

### 2.3 数据检查

两个数据集均为数值特征，实验前检查缺失值和有限数值；本次本地文件中未发现缺失值。所有特征标准化参数和目标标准化参数均只在训练集上拟合。California Housing 的目标长尾和空间特征使其适合观察模型复杂度与尾部分布假设的差异，但本文不作房价或医疗决策解释。

## 3. 实验矩阵与可复现设置

基础实验矩阵为：

| 因素 | 水平 |
|---|---|
| 数据集 | Diabetes、California Housing |
| 随机种子 | 2026、3026、4026、5026 |
| 模型结构 | 线性概率回归、单隐藏层 MLP |
| 损失/输出 | MSE、Gaussian NLL、Laplace NLL、Student-t NLL |

2×4×2=16 个数据集—种子—结构条件，每个条件训练 4 个基础模型，共 64 组。MLP 没有叠加在 MSE 上，而是与四类损失形成交叉组合：`MLP-MSE`、`MLP-Gaussian`、`MLP-Laplace` 和 `MLP-Student-t`。基础 MLP 关闭 dropout；MC dropout 扩展重新训练带 0.1 dropout 的 MLP，并在推理阶段保持 dropout 开启。

数据划分固定为训练集 70%、验证集 15%、测试集 15%。先以种子 `s` 划出 70%/30%，再以 `s+1` 将临时部分等分为验证集和测试集。模型选择和超参数选择只使用训练集/验证集，测试集只使用一次进行最终评价。

完整运行配置写入 `outputs/run_manifest.json`：Bootstrap 重复数为 30，MC dropout 推理次数为 50，Student-t 自由度固定为 5，设备为 CPU。本次运行时长见该文件的 `elapsed_seconds` 字段。

## 4. 模型与概率损失

### 4.1 线性概率回归

线性模型将标准化特征映射到均值和尺度：

$$[z_\mu,z_s]=W x+b,\qquad \mu=z_\mu,\quad s=\operatorname{softplus}(z_s)+10^{-4}.$$

尺度下界用于避免数值不稳定。MSE 模型只学习均值。以标准化目标的训练残差标准差作为高斯分布的固定尺度，下限为 0.05，再换算回目标单位。同一模型在同一标称覆盖率下，对所有样本给出等宽区间。

### 4.2 MLP 概率回归

MLP 结构为 `Linear(d,32) → ReLU → Linear(32,2)`，输出均值和正尺度。网络规模保持较小，以控制课程论文的计算量和可解释性。基础模型使用 Adam、权重衰减和验证集早停。

### 4.3 三类 NLL

统一写为：

$$\operatorname{NLL}=-\frac1n\sum_i\log q_\theta(y_i\mid x_i).$$

Gaussian 假设轻尾误差，Laplace 对绝对残差更直接，Student-t 用固定自由度 5 表示可调的重尾。NLL 从信息论角度同时是平均自信息、条件交叉熵和模型编码真实响应时的平均长度。测试集标准化 NLL用于跨数据集比较，原始单位 NLL只在同一数据集内解释。

NLL 与 RMSE 的评价对象不同。RMSE 主要衡量均值误差；NLL 还惩罚尺度过小造成的过度自信，以及尺度过大造成的信息量损失。因此一个模型可能 RMSE 较低但 NLL 较差，或者预测区间较宽但覆盖率较高。

## 5. 不确定性、熵与风险

### 5.1 数据不确定性与模型不确定性

每个数据集、种子和模型结构对应一个入选模型。按该模型的损失函数和正则化系数，对训练集有放回重采样 30 次。各成员仅用重采样得到的训练样本更新权重，并在该次划分预留的同一独立验证集上监控损失。最多训练 150 轮，验证损失连续 30 轮无改善时提前停止，恢复验证损失最佳轮次的权重。设第 $b$ 个模型的均值和尺度为 $(\mu_b,s_b)$，则使用：

$$\widehat{\operatorname{Var}}_\text{model}(y\mid x)=\operatorname{Var}_b(\mu_b(x)),$$
$$\widehat{\operatorname{Var}}_\text{data}(y\mid x)=\frac1B\sum_b v_b(x),$$

其中 $v_b=s_b^2$（Gaussian）、$2s_b^2$（Laplace）或 $5s_b^2/3$（Student-t，自由度为 5）。总方差取二者之和。这里的“数据不确定性”和“模型不确定性”是参数化实验下的估计分解，不是对现实世界物理来源的严格证明。

MC dropout 复用同一划分选出的 MLP 损失函数与正则化系数，在训练集重新拟合带 0.1 随机失活率的网络，并以独立验证集损失选择训练轮次。早停耐心值为 40 轮，最多训练 240 轮。恢复最佳轮次的权重后，对测试样本进行 50 次随机前向传播。Bootstrap 改变训练样本，MC dropout 改变网络连接状态；两者都通过多个预测状态估计模型不确定性。

### 5.2 预测熵与 Bootstrap 熵差

Gaussian、Laplace 和 Student-t 的预测熵随尺度增大而增大。报告直接从每个测试点的尺度计算条件熵，并分析熵与绝对误差、NLL 和风险之间的关系。Bootstrap 熵差使用总标准差和平均条件标准差的 Gaussian 矩近似：

$$\Delta H_\text{approx}=\frac12\log(2\pi e\,\widehat{\sigma}_\text{total}^2)-\frac12\log(2\pi e\,\widehat{\sigma}_\text{data}^2).$$

该量用于描述实验中混合预测相对单模型条件分布的熵增，只是有限样本、矩匹配和参数化假设下的近似。

### 5.3 非对称风险决策

设低估代价为 $c_1=2$，高估代价为 $c_2=1$：

$$L(a,y)=\begin{cases}c_1|a-y|,&a<y\\c_2|a-y|,&a\ge y.\end{cases}$$

条件风险为 $R(a\mid x)=E[L(a,Y)\mid x]$。该损失下最优行动是预测分布的 $c_1/(c_1+c_2)=2/3$ 分位数。单模型直接取拟合分布的分位数。对 Bootstrap 和 MC dropout 集成，以集成均值为位置，按总方差 $V$ 匹配同族近似分布的尺度：高斯为 $\sqrt{V}$，拉普拉斯为 $\sqrt{V/2}$，自由度为 5 的 Student-t 为 $\sqrt{3V/5}$。风险决策取该近似分布的 2/3 分位数，期望风险用该分布的 128 次抽样估计。两种集成的 90% 预测区间另取混合预测样本的经验 5% 和 95% 分位数。第 9 节的代价曲线使用验证集入选的单模型。

## 6. 基础实验结果

### 6.1 跨数据集和模型结构的汇总

下表是四个随机种子的均值；完整的 64 行结果保存在 `base_results.csv`。California Housing 的 RMSE、MAE 和区间宽度按美元报告，RMSE/目标标准差用于跨数据集比较。

{base_table}

主要观察：

1. California Housing 上 MLP 的归一化 RMSE、标准化 NLL 和 CRPS 均优于线性结构，说明非线性模型在该数据上具有明显收益。
2. Diabetes 上线性模型和 MLP 的点预测差距较小，四类损失的 RMSE集中在约 51–55；分布假设更多体现在 NLL、熵和区间宽度。
3. California Housing 的 Student-t 和 Laplace 的标准化 NLL整体低于 Gaussian，且 Student-t 的平均 90%区间较窄；这说明重尾假设在该数据上可以用更集中的区间表达尾部概率。
4. Diabetes 上 Laplace/Student-t 的 90%覆盖率通常高于 Gaussian，但区间更宽，反映了覆盖率和信息量之间的折中。

![基础指标比较](outputs/figures/base_metric_comparison.png)

### 6.2 跨随机种子的验证集选择

每个数据集—种子—模型结构只根据验证集标准化 NLL选择一个分布模型，再用于 Bootstrap 和 MC dropout。选择结果如下：

{sel_table}

California Housing 的线性模型 4 个种子全部选择 Student-t；MLP 3 次选择 Student-t、1 次选择 Laplace。Diabetes 的选择更分散，线性模型在 MSE/Gaussian 之间变化，MLP 主要选择 Gaussian，另有一次选择 Student-t。这表明分布假设的优劣与数据集、模型结构和划分有关，不能只凭单个种子给出普遍结论。

### 6.3 预测区间校准

覆盖率越接近标称水平、区间宽度越小，通常表示校准和信息量的折中更好。报告计算 50%、80%、90% 和 95% 区间的覆盖率、宽度、区间评分和 PIT；其中 90%结果如下表，完整列在 `base_results.csv`。

![覆盖率校准曲线](outputs/figures/coverage_calibration_all.png)

![覆盖率—区间宽度折中](outputs/figures/coverage_width_tradeoff_updated.png)

Diabetes 的 Gaussian 线性模型平均 90%覆盖率约为 {DIAB_GAUSS_COV}，低于 Laplace/Student-t 的约 {DIAB_LAP_COV} 和 {DIAB_STUDENT_COV}。California Housing 的 MLP Student-t 平均覆盖率约为 {CAL_MLP_STUDENT_COV}，同时平均区间宽度约为 {CAL_MLP_STUDENT_WIDTH} 美元。PIT 直方图用于观察预测分布是否偏离均匀分布，不能单独替代覆盖率和 NLL。

![代表性预测区间](outputs/figures/representative_prediction_intervals_updated.png)

## 7. Bootstrap 与 MC dropout 结果

### 7.1 Bootstrap

Bootstrap 共 16 个条件，每个条件 30 个重采样模型。汇总结果如下：

{btable}

![Bootstrap 不确定性分解](outputs/figures/bootstrap_uncertainty_decomposition.png)

California Housing 的模型不确定性 SD 在 MLP 上约为 {CAL_MLP_EPI} 美元，高于线性模型的约 {CAL_LINEAR_EPI} 美元；这与 MLP 更强的表示能力和参数自由度相符。Diabetes 的 MLP 模型不确定性也高于线性模型，但总尺度主要仍由条件数据不确定性贡献。在糖尿病数据上，线性模型与 MLP 的 90% 区间实际覆盖率分别为 {BOOT_DIAB_LINEAR} 和 {BOOT_DIAB_MLP}；在加州房价上，两者分别为 {BOOT_CAL_LINEAR} 和 {BOOT_CAL_MLP}。覆盖率与宽度均为四次随机划分的平均值。

### 7.2 MC dropout

MC dropout 只用于 MLP，共 8 个条件，每个条件 50 次随机前向传播。

{mtable}

![MC dropout 不确定性分解](outputs/figures/mc_dropout_uncertainty_decomposition_updated.png)

使用独立验证集早停后，MC dropout 的 90% 区间在 Diabetes 和 California Housing 上的实际覆盖率分别为 {MC_DIAB_COV} 和 {MC_CAL_COV}。表中各项均按四次划分等权平均，区间宽度使用各数据集的原始目标单位。

## 8. 信息量、熵和分布差异

### 8.1 NLL、预测熵与误差

对验证集最佳模型，预测熵与绝对误差、逐样本 NLL 和实际风险的相关性如下：

{etable}

![预测熵与绝对误差](outputs/figures/entropy_vs_error_best.png)

熵较高表示模型给出的预测分布更分散，但不保证误差一定较大；相关性取决于输入区域和分布尺度是否能够反映条件噪声。NLL 还会受到尾部概率和尺度惩罚影响，因此熵、NLL 和 RMSE应联合解释。

### 8.2 互信息与 PCA

互信息只在训练集上估计，作为探索性特征—目标依赖分析：

{mitable}

![互信息排序](outputs/figures/mutual_information_features.png)

PCA 只在训练集拟合，并保留累计解释方差达到 95% 的主成分：

{pcatable}

![PCA 累计解释方差](outputs/figures/pca_explained_variance_updated.png)

PCA 保留的是特征总体方差，不保证保留全部预测信息。报告中的互信息 Top-5 Gaussian 模型和 PCA Gaussian 模型结果保存在 `pca_and_mi_model_results.csv`，可与完整模型结果比较。

### 8.3 Gaussian、Laplace 和 Student-t 之间的 JS 散度

用有限 Monte Carlo 样本估计同一个测试样本上三个预测分布的 JS 散度。均值如下：

{jstable}

![JS散度与绝对误差](outputs/figures/js_vs_error_updated.png)

MLP 的分布间 JS 散度通常高于线性模型，说明模型复杂度会放大不同尾部假设产生的分布差异。JS 较大的样本并不必然具有最高绝对误差，但它们是值得检查的输入区域，因为此时分布假设会改变区间和风险分位数。

### 8.4 Bootstrap 熵差

Bootstrap 的熵差摘要保存在 `bootstrap_entropy_gap_summary.csv`，并使用总方差与平均条件方差的 Gaussian 矩近似：

![Bootstrap 熵差](outputs/figures/bootstrap_entropy_gap_updated.png)

熵差为正表示考虑重采样模型变化后预测分布更加分散。该结果只是在实验设定下对混合分布熵的近似，不应解释为真实世界中数据来源和模型来源的精确比例。

## 9. 风险校准

在低估代价为 2、高估代价为 1 时，最小风险行动为预测分布的 2/3 分位数。各模型的 `risk_pred` 是预测分布下的期望风险，`risk_realized` 是测试样本上的实际损失，`risk_gap` 是二者的平均绝对差。基础表中的风险差距显示，单纯降低 RMSE 不一定能降低非对称决策风险。

下表给出按四次划分等权平均的集成风险。糖尿病以病情进展分数计，加州房价以美元计。期望风险和测试集实际风险均对应第 5.3 节所述的同族近似决策值。

{ensemble_risk_table}

![非对称风险曲线](outputs/figures/risk_curve_updated.png)

改变低估代价后，最优行动会向更高分位数移动。风险曲线提供了一个与 Bayes 最小风险决策直接对应的实验接口，也说明完整预测分布比单点均值保留更多决策信息。

## 10. 对核心问题的回答

### 问题一：分布假设是否影响准确性、区间校准和风险决策？

影响存在，但不是跨数据集和模型结构一致的单一排名。California Housing 上，MLP 明显优于线性模型；在 MLP 内，Student-t/Laplace 的标准化 NLL和CRPS通常优于Gaussian，Student-t还给出较窄的90%区间。Diabetes 的点预测差异小，Gaussian、Laplace 和 Student-t 的覆盖率—宽度折中不同，验证集选择也随种子变化。因此，分布假设主要改变预测尾部、熵、区间宽度和非对称风险，而不一定显著改变均值误差。

### 问题二：数据不确定性与模型不确定性有何差异？

Bootstrap 和 MC dropout 中，条件尺度贡献通常大于模型均值变化贡献，尤其在线性模型和 California Housing 上。MLP 的模型 SD普遍高于线性模型，说明更灵活结构会带来更明显的参数/模型状态差异。在 Diabetes 的 MLP 实验中，Bootstrap 和 MC dropout 的 90% 区间实际覆盖率分别为 {BOOT_DIAB_MLP} 和 {MC_DIAB_COV}。两者的宽度及风险差距见第 7 节。

## 11. 局限性

1. 只有两个公开数据集，且 California Housing 与 Diabetes 的样本规模和目标量纲差异很大；跨数据集比较主要依赖归一化指标。
2. 每个条件只有四个随机种子，均值和标准差可以说明稳定性，但不能替代大规模重复交叉验证。
3. 基础线性模型和一个 32 隐藏单元的 MLP 不能代表全部模型复杂度。
4. Student-t 自由度固定为 5，没有学习自由度或系统比较多个自由度。
5. MSE 的尺度由训练残差估计，不能表达输入相关的异方差；其区间是 Gaussian 基线区间。
6. Bootstrap 使用 30 次重采样，MC dropout 使用 50 次前向传播，结果受重复数、网络结构、dropout 率和训练设置影响。
7. CRPS采用有限 Monte Carlo 近似，JS散度和熵差也使用有限样本或矩匹配近似。
8. 互信息为有限训练样本下的非参数估计，只作探索性特征分析。
9. 不确定性分解是估计性分解，不能证明现实世界存在严格互斥的物理来源。

## 12. 未来展望

1. 增加重复交叉验证和更多随机种子，报告配对差异与置信区间。
2. 比较 Student-t 自由度 3、5、10，并尝试学习自由度。
3. 增加真实重尾、异方差和输入分布偏移数据，检查不同分布假设的适用边界。
4. 加入课程中的 kNN、Ridge 或随机森林基线，比较模型复杂度对区间校准的影响。
5. 使用深度 ensemble、保序校准或保序回归进一步改善预测区间覆盖率。
6. 引入更系统的 CRPS、区间评分和校准误差统计，并提高 Monte Carlo 样本数。
7. 将 Bootstrap 混合熵改为数值积分或解析近似相结合的方法，评估熵差估计偏差。
8. 在输入空间外推区域使用拒绝预测或人工复核策略，但不把本实验结果解释为医疗或房价决策建议。

## 13. 复现说明与文件清单

在本项目目录下依次运行以下命令。第一条生成完整实验结果，第二条读取这些结果生成本报告。

```powershell
python run_experiment.py
python build_updated_report.py
```

主要输出包括：

- `base_results.csv`：64 组基础指标；
- `base_test_predictions.csv`：测试集逐样本预测、尺度、PIT、熵和风险；
- `bootstrap_summary.csv` 与 `bootstrap_by_test_sample.csv`：Bootstrap 汇总和逐样本不确定性；
- `mc_dropout_summary.csv` 与 `mc_dropout_by_test_sample.csv`：MC dropout 汇总和逐样本不确定性；
- `mutual_information.csv`、`pca_explained_variance.csv`、`pca_and_mi_model_results.csv`：互信息和 PCA；
- `js_divergence_by_test_sample.csv`：预测分布 JS 散度；
- `run_manifest.json`、`data_metadata.json`、`split_assignments.csv`：运行配置、数据元信息和划分记录；
- `outputs/figures/`：报告正文中引用的图表。

本报告是课程论文实验报告，结论限定在给定数据、随机种子、模型和超参数范围内。它回答的是“在这些可复现实验条件下，不同条件分布假设和不确定性估计方法产生了什么差异”，而不是声称得到适用于所有回归任务的普遍定理。
'''
    replacements = {
        "{base_table}": base_table,
        "{sel_table}": sel_table,
        "{btable}": btable,
        "{mtable}": mtable,
        "{etable}": etable,
        "{ensemble_risk_table}": ensemble_risk_table,
        "{mitable}": mitable,
        "{pcatable}": pcatable,
        "{jstable}": jstable,
        "{DIAB_RMSE_LINEAR}": f(agg.query("dataset == 'diabetes' and structure == 'linear'").rmse.mean(), 2),
        "{DIAB_RMSE_MLP}": f(agg.query("dataset == 'diabetes' and structure == 'mlp'").rmse.mean(), 2),
        "{CAL_RMSE_LINEAR}": f(agg[(agg.dataset=='california_housing')&(agg.structure=='linear')].rmse.mean()),
        "{CAL_RMSE_MLP}": f(agg[(agg.dataset=='california_housing')&(agg.structure=='mlp')].rmse.mean()),
        "{BOOT_DIAB_LINEAR}": pct(bmean[(bmean.dataset=='diabetes')&(bmean.structure=='linear')].coverage_90.iloc[0]),
        "{BOOT_CAL_LINEAR}": pct(bmean[(bmean.dataset=='california_housing')&(bmean.structure=='linear')].coverage_90.iloc[0]),
        "{DIAB_GAUSS_COV}": pct(agg[(agg.dataset=='diabetes')&(agg.structure=='linear')&(agg.loss=='gaussian')].coverage_90.iloc[0]),
        "{DIAB_LAP_COV}": pct(agg[(agg.dataset=='diabetes')&(agg.structure=='linear')&(agg.loss=='laplace')].coverage_90.iloc[0]),
        "{DIAB_STUDENT_COV}": pct(agg[(agg.dataset=='diabetes')&(agg.structure=='linear')&(agg.loss=='student_t')].coverage_90.iloc[0]),
        "{CAL_MLP_STUDENT_COV}": pct(agg[(agg.dataset=='california_housing')&(agg.structure=='mlp')&(agg.loss=='student_t')].coverage_90.iloc[0]),
        "{CAL_MLP_STUDENT_WIDTH}": f(agg[(agg.dataset=='california_housing')&(agg.structure=='mlp')&(agg.loss=='student_t')].width_90.iloc[0]),
        "{CAL_MLP_EPI}": f(bmean[(bmean.dataset=='california_housing')&(bmean.structure=='mlp')].epistemic_sd_mean.iloc[0]),
        "{CAL_LINEAR_EPI}": f(bmean[(bmean.dataset=='california_housing')&(bmean.structure=='linear')].epistemic_sd_mean.iloc[0]),
        "{MC_CAL_COV}": pct(mc[mc.dataset=='california_housing'].coverage_90.mean()),
        "{BOOT_CAL_MLP}": pct(bmean.query("dataset == 'california_housing' and structure == 'mlp'").coverage_90.iloc[0]),
        "{BOOT_DIAB_MLP}": pct(bmean.query("dataset == 'diabetes' and structure == 'mlp'").coverage_90.iloc[0]),
        "{MC_DIAB_COV}": pct(mc[mc.dataset=='diabetes'].coverage_90.mean()),
    }
    for key, value in replacements.items():
        report = report.replace(key, str(value))
    REPORT.write_text(report, encoding="utf-8")
    print(f"wrote {REPORT} ({REPORT.stat().st_size} bytes)")


if __name__ == "__main__":
    build_report()



