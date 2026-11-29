from __future__ import annotations

import json
import math
import os
import random
import tarfile
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from scipy.stats import laplace as scipy_laplace
from scipy.stats import norm as scipy_norm
from scipy.stats import t as scipy_t
from sklearn.decomposition import PCA
from sklearn.datasets import load_diabetes
from sklearn.feature_selection import mutual_info_regression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
FIG = OUT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

SEEDS = [2026, 3026, 4026, 5026]
DATASETS = ["diabetes", "california_housing"]
STRUCTURES = ["linear", "mlp"]
LOSSES = ["mse", "gaussian", "laplace", "student_t"]
ALPHAS = [1e-4, 1e-3, 1e-2]
DF_STUDENT = 5.0
NOMINAL_LEVELS = [0.50, 0.80, 0.90, 0.95]
N_BOOTSTRAP = 30
N_MC_DROPOUT = 50
N_MC_METRIC = 128
N_JS_SAMPLES = 96
DEVICE = torch.device("cpu")

torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
sns.set_theme(style="whitegrid", context="notebook")


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass


def load_california_local() -> Tuple[pd.DataFrame, pd.Series]:
    archive = ROOT / "data" / "california_housing" / "cal_housing.tgz"
    if not archive.exists():
        raise FileNotFoundError(f"California Housing archive not found: {archive}")
    with tarfile.open(archive, "r:gz") as tar:
        member = tar.getmember("CaliforniaHousing/cal_housing.data")
        fh = tar.extractfile(member)
        if fh is None:
            raise RuntimeError("Unable to read cal_housing.data from archive")
        arr = np.loadtxt(fh, delimiter=",")
        with tar.extractfile("CaliforniaHousing/cal_housing.domain") as schema:
            columns = [line.decode("ascii").split(":", 1)[0].strip() for line in schema if line.strip()]
    frame = pd.DataFrame(arr, columns=columns)
    target = frame.pop("medianHouseValue")
    return frame, target


def load_dataset(name: str) -> Tuple[pd.DataFrame, pd.Series, Dict[str, object]]:
    if name == "diabetes":
        d = load_diabetes(scaled=False, as_frame=True)
        X, y = d.data.copy(), d.target.copy()
        meta = {"source": "scikit-learn load_diabetes(scaled=False, as_frame=True)", "n_samples": int(len(y)), "n_features": int(X.shape[1]), "target_unit": "disease progression score"}
    elif name == "california_housing":
        X, y = load_california_local()
        meta = {"source": "local CaliforniaHousing/cal_housing.data archive", "n_samples": int(len(y)), "n_features": int(X.shape[1]), "target_unit": "US dollars, raw archive target; divide by 100000 to match sklearn fetch target"}
    else:
        raise ValueError(name)
    meta["feature_names"] = list(X.columns)
    return X.astype(float), y.astype(float), meta


class LinearProb(torch.nn.Module):
    def __init__(self, d: int):
        super().__init__(); self.linear = torch.nn.Linear(d, 2)

    def forward(self, x: torch.Tensor):
        out = self.linear(x); return out[:, 0], torch.nn.functional.softplus(out[:, 1]) + 1e-4


class MLPProb(torch.nn.Module):
    def __init__(self, d: int, dropout_p: float = 0.0):
        super().__init__(); self.net = torch.nn.Sequential(torch.nn.Linear(d, 32), torch.nn.ReLU(), torch.nn.Dropout(dropout_p), torch.nn.Linear(32, 2))

    def forward(self, x: torch.Tensor):
        out = self.net(x); return out[:, 0], torch.nn.functional.softplus(out[:, 1]) + 1e-4


class LinearMean(torch.nn.Module):
    def __init__(self, d: int):
        super().__init__(); self.linear = torch.nn.Linear(d, 1)

    def forward(self, x: torch.Tensor):
        return self.linear(x).squeeze(-1)


class MLPMean(torch.nn.Module):
    def __init__(self, d: int, dropout_p: float = 0.0):
        super().__init__(); self.net = torch.nn.Sequential(torch.nn.Linear(d, 32), torch.nn.ReLU(), torch.nn.Dropout(dropout_p), torch.nn.Linear(32, 1))

    def forward(self, x: torch.Tensor):
        return self.net(x).squeeze(-1)


def create_model(structure: str, loss_name: str, d: int, dropout_p: float = 0.0):
    if loss_name == "mse":
        return (MLPMean(d, dropout_p) if structure == "mlp" else LinearMean(d)).to(DEVICE)
    return (MLPProb(d, dropout_p) if structure == "mlp" else LinearProb(d)).to(DEVICE)


def distribution_torch(name: str, mu: torch.Tensor, scale: torch.Tensor):
    if name == "gaussian": return torch.distributions.Normal(mu, scale)
    if name == "laplace": return torch.distributions.Laplace(mu, scale)
    if name == "student_t": return torch.distributions.StudentT(torch.tensor(DF_STUDENT), loc=mu, scale=scale)
    raise ValueError(name)


def train_one(structure: str, loss_name: str, Xtr: np.ndarray, ytr: np.ndarray, Xval: np.ndarray, yval: np.ndarray, alpha: float, seed: int, dropout_p: float = 0.0, epochs: int = 350, patience: int = 55):
    seed_all(seed)
    model = create_model(structure, loss_name, Xtr.shape[1], dropout_p=dropout_p)
    opt = torch.optim.Adam(model.parameters(), lr=(0.025 if structure == "linear" else 0.012), weight_decay=alpha)
    xtr, ytr_t = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.float32)
    xval, yval_t = torch.tensor(Xval, dtype=torch.float32), torch.tensor(yval, dtype=torch.float32)
    best_state, best_val, wait = None, float("inf"), 0
    for _ in range(epochs):
        model.train(); opt.zero_grad()
        if loss_name == "mse":
            loss = torch.mean((model(xtr) - ytr_t) ** 2)
        else:
            mu, scale = model(xtr); loss = -distribution_torch(loss_name, mu, scale).log_prob(ytr_t).mean()
        (loss + alpha * sum(torch.sum(p * p) for p in model.parameters())).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0); opt.step()
        model.eval()
        with torch.no_grad():
            if loss_name == "mse":
                val_obj = float(torch.mean((model(xval) - yval_t) ** 2))
            else:
                mu_v, scale_v = model(xval); val_obj = float(-distribution_torch(loss_name, mu_v, scale_v).log_prob(yval_t).mean())
        if np.isfinite(val_obj) and val_obj < best_val - 1e-7:
            best_val, best_state, wait = val_obj, {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= patience: break
    if best_state is not None: model.load_state_dict(best_state)
    return model, float(best_val)


def predict_standardized(model, structure: str, loss_name: str, X: np.ndarray, mse_scale: float | None = None, stochastic: bool = False):
    model.train() if stochastic else model.eval()
    with torch.no_grad():
        xt = torch.tensor(X, dtype=torch.float32)
        if loss_name == "mse":
            mu = model(xt).cpu().numpy(); scale = np.full_like(mu, float(mse_scale if mse_scale is not None else 1.0))
        else:
            mu_t, scale_t = model(xt); mu, scale = mu_t.cpu().numpy(), scale_t.cpu().numpy()
    return mu, np.maximum(scale, 1e-5)


def scipy_dist(name: str, mu: np.ndarray, scale: np.ndarray):
    scale = np.maximum(scale, 1e-6)
    if name == "gaussian" or name == "mse": return scipy_norm(loc=mu, scale=scale)
    if name == "laplace": return scipy_laplace(loc=mu, scale=scale)
    if name == "student_t": return scipy_t(df=DF_STUDENT, loc=mu, scale=scale)
    raise ValueError(name)


def inverse_params(mu_z, scale_z, y_mean: float, y_std: float):
    return mu_z * y_std + y_mean, np.maximum(scale_z * y_std, 1e-7)


def variance_factor(name: str) -> float:
    if name == "laplace": return 2.0
    if name == "student_t": return DF_STUDENT / (DF_STUDENT - 2.0)
    return 1.0


def entropy_values(name: str, scale: np.ndarray) -> np.ndarray:
    s = np.maximum(scale, 1e-8)
    if name == "gaussian" or name == "mse": return 0.5 * np.log(2 * np.pi * np.e * s ** 2)
    if name == "laplace": return np.log(2 * np.e * s)
    return scipy_t.entropy(DF_STUDENT, scale=s)


def sample_distribution(name: str, mu: np.ndarray, scale: np.ndarray, n_samples: int, rng: np.random.Generator):
    if name == "gaussian" or name == "mse": return rng.normal(mu[None, :], scale[None, :], size=(n_samples, len(mu)))
    if name == "laplace": return rng.laplace(mu[None, :], scale[None, :], size=(n_samples, len(mu)))
    return mu[None, :] + scale[None, :] * rng.standard_t(DF_STUDENT, size=(n_samples, len(mu)))


def crps_mc(name: str, mu: np.ndarray, scale: np.ndarray, y: np.ndarray, rng: np.random.Generator, n_samples: int = 128) -> np.ndarray:
    s1, s2 = sample_distribution(name, mu, scale, n_samples, rng), sample_distribution(name, mu, scale, n_samples, rng)
    return np.mean(np.abs(s1 - y[None, :]), axis=0) - .5 * np.mean(np.abs(s1 - s2), axis=0)


def risk_metrics(name: str, mu: np.ndarray, scale: np.ndarray, y: np.ndarray, rng: np.random.Generator, c_under: float = 2.0, c_over: float = 1.0):
    tau = c_under / (c_under + c_over); action = scipy_dist(name, mu, scale).ppf(tau)
    samples = sample_distribution(name, mu, scale, 128, rng)
    loss = np.where(samples > action[None, :], c_under * np.abs(samples - action[None, :]), c_over * np.abs(samples - action[None, :]))
    predicted_risk = np.mean(loss, axis=0); realized_loss = np.where(y > action, c_under * np.abs(y - action), c_over * np.abs(y - action))
    return action, predicted_risk, realized_loss


def evaluate(dataset: str, seed: int, structure: str, loss_name: str, model, X: np.ndarray, y: np.ndarray, y_z: np.ndarray, y_mean: float, y_std: float, mse_scale: float | None, split: str, sample_ids: np.ndarray, rng: np.random.Generator):
    mu_z, scale_z = predict_standardized(model, structure, loss_name, X, mse_scale=mse_scale)
    family = "gaussian" if loss_name == "mse" else loss_name; mu, scale = inverse_params(mu_z, scale_z, y_mean, y_std)
    dist, dist_z = scipy_dist(family, mu, scale), scipy_dist(family, mu_z, scale_z)
    logp, logp_z = dist.logpdf(y), dist_z.logpdf(y_z)
    crps = crps_mc(family, mu, scale, y, rng); _, predicted_risk, realized_loss = risk_metrics(family, mu, scale, y, rng)
    row = {"dataset": dataset, "seed": seed, "structure": structure, "loss": loss_name, "split": split, "n": len(y), "rmse": float(np.sqrt(mean_squared_error(y, mu))), "mae": float(mean_absolute_error(y, mu)), "r2": float(r2_score(y, mu)), "nll": float(-np.mean(logp)), "nll_std": float(-np.mean(logp_z)), "crps": float(np.mean(crps)), "entropy_mean": float(np.mean(entropy_values(family, scale))), "risk_pred": float(np.mean(predicted_risk)), "risk_realized": float(np.mean(realized_loss)), "risk_gap": float(np.mean(np.abs(predicted_risk - realized_loss)))}
    for level in NOMINAL_LEVELS:
        lo, hi = dist.ppf((1 - level) / 2), dist.ppf(1 - (1 - level) / 2); key = int(round(level * 100))
        row[f"coverage_{key}"] = float(np.mean((y >= lo) & (y <= hi))); row[f"width_{key}"] = float(np.mean(hi - lo))
        row[f"interval_score_{key}"] = float(np.mean((hi - lo) + 2/(1-level)*(lo-y)*(y<lo) + 2/(1-level)*(y-hi)*(y>hi)))
    pit = dist.cdf(y)
    row["pit_mean"] = float(np.mean(pit))
    pred_frame = pd.DataFrame({"dataset": dataset, "seed": seed, "structure": structure, "loss": loss_name, "split": split, "sample_id": sample_ids, "y": y, "mu": mu, "scale": scale, "abs_error": np.abs(y-mu), "nll_i": -logp, "pit": pit, "entropy": entropy_values(family, scale), "risk_pred_i": predicted_risk, "risk_realized_i": realized_loss})
    return row, pred_frame, (mu_z, scale_z, mu, scale)


def fit_best_model(structure, loss_name, Xtr, ytr, Xval, yval, seed, alpha=None, dropout_p=0.0, epochs=300, patience=45):
    best = None
    for a in (ALPHAS if alpha is None else [alpha]):
        model, val_obj = train_one(structure, loss_name, Xtr, ytr, Xval, yval, a, seed, dropout_p=dropout_p, epochs=epochs, patience=patience)
        with torch.no_grad():
            if loss_name == "mse":
                val_mu = model(torch.tensor(Xval, dtype=torch.float32)).numpy(); train_mu = model(torch.tensor(Xtr, dtype=torch.float32)).numpy(); val_scale = max(float(np.std(ytr-train_mu)), .05)
                val_nll = float(-np.mean(scipy_norm.logpdf(yval, loc=val_mu, scale=val_scale)))
            else:
                mu_v, s_v = model(torch.tensor(Xval, dtype=torch.float32)); val_nll = float(-np.mean(scipy_dist(loss_name, mu_v.numpy(), s_v.numpy()).logpdf(yval)))
        if best is None or val_nll < best["score"]: best = {"model": model, "alpha": a, "val_obj": val_obj, "score": val_nll}
    return best


def bootstrap_condition(dataset, seed, structure, loss_name, info, Xtr, ytr, Xval, yval, Xte, yte, y_mean, y_std, sample_ids, rng):
    n = len(Xtr); mu_list, scale_list = [], []
    for b in range(30):
        brng = np.random.default_rng(seed*100000 + b + (0 if structure == "linear" else 50000)); idx = brng.integers(0, n, size=n)
        model, _ = train_one(
            structure, loss_name, Xtr[idx], ytr[idx], Xval, yval,
            info["alpha"], seed+b+17, epochs=150, patience=30,
        )
        if loss_name == "mse":
            train_mu = model(torch.tensor(Xtr[idx], dtype=torch.float32)).detach().numpy(); sc = max(float(np.std(ytr[idx]-train_mu)), .05); mu_z, scale_z = predict_standardized(model, structure, loss_name, Xte, mse_scale=sc)
        else: mu_z, scale_z = predict_standardized(model, structure, loss_name, Xte)
        mu_list.append(mu_z*y_std+y_mean); scale_list.append(scale_z*y_std)
    mus, scales = np.asarray(mu_list), np.asarray(scale_list); family = "gaussian" if loss_name == "mse" else loss_name
    ep_var, al_var = np.var(mus, axis=0, ddof=1), np.mean(scales**2, axis=0)*variance_factor(family); total_var = ep_var+al_var
    draws = np.concatenate([sample_distribution(family, mus[b], scales[b], 8, rng) for b in range(30)], axis=0); qlo, qhi = np.quantile(draws, [.05,.95], axis=0); pred_mean = np.mean(mus, axis=0)
    risk_scale = np.sqrt(np.maximum(total_var, 0) / variance_factor(family))
    _, pred_risk, real_loss = risk_metrics(family, pred_mean, risk_scale, yte, rng)
    sample = pd.DataFrame({"dataset":dataset,"seed":seed,"structure":structure,"selected_loss":loss_name,"sample_id":sample_ids,"y":yte,"pred_mean":pred_mean,"aleatoric_sd":np.sqrt(np.maximum(al_var,0)),"epistemic_sd":np.sqrt(np.maximum(ep_var,0)),"total_sd":np.sqrt(np.maximum(total_var,0)),"interval_lo_90":qlo,"interval_hi_90":qhi,"risk_pred_i":pred_risk,"risk_realized_i":real_loss})
    summary = {"dataset":dataset,"seed":seed,"structure":structure,"selected_loss":loss_name,"n_bootstrap":30,"coverage_90":float(np.mean((yte>=qlo)&(yte<=qhi))),"width_90":float(np.mean(qhi-qlo)),"aleatoric_sd_mean":float(np.mean(np.sqrt(np.maximum(al_var,0)))),"epistemic_sd_mean":float(np.mean(np.sqrt(np.maximum(ep_var,0)))),"total_sd_mean":float(np.mean(np.sqrt(np.maximum(total_var,0)))),"risk_pred":float(np.mean(pred_risk)),"risk_realized":float(np.mean(real_loss)),"risk_gap":float(np.mean(np.abs(pred_risk-real_loss)))}
    return summary, sample


def mc_dropout_condition(dataset, seed, loss_name, best_alpha, Xtr, ytr, Xval, yval, Xte, yte, sample_ids, y_mean, y_std, rng):
    info = fit_best_model("mlp", loss_name, Xtr, ytr, Xval, yval, seed+7000, alpha=best_alpha, dropout_p=.1, epochs=240, patience=40)
    model=info["model"]; mus=[]; scales=[]
    for _ in range(50):
        if loss_name == "mse":
            train_mu=model(torch.tensor(Xtr,dtype=torch.float32)).detach().numpy(); sc=max(float(np.std(ytr-train_mu)),.05); mu_z,scale_z=predict_standardized(model,"mlp",loss_name,Xte,mse_scale=sc,stochastic=True)
        else: mu_z,scale_z=predict_standardized(model,"mlp",loss_name,Xte,stochastic=True)
        mus.append(mu_z*y_std+y_mean); scales.append(scale_z*y_std)
    mus,scales=np.asarray(mus),np.asarray(scales); family="gaussian" if loss_name=="mse" else loss_name; ep_var=np.var(mus,axis=0,ddof=1); al_var=np.mean(scales**2,axis=0)*variance_factor(family); total_var=ep_var+al_var
    draws=np.concatenate([sample_distribution(family,mus[k],scales[k],4,rng) for k in range(50)],axis=0); qlo,qhi=np.quantile(draws,[.05,.95],axis=0); pred_mean=np.mean(mus,axis=0)
    risk_scale = np.sqrt(np.maximum(total_var, 0) / variance_factor(family))
    _, pred_risk, real_loss = risk_metrics(family, pred_mean, risk_scale, yte, rng)
    sample=pd.DataFrame({"dataset":dataset,"seed":seed,"structure":"mlp","selected_loss":loss_name,"sample_id":sample_ids,"y":yte,"pred_mean":pred_mean,"aleatoric_sd":np.sqrt(np.maximum(al_var,0)),"epistemic_sd":np.sqrt(np.maximum(ep_var,0)),"total_sd":np.sqrt(np.maximum(total_var,0)),"interval_lo_90":qlo,"interval_hi_90":qhi,"risk_pred_i":pred_risk,"risk_realized_i":real_loss})
    summary={"dataset":dataset,"seed":seed,"structure":"mlp","selected_loss":loss_name,"n_mc":50,"coverage_90":float(np.mean((yte>=qlo)&(yte<=qhi))),"width_90":float(np.mean(qhi-qlo)),"aleatoric_sd_mean":float(np.mean(np.sqrt(np.maximum(al_var,0)))),"epistemic_sd_mean":float(np.mean(np.sqrt(np.maximum(ep_var,0)))),"total_sd_mean":float(np.mean(np.sqrt(np.maximum(total_var,0)))),"risk_pred":float(np.mean(pred_risk)),"risk_realized":float(np.mean(real_loss)),"risk_gap":float(np.mean(np.abs(pred_risk-real_loss)))}
    return summary,sample


def js_pair(name_a, mu_a, scale_a, name_b, mu_b, scale_b, rng):
    sa,sb=sample_distribution(name_a,mu_a,scale_a,96,rng),sample_distribution(name_b,mu_b,scale_b,96,rng); pa,qa=scipy_dist(name_a,mu_a[None,:],scale_a[None,:]).logpdf(sa),scipy_dist(name_b,mu_b[None,:],scale_b[None,:]).logpdf(sa); pb,qb=scipy_dist(name_a,mu_a[None,:],scale_a[None,:]).logpdf(sb),scipy_dist(name_b,mu_b[None,:],scale_b[None,:]).logpdf(sb); ma=np.logaddexp(pa,qa)-math.log(2); mb=np.logaddexp(pb,qb)-math.log(2); return np.maximum(.5*np.mean(pa-ma,axis=0)+.5*np.mean(qb-mb,axis=0),0)


def plot_mutual_information(mi):
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(12, 5), sharex=True)
    for ax, dataset in zip(axes, DATASETS):
        scores = mi.loc[mi.dataset == dataset].groupby("feature").mutual_information.mean()
        scores.sort_values().plot.barh(ax=ax, color="#4472C4")
        ax.set(title=dataset, xlabel="Mean training-set mutual information", ylabel="")
    fig.tight_layout()
    fig.savefig(FIG / "mutual_information_features.png", dpi=180)
    plt.close(fig)


def make_figures(results, preds, bootstrap, mi, pca):
    if results.empty: return
    agg=results.groupby(["dataset","structure","loss"],as_index=False).agg(rmse=("rmse","mean"),nll=("nll","mean"),crps=("crps","mean"),coverage_90=("coverage_90","mean"),width_90=("width_90","mean")); fig,axes=plt.subplots(1,2,figsize=(14,5)); sns.barplot(data=agg,x="loss",y="rmse",hue="structure",ax=axes[0]); axes[0].set_title("RMSE"); axes[0].tick_params(axis="x",rotation=25); sns.barplot(data=agg,x="loss",y="nll",hue="structure",ax=axes[1]); axes[1].set_title("Test NLL"); axes[1].tick_params(axis="x",rotation=25); fig.tight_layout(); fig.savefig(FIG/"base_metric_comparison.png",dpi=180); plt.close(fig)
    cal=[]
    for level in NOMINAL_LEVELS:
        key=f"coverage_{int(level*100)}"
        for (dataset,structure,loss),g in results.groupby(["dataset","structure","loss"]): cal.append({"dataset":dataset,"structure":structure,"loss":loss,"nominal":level,"actual":g[key].mean()})
    cal=pd.DataFrame(cal); g=sns.FacetGrid(cal,col="dataset",row="structure",hue="loss",height=3.4,margin_titles=True); g.map_dataframe(sns.lineplot,x="nominal",y="actual",marker="o")
    for ax in g.axes.flat: ax.plot([0,1],[0,1],"k--",alpha=.5); ax.set_xlim(.45,.98); ax.set_ylim(.45,1.0)
    g.add_legend(); g.fig.suptitle("Prediction interval calibration",y=1.03); g.savefig(FIG/"coverage_calibration_all.png",dpi=180,bbox_inches="tight"); plt.close(g.fig)
    if not preds.empty:
        pick=preds.groupby(["dataset","structure","loss"],as_index=False)["nll_i"].mean().sort_values("nll_i").iloc[0]; sub=preds[(preds.dataset==pick.dataset)&(preds.structure==pick.structure)&(preds.loss==pick.loss)]; fig,ax=plt.subplots(figsize=(7,5)); sns.scatterplot(data=sub,x="entropy",y="abs_error",hue="seed",ax=ax,alpha=.65); ax.set_title(f"Entropy vs error: {pick.dataset}/{pick.structure}/{pick.loss}"); fig.tight_layout(); fig.savefig(FIG/"entropy_vs_error_best.png",dpi=180); plt.close(fig)
    if not bootstrap.empty:
        b=bootstrap.groupby(["dataset","structure"],as_index=False)[["aleatoric_sd_mean","epistemic_sd_mean","total_sd_mean"]].mean().melt(id_vars=["dataset","structure"],var_name="component",value_name="sd"); fig,ax=plt.subplots(figsize=(8,5)); sns.barplot(data=b,x="dataset",y="sd",hue="component",ax=ax); ax.set_title("Bootstrap uncertainty decomposition"); fig.tight_layout(); fig.savefig(FIG/"bootstrap_uncertainty_decomposition.png",dpi=180); plt.close(fig)
    if not mi.empty:
        plot_mutual_information(mi)
    if not pca.empty:
        fig,ax=plt.subplots(figsize=(7,5)); sns.lineplot(data=pca,x="component",y="cumulative_explained_variance",hue="dataset",marker="o",ax=ax); ax.axhline(.95,color="k",linestyle="--",alpha=.5); ax.set_title("PCA cumulative explained variance"); fig.tight_layout(); fig.savefig(FIG/"pca_explained_variance_updated.png",dpi=180); plt.close(fig)


def main():
    start=time.time(); seed_all(SEEDS[0]); all_results=[]; all_preds=[]; split_rows=[]; bootstrap_summaries=[]; bootstrap_samples=[]; mc_summaries=[]; mc_samples=[]; mi_rows=[]; pca_rows=[]; pca_results=[]; js_rows=[]; metadata={}
    for dataset in DATASETS:
        X_df,y_s,meta=load_dataset(dataset); metadata[dataset]=meta; X_all,y_all=X_df.to_numpy(float),y_s.to_numpy(float)
        for seed in SEEDS:
            idx=np.arange(len(y_all)); idx_tr,idx_tmp=train_test_split(idx,test_size=.30,random_state=seed); idx_val,idx_te=train_test_split(idx_tmp,test_size=.50,random_state=seed+1); sx,sy=StandardScaler(),StandardScaler(); Xtr=sx.fit_transform(X_all[idx_tr]); Xval=sx.transform(X_all[idx_val]); Xte=sx.transform(X_all[idx_te]); ytr=sy.fit_transform(y_all[idx_tr,None]).ravel(); yval=sy.transform(y_all[idx_val,None]).ravel(); yte=sy.transform(y_all[idx_te,None]).ravel(); y_mean,y_std=float(sy.mean_[0]),float(sy.scale_[0])
            for i in idx_tr: split_rows.append({"dataset":dataset,"seed":seed,"sample_id":int(i),"split":"train"})
            for i in idx_val: split_rows.append({"dataset":dataset,"seed":seed,"sample_id":int(i),"split":"validation"})
            for i in idx_te: split_rows.append({"dataset":dataset,"seed":seed,"sample_id":int(i),"split":"test"})
            best_models={}; model_outputs={}
            for structure in STRUCTURES:
                print(f"[{dataset} seed={seed}] training {structure}",flush=True)
                for loss_name in LOSSES:
                    info=fit_best_model(structure,loss_name,Xtr,ytr,Xval,yval,seed+len(loss_name)*11,epochs=(260 if structure=="mlp" else 300),patience=45); model=info["model"]; mse_scale=None
                    if loss_name=="mse": mse_scale=max(float(np.std(ytr-model(torch.tensor(Xtr,dtype=torch.float32)).detach().numpy())),.05)
                    row,pred,out=evaluate(dataset,seed,structure,loss_name,model,Xte,y_all[idx_te],yte,y_mean,y_std,mse_scale,"test",idx_te,np.random.default_rng(seed+1000+len(loss_name))); row["alpha"],row["val_objective"],row["val_nll_std"]=info["alpha"],info["val_obj"],info["score"]; all_results.append(row); all_preds.append(pred); best_models[(structure,loss_name)]={**info,"mse_scale":mse_scale}; model_outputs[(structure,loss_name)]=out
                cond=[r for r in all_results if r["dataset"]==dataset and r["seed"]==seed and r["structure"]==structure]; best_row=min(cond,key=lambda z:z["val_nll_std"]); best_models[(structure,"selected")]=best_models[(structure,best_row["loss"])]; best_models[(structure,"selected_loss")]=best_row["loss"]
            for structure in STRUCTURES:
                selected = best_models[(structure, "selected_loss")]
                info = best_models[(structure, "selected")]
                print(f"[{dataset} seed={seed}] bootstrap {structure}/{selected}", flush=True)
                bsum, bsamp = bootstrap_condition(
                    dataset, seed, structure, selected, info, Xtr, ytr, Xval, yval,
                    Xte, y_all[idx_te], y_mean, y_std, idx_te, np.random.default_rng(seed+30000),
                )
                bootstrap_summaries.append(bsum)
                bootstrap_samples.append(bsamp)
                if structure=="mlp":
                    print(f"[{dataset} seed={seed}] MC dropout {selected}", flush=True)
                    msum, msamp = mc_dropout_condition(dataset, seed, selected, info["alpha"], Xtr, ytr, Xval, yval, Xte, y_all[idx_te], idx_te, y_mean, y_std, np.random.default_rng(seed+40000))
                    mc_summaries.append(msum); mc_samples.append(msamp)
            mi=mutual_info_regression(Xtr,ytr,random_state=seed)
            for j,(fname,val) in enumerate(zip(X_df.columns,mi)): mi_rows.append({"dataset":dataset,"seed":seed,"feature":fname,"mutual_information":float(val),"pearson":float(np.corrcoef(Xtr[:,j],ytr)[0,1])})
            top_idx=np.argsort(mi)[::-1][:min(5,Xtr.shape[1])]; top=fit_best_model("linear","gaussian",Xtr[:,top_idx],ytr,Xval[:,top_idx],yval,seed+9000,epochs=300,patience=45); tr,_,_=evaluate(dataset,seed,"linear_mi_top5","gaussian",top["model"],Xte[:,top_idx],y_all[idx_te],yte,y_mean,y_std,None,"test",idx_te,np.random.default_rng(seed+9001)); tr["selected_features"],tr["alpha"]=",".join(X_df.columns[top_idx]),top["alpha"]; pca_results.append(tr)
            pca=PCA(n_components=.95,svd_solver="full",random_state=seed); Xtr_p=pca.fit_transform(Xtr); Xval_p=pca.transform(Xval); Xte_p=pca.transform(Xte)
            for c,(var,cum) in enumerate(zip(pca.explained_variance_ratio_,np.cumsum(pca.explained_variance_ratio_)),1): pca_rows.append({"dataset":dataset,"seed":seed,"component":c,"explained_variance_ratio":float(var),"cumulative_explained_variance":float(cum)})
            pm=fit_best_model("linear","gaussian",Xtr_p,ytr,Xval_p,yval,seed+9100,epochs=300,patience=45); pr,_,_=evaluate(dataset,seed,"linear_pca","gaussian",pm["model"],Xte_p,y_all[idx_te],yte,y_mean,y_std,None,"test",idx_te,np.random.default_rng(seed+9101)); pr["n_components"],pr["alpha"]=int(Xtr_p.shape[1]),pm["alpha"]; pca_results.append(pr)
            for structure in STRUCTURES:
                for a,b in [("gaussian","laplace"),("gaussian","student_t"),("laplace","student_t")]:
                    oa,ob=model_outputs[(structure,a)],model_outputs[(structure,b)]; js=js_pair(a,oa[2],oa[3],b,ob[2],ob[3],np.random.default_rng(seed+50000+len(a)+len(b))); js_rows.append(pd.DataFrame({"dataset":dataset,"seed":seed,"structure":structure,"pair":f"{a}_vs_{b}","sample_id":idx_te,"js":js,"abs_error":np.abs(y_all[idx_te]-oa[2]),"nll_i":-scipy_dist(a,oa[2],oa[3]).logpdf(y_all[idx_te]),"entropy":entropy_values(a,oa[3])}))
    results_df=pd.DataFrame(all_results); preds_df=pd.concat(all_preds,ignore_index=True); bootstrap_df=pd.DataFrame(bootstrap_summaries); bootstrap_samples_df=pd.concat(bootstrap_samples,ignore_index=True); mc_df=pd.DataFrame(mc_summaries); mc_samples_df=pd.concat(mc_samples,ignore_index=True); mi_df=pd.DataFrame(mi_rows); pca_df=pd.DataFrame(pca_rows); pca_results_df=pd.DataFrame(pca_results); js_df=pd.concat(js_rows,ignore_index=True)
    outputs=[(results_df,"base_results.csv"),(preds_df,"base_test_predictions.csv"),(bootstrap_df,"bootstrap_summary.csv"),(bootstrap_samples_df,"bootstrap_by_test_sample.csv"),(mc_df,"mc_dropout_summary.csv"),(mc_samples_df,"mc_dropout_by_test_sample.csv"),(mi_df,"mutual_information.csv"),(pca_df,"pca_explained_variance.csv"),(pca_results_df,"pca_and_mi_model_results.csv"),(js_df,"js_divergence_by_test_sample.csv")]
    for df,name in outputs: df.to_csv(OUT/name,index=False,encoding="utf-8-sig")
    (OUT/"data_metadata.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding="utf-8"); pd.DataFrame(split_rows).to_csv(OUT/"split_assignments.csv",index=False,encoding="utf-8-sig"); make_figures(results_df,preds_df,bootstrap_df,mi_df,pca_df)
    manifest={"created_at":datetime.now().isoformat(timespec="seconds"),"datasets":DATASETS,"seeds":SEEDS,"structures":STRUCTURES,"losses":LOSSES,"n_base_results":int(len(results_df)),"n_base_expected":64,"n_bootstrap_conditions":int(len(bootstrap_df)),"bootstrap_replicates":30,"n_mc_dropout_conditions":int(len(mc_df)),"mc_dropout_passes":50,"student_t_df":DF_STUDENT,"device":str(DEVICE),"elapsed_seconds":float(time.time()-start)}; (OUT/"run_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8"); print(json.dumps(manifest,ensure_ascii=False,indent=2),flush=True)


if __name__ == "__main__": main()
