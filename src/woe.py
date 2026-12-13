import numpy as np
import pandas as pd


def woe_table(bins, y, eps=0.5):
    """Bin başına Good/Bad sayıları, WoE ve IV. Good = ödedi (0), Bad = temerrüt (1).

    WoE_i = ln(%Good_i / %Bad_i)        (pozitif = daha az riskli)
    IV    = sum_i (%Good_i - %Bad_i) * WoE_i
    eps: boş bin durumunda log(0) / 0'a bölme olmasın diye düzeltme (Laplace).
    """
    t = (pd.DataFrame({"bin": bins, "bad": y})
           .groupby("bin", observed=True)["bad"]
           .agg(total="count", bad="sum"))
    t["good"] = t["total"] - t["bad"]
    t["bad_rate"] = t["bad"] / t["total"]
    k = len(t)
    t["pct_good"] = (t["good"] + eps) / (t["good"].sum() + eps * k)
    t["pct_bad"] = (t["bad"] + eps) / (t["bad"].sum() + eps * k)
    t["woe"] = np.log(t["pct_good"] / t["pct_bad"])
    t["iv"] = (t["pct_good"] - t["pct_bad"]) * t["woe"]
    return t


class WoEEncoder:
    """Bin sınırlarını ve WoE'leri SADECE eğitim verisinden öğrenir."""

    def __init__(self, n_bins=10, eps=0.5, clip_counts=None, binary_cols=()):
        self.n_bins = n_bins
        self.eps = eps
        self.clip_counts = clip_counts or {}   # {sütun: üst sınır}, sayım değişkenleri
        self.binary_cols = tuple(binary_cols)
        self.edges_, self.tables_ = {}, {}

    def _bin(self, x, col):
        if col in self.clip_counts:
            return x.clip(upper=self.clip_counts[col]).astype(int)
        if col in self.binary_cols:
            return x.astype(int)
        return pd.cut(x, bins=self.edges_[col], include_lowest=True)

    def fit(self, X, y):
        for col in X.columns:
            if col not in self.clip_counts and col not in self.binary_cols:
                _, edges = pd.qcut(X[col], q=self.n_bins, retbins=True, duplicates="drop")
                edges = np.asarray(edges, dtype=float)
                edges[0], edges[-1] = -np.inf, np.inf   # test verisindeki aşırı değerler için
                self.edges_[col] = edges
            self.tables_[col] = woe_table(self._bin(X[col], col), y, self.eps)
        return self

    def transform(self, X):
        out = pd.DataFrame(index=X.index)
        for col, t in self.tables_.items():
            mapping = t["woe"].to_dict()
            b = self._bin(X[col], col)
            out[col] = b.astype(object).map(mapping).astype(float).fillna(0.0)
        return out

    def iv_summary(self):
        s = pd.Series({c: t["iv"].sum() for c, t in self.tables_.items()}, name="IV")
        return s.sort_values(ascending=False).to_frame()