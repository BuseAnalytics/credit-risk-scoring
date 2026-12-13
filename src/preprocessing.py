#3.2 Temizleme sınıfı (src/preprocessing.py)

#Neden bir sınıf? Medyan ve üst sınırları sadece eğitim verisinden öğrenip teste uygulamak zorundayız.
#Tüm veriden hesaplarsak test bilgisi eğitime sızar (data leakage)

import numpy as np
import pandas as pd

LATE_COLS = ["NumberOfTime30-59DaysPastDueNotWorse",
             "NumberOfTimes90DaysLate",
             "NumberOfTime60-89DaysPastDueNotWorse"]
CAP_COLS = ["RevolvingUtilizationOfUnsecuredLines", "DebtRatio", "MonthlyIncome"]
IMPUTE_COLS = ["MonthlyIncome", "NumberOfDependents", "DebtRatio"] + LATE_COLS


class CreditCleaner:
    """Eğitim verisinden öğrenir (fit), her veriye uygular (transform).

    fix_debt_ratio=True: MonthlyIncome eksik olan satırlarda DebtRatio gerçek bir oran
    değil ham borç tutarıdır; bu satırlarda NaN yapılıp medyanla doldurulur.
    """

    def __init__(self, cap_quantile=0.99, fix_debt_ratio=True):
        self.cap_quantile = cap_quantile
        self.fix_debt_ratio = fix_debt_ratio

    def _prepare(self, X):
        X = X.copy()
        X["late_special_code"] = X[LATE_COLS].isin([96, 98]).any(axis=1).astype(int)
        X[LATE_COLS] = X[LATE_COLS].replace([96, 98], np.nan)
        X["income_missing"] = X["MonthlyIncome"].isna().astype(int)
        if self.fix_debt_ratio:
            X.loc[X["income_missing"] == 1, "DebtRatio"] = np.nan
        return X

    def fit(self, X):
        X = self._prepare(X)
        self.caps_ = X[CAP_COLS].quantile(self.cap_quantile)   # NaN'lar yok sayılır
        self.medians_ = X[IMPUTE_COLS].median()
        return self

    def transform(self, X):
        X = self._prepare(X)
        X[CAP_COLS] = X[CAP_COLS].clip(upper=self.caps_, axis=1)
        X[IMPUTE_COLS] = X[IMPUTE_COLS].fillna(self.medians_)
        return X