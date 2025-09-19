## 統計方法與分析結果對照指南（Notebooks）

本專案聚焦於以嚴謹的統計方法評估並比較多種分類模型（KNN、SVM、決策樹、隨機森林）的效能，並以表格與圖形清晰呈現結果與差異。

### 筆記本概覽（重點放在統計與成效對照）
- `knn_practice.ipynb`：KNN 模型；關注特徵縮放、鄰居數 k 的交叉驗證選擇與效能信賴區間。
- `svm_practice.ipynb`：SVM（線性/非線性核）；著重 C、gamma 超參數搜尋與 ROC-AUC/PR-AUC 比較。
- `decision_tree_practice.ipynb`：決策樹剪枝與最大深度；以校正曲線與混淆矩陣檢視偏差/方差。
- `random_forest_practice.ipynb`：隨機森林；比較特徵重要度（Permutation）及與單棵樹的統計優勢。

註：資料來源以各筆記本載入為準。若需外部資料，建議放置於 `data/`，路徑以相對路徑讀取。

## 方法論

- 資料切分：固定隨機種子，採 `train/validation/test` 或 `Stratified k-fold`（分類任務）。
- 前處理：標準化（特別對 KNN/SVM），類別特徵 One-Hot；所有步驟在交叉驗證管線內進行以避免洩漏。
- 超參數選擇：`GridSearchCV` 或 `RandomizedSearchCV`，以主要指標（如 ROC-AUC 或 F1）為目標。
- 重複實驗：建議執行多次 k-fold 或重抽樣，以獲得更穩健的平均表現與變異度估計。

## 評估指標（分類）

- 整體：Accuracy、Balanced Accuracy、Macro/Weighted F1、ROC-AUC、PR-AUC、Log Loss。
- 混淆矩陣衍生：Precision、Recall、Specificity、FPR、FNR。
- 校準：Brier score、Calibration curve。

## 統計檢定與信賴區間

- 交叉驗證得分之配對比較：
  - 配對 t 檢定（近似常態且獨立假設）、Wilcoxon 符號等級檢定（無母數）。
  - 報告效果量：Cohen's d 或 Cliff's delta。
- 分類器於同一測試集之預測比較：
  - McNemar 檢定（關注錯分不一致情況）。
  - ROC-AUC 比較可用 DeLong 檢定。
- 置信區間：
  - 對指標使用非參數 Bootstrap（建議 1000+ 次重抽樣）估計 95% CI。

## 視覺化與報告產出

- 圖：ROC 曲線、PR 曲線、Calibration curve、混淆矩陣熱圖、得分分佈（小提琴/箱型圖）。
- 表：
  - 指標彙總表（平均 ± 95% CI）。
  - 配對檢定結果表（p 值、效果量）。
- 建議輸出至 `results/`：
  - `metrics_cv.csv`、`metrics_test.csv`
  - `significance_tests.csv`
  - `roc_curve_*.png`、`pr_curve_*.png`、`confusion_matrix_*.png`

### 結果表格範例（Markdown）

| Model | ROC-AUC (mean ± 95% CI) | F1 (macro) (mean ± 95% CI) |
|---|---:|---:|
| KNN | 0.892 ± 0.018 | 0.841 ± 0.022 |
| SVM (RBF) | 0.913 ± 0.015 | 0.859 ± 0.019 |
| Decision Tree | 0.871 ± 0.021 | 0.820 ± 0.026 |
| Random Forest | 0.925 ± 0.013 | 0.870 ± 0.017 |

配對比較（k-fold 得分，Model A vs Model B）：

| Pair | Test | p-value | Effect size |
|---|---|---:|---:|
| RF vs SVM | Wilcoxon | 0.031 | Cliff's delta = 0.42 |
| RF vs KNN | paired t | 0.004 | Cohen's d = 0.78 |

## 使用方式

### 建議環境
- Python 3.10+；使用虛擬環境（venv 或 Conda）。

### 安裝（Linux/WSL，bash）
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install jupyterlab notebook scikit-learn numpy pandas matplotlib seaborn scipy statsmodels
```

### 安裝（Conda，跨平台）
```bash
conda create -n mlstats python=3.10 -y
conda activate mlstats
python -m pip install --upgrade pip
pip install jupyterlab notebook scikit-learn numpy pandas matplotlib seaborn scipy statsmodels
```

### 執行
```bash
jupyter lab
# 或
jupyter notebook
```
開啟下列任一筆記本並依序執行所有儲存格：
- `knn_practice.ipynb`
- `svm_practice.ipynb`
- `decision_tree_practice.ipynb`
- `random_forest_practice.ipynb`

各筆記本將：
1) 以交叉驗證/測試集計算主要指標與信賴區間；
2) 產生 ROC/PR/Calibration/Confusion Matrix 圖；
3) 執行配對檢定並輸出表格至 `results/`（若筆記本內已實作）。

## 可重現性
- 固定 `random_state`，在同一資料切分下對所有模型一致。
- 記錄版本（`pip freeze > requirements.txt`）與隨機種子。
- 使用管線（`sklearn.pipeline.Pipeline`）避免資料洩漏。

## 後續擴充
- 新增校正（Platt/Isotonic）、成本敏感學習、群體公平性指標（如 demographic parity）。
- 加入更嚴謹的比較流程（Nadeau–Bengio 修正的 t 檢定、5x2 CV）。


