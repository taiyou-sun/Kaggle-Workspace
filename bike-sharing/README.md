# Bike Sharing Demand - Kaggle Competition Solution

## 📊 最終結果

| 指標 | スコア |
|------|--------|
| **最終Kaggleスコア** | **0.39810** |
| 初期ベースライン | 0.407 |
| **総改善率** | **2.20%** |

## 🎯 プロジェクト概要

このプロジェクトは、Kaggleの[Bike Sharing Demand](https://www.kaggle.com/c/bike-sharing-demand)コンペティションへの取り組みです。自転車シェアリングサービスの需要予測を行い、時系列データ分析と機械学習モデリングのスキルを実践しました。

## 📁 プロジェクト構成

```
bike-sharing/
├── bike-sharing-demand/          # 元データ
│   ├── train.csv                 # 訓練データ
│   └── test.csv                  # テストデータ
├── data/
│   └── processed/                # 処理済みデータ
│       ├── train_features.csv    # Phase 1特徴量（50個）
│       ├── train_targets.csv     # ターゲット変数
│       └── test_features.csv     # テスト特徴量
├── notebooks/                    # Jupyter notebooks
│   ├── 01_eda.ipynb             # 探索的データ分析
│   ├── 02_feature_engineering.ipynb
│   ├── 03_baseline_model.ipynb
│   ├── 11_casual_registered_split.ipynb  # Phase 2
│   ├── 15_phase2_optimized.ipynb         # Phase 2最適化
│   ├── 16_ensemble_analysis.ipynb        # アンサンブル
│   └── 17_visualization_summary.ipynb    # 可視化まとめ
├── submissions/                  # 提出ファイル
│   ├── baseline_lgb_submission.csv       # 0.407
│   ├── casual_registered_submission.csv  # 0.39874
│   ├── phase2_optimized_submission.csv   # 0.39867
│   └── ensemble_equal_submission.csv     # 0.39810 ⭐
├── visualizations/               # グラフ・図表
│   ├── score_progression.png
│   ├── improvement_breakdown.png
│   └── cv_kaggle_divergence.png
├── SOLUTION_SUMMARY.md          # 詳細な解説
└── README.md                    # このファイル
```

## 🚀 改善の経路

### Phase別スコア推移

| Phase | アプローチ | Kaggle Score | 改善幅 | 状態 |
|-------|-----------|--------------|--------|------|
| Baseline | 単一LightGBM | 0.407 | - | ✅ |
| **Phase 2** | **Casual/Registered分離** | **0.39874** | **-2.05%** | ✅ |
| Phase 3 | 統計量特徴量追加 | 0.40355 | +1.21% | ❌ 過学習 |
| Phase 2.5 | 厳選特徴量 | - | - | ❌ CV悪化 |
| Phase 2最適化 | パラメータ微調整 | 0.39867 | -0.02% | ✅ |
| **Ensemble** | **Phase 2 + 最適化** | **0.39810** | **-0.14%** | ✅ |

### 総改善: **0.407 → 0.39810 = -2.20%**

## 🔑 核心的アプローチ

### 1. Casual/Registered分離予測（最大の改善）

**アイデア**: カジュアルユーザーと登録ユーザーは全く異なる行動パターンを持つ

| ユーザータイプ | 特性 |
|--------------|------|
| **Casual** | 週末・レジャー目的・天候の影響大・昼間にピーク |
| **Registered** | 平日・通勤目的・天候の影響小・朝夕にピーク |

**実装**:
```python
# 別々のモデルで予測
casual_model = LGBMRegressor(...)  # より柔軟なパラメータ
registered_model = LGBMRegressor(...)  # より保守的なパラメータ

# 最終予測
final_count = casual_pred + registered_pred
```

**結果**: 0.407 → 0.39874 (-2.05%改善) ← **最大の貢献**

### 2. 特徴量エンジニアリング（50特徴量）

**カテゴリ別特徴量**:
- **時間特徴量** (8個): year, month, day, hour, dayofweek, quarter, etc.
- **周期的特徴量** (8個): hour_sin/cos, month_sin/cos, dayofweek_sin/cos
- **交互作用特徴量** (9個): workingday_hour, season_weather, temp_humidity, etc.
- **時間帯カテゴリ** (5個): is_rush_hour, is_night, is_weekend, etc.
- **元の特徴量** (20個): season, weather, temp, humidity, etc.

**重要な発見**:
- ✅ 50特徴量が最適
- ❌ Phase 3で62特徴量に増やしたら過学習（0.40355）
- ❌ Phase 2.5で46特徴量に減らしてもCV悪化

### 3. ハイパーパラメータ最適化

**保守的なパラメータで過学習を防止**:

| パラメータ | 変更 | 効果 |
|-----------|------|------|
| subsample | 0.8 → 0.75 | 過学習防止 |
| colsample_bytree | 0.8 → 0.75 | 過学習防止 |
| reg_alpha/lambda | 強化 | 正則化強化 |

**結果**: 0.39874 → 0.39867 (-0.02%改善)

### 4. アンサンブル

**Phase 2とPhase 2最適化の加重平均**:
```python
final_pred = 0.5 * phase2_pred + 0.5 * phase2_optimized_pred
```

**効果**:
- 異なるパラメータ → 予測の多様性
- 過学習リスクの低減
- 安定した予測

**結果**: 0.39867 → 0.39810 (-0.14%改善)

## 📈 学んだこと

### 成功要因

1. **ドメイン知識の活用**
   - Casual/Registeredの分離が最大の改善
   - データの意味を理解することが重要

2. **シンプルイズベスト**
   - 50特徴量が最適
   - 過度な特徴量追加は過学習を招く

3. **過学習の検出**
   - CV-Kaggle乖離に注目
   - Phase 3の失敗（乖離+0.01055）から学んだ

4. **アンサンブルの効果**
   - 異なるアプローチの組み合わせ
   - 予測の安定性向上

### 失敗から学んだこと

1. **Phase 3: 統計量特徴量の過学習**
   - trainデータの統計量（hour_dow_mean等）はtestで異なる可能性
   - CV: 0.3930（改善）→ Kaggle: 0.40355（悪化）

2. **ラグ特徴量の落とし穴**
   - testデータには`count`列がない
   - lag特徴量が全て0になり、スコア1.74893（大失敗）

3. **特徴量の追加は慎重に**
   - Phase 2.5でもCV悪化
   - Phase 2の50特徴量が最適であることを確認

## 🛠️ 使用技術

### モデル
- **LightGBM**: 勾配ブースティング（メインモデル）
- **時系列クロスバリデーション**: TimeSeriesSplit (5-fold)
- **評価指標**: RMSLE (Root Mean Squared Logarithmic Error)

### 特徴量エンジニアリング
- 時間特徴量の抽出
- 周期的特徴量（sin/cos変換）
- 交互作用特徴量
- ドメイン知識に基づくカテゴリ特徴量

### ライブラリ
```python
- pandas, numpy: データ処理
- scikit-learn: モデル評価、前処理
- lightgbm: モデリング
- matplotlib, seaborn: 可視化
```

## 📚 ドキュメント

### 詳細な解説
- **[SOLUTION_SUMMARY.md](SOLUTION_SUMMARY.md)**: 全フェーズの詳細な分析と技術的な学び

### Jupyter Notebooks
1. **[01_eda.ipynb](notebooks/01_eda.ipynb)**: 探索的データ分析
2. **[03_baseline_model.ipynb](notebooks/03_baseline_model.ipynb)**: ベースライン構築
3. **[11_casual_registered_split.ipynb](notebooks/11_casual_registered_split.ipynb)**: Phase 2実装
4. **[15_phase2_optimized.ipynb](notebooks/15_phase2_optimized.ipynb)**: パラメータ最適化
5. **[16_ensemble_analysis.ipynb](notebooks/16_ensemble_analysis.ipynb)**: アンサンブル分析
6. **[17_visualization_summary.ipynb](notebooks/17_visualization_summary.ipynb)**: 可視化まとめ

### 可視化
- **[visualizations/](visualizations/)**: スコア推移、改善内訳、CV-Kaggle乖離などのグラフ

## 🚦 実行方法

### 環境構築
```bash
# 仮想環境の作成
uv venv .venv

# パッケージのインストール
uv pip install pandas numpy matplotlib seaborn scikit-learn lightgbm jupyter ipykernel
```

### ノートブックの実行
```bash
# Jupyter起動
jupyter notebook

# または個別にノートブックを実行
jupyter nbconvert --to notebook --execute notebooks/03_baseline_model.ipynb
```

### 予測の生成
```bash
# Phase 2モデルの学習と予測
jupyter nbconvert --to notebook --execute notebooks/11_casual_registered_split.ipynb

# アンサンブル（最良）
jupyter nbconvert --to notebook --execute notebooks/16_ensemble_analysis.ipynb
```

## 📊 結果の再現

### 提出ファイルの確認
```bash
ls -lh submissions/

# 最良のモデル
cat submissions/ensemble_equal_submission.csv | head
```

### スコア
- **Baseline**: 0.407
- **Phase 2**: 0.39874
- **Phase 2最適化**: 0.39867
- **Ensemble（最良）**: **0.39810**

## 🎓 主要な学び

### 技術的スキル
1. ✅ 時系列データの扱い方（TimeSeriesSplit）
2. ✅ 特徴量エンジニアリングの実践
3. ✅ 過学習の検出と対処
4. ✅ アンサンブル手法の実装

### ビジネス的スキル
1. ✅ ドメイン知識の重要性
2. ✅ データの意味を理解する
3. ✅ 問題の本質を捉える

### 機械学習の実践
1. ✅ CV-Kaggle乖離の重要性
2. ✅ シンプルさと複雑さのバランス
3. ✅ 試行錯誤と検証のプロセス

## 📝 次のステップ

このプロジェクトで得た知見を活かして:
1. より高度なアンサンブル手法（Stacking等）
2. 深層学習アプローチ（LSTM, Transformer等）
3. 他のKaggleコンペティションへの挑戦

## 📧 連絡先

プロジェクトに関する質問や議論は歓迎します。

## 🙏 謝辞

- **Kaggle**: コンペティションプラットフォームの提供
- **データ提供元**: Capital Bikeshare
- **コミュニティ**: 様々な知見とサポート

---

**最終更新**: 2025年11月1日
**バージョン**: 1.0
**ステータス**: 完了 ✅
**最終スコア**: 0.39810 🎉
