# Bike Sharing Demand - 改善過程まとめ

## 最終結果

| 指標 | スコア |
|------|--------|
| **最終Kaggleスコア** | **0.39810** |
| 初期ベースライン | 0.407 |
| **総改善率** | **2.20%** |

---

## 改善過程の全体像

### フェーズ別スコア推移

| フェーズ | アプローチ | CV Score | Kaggle Score | 判定 | 改善幅 |
|---------|-----------|----------|--------------|------|--------|
| **Baseline** | 単一LightGBMモデル | 0.4073 | 0.407 | 基準 | - |
| **Phase 2** | Casual/Registered分離予測 | 0.3980 | 0.39874 | ✅ 成功 | -2.05% |
| Phase 3 | 統計量特徴量追加（62特徴量） | 0.3930 | 0.40355 | ❌ 過学習 | +1.21% |
| Phase 2.5 | 厳選特徴量追加（46特徴量） | 0.4052 | 未提出 | ❌ CV悪化 | - |
| **Phase 2最適化** | ハイパーパラメータ微調整 | 0.3934 | 0.39867 | ✅ 微改善 | -0.02% |
| **Ensemble** | Phase 2 + 最適化 (0.5:0.5) | - | **0.39810** | ✅ **最良** | **-0.14%** |

### 総改善
**0.407 → 0.39810 = -2.20%改善**

---

## 各フェーズの詳細分析

### Phase 1: Baseline（ベースライン確立）

**アプローチ**:
- 単一のLightGBMモデル
- 基本的な特徴量エンジニアリング（50特徴量）

**特徴量**:
1. **時間特徴量**（8個）
   - year, month, day, hour, dayofweek, quarter, dayofyear, weekofyear

2. **周期的特徴量**（8個）
   - hour_sin/cos, month_sin/cos, dayofweek_sin/cos, day_sin/cos

3. **交互作用特徴量**（9個）
   - workingday_hour, season_weather, temp_humidity, temp_windspeed, season_temp, weather_temp, season_month, hour_workingday_interaction, weekend_hour

4. **時間帯カテゴリ**（5個）
   - is_rush_hour, is_night, is_daytime, is_weekend, is_peak_season

5. **元の特徴量**（20個）
   - season, holiday, workingday, weather, temp, atemp, humidity, windspeed等

**モデルパラメータ**:
```python
LGBMRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=10,
    num_leaves=31,
    min_child_samples=20,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)
```

**結果**:
- CV Score: 0.4073
- Kaggle Score: **0.407**
- CV-Kaggle乖離: わずか0.0003 → モデルが安定

---

### Phase 2: Casual/Registered分離予測（最大の改善）

**核心的アイデア**:
カジュアルユーザーと登録ユーザーは**全く異なる行動パターン**を持つため、別々のモデルで予測する。

#### ユーザータイプ別の特性分析

| 特性 | Casualユーザー | Registeredユーザー |
|------|---------------|-------------------|
| **利用目的** | レジャー・観光 | 通勤・通学 |
| **ピーク時間** | 昼間（10-16時） | 朝夕（7-9時、17-19時） |
| **曜日パターン** | 週末に多い | 平日に多い |
| **天候影響** | 大きい（雨だと減少） | 小さい（通勤は必須） |
| **予測難易度** | 高い（不規則） | 低い（規則的） |

#### 実装戦略

**Casualモデル**（柔軟性重視）:
```python
LGBMRegressor(
    n_estimators=300,      # Baselineより多く
    learning_rate=0.05,
    max_depth=12,          # より深く
    num_leaves=40,         # より多く
    min_child_samples=15,  # より少なく（柔軟）
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=0.1
)
```

**Registeredモデル**（保守性重視）:
```python
LGBMRegressor(
    n_estimators=250,
    learning_rate=0.05,
    max_depth=10,
    num_leaves=35,
    min_child_samples=20,  # より多く（保守的）
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.2,         # より強い正則化
    reg_lambda=0.2
)
```

**最終予測**:
```python
final_count = casual_predictions + registered_predictions
```

**結果**:
- Casual CV Score: 0.5706
- Registered CV Score: 0.3950
- **合算 CV Score: 0.3980**
- **Kaggle Score: 0.39874**
- **改善幅: -2.05%** ← 最大の改善！

**成功要因**:
1. ドメイン知識の活用（ユーザータイプの違い）
2. 各ユーザータイプに最適化されたモデル
3. シンプルで汎化性能が高い

---

### Phase 3: 統計量特徴量追加（失敗事例）

**アプローチ**:
Phase 2に以下の特徴量を追加（50→62特徴量）:

1. **トレンド特徴量**（5個）
   - days_since_start, weeks_since_start, months_since_start等

2. **時系列統計量**（13個）
   - hour_dow_mean/median/std/min/max
   - hour_work_mean/median/std
   - season_weather_mean/median
   - **注**: trainデータのみから計算（リークなし）

3. **気象改良特徴量**（12個）
   - comfort_index, ideal_weather, atemp_category等

**結果**:
- CV Score: 0.3930（改善！）
- Kaggle Score: 0.40355（悪化！）
- **CV-Kaggle乖離: +0.01055** ← 過学習の兆候

**失敗原因**:
1. **統計量特徴量が過学習を引き起こした**
   - trainデータの平均値等はtestデータでは異なる可能性
   - 特にhour_dow_mean等の統計量がtrain特有のパターンに適合

2. **特徴量が多すぎた**（62個）
   - モデルが複雑化し、汎化性能が低下

3. **Fold 3の不安定性**
   - Fold 3: 0.5691（他のFoldより悪い）

**教訓**:
- ✅ CV Scoreだけでなく、CV-Kaggle乖離にも注目
- ✅ 統計量特徴量は過学習リスクが高い
- ✅ 特徴量は多ければ良いわけではない

---

### Phase 2.5: 厳選特徴量追加（失敗事例）

**アプローチ**:
Phase 3の反省を活かし、**統計量を除外**してシンプルな特徴量のみ追加:

**追加特徴量**（8個のみ）:
- トレンド: days_since_start, weeks_since_start
- 気象: comfort_index, ideal_weather, bad_weather, temp_diff, very_cold, very_hot

**結果**:
- CV Score: 0.4052（Phase 2より悪化）
- Kaggle Score: 未提出
- 判定: ❌ CV時点で悪化を確認

**失敗原因**:
- 統計量を除外しても、追加特徴量の効果が限定的
- 特にRegisteredモデルが悪化（0.3950 → 0.4039）

**教訓**:
- Phase 2の50特徴量が最適であることを確認
- 無理に特徴量を追加する必要はない

---

### Phase 2最適化: ハイパーパラメータ微調整（微改善）

**アプローチ**:
特徴量は変更せず、**より保守的なパラメータ**で過学習を防止。

**パラメータ調整**:

| パラメータ | Phase 2 | Phase 2最適化 | 変更の狙い |
|-----------|---------|---------------|-----------|
| n_estimators (Casual) | 300 | 280 | やや削減 |
| learning_rate | 0.05 | 0.048 | よりゆっくり学習 |
| max_depth (Casual) | 12 | 11 | やや浅く |
| num_leaves (Casual) | 40 | 38 | やや削減 |
| **subsample** | **0.8** | **0.75** | **過学習防止** |
| **colsample_bytree** | **0.8** | **0.75** | **過学習防止** |
| **reg_alpha (Casual)** | **0.1** | **0.15** | **正則化強化** |
| **reg_lambda (Casual)** | **0.1** | **0.15** | **正則化強化** |
| reg_alpha (Registered) | 0.2 | 0.25 | 正則化強化 |
| reg_lambda (Registered) | 0.2 | 0.25 | 正則化強化 |

**結果**:
- Casual: 0.5706 → 0.5676（0.53%改善）
- Registered: 0.3950 → 0.3891（1.49%改善）
- **合算 CV Score: 0.3934**（Phase 2: 0.3980から1.16%改善）
- **Kaggle Score: 0.39867**（Phase 2: 0.39874から0.02%改善）

**効果**:
- CVでは改善したが、Kaggleでの改善は限定的
- より保守的なパラメータにより安定性が向上

---

### Ensemble: Phase 2 + Phase 2最適化（最終的な成功）

**核心的アイデア**:
異なるパラメータを持つ2つの優れたモデルを組み合わせることで、**予測の安定性**を向上させる。

#### アンサンブルの理論的根拠

**Phase 2とPhase 2最適化の違い**:
- Phase 2: より複雑（subsample=0.8, reg_alpha=0.1）
- Phase 2最適化: より保守的（subsample=0.75, reg_alpha=0.15）

**異なるアプローチ → 異なる予測パターン**:
- 相関係数: 0.9999+（非常に高い）
- しかし微妙な差異がアンサンブルで活きる

#### 実装

**複数の重みでアンサンブルを作成**:

| 重み (Phase 2 : 最適化) | ファイル名 | 特徴 |
|------------------------|-----------|------|
| **0.5 : 0.5** | **ensemble_equal_submission.csv** | **最も安全** |
| 0.55 : 0.45 | ensemble_phase2_55_submission.csv | バランス重視 |
| 0.6 : 0.4 | ensemble_phase2_60_submission.csv | Phase 2寄り |
| 0.7 : 0.3 | ensemble_phase2_70_submission.csv | 大きくPhase 2寄り |
| 0.4 : 0.6 | ensemble_opt_60_submission.csv | 最適化寄り |

**最終予測式**（Equal重み）:
```python
final_count = 0.5 * phase2_predictions + 0.5 * phase2_optimized_predictions
```

**結果**:
- **Kaggle Score: 0.39810**
- Phase 2から: -0.16%改善
- Phase 2最適化から: -0.14%改善
- **Baselineから総改善: -2.20%**

**成功要因**:
1. **予測の多様性**: 異なるパラメータ設定により微妙に異なる予測
2. **安定性の向上**: 単一モデルより過学習リスクが低い
3. **両モデルの強みを活用**: 複雑さと保守性のバランス

---

## 技術的な学び

### 1. ドメイン知識の重要性

**Casual/Registered分離が最大の改善をもたらした**
- データの背後にある意味を理解する
- ビジネスロジックをモデルに反映する
- 機械学習アルゴリズムだけでなく、問題の本質を捉える

### 2. 過学習の検出と対処

**CV-Kaggle乖離に注目**:
- Phase 3: CV 0.3930 vs Kaggle 0.40355（乖離 +0.01055）
- これは過学習の明確なサイン

**対処法**:
- より保守的なパラメータ（subsample削減、正則化強化）
- 特徴量の削減（シンプルイズベスト）
- アンサンブルによる安定化

### 3. 特徴量エンジニアリングの落とし穴

**統計量特徴量の危険性**:
```python
# これは危険！trainのみから計算した統計量
hour_dow_mean = train.groupby(['hour', 'dayofweek'])['count'].mean()
```

**問題点**:
- trainデータに過適合
- testデータでは異なる分布の可能性
- 特にhour × dayofweekのような細かい区分は過学習しやすい

**安全な特徴量**:
- 元データから直接計算（temp, humidity等）
- 周期的特徴量（sin/cos変換）
- ドメイン知識に基づく特徴量（is_rush_hour等）

### 4. アンサンブルの効果

**なぜアンサンブルが有効か？**:

1. **バイアス-バリアンストレードオフ**
   - 複数モデルの平均 → バリアンス（分散）の削減
   - 過学習リスクの低減

2. **予測の多様性**
   - 異なるパラメータ → 異なる予測パターン
   - エラーが相殺される可能性

3. **安定性**
   - 単一モデルより外れ値に強い

### 5. パラメータチューニングの実践

**効果的な調整**:
- `subsample`, `colsample_bytree`: 0.8 → 0.75（過学習防止に最も効果的）
- `reg_alpha`, `reg_lambda`: 正則化の強化
- `n_estimators`: やや削減（過学習防止）

**微妙な調整が効く**:
- learning_rate: 0.05 → 0.048（わずか4%の変更）
- しかしこれらの累積効果が改善につながる

---

## 時系列データ特有の注意点

### 1. TimeSeriesSplit の使用

**通常のK-Foldは使用不可**:
```python
# ❌ 間違い: 未来のデータでtrainし、過去のデータでvalidation
from sklearn.model_selection import KFold

# ✅ 正しい: 時系列を考慮
from sklearn.model_selection import TimeSeriesSplit
tscv = TimeSeriesSplit(n_splits=5)
```

**理由**:
- 時系列データは時間順序が重要
- 未来のデータで過去を予測することは現実的でない

### 2. ラグ特徴量の落とし穴（失敗事例）

**初期の試行で失敗**:
```python
# count_lag_1h, count_lag_24h等を追加
# → スコア 1.74893 (大失敗!)
```

**問題点**:
- testデータには`count`列がない
- lag特徴量が全て0になる
- 予測値が極端に小さくなる（10-30程度）

**教訓**:
- testデータで利用可能な特徴量のみ使用
- ラグ特徴量を使うには動的予測ループが必要（複雑）

### 3. データリークの防止

**統計量特徴量の計算**:
```python
# ✅ 正しい: trainのみから計算
train_stats = train.groupby(['hour', 'dayofweek'])['count'].mean()
test_features = test.merge(train_stats, ...)

# ❌ 間違い: train+testから計算（リーク）
all_data = pd.concat([train, test])
stats = all_data.groupby(...)...
```

---

## モデル選択の理由

### なぜLightGBMか？

1. **勾配ブースティングの強力さ**
   - 非線形な関係を捉えられる
   - 交互作用を自動的に学習

2. **高速な学習**
   - ヒストグラムベースのアルゴリズム
   - 大規模データにも対応

3. **過学習への対応**
   - 豊富な正則化パラメータ
   - subsample, colsample_bytreeで制御可能

4. **カテゴリカル変数のサポート**
   - 特に時系列データの周期性に有効

### なぜlog変換か？

**対数変換の重要性**:
```python
y_log_count = np.log1p(count)  # log(count + 1)
predictions = np.expm1(log_predictions)  # exp(x) - 1
```

**理由**:
1. **評価指標がRMSLE**
   - Root Mean Squared Logarithmic Error
   - log空間で予測するのが最適

2. **スケールの正規化**
   - countは1～900と幅が広い
   - log変換により分布が安定

3. **外れ値への頑健性**
   - 極端に大きな値の影響を抑える

---

## 最終的な推奨アプローチ

### 1. 問題理解
- データの背後にある意味を深く理解する
- ドメイン知識を活用する
- ユーザーの行動パターンを分析する

### 2. シンプルなベースライン
- 複雑な特徴量より、基本的な特徴量で安定したモデルを構築
- CV-Kaggle乖離が小さいことを確認

### 3. ドメイン知識の活用
- Casual/Registeredのような自然な分割を見つける
- 各グループに最適化されたモデルを構築

### 4. 慎重な特徴量追加
- 統計量特徴量は過学習リスクが高い
- シンプルで汎化性能の高い特徴量を優先
- 必ず追加後のCV-Kaggle乖離を確認

### 5. パラメータ最適化
- 過学習防止を最優先（subsample, 正則化）
- 大きな変更より微調整を積み重ねる

### 6. アンサンブル
- 異なるアプローチのモデルを組み合わせる
- 安定性と汎化性能の向上

---

## 改善の時系列まとめ

```
Baseline: 0.407
    ↓ Casual/Registered分離 (-2.05%)
Phase 2: 0.39874
    ↓ パラメータ最適化 (-0.02%)
Phase 2最適化: 0.39867
    ↓ アンサンブル (-0.14%)
最終: 0.39810

総改善: -2.20%
```

**主要な改善源**:
1. **Casual/Registered分離: -2.05%** ← 圧倒的に最大
2. アンサンブル: -0.14%
3. パラメータ最適化: -0.02%

**失敗した試み**:
- Phase 3（統計量特徴量）: +1.21%悪化
- Phase 2.5（厳選特徴量）: CV時点で悪化

---

## 結論

**最終スコア 0.39810は以下の要素の組み合わせで達成**:

1. ✅ **ドメイン知識**: Casual/Registered分離
2. ✅ **シンプルさ**: 50の厳選された特徴量
3. ✅ **保守的なパラメータ**: 過学習の防止
4. ✅ **アンサンブル**: 予測の安定化

**最も重要な学び**:
> 複雑な手法より、問題の本質を捉えたシンプルなアプローチが勝る

**Kaggleコンペティションの本質**:
- アルゴリズムの知識
- ドメイン知識
- データ分析スキル
- 試行錯誤と検証
- これら全ての組み合わせ

---

## 謝辞

このプロジェクトを通じて、機械学習の実践的なスキルと、失敗から学ぶことの重要性を理解することができました。

**特に重要だった失敗**:
- Phase 3の過学習 → CV-Kaggle乖離の重要性を学んだ
- ラグ特徴量の失敗 → testデータの特性を考慮する重要性
- Phase 2.5の失敗 → シンプルイズベストの再確認

**成功の鍵**:
- 諦めずに複数のアプローチを試す
- 各試行から学びを得る
- データの本質を理解する努力
