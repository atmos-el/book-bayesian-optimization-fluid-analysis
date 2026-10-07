# Optunaによる2次元ベイズ最適化

Branin関数をOptunaの`GPSampler`で最小化する最小例です。

```bash
uv sync
uv run python optimize.py
```

30試行の探索位置と最良値履歴を`results/branin_search.png`へ保存します。最初の4試行はランダム初期点、その後はガウス過程による提案です。さらに、探索途中3時点の予測平均、予測分散、logEIと次の提案点を`results/branin_gp_snapshots.png`へ保存します。この診断図の生成部分だけは、実際の提案時点のモデルを表示するためOptunaの非公開APIを参照します。

ガウス過程回帰の説明に使う1次元回帰図は、NumPyとSciPyによる最小実装から生成します。

```bash
uv run python gp_regression.py
```

RBFカーネルの信号標準偏差、長さ尺度、ノイズ標準偏差を周辺尤度最大化で推定します。得られた事後平均と95%信用区間、その予測分布から計算したEIと次の評価点を、`results/gp_and_acquisition.png`へ一枚の図として保存します。

第1章の「山登り型」と「鳥瞰型」の概念図は次のコマンドで生成します。

```bash
uv run python exploration_concept.py
```

複数の極大点を持つ仮想性能分布、局所改善の経路、初期サンプリングから有望領域へ評価を集中させる流れを`results/design_exploration_concept.png`へ保存します。
