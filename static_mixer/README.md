# 2D static mixer: OpenFOAM parameter study

上壁・下壁それぞれ3〜6枚のバッフルを持つ2D静的ミキサーを、Docker版 OpenFOAM で解析します。
流れ場を `simpleFoam`、混合を表す受動スカラーを `scalarTransport` function object で連成反復し、
バッフル長と上下ずれ率に対する混合度–圧力損失のトレードオフを可視化します。

## クイックスタート

```bash
cd examples/static_mixer
uv sync                         # Gmshなどの依存関係をuv.lockどおりに導入
uv run python -m static_mixer.main # 最小の単一ケース実行例
uv run python -m static_mixer.optuna_bo opt_config.json # Optuna BO
uv run python -m static_mixer.optuna_bo opt_config_unconstrained.json # 制約なし比較
uv run python -m static_mixer.main --config case_config_no_baffles.json --case studies/no-baffles-baseline
uv run python -m static_mixer.gpr_phase_exploration # GP再利用と位相差の追加CAE
```

各ケースは入力を直下の`input.json`、形状を`geometry/`、OpenFOAMケースとログを`foam/`、
評価値とPNGを`evaluation/`に保存します。各ケースでは
OpenFOAMの`purgeWrite`により最新ステップと10ステップ前の2世代だけを保持します。

BOは最適化実行ごとに`studies/<study-name>/`を作ります。ケースはその中の`runs/`、
集約結果とOptunaの再開用DBはStudy直下へ保存されます。標準の集約出力は
`bo_samples.csv`と`bo_tradeoff.png`です。

```text
studies/static-mixer-bo-64-m080-penalty/
├── runs/
│   ├── bo_00001/
│   └── ...
├── bo_samples.csv
├── bo_tradeoff.png
└── study.db
```

```bash
touch runs/baseline-gmsh/foam/baseline.foam
paraview runs/baseline-gmsh/foam/baseline.foam
```

## 設定

`case_config.json`が形状・物性・計算条件、`opt_config.json`がStudy条件と設計変数の
探索範囲を保持します。ケース設定の主な値は次の通りです。

標準の`opt_config.json`は、書籍の保存済みデータに合わせて混合指数0.80を制約値とし、初期8 Trial、適応56 Trialの合計64 Trialを実行します。制約未達Trialには違反量に応じた目的値ペナルティを与え、適応探索を実行可能領域へ優先的に向けます。CSVに保存する圧力損失は実測値のままです。解析例外が発生したTrialは`FAIL`として記録され、代理モデルの学習対象から除外されます。

`opt_config_unconstrained.json`は同じ64 Trialを圧力損失だけで探索する比較用設定です。`case_config_no_baffles.json`は探索範囲外の羽根長さ0を評価する参照Caseで、代表物理場の比較にだけ使用し、最適化Studyのサンプルには加えません。

- 流路: 幅 `W=0.04 m`、全長 `9W`（入口助走`2W`＋配置区間`5W`＋出口助走`2W`）
- `baffle_count`: 上下各3–6枚。配置区間内で均等配置
- `baffle_first_length`: 最前列バッフル長さ／幅（0–0.4）
- `baffle_last_length`: 最後列バッフル長さ／幅（0–0.4）。中間は線形補間
- `baffle_stagger`: 上下ずれ率（0=整列、1=半ピッチの完全交互配置）
- `baffle_angle`: 垂直から下流側への傾斜角度（0–45 degree）
- バッフル厚さ: 2 mm
- 出口速度: 0.01 m/s 固定
- 水相当: 動粘度 1e-6 m2/s、スカラー拡散係数 1e-9 m2/s
- 求解: 1ケースずつ実行し、各ケースの`simpleFoam`をMPI 8並列

出口速度固定条件は `outlet` で `U=fixedValue` とし、質量流量を一致させるため入口速度も同値に固定しています。
圧力は全開口で `zeroGradient`、領域内の1セルを基準圧力にしています。
入口は上半分を `T=1`、下半分を `T=0` として混合を定量化します。

混合度は出口断面のface値を算術平均した標準偏差から
`mixing_index = 1 - sigma/sigma_unmixed` と定義します（1が完全混合）。
圧損は運動圧 `p` を密度1000 kg/m3で Pa に換算した入口–出口差です。
評価と長さ方向プロファイルには、幅方向全体の断面混合指数を標準で使用します。

## 最小の単一ケース例

```bash
uv run python -m static_mixer.main \
  --config case_config.json \
  --case runs/example
```

`main`は設定を読み、形状生成、OpenFOAM計算、評価を順に実行する最小サンプルです。
形状や解析条件を変える場合は、別の設定JSONを`--config`へ渡します。

Python APIでは次のパイプラインとして利用できます。

```python
import json
from pathlib import Path

from static_mixer import Case, Evaluator, GeometryBuilder, Solver

with open("case_config.json") as file:
    config = json.load(file)

case = Case.from_config(Path("runs/example"), config)
GeometryBuilder().build(case)
Solver().run(case)
metrics = Evaluator().run(case)
```

`Case.from_config()`はJSONの設定を`Geometry`と`SolverConfig`へ変換し、ケースディレクトリと`input.json`を作ります。`GeometryBuilder.build(case)`は二次元断面を固定パス`geometry/geometry.geo_unrolled`へ保存します。

`Solver.mesh()`は形状ファイルを読み込み、二次元断面を奥行き方向へ1層押し出して`foam/mixer.msh`を生成し、`gmshToFoam`で変換します。設定中の形状ファイル名は`geometry/`基準、メッシュファイル名とVTKディレクトリ名は`foam/`基準です。
`nx`, `ny` は目標要素寸法を決めるために使われます。定量検討前には値を増やして格子収束を確認してください。

## テンプレート構成

```text
case_config.json         形状・物性・境界条件・反復数
opt_config.json          Study条件と設計変数の探索範囲
src/static_mixer/main.py       単一ケースの最小実行例
src/static_mixer/optuna_bo.py  Optunaによる制約付きベイズ最適化
src/static_mixer/geometry.py       GeometryとGeometryBuilder
src/static_mixer/case.py       Case（ケースディレクトリと確定入力）
src/static_mixer/solver.py     SolverとOpenFOAM辞書生成・実行
src/static_mixer/evaluator.py        1ケースの評価と可視化
src/static_mixer/optimization_visualization.py 複数ケースの最適化結果を比較可視化
runs/                    単一ケース実行の出力
studies/                 BO Studyごとのruns、集約結果、Optuna DB
```
