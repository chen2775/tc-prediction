# Tc prediction · V1

用化学式估计超导转变温度（K）。输入可以是单个化学式，也可以是多种候选组成。这个仓库仅保留 V1 温度回归代码、运行说明和示例。训练数据、历史测试集、模型权重及分类模型均留在本机。

## 不需要权重的示例

建议使用 Python 3.12 和独立虚拟环境。在项目根目录运行以下命令。

```bash
python -m pip install -r requirements.txt
python predict.py --features-only La5Ni4O13 La2.1Sm2.9Ni4O13 MgB2
python -m unittest -v test_v1
```

第一条示例命令会列出特征维数、元素种类数和化学计量总数。这个步骤只解析化学式，不会加载权重、训练模型或给出温度。

```text
formula,n_features,n_elements,total_atoms
La5Ni4O13,135,3,22.0
La2.1Sm2.9Ni4O13,135,4,22.0
MgB2,135,2,3.0
```

特征包括 118 个元素原子分数和 17 个统计量。化学式应给出具体计量数，如 `La2.1Sm2.9Ni4O13`。请保持化学式的倍数写法一致。`La5Ni4O13` 和 `La10Ni8O26` 的原子分数相同，但总原子数等特征不同，估计值可能不同。

## 使用本地权重

只加载自己生成或已核实可信的 joblib 文件。反序列化可能执行文件内的代码。以下命令假设本地文件名为 `local/model.joblib`。

```bash
python predict.py --trusted-model local/model.joblib La5Ni4O13 La2.1Sm2.9Ni4O13
```

可以添加 `--sha256` 和事先取得的文件摘要。程序先检查 135 个特征的顺序，再用权重包自带的测试特征核对已保存的预测值，最后输出候选式和温度。这项核对用于发现运行环境或权重不匹配，不能替代独立验证。依赖清单针对代码检查环境，旧权重可能需要保存时使用的软件版本。

## 用自己的数据训练

准备 UTF-8 编码的 `local/train.csv`，首行为 `formula,Tc`。每行给出一个化学式和以 K 为单位的转变温度。脚本保留正温记录，对相同化学式字符串取最高值，并单独记录无法解析的化学式。请使用新的本地输出目录，避免覆盖已有结果。

```bash
python tc_v1_train_predict_all_in_one.py --data local/train.csv --out_dir local/run01 --model_out local/run01/model.joblib --candidates La5Ni4O13 La2.1Sm2.9Ni4O13
```

脚本以 2023 为随机种子，先留出 10% 的行做测试，再从余下样本中留出 10% 做验证。默认按验证集 R² 在 Extra Trees、随机森林和直方图梯度提升回归器之间选择，合并训练集与验证集重新拟合后评估测试集。若只训练 Extra Trees，可加 `--fixed_model extra_trees`。可用 `--help` 查看外部验证和绘图选项。

训练会生成模型、测试预测、候选预测和评价指标。模型包内含测试特征、样本化学式与标签，请将其与原始数据一起保存在本地。仓库的 `.gitignore` 使用文件白名单，新文件默认不跟踪。

## 解释结果

- 训练按行拆分，同一材料族或相同特征向量可能跨分区。新拟合的指标取决于输入顺序和环境，不能据此推断对新材料族的泛化性能。
- 模型不区分相同配比下的不同晶体结构，也没有压力或制备条件输入。估计温度可用于比较候选组成，不能判定某个晶相是否超导。
- `tc_v1_train_predict_all_in_one.py` 和 `v1_features.py` 沿用 V1 原始训练与特征实现。`predict.py` 提供本地预测和特征检查入口。`test_v1.py` 使用示例化学式和模拟输出进行检查，无需读取研究数据。
