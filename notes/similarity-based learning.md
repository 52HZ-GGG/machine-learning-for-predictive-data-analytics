# 基于相似性的学习 学习笔记

> 覆盖：相似性学习的大思想、特征空间、距离度量（Euclidean / Manhattan / Minkowski）、最近邻算法、Voronoi 剖分与决策边界、k 近邻、距离加权 kNN、数据归一化、连续目标预测、其他相似度度量（Russel-Rao / Sokal-Michener / Jaccard / Cosine / Mahalanobis）、维度灾难与特征选择（FSS / BSS）、高效内存检索（k-d 树）
>
> 对应课件：5-Similarity-based Learning (A)(B)；教材 Section 5.1~5.5

**总主线：**

```text
相似性学习的大思想（看历史上最像的那个，照抄结论）
    → 特征空间：把每个实例映射成空间中的一个点
    → 距离度量：Euclidean / Manhattan / Minkowski
    → 最近邻算法（1-NN）
    → 对噪声敏感 → k 近邻（多数投票）
    → 距离加权 k 近邻（按 1/dist² 投票）
    → 量纲问题 → 数据归一化
    → 连续目标 → 返回邻域均值（回归）
    → 其他相似度：二元索引 / Cosine / Mahalanobis
    → 维度灾难 → 特征选择（FSS / BSS）
    → 大数据检索慢 → k-d 树
    → 总结
```

---

## 1. 大思想（The Big Idea）

**相似性学习的基本信念：**

> 做预测最好的办法，就是看看过去什么做法行得通，然后再做一次同样的事。
> （the best way to make a prediction is to simply look at what has worked well in the past and predict the same thing again）

### 1.1 鸭嘴兽的故事（课件的引子）

1798 年，HMS Calcutta 号的 David Collins 中校在新南威尔士 Hawkesbury 河一带探险。一名士兵报告说在河边见到一只奇怪的动物，描述是：

- 有**蹼足**（webbed feet）
- 有**鸭嘴一样的喙**（duck-bill snout）
- 会**低吼**（growled）

为了判断第二天接近它是否危险，你把它的特征和你记忆中的动物做比对（Table 5.1）：

| 特征匹配情况 | 结论 |
|---|---|
| 蹼足 + 鸭嘴 → 很像**鸭子** | 记忆中最相似的动物是鸭子 |
| 会低吼 → 又不像鸭子 | 但低吼这个特征无法解释 |

**如果按最近邻推理，你会把它归类为「鸭子」——这就是相似性学习的全部逻辑：**

> 要给某个东西分类，就在记忆中搜出最相似的实例，然后把它标成和那个最相似实例一样的类。
> （search your memory to find things that are similar and label it with the same class as the most similar thing）

实现这个思路最简单、最著名的算法，就叫**最近邻算法（nearest neighbor algorithm）**。

### 1.2 这背后的归纳偏置（inductive bias）

> **相似的实例（描述特征相近）属于同一类。**

这也是第 1 章说的：学习算法靠「训练数据 + 归纳偏置」两个信息源来对抗不适定问题。相似性学习的偏置就是「相近 ⇒ 同类」。

---

## 2. 两个基础概念

相似性学习的两个基石：

1. **特征空间（feature space）**
2. **相似度度量（similarity metrics）**

### 2.1 特征空间（Feature Space）

> **特征空间**：一个抽象的 $m$ 维空间，把 ABT 中的每一个描述特征当作一根坐标轴，由此建立参照系。

- $m$ = 描述特征的个数
- 数据集中的每个实例，按其描述特征取值被映射成空间中的**一个点**
- 于是「实例之间的相似」就变成了「点之间的距离」

**示例（运动员选秀数据集 Table 5.2）：** 只有 SPEED 和 AGILITY 两个描述特征，所以是一个二维特征空间；每个运动员是一个点，颜色/符号表示目标 `DRAFT`（是否被选中）。

| ID | SPEED | AGILITY | DRAFT | ID | SPEED | AGILITY | DRAFT |
|---:|---:|---:|---|---:|---:|---:|---|
| 1 | 2.50 | 6.00 | No | 11 | 2.00 | 2.00 | No |
| 2 | 3.75 | 8.00 | No | 12 | 5.00 | 2.50 | No |
| 3 | 2.25 | 5.50 | No | 13 | 8.25 | 8.50 | No |
| 4 | 3.25 | 8.25 | No | 14 | 5.75 | 8.75 | Yes |
| 5 | 2.75 | 7.50 | No | 15 | 4.75 | 6.25 | Yes |
| 6 | 4.50 | 5.00 | No | 16 | 5.50 | 6.75 | Yes |
| 7 | 3.50 | 5.25 | No | 17 | 5.25 | 9.50 | Yes |
| 8 | 3.00 | 3.25 | No | 18 | 7.00 | 4.25 | Yes |
| 9 | 4.00 | 4.00 | No | 19 | 7.50 | 8.00 | Yes |
| 10 | 4.25 | 3.75 | No | 20 | 7.25 | 5.75 | Yes |

（Yes = 7 个，No = 13 个）

![alt text](./photos/Feature%20space%20plot.png)

### 2.2 度量必须满足的四条公理

> **相似度度量（similarity metric）**：依据特征空间来衡量两个实例之间相似程度的函数。

数学上，一个函数 $metric(\mathbf a,\mathbf b)$ 要被称为**度量（metric）**，必须满足四条：

| 编号 | 名称 | 条件 |
|---|---|---|
| 1 | **非负性** Non-negativity | $metric(\mathbf a,\mathbf b) \ge 0$ |
| 2 | **同一性** Identity | $metric(\mathbf a,\mathbf b) = 0 \iff \mathbf a = \mathbf b$ |
| 3 | **对称性** Symmetry | $metric(\mathbf a,\mathbf b) = metric(\mathbf b,\mathbf a)$ |
| 4 | **三角不等式** Triangular Inequality | $metric(\mathbf a,\mathbf b) \le metric(\mathbf a,\mathbf c) + metric(\mathbf b,\mathbf c)$ |

**注意：** 不满足全部四条公理的相似度函数，严格来说只能叫**索引（index）**，不能叫 metric。后面 9.1 节会用到这个区分。

---

## 3. 距离度量（Distance Metrics）

### 3.1 欧氏距离（Euclidean Distance）

最著名的距离度量，计算两点之间**直线**的长度。

$m$ 维特征空间中两个实例 $\mathbf a$ 和 $\mathbf b$ 的欧氏距离：

$$
dist_{Euclidean}(\mathbf a,\mathbf b)=\sqrt{\sum_{i=1}^{m}\left(\mathbf a[i]-\mathbf b[i]\right)^2}
\tag{5.1}
$$

**例（Table 5.2 中的 d12 与 d5）：**

- $d_{12}$：SPEED = 5.00，AGILITY = 2.50
- $d_{5}$：SPEED = 2.75，AGILITY = 7.50

$$
\begin{aligned}
dist_{Euclidean}(d_{12},d_5)
&=\sqrt{(5.00-2.75)^2+(2.50-7.50)^2}\\
&=\sqrt{2.25^2+(-5.00)^2}\\
&=\sqrt{5.0625+25}\\
&=\sqrt{30.0625}\\
&=5.4829
\end{aligned}
$$

### 3.2 曼哈顿距离（Manhattan / Taxi-cab Distance）

也叫出租车距离：只能沿街道横竖走，不能穿墙走直线。

$$
dist_{Manhattan}(\mathbf a,\mathbf b)=\sum_{i=1}^{m}abs\left(\mathbf a[i]-\mathbf b[i]\right)
\tag{5.2}
$$

其中 $abs()$ 表示取绝对值。

**例（同上两个实例）：**

$$
\begin{aligned}
dist_{Manhattan}(d_{12},d_5)
&=abs(5.00-2.75)+abs(2.50-7.50)\\
&=2.25+5.00\\
&=7.25
\end{aligned}
$$

![alt text](./photos/Manhattan%20and%20Euclidean%20distance.png)

### 3.3 闵可夫斯基距离（Minkowski Distance）

欧氏距离和曼哈顿距离其实是**同一个家族**的两个特例：

$$
dist_{Minkowski}(\mathbf a,\mathbf b)=\left[\sum_{i=1}^{m}abs\left(\mathbf a[i]-\mathbf b[i]\right)^{p}\right]^{\frac{1}{p}}
\tag{5.3}
$$

| 参数 $p$ | 得到的度量 |
|---|---|
| $p=1$ | **曼哈顿距离** |
| $p=2$ | **欧氏距离** |
| 一般 $p$ | 闵可夫斯基距离 |

**$p$ 的含义（重要）：** $p$ 越大，**取值差异大的那些特征越被强调**——因为差值被 raise 到了 $p$ 次幂。

> 也就是说，相似性模型给出的预测结果，会随你选用的闵可夫斯基距离（$p = 1, 2, \dots, \infty$）而变化。

### 3.4 到底该选哪个？

- 欧氏距离和曼哈顿距离是最常用的两个闵可夫斯基类度量。
- **计算角度**：曼哈顿距离略有优势（不需要平方与开方），数据量极大时这个优势会变得重要。
- **实用性角度**：欧氏距离通常作为**默认选择**。

---

## 4. 标准方法：最近邻算法（The Nearest Neighbor Algorithm）

### 4.1 算法本身

```text
Require: 一组训练实例
Require: 一个待分类的查询实例 q

1. 遍历内存中的所有实例，找出在特征空间中离 q 最近的那个实例
2. 把 q 的预测值设为该最近邻的目标特征取值
```

**一句话：** 1-NN 模型不是「学一个全局函数」，而是把**整个训练集原样存起来**，预测时现场查表。

### 4.2 完整示例：该不该选这个运动员？

**问题：** 一个运动员 SPEED = 6.75，AGILITY = 3.00，是否该选他（Draft）？

把查询放到特征空间里，计算它到 Table 5.2 中每个实例的欧氏距离（Table 5.3）：

| ID | SPEED | AGILITY | DRAFT | Dist. | | ID | SPEED | AGILITY | DRAFT | Dist. |
|---:|---:|---:|---|---:|---|---:|---:|---:|---|---:|
| **18** | **7.00** | **4.25** | **yes** | **1.27** | | 11 | 2.00 | 2.00 | no | 4.85 |
| 12 | 5.00 | 2.50 | no | 1.82 | | 19 | 7.50 | 8.00 | yes | 5.06 |
| 10 | 4.25 | 3.75 | no | 2.61 | | 3 | 2.25 | 5.50 | no | 5.15 |
| 20 | 7.25 | 5.75 | yes | 2.80 | | 1 | 2.50 | 6.00 | no | 5.20 |
| 9 | 4.00 | 4.00 | no | 2.93 | | 13 | 8.25 | 8.50 | no | 5.70 |
| 6 | 4.50 | 5.00 | no | 3.01 | | 2 | 3.75 | 8.00 | no | 5.83 |
| 8 | 3.00 | 3.25 | no | 3.76 | | 14 | 5.75 | 8.75 | yes | 5.84 |
| 15 | 4.75 | 6.25 | yes | 3.82 | | 5 | 2.75 | 7.50 | no | 6.02 |
| 7 | 3.50 | 5.25 | no | 3.95 | | 4 | 3.25 | 8.25 | no | 6.31 |
| 16 | 5.50 | 6.75 | yes | 3.95 | | 17 | 5.25 | 9.50 | yes | 6.67 |

**最近邻是 $d_{18}$（距离 1.27），其 DRAFT = yes → 预测：应该选他。**

（可以把 `Dist.` 一列当作「可疑度排序表」，这和第 2 章的车险欺诈「按分数排队调查」是同一个逻辑。）

### 4.3 Voronoi 剖分与决策边界

最近邻算法的行为可以用几何语言完全刻画：

| 术语 | 定义 |
|---|---|
| **Voronoi 剖分（Voronoi tessellation）** | 把整个空间切分成若干区域，每个区域归一个训练实例所有；区域内任意点到该实例的距离都小于到其它任何实例的距离 |
| **Voronoi 区域（Voronoi region）** | 归属于某个训练实例的区域 = 「预测结果由该实例决定」的全部查询的集合 |
| **决策边界（decision boundary）** | 特征空间中「会预测出不同目标水平」的区域之间的分界线 |

- 每个 Voronoi 区域都是一个**局部模型（local model）**
- 1-NN 把无数个局部模型拼起来，得到一个**隐式的全局模型（implicit global model）**
- 把目标水平相同的相邻 Voronoi 区域合并，就得到最终的决策边界

![alt text](./photos/Voronoi%20tessellation.png)

### 4.4 好处：新数据可以立刻吃掉

最近邻算法的一大优点是**更新模型极其容易**——只要把新实例加进训练集，模型就自动更新了，不需要重新训练。

**例：** 上面那个运动员（SPEED = 6.75，AGILITY = 3.00，实际被选中了）被追加进数据集，成为 $d_{21}$（Table 5.4 共 21 个实例）。

| ID | SPEED | AGILITY | DRAFT | ID | SPEED | AGILITY | DRAFT |
|---:|---:|---:|---|---:|---:|---:|---|
| 1 | 2.50 | 6.00 | no | 12 | 5.00 | 2.50 | no |
| 2 | 3.75 | 8.00 | no | 13 | 8.25 | 8.50 | no |
| 3 | 2.25 | 5.50 | no | 14 | 5.75 | 8.75 | yes |
| 4 | 3.25 | 8.25 | no | 15 | 4.75 | 6.25 | yes |
| 5 | 2.75 | 7.50 | no | 16 | 5.50 | 6.75 | yes |
| 6 | 4.50 | 5.00 | no | 17 | 5.25 | 9.50 | yes |
| 7 | 3.50 | 5.25 | no | 18 | 7.00 | 4.25 | yes |
| 8 | 3.00 | 3.25 | no | 19 | 7.50 | 8.00 | yes |
| 9 | 4.00 | 4.00 | no | 20 | 7.25 | 5.75 | yes |
| 10 | 4.25 | 3.75 | no | **21** | **6.75** | **3.00** | **yes** |
| 11 | 2.00 | 2.00 | no | | | | |

加了这一行，Voronoi 剖分被重新切割，决策边界随之改变——**新知识即时生效**。

---

## 5. 尾声（Epilogue）：这个故事暴露了监督学习的两个根本假设

第二天你亲自见到了那只动物，发现**它绝对不是鸭子——它是鸭嘴兽**。

> 你们是第一批见到鸭嘴兽的欧洲人。

这个结尾illustrate了监督机器学习的两个重要且相关的方面：

**1. 平稳性假设（stationarity assumption）**

> 监督机器学习假设**数据不随时间变化（保持平稳）**。

过去的数据分布 = 未来的数据分布，学习才有意义。鸭嘴兽故事里，「记忆中的动物库」是可以被现实推翻的。

**2. 分类模型只能在训练集出现过的类之间做区分**

> 监督学习产生的是「区分训练数据中已存在的那些类」的模型。

如果模型是在狮子、青蛙、鸭子之间训练出来的，那么**无论查询实际是什么，它都只会输出狮子 / 青蛙 / 鸭子**——哪怕查询是鸭嘴兽。

**启示：** 模型是封闭世界的（closed-world）。遇到训练集里没有的新类别，模型不会说「我不知道」，只会硬塞进已有的类里。这和「概念漂移（concept drift）」是同一类风险。

---

## 6. 处理噪声：k 近邻（k Nearest Neighbor）

### 6.1 为什么 1-NN 怕噪声

> 最近邻算法本质上是一组**以单个实例定义的局部模型**。

后果：

- 任何**描述错误或标签错误**的训练实例，都会变成一个错误的局部模型 → 直接导致错误的预测
- 一个孤立的噪声点，会在 Voronoi 剖分中挖出一块只属于它自己的「飞地」

**最直接的缓解思路：稀释算法对单个（可能有噪声的）实例的依赖。**

### 6.2 k 近邻模型

> **k 近邻模型**：用距离查询 $\mathbf q$ 最近的 $k$ 个邻居进行**多数投票**来决定预测的目标水平。

$$
\mathbf M_k(\mathbf q)=\underset{l\,\in\,levels(\mathbf t)}{\arg\max}\sum_{i=1}^{k}\delta(t_i,l)
\tag{5.4}
$$

其中 $\delta(t_i,l)$ 是**克罗内克 δ 函数（Kronecker delta function）**：

$$
\delta(i,j)=
\begin{cases}
1, & i=j\\
0, & i\neq j
\end{cases}
$$

**读法：** 对每个候选目标水平 $l$，数一数 $k$ 个邻居里有多少个的标签正好是 $l$，取票数最多的那个。

### 6.3 $k$ 的权衡（永远的 trade-off）

| $k$ 取值 | 风险 | 术语 |
|---|---|---|
| **太小**（如 $k=1$） | 对数据中的噪声敏感 | **过拟合（overfitting）** |
| **太大** | 丢掉数据的真实模式 | **欠拟合（underfitting）** |

![alt text](./photos/Decision%20boundaries%20with%20different%20k.png)

**观察：** $k$ 增大 → 决策边界逐渐变平滑、变得「不那么锯齿」；但 $k$ 过大时，边界会退化成一个粗糙的大分区，少数类的区域被吞掉。

### 6.4 不平衡数据集（Imbalanced Dataset）的额外麻烦

> **不平衡数据集**：某一目标水平的实例数量显著多于另一水平的数据集。

- 这种情况下，$k$ 增大时，**多数类的目标水平会逐渐主导整个特征空间**
- 例：99% 是 No、1% 是 Yes，$k$ 取很大时，几乎任何查询的邻域都被 No 淹没

**怎么办？**

1. **最常用的做法**：做评估实验（evaluation experiments），试不同的 $k$，选表现最好的那个
2. **另一个思路**：改用**加权 k 近邻**

### 6.5 距离加权 k 近邻（Distance Weighted k Nearest Neighbor）

核心思想：**近的邻居说话分量更大。**

每个邻居 $d$ 的投票权重 = 它与查询 $\mathbf q$ 之间距离平方的倒数：

$$
w(\mathbf q,\mathbf d)=\frac{1}{dist(\mathbf q,\mathbf d)^2}
\tag{5.5}
$$

加权 k 近邻模型：

$$
\mathbf M_k(\mathbf q)=\underset{l\,\in\,levels(\mathbf t)}{\arg\max}\sum_{i=1}^{k}\ \frac{1}{dist(\mathbf q,\mathbf d_i)^2}\times\delta(t_i,l)
\tag{5.6}
$$

**带来的两个好处：**

1. **$k$ 可以直接设成训练集的全部大小** —— 把所有实例都纳入预测。因为离得很远的实例权重自然趋近于 0，不会干扰结论，「丢掉真实模式」的问题就不那么尖锐了。
2. **决策边界更平滑** —— 往往意味着模型对目标水平之间的过渡刻画得更好。

![alt text](./photos/Weighted%20kNN%20decision%20boundary.png)

**但仍有代价 / 局限：**

- 加权也**不能消除**噪声：课件指出，右上角那块区域仍然被判为 No——**处理数据集中的噪声没有银弹（no silver bullet）**。加权只是降低了噪声实例的影响。
- 数据集**极度不平衡**时，即使加权，多数类仍可能主导。
- 数据集**非常大**时，「计算查询到所有训练实例的距离平方的倒数」的计算代价可能高到不可行。

---

## 7. 数据归一化（Data Normalization）

### 7.1 问题：量纲不同导致某些特征「一个人说了算」

**场景：** 某金融机构要做直营营销（direct marketing），向客户推销养老金产品。用欧氏距离的最近邻模型预测「哪些客户最可能响应」。

数据集（Table 5.5）：

| ID | SALARY | AGE | PURCH | ID | SALARY | AGE | PURCH |
|---:|---:|---:|---|---:|---:|---:|---|
| 1 | 53,700 | 41 | No | 6 | 55,900 | 57 | Yes |
| 2 | 65,300 | 37 | No | 7 | 48,600 | 26 | No |
| 3 | 48,900 | 45 | Yes | 8 | 72,800 | 60 | Yes |
| 4 | 64,800 | 49 | Yes | 9 | 45,300 | 34 | No |
| 5 | 44,200 | 30 | No | 10 | 73,200 | 52 | Yes |

**查询：** $\langle \text{SALARY} = 56{,}000,\ \text{AGE} = 35\rangle$

用欧氏距离算出到每个实例的距离（Table 5.6，两列分别是「两个特征都用」和「只用其中一个特征」时的距离/邻居排名）：

| ID | SALARY | AGE | Purch. | Dist.(Salary+Age) | Dist.(Salary Only) | Dist.(Age Only) |
|---:|---:|---:|---|---:|---:|---:|
| 1 | 53,700 | 41 | No | 2,300.0078 | 2,300 | 6 |
| 2 | 65,300 | 37 | No | 9,300.0002 | 9,300 | 2 |
| 3 | 48,900 | 45 | Yes | 7,100.0070 | 7,100 | 10 |
| 4 | 64,800 | 49 | Yes | 8,800.0111 | 8,800 | 14 |
| 5 | 44,200 | 30 | No | 11,800.0011 | 11,800 | 5 |
| **6** | **55,900** | **57** | **Yes** | **102.3914** | **100** | 22 |
| 7 | 48,600 | 26 | No | 7,400.0055 | 7,400 | 9 |
| 8 | 72,800 | 60 | Yes | 16,800.0186 | 16,800 | 25 |
| 9 | 45,300 | 34 | No | 10,700.0000 | 10,700 | 1 |
| 10 | 73,200 | 52 | Yes | 17,200.0084 | 17,200 | 17 |

**观察到的怪异之处：**

- 两个特征都用时，最近邻是 $d_6$ → 预测 **Yes**
- 只用 SALARY 时，最近邻还是 $d_6$ → **Yes**
- 但只用 AGE 时，最近邻是 $d_9$ → **No**

**原因：** SALARY 的取值在 44,200 ~ 73,200（跨度 29,000），AGE 只有 26 ~ 60（跨度 34）。两者量纲差了三数量级，**SALARY 项完全盖过了 AGE 项**（距离里 SALARY 的贡献是几千，AGE 的贡献只有几十）。

> 这等价于说：**两个特征的方差不同**，方差大的特征在距离计算中天然占主导。

### 7.2 解法：范围归一化（Range Normalization）

$$
a_i'=\frac{a_i-\min(a)}{\max(a)-\min(a)}\times(high-low)+low
$$

（这就是第 3 章数据准备里讲的归一化公式，此处是它在 kNN 语境下的动机。）

**举例：对 Table 5.5 的 $d_1$ 做 $[0,1]$ 范围归一化**

$$
\text{SALARY}:\ \left(\frac{53{,}700-44{,}200}{73{,}200-44{,}200}\right)\times(1.0-0.0)+0=0.3276
$$

$$
\text{AGE}:\ \left(\frac{41-26}{60-26}\right)\times(1.0-0.0)+0=0.4412
$$

归一化后再算距离（Table 5.7）：

| ID | SALARY' | AGE' | Purch. | Dist.(both) | Dist.(Salary) | Dist.(Age) |
|---:|---:|---:|---|---:|---:|---:|
| **1** | **0.3276** | **0.4412** | **No** | **0.1935** | 0.0793 | 0.17647 |
| 2 | 0.7276 | 0.3235 | No | 0.3260 | 0.3207 | 0.05882 |
| 3 | 0.1621 | 0.5588 | Yes | 0.3827 | 0.2448 | 0.29412 |
| 4 | 0.7103 | 0.6765 | Yes | 0.5115 | 0.3034 | 0.41176 |
| 5 | 0.0000 | 0.1176 | No | 0.4327 | 0.4069 | 0.14706 |
| 6 | 0.4034 | 0.9118 | Yes | 0.6471 | 0.0034 | 0.64706 |
| 7 | 0.1517 | 0.0000 | No | 0.3677 | 0.2552 | 0.26471 |
| 8 | 0.9862 | 1.0000 | Yes | 0.9361 | 0.5793 | 0.73529 |
| 9 | 0.0379 | 0.2353 | No | 0.3701 | 0.3690 | 0.02941 |
| 10 | 1.0000 | 0.7647 | Yes | 0.7757 | 0.5931 | 0.50000 |

**归一化后最近邻变成了 $d_1$（0.1935）→ 预测 No。** 结论完全反转。

> **重点结论：**
> 「归一化对几乎所有机器学习算法都很重要，不只是最近邻！」
> —— 课件原话。任何基于距离 / 基于数值大小的模型都要做。

---

## 8. 预测连续目标（Predicting Continuous Targets）

### 8.1 从分类到回归：把投票换成求均值

k 近邻方法很容易改造为处理**连续目标特征**：

> 返回邻域内的**平均值**。

$$
\mathbf M_k(\mathbf q)=\frac{1}{k}\sum_{i=1}^{k}t_i
\tag{5.7}
$$

（分类时是「多数投票」，回归时是「算术平均」——这和集成学习里的聚合规则是同一个思路。）

### 8.2 完整示例：稀有威士忌的拍卖定价

**场景：** 我们是稀有威士忌经销商，想为一瓶即将拍卖的威士忌定一个底价（reserve price）。用 kNN 模型，根据历史上相似酒瓶的成交价来预测价格。

**查询：** 一瓶**陈年 2 年**、杂志评分 **5 分**（满分 5）的威士忌。

原始数据（Table 5.8）：

| ID | AGE | RATING | PRICE | ID | AGE | RATING | PRICE |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 2 | 30.00 | 11 | 19 | 5 | 500.00 |
| 2 | 12 | 3.5 | 40.00 | 12 | 6 | 4.5 | 200.00 |
| 3 | 10 | 4 | 55.00 | 13 | 8 | 3.5 | 65.00 |
| 4 | 21 | 4.5 | 550.00 | 14 | 22 | 4 | 120.00 |
| 5 | 12 | 3 | 35.00 | 15 | 6 | 2 | 12.00 |
| 6 | 15 | 3.5 | 45.00 | 16 | 8 | 4.5 | 250.00 |
| 7 | 16 | 4 | 70.00 | 17 | 10 | 2 | 18.00 |
| 8 | 18 | 3 | 85.00 | 18 | 30 | 4.5 | 450.00 |
| 9 | 18 | 3.5 | 78.00 | 19 | 1 | 1 | 10.00 |
| 10 | 16 | 3 | 75.00 | 20 | 4 | 3 | 30.00 |

**注意：AGE 范围 0~30，RATING 范围 1~5，量纲不同 → 先做 $[0,1]$ 范围归一化**（Table 5.9）：

| ID | AGE' | RATING' | PRICE | ID | AGE' | RATING' | PRICE |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.0000 | 0.25 | 30.00 | 11 | 0.6333 | 1.00 | 500.00 |
| 2 | 0.4000 | 0.63 | 40.00 | 12 | 0.2000 | 0.88 | 200.00 |
| 3 | 0.3333 | 0.75 | 55.00 | 13 | 0.2667 | 0.63 | 65.00 |
| 4 | 0.7000 | 0.88 | 550.00 | 14 | 0.7333 | 0.75 | 120.00 |
| 5 | 0.4000 | 0.50 | 35.00 | 15 | 0.2000 | 0.25 | 12.00 |
| 6 | 0.5000 | 0.63 | 45.00 | 16 | 0.2667 | 0.88 | 250.00 |
| 7 | 0.5333 | 0.75 | 70.00 | 17 | 0.3333 | 0.25 | 18.00 |
| 8 | 0.6000 | 0.50 | 85.00 | 18 | 1.0000 | 0.88 | 450.00 |
| 9 | 0.6000 | 0.63 | 78.00 | 19 | 0.0333 | 0.00 | 10.00 |
| 10 | 0.5333 | 0.50 | 75.00 | 20 | 0.1333 | 0.50 | 30.00 |

（归一化公式：$\text{AGE}' = \text{AGE}/30$；$\text{RATING}' = (\text{RATING}-1)/4$）

**查询实例归一化后：** $\text{AGE}' = 2/30 = 0.0667$，$\text{RATING}' = (5-1)/4 = 1.0$。

![alt text](./photos/Whiskey%20feature%20space%20kNN.png)

**$k=3$ 时，三个最近邻是 $d_{12}$、$d_{16}$、$d_3$：**

$$
\frac{200.00+250.00+55.00}{3}=168.33
$$

### 8.3 加权版本的回归公式

距离加权 k 近邻用于连续目标时，预测式改为**加权平均**：

$$
\mathbf M_k(\mathbf q)=\frac{\sum_{i=1}^{k}\dfrac{1}{dist(\mathbf q,\mathbf q_i)^2}\times t_i}{\left[\sum_{i=1}^{k}\dfrac{1}{dist(\mathbf q,\mathbf q_i)^2}\right]}
\tag{5.8}
$$

**把 $k$ 设为 20（全部数据集），逐实例计算（Table 5.10）：**

| ID | Price | Distance | Weight $=1/d^2$ | Price × Weight |
|---:|---:|---:|---:|---:|
| 1 | 30.00 | 0.7530 | 1.7638 | 52.92 |
| 2 | 40.00 | 0.5017 | 3.9724 | 158.90 |
| 3 | 55.00 | 0.3655 | 7.4844 | 411.64 |
| 4 | 550.00 | 0.6456 | 2.3996 | 1,319.78 |
| 5 | 35.00 | 0.6009 | 2.7692 | 96.92 |
| 6 | 45.00 | 0.5731 | 3.0450 | 137.03 |
| 7 | 70.00 | 0.5294 | 3.5679 | 249.75 |
| 8 | 85.00 | 0.7311 | 1.8711 | 159.04 |
| 9 | 78.00 | 0.6520 | 2.3526 | 183.50 |
| 10 | 75.00 | 0.6839 | 2.1378 | 160.33 |
| 11 | 500.00 | 0.5667 | 3.1142 | 1,557.09 |
| **12** | **200.00** | **0.1828** | **29.9376** | **5,987.53** |
| 13 | 65.00 | 0.4250 | 5.5363 | 359.86 |
| 14 | 120.00 | 0.7120 | 1.9726 | 236.71 |
| 15 | 12.00 | 0.7618 | 1.7233 | 20.68 |
| **16** | **250.00** | **0.2358** | **17.9775** | **4,494.38** |
| 17 | 18.00 | 0.7960 | 1.5783 | 28.41 |
| 18 | 450.00 | 0.9417 | 1.1277 | 507.48 |
| 19 | 10.00 | 1.0006 | 0.9989 | 9.99 |
| 20 | 30.00 | 0.5044 | 3.9301 | 117.90 |
| | | **Totals:** | **99.2604** | **16,249.85** |

$$
\mathbf M_k(\mathbf q)=\frac{16{,}249.85}{99.2604}=163.7
$$

**注意：** 距离最近的 $d_{12}$ 权重高达 29.94，是 $d_{19}$（0.9989）的 30 倍——「近邻说话分量大」被体现得非常彻底。

### 8.4 标准 kNN 与加权 kNN 怎么选

| 情形 | 结论 |
|---|---|
| 特征空间**填充得比较充分**（数据密集） | 两者结果**非常接近** |
| 特征空间**稀疏** | **加权 kNN 通常更准** |

**怎么验证？** 真的把酒拿去拍卖，看哪个模型预测更准。数据量大时，则通过**评估实验**比较不同 $k$ 的表现。

---

## 9. 其他相似度度量（Other Measures of Similarity）

### 9.1 先厘清：metric 还是 index？

我们常说「相似」和「距离」是一回事（用特征空间中的距离来度量相似），但严格来说：

| 概念 | 要求 |
|---|---|
| **metric（度量）** | 必须满足四条公理：非负性、同一性、对称性、三角不等式 |
| **index（索引）** | **不满足全部四条**的相似度度量 |

本节三类：

1. **二元描述特征的相似度索引**：Russel-Rao、Sokal-Michener、Jaccard
2. **余弦相似度（Cosine Similarity）** —— index
3. **马氏距离（Mahalanobis Distance）** —— metric

### 9.2 二元特征的相似度索引

如果数据集里的描述特征都是二元的，通常**不要用基于距离的度量**，而应该直接用共现 / 共缺来定义相似度。

**数据集（Table 5.11）：** 两位网站试用用户的行为，以及他们最终是否注册

| ID | PROFILE | FAQ | HELPFORUM | NEWSLETTER | LIKED | Signup |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 1 | 1 | 1 | 0 | 1 | Yes |
| 2 | 1 | 0 | 0 | 0 | 0 | No |
| **q** | **1** | **0** | **1** | **0** | **0** | **?** |

特征含义（True = 1，False = 0）：

- **PROFILE**：注册免费试用时是否填写了资料表？
- **FAQ**：是否阅读了常见问题页？
- **HELPFORUM**：是否在帮助论坛发帖提问？
- **NEWSLETTER**：是否订阅了每周通讯？
- **LIKED**：是否在 Facebook 上给网站点了赞？

**问题：查询 $q$ 更像 $d_1$ 还是更像 $d_2$？**

#### 四个计数（核心工具）

| 记号 | 名称 | 含义 |
|---|---|---|
| **CP** | co-presence | $q$ 与 $d$ **同一特征上同时为真（1,1）** 的次数 |
| **CA** | co-absence | $q$ 与 $d$ **同一特征上同时为假（0,0）** 的次数 |
| **PA** | presence-absence | $q$ 为真、$d$ 为假（$q$=1, $d$=0）的次数 |
| **AP** | absence-presence | $q$ 为假、$d$ 为真（$q$=0, $d$=1）的次数 |

**对本例逐特征统计（Table 5.12）：**

| | $q$=1 | $q$=0 |
|---|---|---|
| $d_1$=1 | **CP = 2**（PROFILE, HELPFORUM） | **AP = 2**（FAQ, LIKED） |
| $d_1$=0 | **PA = 0** | **CA = 1**（NEWSLETTER） |

| | $q$=1 | $q$=0 |
|---|---|---|
| $d_2$=1 | **CP = 1**（PROFILE） | **AP = 0** |
| $d_2$=0 | **PA = 1**（HELPFORUM） | **CA = 3**（FAQ, NEWSLETTER, LIKED） |

（特征总数 $|\mathbf q| = 5$）

---

#### （1）Russel-Rao

**定义：共现次数 ÷ 二元特征总数。**

$$
sim_{RR}(\mathbf q,\mathbf d)=\frac{CP(\mathbf q,\mathbf d)}{|\mathbf q|}
\tag{5.9}
$$

$$
sim_{RR}(\mathbf q,\mathbf d_1)=\frac{2}{5}=0.4
\qquad
sim_{RR}(\mathbf q,\mathbf d_2)=\frac{1}{5}=0.2
$$

**结论：$q$ 更像 $d_1$。**

---

#### （2）Sokal-Michener

**定义：（共现 + 共缺）÷ 二元特征总数。**

$$
sim_{SM}(\mathbf q,\mathbf d)=\frac{CP(\mathbf q,\mathbf d)+CA(\mathbf q,\mathbf d)}{|\mathbf q|}
\tag{5.10}
$$

$$
sim_{SM}(\mathbf q,\mathbf d_1)=\frac{2+1}{5}=0.6
\qquad
sim_{SM}(\mathbf q,\mathbf d_2)=\frac{1+3}{5}=0.8
$$

**结论：$q$ 更像 $d_2$。**（和 Russel-Rao 完全相反！）

---

#### （3）Jaccard

**定义：忽略共缺（co-absence），只在「至少一方为真」的范围内算比例。**

$$
sim_{J}(\mathbf q,\mathbf d)=\frac{CP(\mathbf q,\mathbf d)}{CP(\mathbf q,\mathbf d)+PA(\mathbf q,\mathbf d)+AP(\mathbf q,\mathbf d)}
\tag{5.11}
$$

$$
sim_{J}(\mathbf q,\mathbf d_1)=\frac{2}{2+0+2}=\frac{2}{4}=0.5
\qquad
sim_{J}(\mathbf q,\mathbf d_2)=\frac{1}{1+1+0}=\frac{1}{2}=0.5
$$

**结论：$q$ 与 $d_1$、$d_2$ 同样相似！**（第三种答案）

---

#### 该选哪个？（重要结论）

> 同一份数据，只因为换了相似度索引，相似性判断就**剧烈改变**——这说明**选对索引**极其重要。

- **Jaccard 适用于稀疏的二元数据**（大部分取值为 0 的场景，此时共缺没有信息量，Sokal-Michener 会被大量 0-0 拉偏）
- 除此之外，**没有硬性规则**告诉你在三者之间怎么选
- 做对选择需要**理解任务需求**，并把它和「你希望模型强调哪些特征」匹配起来
- 实践上仍然要靠实验

### 9.3 余弦相似度（Cosine Similarity）—— 一个 index

**适用：连续描述特征。**

**几何含义：** 两个实例对应的向量（从原点指向该实例）之间**夹角的余弦**。

**计算：** 两个实例描述特征值的**归一化点积（normalized dot product）**。

**点积（dot product）：** 两个由 $m$ 个描述特征定义的实例 $\mathbf a$、$\mathbf b$：

$$
\mathbf a\cdot\mathbf b=\sum_{i=1}^{m}\mathbf a[i]\times\mathbf b[i]=\mathbf a[1]\times\mathbf b[1]+\cdots+\mathbf a[m]\times\mathbf b[m]
\tag{5.12}
$$

**向量长度：**

$$
|\mathbf a|=\sqrt{\sum_{i=1}^{m}\mathbf a[i]^2}
$$

**几何解释：** 点积 = 夹角余弦 × 两个向量的长度

$$
\sum_{i=1}^{m}\mathbf a[i]\mathbf b[i]=|\mathbf a|\times|\mathbf b|\times\cos\theta
\tag{5.13}
$$

**余弦相似度定义：**

$$
sim_{COSINE}(\mathbf a,\mathbf b)=\frac{\mathbf a\cdot\mathbf b}{|\mathbf a|\times|\mathbf b|}
=\frac{\sum_{i=1}^{m}\mathbf a[i]\times\mathbf b[i]}{\sqrt{\sum_{i=1}^{m}\mathbf a[i]^2}\times\sqrt{\sum_{i=1}^{m}\mathbf b[i]^2}}
\tag{5.15}
$$

**取值范围：** $[0, 1]$

| 取值 | 含义 |
|---|---|
| **1** | 最大相似 |
| **0** | 最大不相似 |

**为什么它有用？** $\mathbf a$ 和 $\mathbf b$ 的**非负**特征下，余弦相似度对**数值的相对分布**敏感，而对**数值的绝对大小（magnitude）不敏感**——因为计算中所有实例都被归一化到一个以原点为球心、半径 1.0 的**超球面（hypersphere）**上。

> **hypersphere**：维度超过三维的球面。

**例：移动通信场景**

用两个描述特征刻画客户：每月平均短信数 **SMS**、每月平均语音通话数 **VOICE**。

$$
d_1=\langle \text{SMS}=97,\ \text{VOICE}=21\rangle
\qquad
d_2=\langle \text{SMS}=181,\ \text{VOICE}=184\rangle
$$

$$
sim_{COSINE}(d_1,d_2)=\frac{97\times181+21\times184}{\sqrt{97^2+21^2}\times\sqrt{181^2+184^2}}
=\frac{21{,}421}{99.247\times258.103}=0.8362
$$

**再看一个「纯倍数」的例子：**

$$
d_3=\langle \text{SMS}=194,\ \text{VOICE}=42\rangle
$$

$d_3$ 恰好是 $d_1$ 的两倍，方向完全一致：

$$
sim_{COSINE}(d_1,d_3)=\frac{97\times194+21\times42}{\sqrt{97^2+21^2}\times\sqrt{194^2+42^2}}=\frac{19{,}700}{19{,}700}=1.0
$$

**结论：$d_1$ 与 $d_3$ 完全相似（1.0），尽管它们的绝对量级差两倍。**

**两个适用场景：**

1. **你关心的是「各描述特征之间的相对分布」，而不是数值的绝对大小**
2. **稀疏的（含大量 0 的）非二元数据** —— 因为点积中 $0\times0=0$，**共缺被自动忽略**（类似 Jaccard 的效果）

### 9.4 马氏距离（Mahalanobis Distance）—— 一个 metric

**与前面所有距离度量的根本不同：**

> 马氏距离在判断相似性时，会**考虑数据集中实例的散布（spread）情况**。

**直觉例子（Figure 5.15）：** 三个二元数据集，中心点都是 $A(50,50)$，两个查询 $B(30,70)$ 和 $C(70,70)$ 到 $A$ 的**欧氏距离相同**。

| 数据分布 | 谁离 $A$ 更近（马氏意义下） |
|---|---|
| (a) 绕中心均匀散布（无协方差） | 一样近（此时马氏距离 = 欧氏距离） |
| (b) 负协方差（数据沿「左上—右下」方向拉长） | **$B$ 更近**（$B$ 恰好落在数据拉长的方向上） |
| (c) 正协方差（数据沿「左下—右上」方向拉长） | **$C$ 更近** |

**协方差如何缩放距离：**

- 沿着**数据散布很开**的方向 → 距离被**缩小**
- 沿着**数据挤得很紧**的方向 → 距离被**放大**

**定义：**

$$
dist_{Mahalanobis}(\mathbf a,\mathbf b)=
\sqrt{
[\mathbf a-\mathbf b]^T
\ \Sigma^{-1}\
[\mathbf a-\mathbf b]
}
\tag{5.16}
$$

其中 $\Sigma^{-1}$ 是**逆协方差矩阵（inverse covariance matrix）**，由数据集中所有实例计算得到，满足 $\Sigma^{-1}\Sigma=\mathbf I$。

**协方差矩阵的定义（回顾第 3 章）：**

$$
cov(a,b)=\frac{1}{n-1}\sum_{i=1}^{n}(a_i-\bar a)(b_i-\bar b)
$$

$$
var(a)=\frac{\sum_{i=1}^{n}(a_i-\bar a)^2}{n-1}
$$

$$
\Sigma_{\{a,b,\dots,z\}}=
\begin{bmatrix}
var(a) & cov(a,b) & \cdots & cov(a,z)\\
cov(b,a) & var(b) & \cdots & cov(b,z)\\
\vdots & \vdots & \ddots & \vdots\\
cov(z,a) & cov(z,b) & \cdots & var(z)
\end{bmatrix}
$$

**几何解释（理解这一句就够）：** 马氏距离定义了一个**正交归一（orthonormal）坐标系**：

1. 原点在被计算距离的那个实例上（式 5.16 中的 $\mathbf a$）
2. 主轴对齐到**数据集散布最大的方向**
3. 所有轴的单位被缩放，使数据集在每根轴上都是**单位方差**
4. 这个「旋转 + 缩放」正是**乘以逆协方差矩阵 $\Sigma^{-1}$** 的效果

**特例：** 如果 $\Sigma^{-1}=\mathbf I$（单位矩阵），就**不发生任何缩放和旋转**——所以 Figure 5.15(a) 那种特征间无协方差的数据集，马氏距离**就是欧氏距离**。

**数值示例（Figure 5.15(c) 的数据集）：**

由数据集直接算出协方差矩阵与逆矩阵：

$$
\Sigma=
\begin{bmatrix}
82.39 & 74.26\\
74.26 & 84.22
\end{bmatrix}
\qquad
\Sigma^{-1}=
\begin{bmatrix}
0.0591 & -0.0521\\
-0.0521 & 0.0578
\end{bmatrix}
$$

$$
\begin{aligned}
dist_{Mahalanobis}(A,B)
&=\sqrt{
\begin{bmatrix}-20 & 20\end{bmatrix}
\begin{bmatrix}0.0591 & -0.0521\\-0.0521 & 0.0578\end{bmatrix}
\begin{bmatrix}-20\\20\end{bmatrix}
}=9.4049\\[4pt]
dist_{Mahalanobis}(A,C)
&=\sqrt{
\begin{bmatrix}20 & 20\end{bmatrix}
\begin{bmatrix}0.0591 & -0.0521\\-0.0521 & 0.0578\end{bmatrix}
\begin{bmatrix}20\\20\end{bmatrix}
}=2.2540
\end{aligned}
$$

（$A(50,50)$、$B(30,70)$、$C(70,70)$）

**这个结果可以用来做「异常 / 归属判断」：**

> $B$ 和 $C$ 是否来自数据集所抽样的同一总体？
>
> 在 Figure 5.15(c) 这个正协方差数据集上，合理的结论是：**$C$ 是该数据集的成员，而 $B$ 很可能不是。**

（欧氏意义下 $B$、$C$ 到 $A$ 的距离完全相等；马氏意义下 $C$ 远近于 $B$。）

![alt text](./photos/Mahalanobis%20distance.png)

### 9.5 本节小结

这些度量 / 索引通常用在**闵可夫斯基距离不合适**的场合。课件列的清单：

- Russel-Rao、Sokal-Michener、Jaccard 相似度
- 余弦相似度（Cosine similarity）
- 马氏距离（Mahalanobis distance）
- Tanimoto 相似度
- Pearson 相关系数
- …

**关键要点：**

1. **选一个与数据集性质相匹配的相似度度量 / 索引，非常重要。**
2. **永远需要通过实验来确定**——对某个具体预测模型而言，哪种相似度度量最有效。

---

## 10. 维度灾难与特征选择（Feature Selection）

### 10.1 直觉与反直觉

**直觉：** 给数据集加更多描述特征，每个实例的信息更丰富，模型应该更准。

**现实：** 描述特征数量增加到某个点之后，**继续加特征反而会让模型的预测能力下降**。

### 10.2 为什么？—— 预测能力的两条来源

模型的预测能力，本质上来自下面两者之一：

1. **把特征空间按「目标值相同的训练实例簇」划分成区域**，落在某区域内的查询就赋该簇的目标值
   - 例：**Voronoi 剖分**
2. **用查询附近若干训练实例的目标值做插值（多数投票 / 平均）**
   - 例：**k 近邻**

**两条路都依赖同一个前提：训练实例在特征空间中有合理的采样密度。**

### 10.3 采样密度与维度灾难

> **采样密度（sampling density）**：训练实例在整个特征空间中的平均密度。

$$
density=\sqrt[m]{k}=k^{\frac{1}{m}}
\tag{5.17}
$$

- $k$ = 单位超立方体内包含的实例数
- $m$ = 特征空间的维数

**如果采样密度太低**，特征空间中大片区域根本没有训练实例 → **模型退化成瞎猜**。

**用式 (5.17) 感受一下（Figure 5.18）：**

| $m$ | $k$ | $density=k^{1/m}$ |
|---|---|---|
| 1 | 10 | 10 |
| 2 | 4 | $4^{1/2}=2$ |
| 3 | 2 | $2^{1/3}=1.2599$ |

**要维持密度必须付出什么代价（Figure 5.18(d)(e)）：**

- 1 维时需要 29 个实例
- 2 维时：$29\times29=841$
- 3 维时：$29\times29\times29=24{,}389$

![alt text](./photos/Curse%20of%20dimensionality.png)

> **维数每增加一维，要维持同样的采样密度，实例数必须指数级增长。**

否则，在高维特征空间里会到达一个「**大部分空间都是空的**」的状态。此时基于这些训练实例的模型，**预测能力会开始下降**。

$$
\boxed{\text{描述特征数量} \longleftrightarrow \text{特征空间中实例密度} \text{ 之间的这种权衡} = \textbf{维度灾难（curse of dimensionality）}}
$$

**避免维度灾难最好的方法：把描述特征的数量限制到尽可能小的集合 → 特征选择（Feature Selection）。**

### 10.4 特征的四种类型（做特征选择前必须分清）

| 类型 | 定义 |
|---|---|
| **预测性 Predictive** | 提供了估计目标特征正确取值的有用信息 |
| **交互性 Interacting** | 单独看对目标特征无信息；**与一个或多个其它特征组合起来**才变得有信息 |
| **冗余 Redundant** | 与另一个描述特征**强相关** |
| **无关 Irrelevant** | 不提供任何估计目标特征取值的有用信息 |

**这四类的区分直接决定了下面两种方法的取舍。**

### 10.5 最容易的做法：排序并剪枝（Rank and Prune）

- 用一个「预测性度量」给特征**排名**，把排在前 $X\%$ 之外的全部**剪掉**
- 这类预测性度量称为**过滤器（filters）**——因为它们是在学习发生**之前**用来过滤掉看似无关的特征

**致命缺陷：** 每个特征的预测性是**孤立评估**的。因此：

- ❌ **会排除交互性特征**（单独看无信息，组合起来才有用）
- ❌ **会保留冗余特征**（每个单独看都很有信息，但重复了）

### 10.6 理想的方案与降级方案

**理想：** 对每个可能的特征子集都建一个模型，评估全部模型的性能，选出最好的那个子集。

**为什么不可行：** $d$ 个特征 → $2^d$ 个可能的特征子集。除非 $d$ 极小，否则根本评不完。

**实际做法：** 把特征选择建模成一个**贪心局部搜索（greedy local search）**问题，搜索空间中的每个状态对应一个候选特征子集。

**搜索的三阶段：**

| 阶段 | 做什么 |
|---|---|
| 1. **子集生成（Subset Generation）** | 生成当前最优子集的「后继」候选特征子集 |
| 2. **子集选择（Subset Selection）** | 从候选子集中选出最值得移动过去的那个（filter approach / wrapper approach / …） |
| 3. **终止条件（Termination Condition）** | 决定搜索何时停止 |

### 10.7 两种搜索路线

#### （1）前向顺序选择 FSS（Forward Sequential Selection）

- 从**空特征集**开始
- 后继 = 在当前最优子集上**只加一个特征**得到的所有子集
- 当**没有可访问的特征子集比当前子集更好**时终止

#### （2）后向顺序选择 BSS（Backward Sequential Selection）

- 从**包含全部特征**的子集开始
- 后继 = 在当前最优子集上**只删一个特征**得到的所有子集
- 当**没有可访问的特征子集比当前子集更好或一样好**时终止

### 10.8 FSS vs BSS

**共同的局限：**

> FSS 和 BSS **都不考虑「同时增删多个特征的组合效果」**，因此都**无法保证**找到绝对最优的特征子集。

| 维度 | FSS | BSS |
|---|---|---|
| 适合场景 | 预期数据集中有**大量无关特征** | 希望纳入**交互性特征组** |
| 计算成本 | **更低**（平均生成的子集更小） | 更高（要评估更大的子集） |
| 风险 | 很可能**排除交互性特征** | 计算开销大 |

**决策规则：**

> 如果**模型性能**比计算代价更重要 → 选 **BSS**；否则 → 用 **FSS**。

**两个补充要点：**

- 特征选择可以和**几乎任何机器学习算法**搭配使用，不是相似性方法专属
- 特征选择在**特征数量很大**时才适合

---

## 11. 高效内存检索：k-d 树（Efficient Memory Search）

### 11.1 动机

最近邻算法把**整个训练集都存在内存里**，这对时间复杂度很不利，数据量大时尤其明显。

> **思路：** 假设训练集相对稳定，就可以用一次性的预计算（one-off computation）建立一个**索引（index）**，让最近邻可以被快速检索出来。

### 11.2 k-d 树是什么

> **k-d tree** = **k-dimensional tree**，最著名的这类索引之一。

- 一棵**平衡二叉树（balanced binary tree）**
- 树中**每个节点索引一个训练实例**
- 构造时保证：**在树中相邻的节点，对应特征空间中相邻的实例**

### 11.3 构造方法

```text
1. 先选一个特征，用该特征的【中位数】把数据分成两份
2. 对两个新分区递归地继续分裂……
3. 当某个分区中的实例少于两个时，递归停止
```

**要做的关键决策：** 如何选「按哪个特征分裂」。
**最常用的做法：** 在构建树之前，给描述特征**人为规定一个顺序**，轮流使用。

**示例（运动员数据集 Table 5.4，21 个实例）：**

1. **第一次按 SPEED 分裂**，阈值 4.5 → 左子树含 SPEED ≤ 4.5 的实例，右子树含 SPEED > 4.5 的
2. **对根节点的左孩子按 AGILITY 分裂**，阈值 5.5
3. 对每个新分区重复上述过程，直到分区内实例少于两个

![alt text](./photos/k-d%20tree.png)

### 11.4 检索算法（Algorithm 3）

```text
Require: 查询实例 q 和一棵 k-d 树 kdtree

 1: best = null
 2: best-distance = ∞
 3: node = descendTree(kdtree, q)          # 沿树下行到叶节点
 4: while node != NULL do
 5:     if distance(q, node) < best-distance then
 6:         best = node
 7:         best-distance = distance(q, node)
 8:     end if
 9:     if boundaryDist(q, node) < best-distance then
10:         node = descendTree(node, q)     # 去另一分支的子树里找
11:     else
12:         node = parent(node)             # 回溯到父节点
13:     end if
14: end while
15: return best
```

**逐段理解（课件对 Algorithm 3 的说明）：**

| 行号 | 含义 |
|---|---|
| **Line 3** | 从根节点开始**沿树下行**：在每个内部节点，按查询在该节点测试特征上的取值选分支，直到到达一个叶节点 |
| **Line 5~8** | 把该叶节点索引的实例存入 `best`，并把 `best-distance` 设为该实例与查询之间的距离 |
| **Line 4~14** | 继续搜索整棵树，寻找比 `best` 中实例**更接近查询**的实例 |

**每个节点上做三件事（Line 4~15）：**

1. **检查节点是否为 NULL**（Line 4）。若为 NULL，说明已经回到树的根节点的父节点，算法应**终止**（Line 15），返回 `best` 中存的实例。
2. **检查该节点索引的实例是否比当前 `best` 节点更接近查询**（Lines 5~8）。若是，则更新 `best` 与 `best-distance`。
3. **决定下一步去哪个节点**（Lines 9~13）：去**父节点**，还是去**该节点另一分支下的子树**。
   - 判据是 `boundaryDist(q, node) < best-distance`：只有当「查询到该节点划分边界」的距离小于当前最优距离时，另一侧才可能有更近的邻居，才值得下去找。

> 课件特别注明：教材 2nd Edition 的文字描述与 Algorithm 3（P200）中的行号**不符**（1st Edition 的伪代码行号编排不同）——读的时候以伪代码为准。

### 11.5 检索示例

**查询：** SPEED = 6.00，AGILITY = 3.50。

- 检索中**被检查的节点**（实例）：$d_{21}$、$d_{15}$、$d_{12}$、$d_{20}$、$d_{18}$
- 这些节点在**树索引中相邻**，对应它们在**特征空间中相邻**
- **最终返回的最近邻：$d_{21}$**

**收益：** 不需要计算查询与数据集中**每一个**实例的距离。数据量越大，这个收益越明显。

### 11.6 什么时候不该用 k-d 树

| 条件 | 说明 |
|---|---|
| **实例数远多于特征数** | k-d 树效率尚可 |
| **经验法则** | 对 $m$ 个描述特征，大约要有 $2^m$ 个实例 |
| **低于这个比例** | k-d 树的效率会**明显下降** |

### 11.7 其它索引结构

- 局部敏感哈希（locality sensitive hashing）
- R-Trees、B-Trees、M-Trees、VoR-Trees
- …

它们与 k-d 树的共同点：都是**建立索引以实现高效检索**。
差别在于各自更适合不同的数据集 —— **具体哪个最好，往往需要实验来定。**

---

## 12. 全章小结（Summary）

课件的总结要点：

- [ ] 最近邻模型对**目标特征中的噪声**非常敏感，最直接的解决办法是改用 **k 近邻**
- [ ] 使用最近邻模型时，**几乎总是**要做**归一化**
- [ ] 最近邻模型很容易改造为处理**连续目标**
- [ ] 存在**很多种**相似度度量，必须选与数据性质匹配的那一种
- [ ] **特征选择**对最近邻算法尤其重要——它缓解**维度灾难**
- [ ] 实例数变大时最近邻模型会变慢 —— **k-d 树**这类技术可以帮忙

**贯穿全章的两条主线：**

```text
数据侧：噪声 → k 近邻 / 加权 k 近邻 / 归一化
模型侧：维度 → 特征选择（FSS / BSS）
       规模 → 索引结构（k-d 树）
```

**一句话：**
相似性学习用「记忆中最像的那个实例」来做预测，直觉、可解释、能增量更新；代价是对噪声敏感、需要归一化、受维度灾难拖累、且预测时要搜索内存——于是有 k 近邻、加权 k 近邻、归一化、特征选择、k-d 树这一整套补丁。

---

## 13. 公式与方法速查卡

### 13.1 距离度量

| 指标 | 公式 |
|---|---|
| 欧氏距离 | $dist_{Euclidean}(\mathbf a,\mathbf b)=\sqrt{\sum_{i=1}^{m}(\mathbf a[i]-\mathbf b[i])^2}$ |
| 曼哈顿距离 | $dist_{Manhattan}(\mathbf a,\mathbf b)=\sum_{i=1}^{m}abs(\mathbf a[i]-\mathbf b[i])$ |
| 闵可夫斯基距离 | $dist_{Minkowski}(\mathbf a,\mathbf b)=\left[\sum_{i=1}^{m}abs(\mathbf a[i]-\mathbf b[i])^p\right]^{1/p}$ |
| $p$ 的含义 | $p=1$ → 曼哈顿；$p=2$ → 欧氏；$p$ 越大越强调差异大的特征 |

### 13.2 k 近邻

| 指标 | 公式 |
|---|---|
| 度量公理 | 非负性、同一性、对称性、三角不等式 |
| kNN 分类（多数投票） | $\mathbf M_k(\mathbf q)=\arg\max_{l\in levels(\mathbf t)}\sum_{i=1}^{k}\delta(t_i,l)$ |
| 距离权重 | $w(\mathbf q,\mathbf d)=\dfrac{1}{dist(\mathbf q,\mathbf d)^2}$ |
| 加权 kNN 分类 | $\mathbf M_k(\mathbf q)=\arg\max_{l}\sum_{i=1}^{k}\dfrac{1}{dist(\mathbf q,\mathbf d_i)^2}\delta(t_i,l)$ |
| kNN 回归（均值） | $\mathbf M_k(\mathbf q)=\dfrac{1}{k}\sum_{i=1}^{k}t_i$ |
| 加权 kNN 回归 | $\mathbf M_k(\mathbf q)=\dfrac{\sum_{i=1}^{k}\frac{1}{dist(\mathbf q,\mathbf q_i)^2}t_i}{\sum_{i=1}^{k}\frac{1}{dist(\mathbf q,\mathbf q_i)^2}}$ |

### 13.3 归一化（与第 3 章一致）

| 指标 | 公式 |
|---|---|
| 范围归一化 | $a_i'=\dfrac{a_i-\min(a)}{\max(a)-\min(a)}\times(high-low)+low$ |
| 标准分数 | $a_i'=\dfrac{a_i-\bar a}{sd(a)}$ |

### 13.4 其他相似度度量

| 指标 | 公式 | metric / index |
|---|---|---|
| Russel-Rao | $sim_{RR}(\mathbf q,\mathbf d)=\dfrac{CP}{|\mathbf q|}$ | index |
| Sokal-Michener | $sim_{SM}(\mathbf q,\mathbf d)=\dfrac{CP+CA}{|\mathbf q|}$ | index |
| Jaccard | $sim_J(\mathbf q,\mathbf d)=\dfrac{CP}{CP+PA+AP}$ | index |
| 余弦相似度 | $sim_{COSINE}(\mathbf a,\mathbf b)=\dfrac{\mathbf a\cdot\mathbf b}{\lvert\mathbf a\rvert\lvert\mathbf b\rvert}$，取值 $[0,1]$ | index |
| 马氏距离 | $dist_{Mahalanobis}(\mathbf a,\mathbf b)=\sqrt{[\mathbf a-\mathbf b]^T\Sigma^{-1}[\mathbf a-\mathbf b]}$ | metric |
| 协方差 | $cov(a,b)=\dfrac{1}{n-1}\sum(a_i-\bar a)(b_i-\bar b)$ | — |

### 13.5 维度与检索

| 指标 | 公式 / 规则 |
|---|---|
| 采样密度 | $density=k^{1/m}$ |
| 维持密度的代价 | 维度 +1，实例数需指数级增长 |
| 特征子集总数 | $2^d$ |
| k-d 树实例数经验法则 | 约 $2^m$（$m$ = 特征数） |

### 13.6 方法速查

| 类别 | 方法 |
|---|---|
| 距离度量 | Euclidean、Manhattan、Minkowski |
| 抗噪声 | k 近邻（多数投票）、距离加权 k 近邻 |
| 数据准备 | 范围归一化、标准分数 |
| 连续目标 | kNN 均值、加权 kNN 加权平均 |
| 相似度度量 | Russel-Rao、Sokal-Michener、Jaccard、Cosine、Mahalanobis、Tanimoto、Pearson |
| 特征选择 | Rank and Prune（filter）、FSS、BSS |
| 特征分类 | Predictive、Interacting、Redundant、Irrelevant |
| 高效检索 | k-d 树、LSH、R-Trees、B-Trees、M-Trees、VoR-Trees |

---

## 14. 术语中英对照

| 中文 | 英文 |
|---|---|
| 基于相似性的学习 | Similarity-based Learning |
| 最近邻算法 | Nearest Neighbor Algorithm |
| k 近邻 | k Nearest Neighbor (kNN) |
| 距离加权 k 近邻 | Distance Weighted k Nearest Neighbor |
| 特征空间 | Feature Space |
| 相似度度量 | Similarity Metric |
| 相似度索引 | Similarity Index |
| 非负性 | Non-negativity |
| 同一性 | Identity |
| 对称性 | Symmetry |
| 三角不等式 | Triangular Inequality |
| 欧氏距离 | Euclidean Distance |
| 曼哈顿距离 | Manhattan Distance |
| 出租车距离 | Taxi-cab Distance |
| 闵可夫斯基距离 | Minkowski Distance |
| 维诺伊剖分 | Voronoi Tessellation |
| 维诺伊区域 | Voronoi Region |
| 决策边界 | Decision Boundary |
| 局部模型 | Local Model |
| 隐式全局模型 | Implicit Global Model |
| 平稳性假设 | Stationarity Assumption |
| 克罗内克 δ 函数 | Kronecker Delta Function |
| 不平衡数据集 | Imbalanced Dataset |
| 过拟合 / 欠拟合 | Overfitting / Underfitting |
| 归一化 | Normalization |
| 范围归一化 | Range Normalization |
| 标准分数 | Standard Scores / z-score |
| 余弦相似度 | Cosine Similarity |
| 点积 | Dot Product |
| 超球面 | Hypersphere |
| 马氏距离 | Mahalanobis Distance |
| 逆协方差矩阵 | Inverse Covariance Matrix |
| 混杂因素 | Confounding Feature |
| 采样密度 | Sampling Density |
| 维度灾难 | Curse of Dimensionality |
| 特征选择 | Feature Selection |
| 预测性特征 | Predictive Feature |
| 交互性特征 | Interacting Feature |
| 冗余特征 | Redundant Feature |
| 无关特征 | Irrelevant Feature |
| 过滤器 | Filter |
| 排序并剪枝 | Rank and Prune |
| 贪心局部搜索 | Greedy Local Search |
| 前向顺序选择 | Forward Sequential Selection (FSS) |
| 后向顺序选择 | Backward Sequential Selection (BSS) |
| k 维树 | k-d Tree |
| 局部敏感哈希 | Locality Sensitive Hashing |

---

## 15. 总结

```text
大思想（记忆中最像的那个）
→ 特征空间（实例 → 点）
→ 度量四公理
→ Euclidean / Manhattan / Minkowski
→ 最近邻算法（1-NN）+ 运动员选秀示例
→ Voronoi 剖分与决策边界
→ 尾声：平稳性假设 & 封闭世界
→ k 近邻（多数投票）、k 的权衡、不平衡数据
→ 距离加权 k 近邻
→ 归一化（养老金营销示例：结论反转）
→ 连续目标（威士忌定价示例：均值 & 加权平均）
→ 其他相似度：RR / SM / Jaccard / Cosine / Mahalanobis
→ 维度灾难 & 采样密度
→ 特征选择：四类特征、Rank&Prune、FSS / BSS
→ k-d 树：构造、Algorithm 3、适用条件
```

**一句话：**
从「看历史上最像的那个」这一朴素直觉出发，先建立特征空间和距离度量，再经过 k 近邻、加权、归一化、其他相似度度量，最后用特征选择对抗维度灾难、用 k-d 树对抗检索开销——相似性学习是全书中**最直观、最容易解释、也最容易增量更新**的一类模型，同时它的每个短板都对应着一个具体的补丁。
