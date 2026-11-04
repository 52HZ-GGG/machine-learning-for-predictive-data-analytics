# 基于概率的学习 学习笔记

> 覆盖：概率论基础、联合概率分布与 summing out、贝叶斯定理、链式法则、贝叶斯 MAP 预测、假阳性悖论、条件独立与因子分解、朴素贝叶斯分类器、拉普拉斯平滑、连续特征之概率密度函数、连续特征之分箱、贝叶斯网络（CPT / Markov blanket / sum out / 结构学习 / Gibbs sampling）
>
> 对应课件：6-Probability-based Learning (A)(B)；教材 Section 6.1~6.5、Appendix B

**总主线：**

```text
概率论基础（概率函数 / 联合 / 条件 / 分布）
    → 联合概率分布 & summing out
    → 贝叶斯定理（正向推理 ↔ 逆向推理互换）
    → 链式法则：联合概率拆成条件概率连乘
    → 贝叶斯 MAP 预测（先验 × 似然）
    → 完整算例：脑膜炎诊断
    → 暴露缺陷：数据不足 → 0 概率 → 过拟合（维度灾难）
    → 条件独立 → 因子分解
    → 标准方法：朴素贝叶斯分类器
    → 零概率问题 → 拉普拉斯平滑
    → 连续特征：概率密度函数（PDF）
    → 连续特征：分箱（Binning）
    → 更一般的图模型：贝叶斯网络
        → CPT / 联合分解 / Markov blanket / sum out
        → 结构学习（BIC / causal graph）
        → 精确推理太贵 → Gibbs sampling
    → 总结
```

---

## 1. 大思想（The Big Idea）

> 基于概率的预测方法，骨干是**贝叶斯定理**。

### 1.1 找皇后（Find the Lady）的故事

想象你在县集市上，摊主摆了个「找皇后」的三张牌游戏——几百年来骗子靠它骗钱。

规则：三张扣着的牌，其中一张是皇后（Q），你猜哪一张是皇后。

**第一步：先看初始可能性（Figure 6.1(c)）。**
没任何证据时，三张牌等可能：

$$
P(\text{左})=P(\text{中})=P(\text{右})=\frac{1}{3}
$$

**第二步：观察，更新信念（Figure 6.1(d)）。**
你盯着摊主玩了 30 局，发现他有个习惯：

| 位置 | 出现次数 | 频率 |
|---|---:|---:|
| 右 | 19 | 0.633 |
| 中 | 8 | 0.267 |
| 左 | 3 | 0.100 |

于是你的**似然估计（likelihood estimates）**被修正为 $P(\text{右}) \approx 0.633$，而不是 $1/3$。

**第三步：新证据到来，再更新（Figure 6.2）。**
一阵风把右边那张牌吹翻了——它不是皇后。于是 $P(\text{右}) = 0$，概率质量重新分配到左、中。

**这就是全部思想：**

> 用**似然估计**决定最该做哪个预测；
> 更重要的是，**根据收集到的数据和任何新出现的证据，不断修正这些预测**。

![alt text](./photos/Find%20the%20lady.png)

### 1.2 与第 1 章的呼應

- 「先验 + 证据 → 后验」正对应第 1 章说的两个信息源：**训练数据** + **归纳偏置**
- 概率模型的归纳偏置是：**相似的证据支持同一个结论，而结论的可信度可以用概率量化**
- 它和第 4 章（信息论 / 熵）、第 5 章（相似性）是三条平行路线；概率路线是唯一**显式输出置信度**的

---

## 2. 概率论基础（Fundamentals）

### 2.1 四个基本概念

| 概念 | 定义 |
|---|---|
| **概率函数 Probability function** $P(\cdot)$ | 返回某个特征取某个具体值的概率 |
| **联合概率 Joint probability** | 多个不同特征**同时**取一组具体值的概率，写作 $P(X,Y)$ |
| **条件概率 Conditional probability** | 已知某特征取值时，另一特征取某值的概率，写作 $P(X\mid Y)$ |
| **概率分布 Probability distribution** | 描述一个特征取每个可能值的概率的数据结构；**所有取值概率之和必须 = 1.0** |
| **联合概率分布 Joint probability distribution** | 对多个特征取值组合的概率分布，写成多维矩阵，每格是一个组合的概率；**所有格子之和必须 = 1.0** |

**贯穿全章的例子（Table 6.1）：脑膜炎诊断**

- 目标特征：`MENINGITIS`（是否患脑膜炎）
- 描述特征：`HEADACHE`（头痛）、`FEVER`（发热）、`VOMITING`（呕吐）

| ID | HEADACHE | FEVER | VOMITING | MENINGITIS |
|---:|---|---|---|---|
| 1 | true | true | false | false |
| 2 | false | true | false | false |
| 3 | true | false | true | false |
| 4 | true | false | true | false |
| 5 | false | true | false | **true** |
| 6 | true | false | true | false |
| 7 | true | false | true | false |
| 8 | true | false | true | **true** |
| 9 | false | true | false | false |
| 10 | true | false | true | **true** |

（`MENINGITIS = true` 只有 3 条：$d_5, d_8, d_{10}$）

### 2.2 联合概率分布与 Summing Out

对 4 个二元特征 $H,F,V,M$，联合概率分布是一个 $2\times2\times2\times2$ 的矩阵：

$$
P(H,F,V,M)=
\begin{bmatrix}
P(h,f,v,m) & P(h,f,v,\neg m) & \cdots\\
P(h,\neg f,v,m) & P(h,\neg f,v,\neg m) & \cdots\\
\vdots & \vdots & \ddots
\end{bmatrix}
\tag{6.1}
$$

> **Summing out（边缘化）**：有了联合概率分布，任何事件的概率都可以通过**把该事件为真的那些格子加起来**得到。

$$
P(h,\neg f,v)=\sum_{m\in\{m,\neg m\}}P(h,\neg f,v,m)
$$

**对本例：** $h,\neg f,v$ 为真的行是 $d_3,d_4,d_6,d_7,d_8,d_{10}$ → 6 行 → $P(h,\neg f,v)=6/10=0.6$

---

## 3. 贝叶斯定理（Bayes' Theorem）

### 3.1 一句话版本

> **已知某事件的一组证据，则该事件已经发生的概率 = 证据由该事件引起的概率 × 该事件本身的概率（再除以证据的概率）。**

对应到机器学习的词汇：

| 贝叶斯术语 | 机器学习术语 |
|---|---|
| Event（事件） | Target feature（目标特征） |
| Evidence（证据） | Descriptive feature（描述特征） |

### 3.2 公式

$$
P(X\mid Y)=\frac{P(Y\mid X)\times P(X)}{P(Y)}
\tag{6.2}
$$

两个方向：

| 方向 | 形式 | 难度 |
|---|---|---|
| **正向推理 forward reasoning** | $P(Y\mid X)$：已知事件，推断它会造成什么证据 | 容易 |
| **逆向推理 inverse reasoning** | $P(X\mid Y)$：已知证据，推断是哪个事件造成的 | 困难 |

> **贝叶斯定理的价值：它让你在这两种推理之间自由来回切换。**

### 3.3 完整算例：罕见病检测（为什么"99% 准确"不等于 99% 有病）

体检后医生告诉你一个坏消息和一个好消息：

- **坏消息**：你检测结果为阳性，而该检测准确率 99%（患病时检出阳性的概率是 0.99，健康时检出阴性的概率也是 0.99）
- **好消息**：这病极罕见，**每 10,000 人只有 1 人**患病

**问：你实际患病的概率是多少？为什么病的罕见性是好消息？**

已知：

$$
P(d)=0.0001,\quad P(\neg d)=0.9999
$$
$$
P(t\mid d)=0.99,\quad P(\neg t\mid d)=0.01,\quad P(t\mid\neg d)=0.01,\quad P(\neg t\mid\neg d)=0.99
$$

**第一步：先算证据的总概率（分母）**

$$
\begin{aligned}
P(t)&=P(t\mid d)P(d)+P(t\mid\neg d)P(\neg d)\\
&=0.99\times0.0001+0.01\times0.9999\\
&=0.000099+0.009999\\
&=0.0101
\end{aligned}
$$

**第二步：套贝叶斯定理**

$$
P(d\mid t)=\frac{P(t\mid d)P(d)}{P(t)}=\frac{0.99\times0.0001}{0.0101}=\frac{0.000099}{0.0101}\approx 0.0098
$$

**结论：阳性之后，你真正患病的概率只有约 1%！**

**为什么罕见性是"好消息"？** 因为 $P(t\mid\neg d)=0.01$ 乘以 9999 个健康人，会产生约 100 个**假阳性**；而 $P(t\mid d)=0.99$ 乘以 1 个病人，只产生不到 1 个真阳性。**假阳性数量压倒真阳性。**

### 3.4 分母：归一化常数

分母 $P(X)$ 是**证据的先验概率**，它起的作用是**归一化常数（normalization constant）**：

$$
0\le P(X\mid Y)\le 1
\qquad\text{且}\qquad
\sum_{i}P(X_i\mid Y)=1.0
$$

**三种算法：**

| 方法 | 公式 |
|---|---|
| **直接从数据数** | $P(Y)=\dfrac{\lvert\{\text{rows where }Y\text{ is the case}\}\rvert}{\lvert\{\text{rows in the dataset}\}\rvert}$ （式 6.3） |
| **全概率公式（Theorem of Total Probability）** | $P(Y)=\sum_{i}P(Y\mid X_i)P(X_i)$ （式 6.4） |
| **事后归一化** | 只算分子，最后把所有候选的分子加起来做归一化 |

### 3.5 广义贝叶斯定理（Generalized Bayes' Theorem）

把"事件 $X$"换成"目标特征 $t$ 取水平 $l$"，把"证据 $Y$"换成"查询实例 $\mathbf q$ 的全部描述特征取值"：

$$
P(t=l\mid \mathbf q[1],\dots,\mathbf q[m])
=\frac{P(\mathbf q[1],\dots,\mathbf q[m]\mid t=l)\times P(t=l)}{P(\mathbf q[1],\dots,\mathbf q[m])}
\tag{6.8}
$$

**要算三个概率：**

| 编号 | 概率 | 含义 |
|---|---|---|
| 1 | $P(t=l)$ | 目标特征取水平 $l$ 的**先验概率** |
| 2 | $P(\mathbf q[1],\dots,\mathbf q[m])$ | 查询实例描述特征取这组值的**联合概率** |
| 3 | $P(\mathbf q[1],\dots,\mathbf q[m]\mid t=l)$ | 在 $t=l$ 条件下，描述特征取这组值的**条件概率** |

---

## 4. 链式法则（Chain Rule）

把联合概率拆成条件概率的连乘：

$$
\begin{aligned}
P(\mathbf q[1],\dots,\mathbf q[m])
={}&P(\mathbf q[1])\times P(\mathbf q[2]\mid\mathbf q[1])\times\cdots\\
&\times P(\mathbf q[m]\mid\mathbf q[1],\dots,\mathbf q[m-1])
\end{aligned}
$$

**加条件时，只需给每一项都加上同一个条件项：**

$$
\begin{aligned}
P(\mathbf q[1],\dots,\mathbf q[m]\mid t=l)
={}&P(\mathbf q[1]\mid t=l)\times P(\mathbf q[2]\mid\mathbf q[1],t=l)\times\cdots\\
&\times P(\mathbf q[m]\mid\mathbf q[1],\dots,\mathbf q[m-1],t=l)
\end{aligned}
$$

**要点：** 链式法则**没有任何假设**，它总是成立。真正的问题是——拆出来的项太多，每一项都需要从数据里数出来（见第 6 节）。

---

## 5. 贝叶斯预测（Bayesian Prediction）

### 5.1 MAP 预测模型

> **MAP = Maximum A Posteriori（最大后验）**

$$
\mathbf M_{MAP}(\mathbf q)=\underset{l\in level(\mathbf t)}{\arg\max}\ P(t=l\mid\mathbf q[1],\dots,\mathbf q[m])
$$

**去掉归一化**（因为分母对所有 $l$ 都一样，比较大小看不看它都行）：

$$
\mathbf M_{MAP}(\mathbf q)=\underset{l\in level(\mathbf t)}{\arg\max}\ P(\mathbf q[1],\dots,\mathbf q[m]\mid t=l)\times P(t=l)
\tag{6.16'}
$$

**记法：** $\text{后验} = \text{似然}\times\text{先验}$，预测时**只比分子**。

### 5.2 完整算例：脑膜炎诊断

**查询 1：** `HEADACHE = true, FEVER = false, VOMITING = true`，问 `MENINGITIS = ?`

$MENINGITIS$ 只有两个取值，所以算两次。

**先算 $m$ 的那一边：**

$$
P(m)=\frac{|\{d_5,d_8,d_{10}\}|}{|\{d_1,\dots,d_{10}\}|}=\frac{3}{10}=0.3
$$

$$
P(h,\neg f,v)=\frac{|\{d_3,d_4,d_6,d_7,d_8,d_{10}\}|}{10}=\frac{6}{10}=0.6
$$

**分子 $P(h,\neg f,v\mid m)$ 用链式法则算：**

$$
P(h,\neg f,v\mid m)=P(h\mid m)\times P(\neg f\mid h,m)\times P(v\mid \neg f,h,m)
$$

只看 $m$ 成立的 3 行 $\{d_5,d_8,d_{10}\}$，逐项数：

| 项 | 条件集合 | 数法 | 结果 |
|---|---|---|---|
| $P(h\mid m)$ | $\{d_5,d_8,d_{10}\}$ | $h$ 为真：$d_8,d_{10}$ | $2/3=0.6666$ |
| $P(\neg f\mid h,m)$ | $\{d_8,d_{10}\}$ | $\neg f$ 为真：全部 | $2/2=1.0$ |
| $P(v\mid \neg f,h,m)$ | $\{d_8,d_{10}\}$ | $v$ 为真：全部 | $2/2=1.0$ |

$$
P(h,\neg f,v\mid m)=\frac{2}{3}\times\frac{2}{2}\times\frac{2}{2}=0.6666
$$

$$
P(m\mid h,\neg f,v)=\frac{0.6666\times0.3}{0.6}=\frac{0.2}{0.6}=0.3333
$$

**另一边的 $\neg m$：**

$$
\begin{aligned}
P(\neg m\mid h,\neg f,v)
&=\frac{P(h\mid\neg m)\times P(\neg f\mid h,\neg m)\times P(v\mid\neg f,h,\neg m)\times P(\neg m)}{P(h,\neg f,v)}\\
&=\frac{0.7143\times0.8\times1.0\times0.7}{0.6}\\
&=\frac{0.4}{0.6}=0.6667
\end{aligned}
$$

（$\neg m$ 有 7 行 $\{d_1,d_2,d_3,d_4,d_6,d_7,d_9\}$；$P(h\mid\neg m)=5/7=0.7143$，$P(\neg f\mid h,\neg m)=4/5=0.8$）

**也有个校验：** $0.3333+0.6667=1.0$ ✓

**结论：**

$$
P(m\mid h,\neg f,v)=0.3333,\qquad P(\neg m\mid h,\neg f,v)=0.6667
$$

> **即使病人既头痛又呕吐，不患脑膜炎的概率仍是患病的两倍。**

### 5.3 假阳性悖论（The Paradox of the False Positive）

上面这个结果看起来自相矛盾：

| 量 | 值 |
|---|---|
| **后验** $P(m\mid h,\neg f,v)$ | **0.3333**（挺低） |
| **似然** $P(h,\neg f,v\mid m)$ | **0.6666**（挺高） |

**原因：先验 $P(m)=0.3$ 太小，压住了似然。**

> **假阳性悖论：** 如果忘记把先验因素算进去，就会出现这个悖论——**要用模型预测一个罕见事件，模型的准确率就必须达到「该事件有多罕见」那样的量级，否则会有相当大概率产生假阳性预测**（即事件并未发生却预测它发生）。

**用罕见病的例子看得最清楚：**

$$
P(t\mid d)=0.99 \quad\text{（似然很高）}
$$
$$
P(d\mid t)=0.0098 \quad\text{（后验很低）}
$$
$$
\text{而}\quad P(d)=0.0001 \quad\text{（先验极低）}
$$

> 检测准确率（0.99）远**不及**疾病罕见程度（0.0001）的倒数，所以假阳性满天飞。

---

## 6. 这条路线的致命缺陷：维度灾难与过拟合

### 6.1 换个查询就崩了

**查询 2：** `HEADACHE = true, FEVER = true, VOMITING = false`

$$
P(m\mid h,f,\neg v)=\frac{P(h\mid m)P(f\mid h,m)P(\neg v\mid f,h,m)P(m)}{P(h,f,\neg v)}=\frac{0.6666\times0\times0\times0.3}{0.1}=0
$$

$$
P(\neg m\mid h,f,\neg v)=\frac{0.7143\times0.2\times1.0\times0.7}{0.1}=1.0
$$

**结果：$P(m)=0$，$P(\neg m)=1.0$。**

### 6.2 这显然不对劲

> 「一个既头痛又发烧的病人患脑膜炎的概率，应该**大于零**才对！」

问题出在哪？

| 环节 | 数值 |
|---|---|
| $P(h,f,\neg v)$ | 只有 **1 行**（$d_1$）匹配 → $0.1$ |
| $P(h,f,\neg v\mid m)$ | $m$ 的 3 行里**一行都不匹配** → $0$ |
| 后果 | 后验被钉死在 0 / 1 |

**诊断：**

1. **数据集不够大** —— 每个条件概率都要"数出足够多的同条件实例"
2. **模型在过拟合训练数据** —— 它记住的是 10 行数据，不是疾病的规律

### 6.3 本质是维度灾难

> 随着描述特征数量增长，数据集规模必须**指数级增长**，才能保证**任何**一个条件概率都还有足够多的、满足条件的实例，从而使算出来的概率是合理的。

$m$ 个二元特征 → 联合分布有 $2^m$ 个格子。10 行数据填 $2^4=16$ 个格子已经很勉强，再加特征就彻底空了。

> **条件独立（conditional independence）与因子分解（factorization）就是用来克服这个缺陷的。**

---

## 7. 条件独立与因子分解

### 7.1 独立（Independence）

> 如果知道一个事件对另一个事件的概率**没有任何影响**（反之亦然），两个事件就**相互独立**。

**独立时：**

$$
P(X\mid Y)=P(X)
\qquad
P(X,Y)=P(X)\times P(Y)
$$

**不独立（dependent）时：**

$$
P(X\mid Y)=\frac{P(X,Y)}{P(Y)}
\qquad
P(X,Y)=P(X\mid Y)P(Y)=P(Y\mid X)P(X)
$$

### 7.2 条件独立（Conditional Independence）

> 完全独立很罕见。更常见的是：**当我们知道第三个事件已经发生时，两个事件变得独立。**

> 已知 $Z$ 的条件下，$X$ 与 $Y$ **条件独立**：

$$
P(X\mid Y,Z)=P(X\mid Z)
\qquad
P(X,Y\mid Z)=P(X\mid Z)\times P(Y\mid Z)
$$

**直觉：** 如果 $t=l$ 是 $q[1],\dots,q[m]$ 的**共同原因**（cause），那么在已知 $t=l$ 的前提下，这些症状之间就条件独立了。

### 7.3 因子分解（Factorization）

如果 $t=l$ **导致**（causes）$q[1],\dots,q[m]$ 发生，则在已知 $t=l$ 时 $q[1],\dots,q[m]$ 相互条件独立，链式法则可大幅化简：

$$
\begin{aligned}
P(\mathbf q[1],\dots,\mathbf q[m]\mid t=l)
&=\prod_{i=1}^{m}P(\mathbf q[i]\mid t=l)
\end{aligned}
\tag{6.13}
$$

**代回贝叶斯定理：**

$$
P(t=l\mid\mathbf q[1],\dots,\mathbf q[m])
=\frac{\left[\prod_{i=1}^{m}P(\mathbf q[i]\mid t=l)\right]\times P(t=l)}{P(\mathbf q[1],\dots,\mathbf q[m])}
\tag{6.14}
$$

**规模对比（这是本节的核心价值）：**

| 写法 | 需要存的参数 |
|---|---|
| **无条件独立分解**（链式法则） | $P(X\mid W)\cdot P(Y\mid X,W)\cdot P(Z\mid Y,X,W)\cdot P(W)$ —— 项数随特征数**指数增长** |
| **条件独立分解** | $P(X\mid W)\cdot P(Y\mid W)\cdot P(Z\mid W)\cdot P(W)$ —— 每项都只依赖**一个**父节点 |

$$
\underbrace{P(X,Y,Z,W)}_{4\text{ 个特征的联合}}
=\underbrace{P(X\mid W)}_{\text{Factor 1}}\times\underbrace{P(Y\mid W)}_{\text{Factor 2}}\times\underbrace{P(Z\mid W)}_{\text{Factor 3}}\times\underbrace{P(W)}_{\text{Factor 4}}
$$

### 7.4 脑膜炎的因子

假设三个症状在给定 $MENINGITIS$ 后相互条件独立，那么整个联合分布只需要**存 4 个因子**：

$$
P(H,F,V,M)=P(M)\times P(H\mid M)\times P(F\mid M)\times P(V\mid M)
$$

| 因子 | 内容 |
|---|---|
| Factor 1 | $P(M)$ |
| Factor 2 | $P(h\mid m),\ P(h\mid\neg m)$ |
| Factor 3 | $P(f\mid m),\ P(f\mid\neg m)$ |
| Factor 4 | $P(v\mid m),\ P(v\mid\neg m)$ |

**从数据里数出来：**

| 因子 | 值 | 数法 |
|---|---|---|
| $P(m)$ | 0.3 | 3/10 |
| $P(h\mid m)$ / $P(h\mid\neg m)$ | 0.6666 / 0.7143 | 2/3、5/7 |
| $P(f\mid m)$ / $P(f\mid\neg m)$ | 0.3333 / 0.4286 | 1/3、3/7 |
| $P(v\mid m)$ / $P(v\mid\neg m)$ | 0.6666 / 0.5714 | 2/3、4/7 |

### 7.5 用因子重算查询 2

**查询：** `h = true, f = true, v = false`

$$
P(m\mid h,f,v)=\frac{P(h\mid m)P(f\mid m)P(\neg v\mid m)P(m)}{\sum_{i}P(h\mid M_i)P(f\mid M_i)P(\neg v\mid M_i)P(M_i)}
$$

$$
=\frac{0.6666\times0.3333\times0.3333\times0.3}{0.6666\times0.3333\times0.3333\times0.3+0.7143\times0.4286\times0.4286\times0.7}
=\frac{0.02222}{0.02222+0.09184}
$$

$$
\boxed{P(m\mid h,f,v)=0.1948}
\qquad
\boxed{P(\neg m\mid h,f,v)=0.8052}
$$

**对比之前的结果：**

| 方法 | $P(m)$ | $P(\neg m)$ |
|---|---|---|
| 链式法则（无假设） | **0** | **1.0** |
| 条件独立分解 | 0.1948 | 0.8052 |

**MAP 结论没变（仍预测 $\neg m$），但后验概率不再极端——模型不再被 0/1 钉死，并且它真的在"泛化"。**

---

## 8. 标准方法：朴素贝叶斯分类器（Naive Bayes' Classifier）

### 8.1 定义

> **朴素贝叶斯模型**：在「给定目标特征水平时，实例中各个描述特征相互条件独立」的假设下，返回 MAP 预测。

$$
\mathbf M(\mathbf q)=\underset{l\in level(\mathbf t)}{\arg\max}\ \left(\prod_{i=1}^{m}P(\mathbf q[i]\mid t=l)\right)\times P(t=l)
\tag{6.16}
$$

**"朴素（naive）"在哪？** 它**天真地假设**：领域内每个描述特征，在给定目标特征状态时，与所有其它描述特征条件独立。

### 8.2 为什么这个"错"的假设反而好用

| 优势 | 说明 |
|---|---|
| **抗数据碎片化** | 只需估计「单特征 × 目标」的二维表，不需要 $2^m$ 维联合表 |
| **缓解维度灾难** | 小数据集 / 稀疏数据下尤其重要 |
| **适合文本分析** | 例如**垃圾邮件过滤**（词袋特征维度极高但稀疏） |
| **天然处理缺失特征值** | 缺失的那个特征直接从乘积里去掉即可 |

> 这个假设虽然经常是**错的**，但它让朴素贝叶斯能以**最大程度因子分解**它使用的领域表示。
> 令人惊讶的是，考虑到这个假设的朴素与强度，**朴素贝叶斯往往表现相当不错**。

### 8.3 训练极其简单（只有两步）

1. 计算每个目标水平的**先验**
2. 计算每个特征在**每个目标水平下的条件概率**

### 8.4 完整算例：贷款申请欺诈检测

**数据集（Table 6.2）：** 20 条贷款申请

| ID | CREDIT HISTORY | GUARANTOR / COAPPLICANT | ACCOMODATION | FRAUD |
|---:|---|---|---|---|
| 1 | current | none | own | true |
| 2 | paid | none | own | false |
| 3 | paid | none | own | false |
| 4 | paid | **guarantor** | rent | true |
| 5 | arrears | none | own | false |
| 6 | arrears | none | own | true |
| 7 | current | none | own | false |
| 8 | arrears | none | own | false |
| 9 | current | none | rent | false |
| 10 | none | none | own | true |
| 11 | current | coapplicant | own | false |
| 12 | current | none | own | true |
| 13 | current | none | rent | true |
| 14 | paid | none | own | false |
| 15 | arrears | none | own | false |
| 16 | current | none | own | false |
| 17 | arrears | coapplicant | rent | false |
| 18 | arrears | none | **free** | false |
| 19 | arrears | none | own | false |
| 20 | paid | none | own | false |

（`FRAUD = true`：$d_1,d_4,d_6,d_{10},d_{12},d_{13}$，共 6 条；`false` 14 条）

**从数据数出的概率（Table 6.3）：**

| 概率 | 值 | 概率 | 值 |
|---|---:|---|---:|
| $P(fr)$ | 0.3 | $P(\neg fr)$ | 0.7 |
| $P(CH=none\mid fr)$ | 0.1666 | $P(CH=none\mid\neg fr)$ | **0** |
| $P(CH=paid\mid fr)$ | 0.1666 | $P(CH=paid\mid\neg fr)$ | 0.2857 |
| $P(CH=current\mid fr)$ | 0.5 | $P(CH=current\mid\neg fr)$ | 0.2857 |
| $P(CH=arrears\mid fr)$ | 0.1666 | $P(CH=arrears\mid\neg fr)$ | 0.4286 |
| $P(GC=none\mid fr)$ | 0.8334 | $P(GC=none\mid\neg fr)$ | 0.8571 |
| $P(GC=guarantor\mid fr)$ | 0.1666 | $P(GC=guarantor\mid\neg fr)$ | **0** |
| $P(GC=coapplicant\mid fr)$ | **0** | $P(GC=coapplicant\mid\neg fr)$ | 0.1429 |
| $P(ACC=own\mid fr)$ | 0.6666 | $P(ACC=own\mid\neg fr)$ | 0.7857 |
| $P(ACC=rent\mid fr)$ | 0.3333 | $P(ACC=rent\mid\neg fr)$ | 0.1429 |
| $P(ACC=free\mid fr)$ | **0** | $P(ACC=free\mid\neg fr)$ | 0.0714 |

**查询 A：** `CH = paid, GC = none, ACC = rent`

$$
\left(\prod_{k=1}^{m}P(\mathbf q[k]\mid fr)\right)\times P(fr)=0.1666\times0.8334\times0.3333\times0.3=\mathbf{0.0139}
$$

$$
\left(\prod_{k=1}^{m}P(\mathbf q[k]\mid\neg fr)\right)\times P(\neg fr)=0.2857\times0.8571\times0.1429\times0.7=\mathbf{0.0245}
$$

**预测：`FRAUDULENT = false`**（0.0245 > 0.0139）

> **注意这里模型在"泛化"：** 数据集里没有哪一行同时是 `paid + none + rent`，但模型仍给出了概率——这正是条件独立带来的覆盖能力。

### 8.5 零概率问题（0.0 陷阱）

**查询 B：** `CH = paid, GC = guarantor, ACC = free`

$$
P(fr)\text{ 分数}=0.1666\times0.1666\times\mathbf{0}\times0.3=0
\qquad
P(\neg fr)\text{ 分数}=0.2857\times\mathbf{0}\times0.0714\times0.7=0
$$

**两个候选都是 0，模型无法做决策。**

原因：Table 6.3 里有 4 个 **0**（$P(CH=none\mid\neg fr)$、$P(GC=guarantor\mid\neg fr)$、$P(GC=coapplicant\mid fr)$、$P(ACC=free\mid fr)$），只要查询命中其中一个，整个连乘就被清零。

---

## 9. 平滑（Smoothing）

### 9.1 拉普拉斯平滑（Laplacian Smoothing）

> **平滑**：从概率份额较多的那些事件上取一点概率，分给这一组里其它概率（尤其是 0 的那些）。

$$
P(f=v\mid t)=\frac{count(f=v\mid t)+k}{count(f\mid t)+\left(k\times|Domain(f)|\right)}
$$

| 符号 | 含义 |
|---|---|
| $count(f=v\mid t)$ | 满足 $f=v$ 且目标为 $t$ 的行数 |
| $count(f\mid t)$ | 目标为 $t$ 的总行数 |
| $\lvert Domain(f)\rvert$ | 特征 $f$ 的取值个数（水平数） |
| $k$ | 预设参数 |

**$k$ 的含义：**

- $k$ 越大，平滑越强——从大概率那里拿走的概率质量越多，分给小概率的越多
- 通常取**小值**：1、2、3

**注意：先验 $P(t)$ 不做平滑**（课件里 $P(fr)=0.3$、$P(\neg fr)=0.7$ 保持不变）。

### 9.2 算例：对 GUARANTOR/COAPPLICANT 平滑（$k=3$，条件为 $\neg fr$）

| 参数 | 值 |
|---|---:|
| $count(GC\mid\neg fr)$ | 14 |
| $count(GC=none\mid\neg fr)$ | 12 |
| $count(GC=guarantor\mid\neg fr)$ | 0 |
| $count(GC=coapplicant\mid\neg fr)$ | 2 |
| $\lvert Domain(GC)\rvert$ | 3 |

| 原始概率 | 值 | → | 平滑后 | 计算 | 值 |
|---|---:|---|---|---|---:|
| $P(GC=none\mid\neg fr)$ | 0.8571 | → | $P(GC=none\mid\neg fr)$ | $\frac{12+3}{14+(3\times3)}$ | **0.6522** |
| $P(GC=guarantor\mid\neg fr)$ | 0 | → | $P(GC=guarantor\mid\neg fr)$ | $\frac{0+3}{14+9}$ | **0.1304** |
| $P(GC=coapplicant\mid\neg fr)$ | 0.1429 | → | $P(GC=coapplicant\mid\neg fr)$ | $\frac{2+3}{14+9}$ | **0.2174** |

三者和 $=0.6522+0.1304+0.2174=1.0$ ✓

### 9.3 平滑后的完整概率表（Table 6.8，$k=3$）

| 概率 | 平滑前 | 平滑后 | 概率 | 平滑前 | 平滑后 |
|---|---:|---:|---|---:|---:|
| $P(fr)$ | 0.3 | **0.3** | $P(\neg fr)$ | 0.7 | **0.7** |
| $P(CH=none\mid fr)$ | 0.1666 | 0.2222 | $P(CH=none\mid\neg fr)$ | 0 | **0.1154** |
| $P(CH=paid\mid fr)$ | 0.1666 | 0.2222 | $P(CH=paid\mid\neg fr)$ | 0.2857 | 0.2692 |
| $P(CH=current\mid fr)$ | 0.5 | 0.3333 | $P(CH=current\mid\neg fr)$ | 0.2857 | 0.2692 |
| $P(CH=arrears\mid fr)$ | 0.1666 | 0.2222 | $P(CH=arrears\mid\neg fr)$ | 0.4286 | 0.3462 |
| $P(GC=none\mid fr)$ | 0.8334 | 0.5333 | $P(GC=none\mid\neg fr)$ | 0.8571 | 0.6522 |
| $P(GC=guarantor\mid fr)$ | 0.1666 | 0.2667 | $P(GC=guarantor\mid\neg fr)$ | 0 | **0.1304** |
| $P(GC=coapplicant\mid fr)$ | 0 | **0.2** | $P(GC=coapplicant\mid\neg fr)$ | 0.1429 | 0.2174 |
| $P(ACC=own\mid fr)$ | 0.6666 | 0.4667 | $P(ACC=own\mid\neg fr)$ | 0.7857 | 0.6087 |
| $P(ACC=rent\mid fr)$ | 0.3333 | 0.3333 | $P(ACC=rent\mid\neg fr)$ | 0.1429 | 0.2174 |
| $P(ACC=free\mid fr)$ | 0 | **0.2** | $P(ACC=free\mid\neg fr)$ | 0.0714 | 0.1739 |

**观察：所有 0 都被"抬"起来了，同时原本的大概率被压低。**

### 9.4 平滑后重算查询 B（`paid, guarantor, free`）

$$
P(fr)\text{ 分数}=0.3\times0.2222\times0.2667\times0.2=\mathbf{0.0036}
$$

$$
P(\neg fr)\text{ 分数}=0.7\times0.2692\times0.1304\times0.1739=\mathbf{0.0043}
$$

**预测：`FRAUDULENT = false`**（0.0043 > 0.0036）

**对比：**

| 状态 | $P(fr)$ 分数 | $P(\neg fr)$ 分数 | 能否决策 |
|---|---:|---:|---|
| 平滑前 | 0 | 0 | ❌ 无法决策 |
| 平滑后 | 0.0036 | 0.0043 | ✅ 预测 false |

---

## 10. 连续特征之一：概率密度函数（PDF）

### 10.1 什么是 PDF

> **概率密度函数（Probability Density Function, PDF）**：用一个数学函数来表示连续特征的概率分布。

例如正态分布：

$$
N(x\mid\mu,\sigma)=\frac{1}{\sqrt{2\pi}\,\sigma}\,e^{-\frac{(x-\mu)^2}{2\sigma^2}}
$$

**68–95–99.7 法则：**

| 范围 | 约含观测比例 |
|---|---|
| $\mu\pm1\sigma$ | 68% |
| $\mu\pm2\sigma$ | 95% |
| $\mu\pm3\sigma$ | 99.7% |

**PDF 定义一条密度曲线，曲线形状由两件事决定：**

1. 用来定义 PDF 的**统计分布**（normal / student-t / exponential / …）
2. 该分布的**参数取值**

### 10.2 几个常用分布

#### （1）正态分布 Normal

- 位置参数 $\mu$、尺度参数 $\sigma$
- **轻尾（light tails）**
- 属于**位置-尺度族（location-scale family）**

#### （2）Student-t 分布

概率密度函数用到 **Gamma 函数**：

$$
\Gamma(t)=\int_{0}^{\infty}k^{t-1}e^{-k}\,dk
$$

- 关于**单峰对称**
- 参数 $\kappa$ 是**自由度（degrees of freedom）**
- 用于拟合数据时，**自由度 = 样本量 − 1**
- 也属于位置-尺度族：位置参数 $\phi$（峰的位置）、非负尺度参数 $\rho$（散布程度）
- **重尾（fat/heavy tails）**

**正态 vs Student-t 的核心区别：**

| 分布 | 尾部 | 后果 |
|---|---|---|
| 正态 | **轻尾** | 对**离群点敏感** |
| Student-t | **重尾** | 对**离群点更稳健（robust）** |

![alt text](./photos/Light%20tails%20vs%20heavy%20tails.png)

> **常见错误：** 很多分析者一看到单峰数据就默认套正态分布。
> 应该先用统计检验（如 **Kolmogorov-Smirnov 检验**）判断特征是否真的是正态；如果不是，Student-t 之类的另一个单峰分布可能是更好的拟合。
> 数据量较小或含噪声时，Student-t 对离群点的稳健性是选它的另一个理由。

#### （3）指数分布 Exponential

$$
P(x)=\lambda e^{-\lambda x}
$$

- 参数 $\lambda$ 称为**速率（rate）**
- $\lambda$ 越大，左侧峰值越高、衰减越陡
- **拟合方法：** $\lambda = \dfrac{1}{\text{特征的样本均值}}$

**指数分布常用来建模等待时间：**

- 客服电话多久被接起
- 等公交要等多久
- ……

其中 $\lambda = 1/\text{事件发生的平均时间}$。

#### （4）高斯混合（Mixture of Gaussians）

> 用于表示由**多个子群体**构成的数据。

- 密度曲线的多个峰来自不同子群体（多峰的分布叫 **multimodal**）
- 每个被合并的正态称为一个**成分（component）**
- 成分在加和中的**权重（weight）**决定它对整体密度的贡献
- **每个成分有 3 个参数：** 均值 $\mu$、标准差 $\sigma$、权重 $\omega$
- **所有权重之和必须 = 1**

![alt text](./photos/Mixture%20of%20Gaussians.png)

### 10.3 用 PDF 算概率：面积

> A PDF 是对**密度直方图**的抽象。

**关键认识：** 要用 PDF 算"概率"，必须想成**曲线在某个区间下方的面积**。

$$
P(x-\epsilon/2 \le X \le x+\epsilon/2)\approx PDF(x)\times\epsilon
$$

（可由查概率表，或对区间做积分得到精确面积）

![alt text](./photos/Area%20under%20a%20density%20curve.png)

**近似误差来自两块：**

- 面积 $A$：曲线下被近似**漏掉**的部分
- 面积 $B$：曲线外被近似**误算进**的部分

区间越窄，两块都越小，误差越小。

> **没有硬性规则决定区间大小。**
> 实际做法：**干脆不乘区间宽度**，直接把 PDF 返回的值当作"该特征取该值的**相对**似然度量"。
> 因为朴素贝叶斯里所有候选水平都要乘同样的量，比较大小不受影响。

### 10.4 完整算例：给贷款欺诈加一个连续特征 ACCOUNT BALANCE

**新数据集（Table 6.11）：** 在 Table 6.2 上加一列 `ACCOUNT BALANCE`（申请时账户余额）

| ID | CREDIT HISTORY | GUARANTOR/COAPPLICANT | ACCOMODATION | ACCOUNT BALANCE | FRAUD |
|---:|---|---|---|---:|---|
| 1 | current | none | own | 56.75 | true |
| 2 | current | none | own | 1,800.11 | false |
| 3 | current | none | own | 1,341.03 | false |
| 4 | paid | guarantor | rent | 749.50 | true |
| 5 | arrears | none | own | 1,150.00 | false |
| 6 | arrears | none | own | 928.30 | true |
| 7 | current | none | own | 250.90 | false |
| 8 | arrears | none | own | 806.15 | false |
| 9 | current | none | rent | 1,209.02 | false |
| 10 | none | none | own | 405.72 | true |
| 11 | current | coapplicant | own | 550.00 | false |
| 12 | current | none | own | 223.89 | true |
| 13 | current | none | rent | 103.23 | true |
| 14 | paid | none | own | 758.22 | false |
| 15 | arrears | none | own | 430.79 | false |
| 16 | current | none | own | 675.11 | false |
| 17 | arrears | coapplicant | rent | 1,657.20 | false |
| 18 | arrears | none | free | 1,405.18 | false |
| 19 | arrears | none | own | 760.51 | false |
| 20 | current | none | own | 985.41 | false |

**第一步：为每个目标水平各定义一个 PDF（两者不必用同一种分布）**

$$
P(AB=X\mid fr)=PDF_1(AB=X\mid fr)
\qquad
P(AB=X\mid\neg fr)=PDF_2(AB=X\mid\neg fr)
$$

**第二步：看直方图形状选分布（Figure 6.8）**

| 子集 | 形状 | 选用的分布 |
|---|---|---|
| $FRAUDULENT=true$ | 低值密集、向右拖尾 | **指数分布** |
| $FRAUDULENT=false$ | 近似钟形 | **正态分布** |

![alt text](./photos/Fitted%20PDFs%20for%20account%20balance.png)

**第三步：拟合参数（Table 6.12）**

| 子集 | 样本 | 统计量 | 参数 |
|---|---|---|---|
| $fr$（6 条） | 56.75, 749.50, 928.30, 405.72, 223.89, 103.23 | 均值 $\bar x=411.22$ | $\lambda=\dfrac{1}{411.22}=$ **0.0024** |
| $\neg fr$（14 条） | 1800.11, 1341.03, 1150.00, 250.90, 806.15, 1209.02, 550.00, 758.22, 430.79, 675.11, 1657.20, 1405.18, 760.51, 985.41 | 均值 $\mu=984.26$，标准差 $\sigma=460.94$ | $N(\mu=984.26,\ \sigma=460.94)$ |

**第四步：查询 `CH=paid, GC=guarantor, ACC=free, AB=759.07`**

$$
P(AB=759.07\mid fr)=\lambda e^{-\lambda x}=0.0024\times e^{-0.0024\times759.07}\approx\mathbf{0.00039}
$$

$$
P(AB=759.07\mid\neg fr)=N(759.07\mid 984.26,460.94)\approx\mathbf{0.00077}
$$

**第五步：算分数**

$$
P(fr)\text{ 分数}=0.3\times0.2222\times0.2667\times0.2\times0.00039=\mathbf{0.0000014}
$$

$$
P(\neg fr)\text{ 分数}=0.7\times0.2692\times0.1304\times0.1739\times0.00077=\mathbf{0.0000033}
$$

**预测：`FRAUDULENT = false`**

---

## 11. 连续特征之二：分箱（Binning）

### 11.1 方法

第 3 章讲过两种最常用的分箱技术——**等宽（equal-width）**与**等频（equal-frequency）**——都可以把连续特征变成分类特征。

> **推荐：等频分箱（equal-frequency binning）。**

**分箱后必做一件事：记录原始连续特征的桶边界（thresholds）**，这样查询时才能把新值映射到对应的桶。

### 11.2 算例：再加一个连续特征 LOAN AMOUNT

数据集增加 `LOAN AMOUNT`（申请贷款金额），然后做 4 个**等频**分箱（Table 6.15，按贷款金额升序排列）：

| ID | LOAN AMOUNT | BINNED | FRAUD | ID | LOAN AMOUNT | BINNED | FRAUD |
|---:|---:|---|---|---:|---:|---|---|
| 15 | 500 | bin1 | false | 9 | 20,000 | bin3 | false |
| 19 | 500 | bin1 | false | 7 | 25,000 | bin3 | false |
| 1 | 900 | bin1 | true | 5 | 32,000 | bin3 | false |
| 10 | 9,500 | bin1 | true | 20 | 35,000 | bin3 | false |
| 12 | 9,850 | bin1 | true | 3 | 48,000 | bin3 | false |
| 4 | 10,000 | bin2 | true | 18 | 50,000 | bin4 | false |
| 17 | 15,450 | bin2 | false | 14 | 65,000 | bin4 | false |
| 16 | 16,000 | bin2 | false | 13 | 95,500 | bin4 | true |
| 11 | 16,750 | bin2 | false | 2 | 150,000 | bin4 | false |
| 8 | 18,500 | bin2 | false | 6 | 250,000 | bin4 | true |

**桶边界（thresholds）：**

| 桶 | 区间 |
|---|---|
| bin1 | $\le 9{,}925$ |
| bin2 | $9{,}925 < x \le 19{,}250$ |
| bin3 | $19{,}250 < x \le 49{,}000$ |
| bin4 | $x > 49{,}000$ |

### 11.3 分箱后仍需平滑

即使使用等频分箱，**仍可能出现极端条件概率**。

**本例：** bin3 的 5 条实例**全部**是 `FRAUD = false`，于是

$$
P(BLA=bin3\mid fr)=0
\qquad\text{而}\qquad
P(BLA=bin3\mid\neg fr)=1
$$

> **必须把分箱和平滑结合使用**，才能压住这种极端概率。

**对 4 个桶做拉普拉斯平滑（$k=3$，$\lvert Domain(BLA)\rvert=4$，$fr$ 有 6 条、$\neg fr$ 有 14 条）：**

| 桶 | 计数（$fr$ / $\neg fr$） | 平滑前 | → | 平滑后 |
|---|---|---|---|---|
| bin1 | 3 / 2 | $3/6=0.5$ / $2/14=0.1429$ | → | $\frac{3+3}{6+12}=\mathbf{0.3333}$ / $\frac{2+3}{14+12}=\mathbf{0.1923}$ |
| bin2 | 1 / 4 | $1/6=0.1667$ / $4/14=0.2857$ | → | $\frac{1+3}{18}=\mathbf{0.2222}$ / $\frac{4+3}{26}=\mathbf{0.2692}$ |
| bin3 | 0 / 5 | $0/6=0$ / $5/14=0.3571$ | → | $\frac{0+3}{18}=\mathbf{0.1667}$ / $\frac{5+3}{26}=\mathbf{0.3077}$ |
| bin4 | 2 / 3 | $2/6=0.3333$ / $3/14=0.2143$ | → | $\frac{2+3}{18}=\mathbf{0.2778}$ / $\frac{3+3}{26}=\mathbf{0.2308}$ |

（每个 $fr$ 列和 = 1，每个 $\neg fr$ 列和 = 1 ✓）

### 11.4 最终查询（4 个分类 + 1 个连续）

**查询：** `CH=paid, GC=guarantor, ACC=free, AB=759.07, LA=8,000`

$LA=8{,}000 \le 9{,}925$ → 落在 **bin1**。

$$
P(fr)\text{ 分数}=0.0000014\times0.3333=\mathbf{0.000000462}
$$

$$
P(\neg fr)\text{ 分数}=0.0000033\times0.1923=\mathbf{0.000000633}
$$

**预测：`FRAUDULENT = false`**

---

## 12. 贝叶斯网络（Bayesian Networks）

### 12.1 动机：从两个极端之间找折中

前面两条路各走极端：

| 模型 | 假设强度 | 参数规模 |
|---|---|---|
| **全联合分布** | 无假设，最精确 | 随特征数**指数爆炸** |
| **朴素贝叶斯** | 假设所有描述特征全局条件独立 | 极小，但可能失真 |

> **贝叶斯网络用图结构编码特征子集之间的结构性关系——直接因果影响与条件独立——从而给出一个折中方案。**

- 表示通常比全联合分布**紧凑**
- 但**不强制**断言所有描述特征之间全局条件独立
- 是**全联合分布与朴素贝叶斯之间的中间态**，在模型紧凑性与预测精度之间提供有用的折中
- **反过来看：朴素贝叶斯分类器就是一个具有特定拓扑结构的贝叶斯网络**——所有描述特征都是目标特征的子节点，且彼此之间没有边

![alt text](./photos/Naive%20Bayes%20as%20a%20Bayesian%20network.png)

（用式 (6.19) 验证：对朴素贝叶斯的星形拓扑，$t$ 的 Markov blanket 只有它的子节点 $d_1,\dots,d_m$，于是

$$
P(t,n)=P(t)\prod_{j\in Children(t)}P(j\mid t)
$$

正是式 (6.16) 的预言模型，两者等价。）

### 12.2 三要素

贝叶斯网络是一个**有向无环图（directed acyclical graph, DAG）**，由三个基本元素组成：

| 元素 | 说明 |
|---|---|
| **节点 Nodes** | 领域中的每个特征由图中**一个节点**表示 |
| **边 Edges** | 节点之间用**有向链接**连接；连接方式编码节点间的**影响**与**条件独立**关系 |
| **条件概率表 CPT** | 每个节点都配一张 CPT；CPT 列出该节点所表示特征的概率分布，条件是其**通过边相连的其它节点** |

![alt text](./photos/Bayesian%20network%20examples.png)

**两个例子：**

- **(a)** 两个二元特征：$A \to B$。结构陈述的是：**$A$ 的取值直接影响 $B$ 的取值**。
  （$A$ 是 **parent node 父节点**，$B$ 是 **child node 子节点**）
- **(b)** 4 个二元特征，含一条跨越 **3 代节点**的路径：$D, C, B$。结构为 $A\to B$、$D\to C$、$C\to B$。

### 12.3 联合事件的分解

有向边 $A\to B$ 在概率上陈述：

$$
P(A,B)=P(B\mid A)\times P(A)
\tag{6.17}
$$

**例：**

$$
P(a,\neg b)=P(\neg b\mid a)\times P(a)=0.7\times0.4=0.28
$$

**一般地**，对 $N$ 个节点的网络，事件 $x_1,\dots,x_n$ 的概率为：

$$
P(x_1,\dots,x_n)=\prod_{i=1}^{n}P\left(x_i\mid Parents(x_i)\right)
\tag{6.18}
$$

其中 $Parents(x_i)$ 表示图中**直接连入**节点 $x_i$ 的节点集合。

**这就是全联合分布的一个紧凑表示。**

**例：用图 6.9(b) 算 $P(a,\neg b,\neg c,d)$**

$$
P(a,\neg b,\neg c,d)=P(\neg b\mid a,\neg c)\times P(\neg c\mid d)\times P(a)\times P(d)
$$

$$
=0.5\times0.8\times0.4\times0.4=0.064
$$

**图 6.9(b) 的完整 CPT 与全联合分布（Table，16 行，总和 = 1.0）：**

| $A$ | $D$ | $C$ | $B$ | $P(A)$ | $P(D)$ | $P(C\mid D)$ | $P(B\mid A,C)$ | $P(A,D,C,B)$ |
|---|---|---|---|---|---|---|---|---:|
| T | T | T | T | 0.4 | 0.4 | 0.2 | 0.2 | 0.0064 |
| T | T | T | F | 0.4 | 0.4 | 0.2 | 0.8 | 0.0256 |
| T | T | F | T | 0.4 | 0.4 | 0.8 | 0.5 | 0.0640 |
| T | T | F | F | 0.4 | 0.4 | 0.8 | 0.5 | 0.0640 |
| T | F | T | T | 0.4 | 0.6 | 0.2 | 0.2 | 0.0096 |
| T | F | T | F | 0.4 | 0.6 | 0.2 | 0.8 | 0.0384 |
| T | F | F | T | 0.4 | 0.6 | 0.8 | 0.5 | 0.0960 |
| T | F | F | F | 0.4 | 0.6 | 0.8 | 0.5 | 0.0960 |
| F | T | T | T | 0.6 | 0.4 | 0.2 | 0.4 | 0.0192 |
| F | T | T | F | 0.6 | 0.4 | 0.2 | 0.6 | 0.0288 |
| F | T | F | T | 0.6 | 0.4 | 0.8 | 0.3 | 0.0576 |
| F | T | F | F | 0.6 | 0.4 | 0.8 | 0.7 | 0.1344 |
| F | F | T | T | 0.6 | 0.6 | 0.2 | 0.4 | 0.0288 |
| F | F | T | F | 0.6 | 0.6 | 0.2 | 0.6 | 0.0432 |
| F | F | F | T | 0.6 | 0.6 | 0.8 | 0.3 | 0.0864 |
| F | F | F | F | 0.6 | 0.6 | 0.8 | 0.7 | 0.2016 |

**读法：** $P(C\mid D)$ 与 $A,B$ 无关（$C$ 的父节点只有 $D$）；$P(B\mid A,C)$ 同时依赖 $A$ 与 $C$。

### 12.4 用贝叶斯定理反向推理

贝叶斯网络不只能算正向（父→子），也能**用贝叶斯定理把依赖方向反转**。

**例：** 对图 6.9(a) 的简单网络，算 $P(a\mid\neg b)$

$$
P(a\mid\neg b)=\frac{P(\neg b\mid a)P(a)}{P(\neg b)}
=\frac{P(\neg b\mid a)P(a)}{\sum_{A_i}P(\neg b\mid A_i)P(A_i)}
$$

$$
=\frac{0.7\times0.4}{0.7\times0.4+0.6\times0.6}=\frac{0.28}{0.64}=0.4375
$$

### 12.5 Markov blanket（马尔可夫毯）

**核心概念：** 判断"条件独立"时，不光要看父节点，还要看**子节点以及子节点的其它父节点**。

> **Markov blanket（马尔可夫毯）**：图中使得某节点与图中其余部分**独立**的那组节点。

![alt text](./photos/Markov%20blanket.png)

（灰色节点 = 黑色节点的 Markov blanket；已知灰色节点状态后，黑节点与所有白色节点条件独立）

**节点 $x_i$ 的条件独立定义：**

$$
\begin{aligned}
P\left(x_i\mid x_1,\dots,x_{i-1},x_{i+1},\dots,x_n\right)
\ \propto\ 
&P\left(x_i\mid Parents(x_i)\right)\\
&\times\prod_{x_j\in Children(x_i)}P\left(x_j\mid Parents(x_j)\right)
\end{aligned}
\tag{6.19}
$$

> **易错点：** 教材/课件把式 (6.19) 写成等号，但右边其实只给出**与条件概率成比例**的量，必须对 $x_i$ 的所有取值**归一化**才是概率。

**例：算 $P(c\mid\neg a,b,d)$**

$$
P(c\mid\neg a,b,d)\ \propto\ P(c\mid d)\times P(b\mid\neg a,c)=0.2\times0.4=0.08
$$

$$
P(\neg c\mid\neg a,b,d)\ \propto\ P(\neg c\mid d)\times P(b\mid\neg a,\neg c)=0.8\times0.3=0.24
$$

**归一化：**

$$
P(c\mid\neg a,b,d)=\frac{0.08}{0.08+0.24}=\frac{0.08}{0.32}=\mathbf{0.25}
\qquad
P(\neg c\mid\neg a,b,d)=\mathbf{0.75}
$$

**对照验证（直接查全联合分布）：**

$$
P(c\mid\neg a,b,d)=\frac{P(\neg a,b,c,d)}{P(\neg a,b,d)}=\frac{0.0192}{0.0192+0.0576}=\frac{0.0192}{0.0768}=0.25\ \checkmark
$$

> **注意：$P(c\mid\neg a,b,d)=0.25 \neq P(c\mid d)=0.2$。** 这说明在贝叶斯网络里，只知道父节点 $D$ **不足以**让 $C$ 独立——因为 $C$ 还有一个子节点 $B$ 被观测到了。

### 12.6 父节点未知：sum out

**问题：** 如果某节点的**父节点取值未知**，计算就变复杂了。

**原因链：**

1. 该节点变得依赖其**未知父节点的祖先**
2. 要算该节点的分布，必须把这个未知父节点 **sum out**
3. 要做这个 sum out，又得知道这个未知父节点的分布
4. 而这又要求把"父节点的父节点"sum out……如此递归

**例：算 $P(b\mid a,d)$，其中 $C$ 的状态未知**

$$
P(b\mid a,d)=\sum_{c_i}P(b\mid a,C=c_i,d)
=\frac{\sum_{c_i}P(b\mid a,c_i)P(a)P(c_i\mid d)P(d)}{\sum_{c_i}P(a)P(c_i\mid d)P(d)}
$$

**逐项算（$c$ 与 $\neg c$ 两种）：**

| 项 | 计算 | 值 |
|---|---|---:|
| $P(a,b,c,d)$ | $P(b\mid a,c)P(a)P(c\mid d)P(d)=0.2\times0.4\times0.2\times0.4$ | 0.0064 |
| $P(a,b,\neg c,d)$ | $0.5\times0.4\times0.8\times0.4$ | 0.0640 |
| $P(a,b,d)$ | 两者之和 | **0.0704** |
| $P(a,d)$ | $\sum_c P(a)P(c\mid d)P(d)=0.4\times0.2\times0.4+0.4\times0.8\times0.4$ | **0.16** |

$$
P(b\mid a,d)=\frac{0.0704}{0.16}=\mathbf{0.44}
$$

**反过来校验 $P(c\mid a,b,d)$：**

$$
P(c\mid a,b,d)=\frac{0.0064}{0.0704}=\frac{1}{11}\approx0.0909
\qquad
P(\neg c\mid a,b,d)=\frac{0.064}{0.0704}=\frac{10}{11}\approx0.9091
$$

两者之和 = 1 ✓

#### 更直接的算法：不算分母

同一道题其实不需要那串分母，直接对未知变量**加权求和**即可：

$$
\begin{aligned}
P(b\mid a,d)
&=P(b\mid a,c)\cdot P(c\mid d)+P(b\mid a,\neg c)\cdot P(\neg c\mid d)\\
&=0.2\times0.2+0.5\times0.8\\
&=0.04+0.40\\
&=\mathbf{0.44}
\end{aligned}
$$

四个表项、两次乘法、一次加法。**没有 $P(a)$，没有 $P(d)$，没有分母。**

#### 两种写法的关系

| | 前面的写法（全联合相除） | 直接写法（加权求和） |
|---|---|---|
| 项 1 | $0.2\times0.4\times0.2\times0.4=0.0064$ | $0.2\times0.2=0.04$ |
| 项 2 | $0.5\times0.4\times0.8\times0.4=0.0640$ | $0.5\times0.8=0.40$ |
| 分子 | $0.0704$ | $0.44$ |
| 分母 | $0.16$ | 无 |
| 结果 | $0.0704/0.16=0.44$ | $0.44$ |

**两者恰好相差一个因子 $0.16$：**

$$
0.0064=0.16\times0.04,\qquad 0.064=0.16\times0.40
$$

$$
P(a)P(d)=0.4\times0.4=0.16,\qquad \text{分母}=0.16\times(\underbrace{0.2+0.8}_{=\,1})=0.16
$$

即：分子 $=0.16\times0.44$，分母 $=0.16\times1$，比值仍是 $0.44$。**$0.16$ 在分子分母各出现一次，被约掉了。**

#### 为什么可以这样：四步推导

**第 1 步：全概率公式**（无任何假设，永远成立）

固定 $a,d$，对未知的 $c$ 穷举：

$$
P(b\mid a,d)=\sum_c P(b\mid a,c,d)\cdot P(c\mid a,d)
$$

**第 2 步：$B$ 的父节点只有 $A$ 和 $C$**

给定 $a,c$ 之后 $B$ 与 $D$ 无关：

$$
P(b\mid a,c,d)=P(b\mid a,c)
$$

**第 3 步：$C$ 的父节点只有 $D$**

给定 $d$ 之后 $C$ 与 $A$ 无关：

$$
P(c\mid a,d)=P(c\mid d)
$$

**第 4 步：合并**

$$
P(b\mid a,d)=\sum_c P(b\mid a,c)\,P(c\mid d)
$$

**四个因子变成两个。$P(a)$、$P(d)$ 根本没有出现——不是"约掉"的，而是"从头就不需要"。**

#### 背后的思想

**（1）条件概率 = 对未知变量做加权平均**

$P(b\mid a,d)$ 问的是"已知 $a,d$ 时 $b$ 的概率"。既然 $c$ 不知道，就要**对 $c$ 的所有可能做加权平均，权重是 $c$ 本身有多可能**。

权重不能随便定，**必须由结构给出**（这里是 $P(c\mid d)$）。换成均匀平均就错了：

| 做法 | 结果 |
|---|---|
| 忽略 $c$，两种情形取平均 | $0.35$ ✗ |
| 猜 $c=\neg c$（它更常见） | $0.50$ ✗ |
| 按 $P(c\mid d)=(0.2,\ 0.8)$ 加权 | $\mathbf{0.44}$ ✓ |

$0.35$ 与 $0.44$ 差约 26%。**"加权"不是修辞，权重直接决定答案。**

**（2）常数因子可以提出求和号**

$P(a)$、$P(d)$ 不含 $c$，对求和而言是常数：

$$
\sum_c P(b\mid a,c)\,P(a)\,P(c\mid d)\,P(d)=P(a)P(d)\sum_c P(b\mid a,c)\,P(c\mid d)
$$

分母里也有同一个常数，于是整体约掉。**分母不是"算出来"的，是被"消掉"的。**

**（3）求和只作用于含该变量的因子**

$$
\sum_c \underbrace{P(b\mid a,c)}_{\text{含 }c}\cdot\underbrace{P(c\mid d)}_{\text{含 }c}
$$

$P(a)$、$P(d)$ **不含 $c$，根本不进求和**。反过来，先展开完整联合再相除，等于把它们乘进去又除掉——绕了一圈。

**这正是 sum out 的精髓：求和的作用域被限制在含该变量的少数局部因子上，而不是整张联合表。** 贝叶斯网络能处理大规模问题，靠的就是这一点。

#### 为什么结果自动归一化

不需要分母，更深一层的理由是：

$$
\sum_b\sum_c P(b\mid a,c)P(c\mid d)=\sum_c P(c\mid d)\underbrace{\sum_b P(b\mid a,c)}_{=\,1}=\sum_c P(c\mid d)=1
$$

$P(\cdot\mid d)$ 本身是概率分布。**把若干归一化的分布加权混合，结果必然归一。**

#### 什么时候不能这样省

若求 $P(c\mid\neg a,b,d)$（$b$ 是 $c$ 的**子节点**，属于逆向推理）：

$$
P(c\mid d)\times P(b\mid\neg a,c)=0.2\times0.4=0.08
\qquad
P(\neg c\mid d)\times P(b\mid\neg a,\neg c)=0.8\times0.3=0.24
$$

$$
0.08+0.24=0.32\neq1\ \Rightarrow\ \text{必须除以 }0.32\ \Rightarrow\ 0.25
$$

**原因：这个乘积不是完整的联合分布**（缺了 $P(\neg a)$、$P(d)$ 这些常数因子），所以不归一。

| 求什么 | 求和方向 | 分母 |
|---|---|---|
| $P(b\mid a,d)$ | **顺箭头**（消掉父节点 $C$） | 自动为 1，**可省** |
| $P(c\mid\neg a,b,d)$ | **逆箭头**（条件里含子节点 $B$） | **必须保留** |

**一句话：顺箭头求和可以省分母，逆箭头推理必须留分母。**

### 12.7 贝叶斯网络的优势（总结这段）

> 这个例子展示了贝叶斯网络的力量：
>
> 当我们**没有**网络所有节点状态的完整知识时，就**钳制（clamp）**已知节点的取值，并对其余未知节点 **sum out**。
> 而且在计算过程中，**只需要以节点的 Markov blanket 为条件**，这就**极大减少**了网络所需的概率数量。

**这段话其实说了两件事，分开看就清楚了。**

**① 钳制已知、sum out 未知** —— 就是 12.6 做的事：已知变量当常数固定，未知变量积掉。

**② 只需要以 Markov blanket 为条件** —— 这一条讲的是 12.5 的情形，不是 12.6 的例子。

由式 (6.18)：

$$
P(x_i\mid \text{其余所有节点})\ \propto\ P\big(x_i\mid Parents(x_i)\big)\times\prod_{x_j\in Children(x_i)}P\big(x_j\mid Parents(x_j)\big)
$$

右边只出现三类节点：

- $x_i$ 的**父节点**
- $x_i$ 的**子节点**
- 这些**子节点的其它父节点**

这三类合起来**正好就是 Markov blanket**。所以这句话的意思是：求某节点"其余全知道"时的分布，**只看这几个邻居就够，不必涉及整张网络**。

**验证（对应 12.5）：** 算 $P(c\mid\neg a,b,d)$ 时用的式子是

$$
P(c\mid d)\times P(b\mid\neg a,c)
$$

出现的变量恰好是 $C$ 的 Markov blanket $\{D,B,A\}$，其它节点一个都没有出现。

**③ "极大减少概率数量"指的是存储量，不是这一次的计算量。**

| 表示方式 | 4 节点网络需存的自由参数 |
|---|---|
| 全联合表 | $2^4-1=15$ |
| 本网络的局部 CPT | $1+1+2+4=8$ |

（四项分别是 $P(A)$、$P(D)$、$P(C\mid D)$、$P(B\mid A,C)$）

在 4 个节点上只差不到一倍，**节点数一多，$2^n$ 与局部 CPT 的差距才真正拉开**。

**小结：① 讲的是推理流程，②③ 讲的是参数只依赖局部——是两件事，只是被写在了同一段里。**

### 12.8 学习贝叶斯网络

**两种途径：** 手工构建，或从数据学习。

**从数据学习的难点：**

- 同时学习**拓扑结构**和 CPT 里的**参数**，是一个**计算困难**的任务
- 一个关键困难：**同一个全联合概率分布可以对应多个不同的贝叶斯网络**（见 Figure 6.21 —— 两个不同网络定义同一个联合分布）

**例：证明两个网络等价（都用它算 $P(\neg a,b,c)$）**

| 网络 | 计算 | 结果 |
|---|---|---:|
| (a) | $P(\neg a,b,c)=P(c\mid\neg a,b)\times P(b\mid\neg a)\times P(\neg a)=0.25\times0.5\times0.4$ | 0.05 |
| (b) | $P(\neg a,b,c)=P(\neg a\mid c,b)\times P(b\mid c)\times P(c)=0.5\times0.5\times0.2$ | 0.05 |

**基本方法：局部搜索（local search）**

```text
1. 给定一个种子网络（seed network）
2. 迭代地调整它：加边 / 删边 / 反转边（和/或 增加删除隐节点）
3. 每次结构调整后，迭代地进行参数学习
4. 搜索在"网络拓扑 + CPT 参数"的空间中移动，
   寻找与数据拟合最好的那个
```

**防止过拟合：** 目标函数必须避免通过"造一个连接极密的图"来过度拟合数据。

**常用准则 → 最小描述长度原则（minimum description length）：** 参数最少（描述最短）的解就是最好的解。

**BIC（Bayesian Information Criterion）：**

$$
BIC(g,D)=-log_eP(D\mid\hat P,g)+\left(\frac{d}{2}\times log_e n\right)
$$

| 符号 | 含义 |
|---|---|
| $g$ | 网络图 |
| $D$ | 训练数据 |
| $\hat P$ | $g$ 的 CPT 中的条目集合 |
| $d$ | $g$ 的参数个数（CPT 有多少条目） |
| $n$ | $D$ 中的实例数 |

- 第一项：描述模型**对数据的预测有多好**
- 第二项：**惩罚复杂模型**

**最简单的构建方式 —— 混合法（hybrid approach）：**

1. 网络**拓扑由人给定**
2. 学习任务只是**从数据归纳 CPT**

**给什么拓扑最好？答案：因果图（causal graph）**

> 拓扑结构**正确反映数据集中特征之间因果关系**的贝叶斯网络，称为**因果图**。

**用因果图的两个优势：**

| 优势 | 说明 |
|---|---|
| 1 | 用因果关系思考相对容易，因此编码这些关系的网络也相对容易理解 |
| 2 | 反映领域因果结构的网络，**连接更少、CPT 条目更少**，因而更紧凑 |

### 12.9 用贝叶斯网络做预测

$$
\mathbf M(\mathbf q)=\underset{l\in level(\mathbf t)}{\arg\max}\ BayesianNetwork(t=l,\mathbf q)
\tag{6.23}
$$

> 即：计算目标特征在查询描述特征状态下的**概率分布**，返回**最大后验概率**对应的水平。

#### 例：腐败（Corruption）领域

**数据（Table 6.18(a)）：** 20 个国家的社会经济数据

| 特征 | 含义 |
|---|---|
| **GINI COEF** | 基尼系数，衡量社会平等程度，越大越不平等 |
| **SCHOOL YEARS** | 成年女性平均受教育年数 |
| **LIFE EXP** | 出生时预期寿命 |
| **CPI** | 清廉感知指数（**目标特征**），0 = 极度腐败，100 = 非常清廉 |

| ID | GINI | SCHOOL YEARS | LIFE EXP | CPI | ID | GINI | SCHOOL YEARS | LIFE EXP | CPI |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 27.82 | 0.40 | 59.61 | 1.52 | 11 | 39.20 | 12.50 | 81.30 | 5.81 |
| 2 | 44.49 | 10.10 | 75.77 | 3.00 | 12 | 36.17 | 12.30 | 80.67 | 9.46 |
| 3 | 35.19 | 11.50 | 82.09 | 8.84 | 13 | 48.83 | 4.10 | 51.30 | 2.45 |
| 4 | 54.69 | 7.20 | 73.12 | 3.77 | 14 | 40.11 | 12.90 | 67.62 | 2.45 |
| 5 | 32.56 | 14.20 | 80.99 | 8.67 | 15 | 42.48 | 6.10 | 81.79 | 9.17 |
| 6 | 42.06 | 6.40 | 74.87 | 3.64 | 16 | 63.14 | 8.50 | 54.55 | 4.08 |
| 7 | 30.77 | 5.30 | 70.48 | 2.86 | 17 | 25.00 | 12.80 | 81.43 | 9.30 |
| 8 | 28.31 | 12.00 | 80.24 | 8.05 | 18 | 35.97 | 13.00 | 80.09 | 7.78 |
| 9 | 59.21 | 3.40 | 45.00 | 1.80 | 19 | 40.81 | 13.70 | 78.51 | 7.14 |
| 10 | 34.28 | 11.50 | 80.15 | 7.54 | 20 | 50.10 | 6.70 | 53.68 | 2.23 |

（Table 6.18(b) 把这些特征都**二值化**成 low / high，CPT 由二值化后的数据算得）

**因果结构（Figure 6.13）：**

> 社会越平等 → 在健康与教育上的投入越高 → 腐败程度越低

$$
GC \longrightarrow SY,\qquad GC \longrightarrow LE,\qquad SY \longrightarrow CPI,\qquad LE \longrightarrow CPI
$$

![alt text](./photos/Corruption%20domain%20Bayesian%20network.png)

**用到的 CPT：**

| 表 | 值 |
|---|---|
| $P(GC=H)=0.5$ | （先验） |
| $P(SY=H\mid GC=L)=0.8$，$P(SY=H\mid GC=H)=0.2$ | |
| $P(LE=H\mid GC=L)=0.8$，$P(LE=H\mid GC=H)=0.2$ | |
| $P(CPI=H\mid SY=H,LE=H)=1.0$ | |
| $P(CPI=H\mid SY=H,LE=L)=0$ | |

#### 情形 1：所有描述特征已知

**查询：** `GINI COEF = low, SCHOOL YEARS = high, LIFE EXP = high`

因为 $CPI$ 的**两个父节点都已知**，$CPI$ 的分布**与 GINI COEF 无关**——直接从 $CPI$ 节点的 CPT 读出即可：

$$
P(CPI=H\mid SY=H,LE=H)=1.0
$$

**预测：`CPI = high`**

#### 情形 2：有描述特征缺失

**查询：** `GINI COEF = high, SCHOOL YEARS = high`（**LIFE EXP 缺失**）

$$
P(CPI=H\mid SY=H,GC=H)=\frac{\sum_{i\in\{H,L\}}P(CPI=H,SY=H,GC=H,LE=i)}{P(SY=H,GC=H)}
$$

**分子（把缺失的 $LE$ sum out）：**

$$
\begin{aligned}
&=\sum_{i\in\{H,L\}}\left[P(CPI=H\mid SY=H,LE=i)\times P(SY=H\mid GC=H)\times P(LE=i\mid GC=H)\times P(GC=H)\right]\\
&=1.0\times0.2\times0.2\times0.5+0\times0.2\times0.8\times0.5\\
&=0.02
\end{aligned}
$$

**分母：**

$$
P(SY=H,GC=H)=P(SY=H\mid GC=H)\times P(GC=H)=0.2\times0.5=0.1
$$

**结果：**

$$
P(CPI=H\mid SY=H,GC=H)=\frac{0.02}{0.1}=\mathbf{0.2}
$$

**所以 $P(CPI=low)=0.8$，网络预测 `CPI = low`。**

> **这就是贝叶斯网络最漂亮的地方：它给"查询中有一个或多个描述特征值缺失"的情形，提供了一个优雅的解决方案。**
> 其他模型要么得先填补缺失值，要么直接无法处理。

### 12.10 Gibbs 采样（近似推理）

**动机：** 用贝叶斯网络做**精确推理（exact inference）**时，计算复杂度可能爆炸。一个流行的应对方式是用 **MCMC（Markov Chain Monte Carlo）** 算法来**近似**所需的概率分布。

> **Gibbs 采样（Gibbs sampling）**是最著名的 MCMC 算法之一。

**步骤：**

```text
1. 钳制（clamp）证据变量的取值，随机初始化非证据变量的取值
2. 用"该节点以其网络其余部分为条件的分布"来改变某个非证据变量的值，
   由此生成一个样本
3. 选择哪个非证据节点来改变，可以随机，也可以按预定义的顺序迭代
4. 每更新一个节点，就相当于生成了一个新样本
```

**形式化：** 设网络有 3 个非证据节点，按预定义顺序更新，在第 $\tau$ 轮各节点取值为 $x_1^{(\tau)},x_2^{(\tau)},x_3^{(\tau)}$，则接下来的四个状态是：

$$
\begin{aligned}
1.\quad &\left\langle x_1^{(\tau+1)}\gets P\left(x_1\mid x_2^{(\tau)},x_3^{(\tau)}\right),\ x_2^{(\tau)},\ x_3^{(\tau)}\right\rangle\\
2.\quad &\left\langle x_1^{(\tau+1)},\ x_2^{(\tau+2)}\gets P\left(x_2\mid x_1^{(\tau+1)},x_3^{(\tau)}\right),\ x_3^{(\tau)}\right\rangle\\
3.\quad &\left\langle x_1^{(\tau+1)},\ x_2^{(\tau+2)},\ x_3^{(\tau+3)}\gets P\left(x_3\mid x_1^{(\tau+1)},x_2^{(\tau+2)}\right)\right\rangle\\
4.\quad &\left\langle x_1^{(\tau+4)}\gets P\left(x_1\mid x_2^{(\tau+2)},x_3^{(\tau+3)}\right),\ x_2^{(\tau+2)},\ x_3^{(\tau+3)}\right\rangle
\end{aligned}
$$

**算例：** 对 Figure 6.13 的网络，查询 `GINI COEF = high, SCHOOL YEARS = high`

- 使用 **30 轮 burn-in（预热）**
- 用**每 7 轮抽样一次**做 **thinning（稀释）**

| 生成样本数 | $CPI=high$ 的相对频率 |
|---:|---:|
| 500 | 0.196 |
| 2,000 | **0.1975** |
| 精确计算 | **0.2** |

> 相对频率随样本数增加而**逼近真实分布**——这正是 MCMC 收敛的体现。

**用 Gibbs 采样做预测：**

$$
\mathbf M(\mathbf q)=\underset{l\in level(\mathbf t)}{\arg\max}\ Gibbs(t=l,\mathbf q)
\tag{6.24}
$$

---

## 13. 课件附带的期末题（2020）

课件在贝叶斯网络部分放了一道 2020 年期末题作为综合练习：给定一个 4 变量布尔网络的部分 CPT，要求**反解**若干条件分布（如 $P(c)$、$P(D,C\mid A,B)$）以及 CPT 中的未知参数 $P_1,\dots,P_4$。

**解题套路（这道题考的就是这三件事）：**

1. **先做条件独立判定** —— 用式 (6.18) 把联合概率按父节点分解
2. **对未知节点 sum out** —— 用全概率公式把不需要的变量积掉
3. **反解 CPT 参数** —— 把已知的条件概率写成含 $P_i$ 的方程，解出 $P_i$，并用 $0\le P_i\le1$ 约束筛选合理解

---

## 14. 全章小结（Summary）

课件总结要点：

- [ ] 朴素贝叶斯模型可能遭遇**较罕见事件的零概率**问题 —— **平滑**是简单的解法
- [ ] 概率模型处理连续特征有**两种方式**：**概率密度函数**与**分箱**
- [ ] 用 PDF 要求我们把观测数据**匹配到某个已有分布**上
- [ ] 分箱虽然会**损失信息**，但它是概率模型中处理连续特征**简单而有效**的方法
- [ ] 贝叶斯网络的表示通常比**全联合分布**更紧凑，但又**不必**断言所有描述特征之间全局条件独立

**贯穿全章的三条主线：**

```text
概率侧：贝叶斯定理 → 链式法则 → 因子分解 → 朴素贝叶斯
工程侧：零概率 → 平滑；连续特征 → PDF / 分箱
结构侧：全联合分布 ← 贝叶斯网络 → 朴素贝叶斯
         （中间态：既不爆炸，也不瞎假设）
```

**一句话：**
基于概率的学习用**贝叶斯定理**把"我从证据反推原因"这件难事变简单；代价是要算一堆条件概率，而数据不够时就会撞上零概率和过拟合——于是有**条件独立 / 因子分解**（朴素贝叶斯）来压缩参数量、**平滑**来救零概率、**PDF 与分箱**来处理连续特征；当"全局条件独立"这个假设太粗暴时，就用**贝叶斯网络**把假设精确地放在需要的地方，代价是推理变贵，于是又有了 **Gibbs 采样**。

---

## 15. 公式与方法速查卡

### 15.1 概率基础

| 指标 | 公式 |
|---|---|
| 联合概率（dependent） | $P(X,Y)=P(X\mid Y)P(Y)=P(Y\mid X)P(X)$ |
| 联合概率（independent） | $P(X,Y)=P(X)\times P(Y)$ |
| 条件独立 | $P(X,Y\mid Z)=P(X\mid Z)\times P(Y\mid Z)$ |
| 链式法则 | $P(\mathbf q[1],\dots,\mathbf q[m])=P(\mathbf q[1])\times P(\mathbf q[2]\mid\mathbf q[1])\times\cdots$ |

### 15.2 贝叶斯

| 指标 | 公式 |
|---|---|
| 贝叶斯定理 | $P(X\mid Y)=\dfrac{P(Y\mid X)\times P(X)}{P(Y)}$ |
| 先验（从数据数） | $P(Y)=\dfrac{\lvert\{\text{rows where }Y\ is\ the\ case}\}\rvert}{\lvert\{\text{rows}\}\rvert}$ |
| 全概率公式 | $P(Y)=\sum_{i}P(Y\mid X_i)P(X_i)$ |
| 广义贝叶斯 | $P(t=l\mid\mathbf q)=\dfrac{P(\mathbf q\mid t=l)P(t=l)}{P(\mathbf q)}$ |
| MAP 预测 | $\mathbf M_{MAP}(\mathbf q)=\arg\max_{l}\ P(\mathbf q\mid t=l)\times P(t=l)$ |

### 15.3 条件独立与朴素贝叶斯

| 指标 | 公式 |
|---|---|
| 条件独立分解 | $P(\mathbf q[1],\dots,\mathbf q[m]\mid t=l)=\prod_{i=1}^{m}P(\mathbf q[i]\mid t=l)$ |
| 朴素贝叶斯后验 | $P(t=l\mid\mathbf q)=\dfrac{\left[\prod_{i}P(\mathbf q[i]\mid t=l)\right]P(t=l)}{P(\mathbf q)}$ |
| 朴素贝叶斯预测 | $\mathbf M(\mathbf q)=\arg\max_{l}\ \left(\prod_{i=1}^{m}P(\mathbf q[i]\mid t=l)\right)\times P(t=l)$ |

### 15.4 平滑

| 指标 | 公式 |
|---|---|
| 拉普拉斯平滑 | $P(f=v\mid t)=\dfrac{count(f=v\mid t)+k}{count(f\mid t)+k\times\lvert Domain(f)\rvert}$ |
| $k$ 的经验取值 | 1、2、3 |

### 15.5 概率密度函数

| 分布 | 密度函数 | 参数 |
|---|---|---|
| 正态 Normal | $N(x\mid\mu,\sigma)=\dfrac{1}{\sqrt{2\pi}\sigma}e^{-\frac{(x-\mu)^2}{2\sigma^2}}$ | $\mu,\sigma$ |
| 指数 Exponential | $P(x)=\lambda e^{-\lambda x}$ | $\lambda=1/\bar x$ |
| Student-t | 含 Gamma 函数 $\Gamma(t)=\int_0^{\infty}k^{t-1}e^{-k}dk$ | $\kappa$ = 自由度 = $n-1$ |
| 高斯混合 | $\sum_{j}\omega_j N(x\mid\mu_j,\sigma_j)$ | 每个成分 $(\mu_j,\sigma_j,\omega_j)$，$\sum\omega_j=1$ |

| 近似 | 公式 |
|---|---|
| 区间概率近似 | $P(x\pm\epsilon/2)\approx PDF(x)\times\epsilon$ |
| 归一化缺省做法 | 直接取 $PDF(x)$ 作相对似然 |

### 15.6 贝叶斯网络

| 指标 | 公式 |
|---|---|
| 联合分解 | $P(x_1,\dots,x_n)=\prod_{i=1}^{n}P(x_i\mid Parents(x_i))$ |
| 两节点 | $P(A,B)=P(B\mid A)P(A)$ |
| Markov blanket | $P(x_i\mid\text{rest})\propto P(x_i\mid Parents(x_i))\prod_{x_j\in Children(x_i)}P(x_j\mid Parents(x_j))$ |
| 预测 | $\mathbf M(\mathbf q)=\arg\max_{l}\ BayesianNetwork(t=l,\mathbf q)$ |
| Gibbs 预测 | $\mathbf M(\mathbf q)=\arg\max_{l}\ Gibbs(t=l,\mathbf q)$ |
| BIC | $BIC(g,D)=-log_eP(D\mid\hat P,g)+\left(\dfrac{d}{2}log_en\right)$ |

### 15.7 方法速查

| 类别 | 方法 |
|---|---|
| 预测模型 | 贝叶斯 MAP、朴素贝叶斯 |
| 抗零概率 | 拉普拉斯平滑（$k=1,2,3$） |
| 连续特征 | 概率密度函数（Normal / Student-t / Exponential / Mixture of Gaussians）；等频分箱 |
| 分箱 | 等宽、等频（**推荐等频**）；分箱后**仍需平滑** |
| 图模型 | 贝叶斯网络（DAG + CPT） |
| 条件独立 | Markov blanket（父 + 子 + 子的其它父） |
| 结构学习 | 局部搜索 + BIC；因果图；混合法（拓扑给定，只学 CPT） |
| 近似推理 | MCMC、Gibbs sampling（burn-in、thinning） |

---

## 16. 术语中英对照

| 中文 | 英文 |
|---|---|
| 基于概率的学习 | Probability-based Learning |
| 贝叶斯定理 | Bayes' Theorem |
| 概率函数 | Probability Function |
| 联合概率 | Joint Probability |
| 条件概率 | Conditional Probability |
| 概率分布 | Probability Distribution |
| 联合概率分布 | Joint Probability Distribution |
| 边缘化求和 | Summing Out |
| 正向推理 / 逆向推理 | Forward Reasoning / Inverse Reasoning |
| 全概率公式 | Theorem of Total Probability |
| 归一化常数 | Normalization Constant |
| 广义贝叶斯定理 | Generalized Bayes' Theorem |
| 链式法则 | Chain Rule |
| 最大后验 | Maximum A Posteriori (MAP) |
| 后验 / 先验 / 似然 | Posterior / Prior / Likelihood |
| 假阳性悖论 | The Paradox of the False Positive |
| 条件独立 | Conditional Independence |
| 因子分解 | Factorization |
| 因子 | Factor |
| 朴素贝叶斯分类器 | Naive Bayes' Classifier |
| 维度灾难 | Curse of Dimensionality |
| 数据碎片化 | Data Fragmentation |
| 平滑 | Smoothing |
| 拉普拉斯平滑 | Laplacian Smoothing |
| 概率密度函数 | Probability Density Function (PDF) |
| 正态分布 | Normal / Gaussian Distribution |
| Student-t 分布 | Student-t Distribution |
| 重尾 / 轻尾 | Heavy (Fat) Tails / Light Tails |
| 位置-尺度族 | Location-scale Family |
| 自由度 | Degrees of Freedom |
| Gamma 函数 | Gamma Function |
| 指数分布 | Exponential Distribution |
| 速率 | Rate |
| 高斯混合 | Mixture of Gaussians |
| 成分 | Component |
| 权重 | Weight |
| 多峰 | Multimodal |
| 单峰 | Unimodal |
| 稳健性 | Robustness |
| 离群点 | Outlier |
| 分箱 | Binning |
| 等宽分箱 | Equal-width Binning |
| 等频分箱 | Equal-frequency Binning |
| 桶边界 / 阈值 | Bin Thresholds |
| 贝叶斯网络 | Bayesian Network |
| 有向无环图 | Directed Acyclical Graph (DAG) |
| 条件概率表 | Conditional Probability Table (CPT) |
| 父节点 / 子节点 | Parent Node / Child Node |
| 马尔可夫毯 | Markov Blanket |
| 钳制 | Clamp |
| 因果图 | Causal Graph |
| 最小描述长度 | Minimum Description Length |
| 贝叶斯信息准则 | Bayesian Information Criterion (BIC) |
| 局部搜索 | Local Search |
| 种子网络 | Seed Network |
| 混合法 | Hybrid Approach |
| 精确推理 | Exact Inference |
| 马尔可夫链蒙特卡洛 | Markov Chain Monte Carlo (MCMC) |
| 吉布斯采样 | Gibbs Sampling |
| 预热 | Burn-in |
| 稀释 | Thinning |

---

## 17. 总结

```text
找皇后（先验 → 观测 → 修正）
→ 概率论基础：概率函数 / 联合 / 条件 / 分布
→ 联合分布 + summing out
→ 贝叶斯定理：正向 ↔ 逆向
→ 罕见病算例：0.99 准确率 → 0.0098 后验
→ 归一化常数（三种算法）
→ 广义贝叶斯定理
→ 链式法则
→ 贝叶斯 MAP 预测
→ 脑膜炎算例：0.3333 / 0.6667
→ 假阳性悖论：先验太小压住似然
→ 第二个查询：0 / 1.0 → 过拟合 + 维度灾难
→ 条件独立 → 因子分解（4 个因子）
→ 重算：0.1948 / 0.8052
→ 朴素贝叶斯分类器
→ 贷款欺诈算例（0.0139 vs 0.0245）
→ 零概率问题（查询 B：0 vs 0）
→ 拉普拉斯平滑（0.0036 vs 0.0043）
→ 连续特征：PDF（指数 + 正态，0.0000014 vs 0.0000033）
→ 连续特征：分箱（等频 4 桶，0.000000462 vs 0.000000633）
→ 贝叶斯网络：DAG + CPT
    → 联合分解 / 反向推理
    → Markov blanket（注意归一化！）
    → sum out 未知父节点
    → 结构学习（BIC / 因果图）
    → 预测（含缺失特征：腐败算例 0.02/0.1 = 0.2）
    → 近似推理：Gibbs sampling（0.196 → 0.1975 → 0.2）
→ 总结
```

**一句话：**
概率路线是全书唯一**显式输出置信度**的模型家族。它从贝叶斯定理出发，用"先验 × 似然"做决策；用条件独立把指数级的参数降下来（朴素贝叶斯）；用平滑救活零概率；用 PDF 和分箱把连续特征纳进来；最后用贝叶斯网络把"哪些特征独立、哪些不独立"从**全局假设**降级为**局部结构**——代价是推理变贵，于是用 Gibbs 采样近似。
