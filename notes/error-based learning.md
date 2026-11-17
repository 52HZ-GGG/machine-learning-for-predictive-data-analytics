# 基于误差的学习 学习笔记

> 覆盖：误差学习的大思想、简单线性回归、平方误差和、误差曲面、多元线性回归、梯度下降与权重更新规则、学习率与初始权重、权重衰减、分类描述特征编码、逻辑回归、基函数与非线性关系、多项逻辑回归、支持向量机与核函数
>
> 对应课件：7-Error-based Learning (A)(B)；教材 Section 7.1~7.5、Appendix C

**总主线：**

```text
大思想：先随便给一组参数，用误差函数判断好坏，再一点点调
    → 简单线性回归：y = w[0] + w[1]x
    → 误差函数 L2：平方误差和（为什么平方、为什么乘 1/2）
    → 误差曲面：权重空间里的一只碗，碗底就是最优参数
    → 多元线性回归：加维、点积、哑特征 d[0] = 1
    → 梯度下降：看斜率、往低处走、重复
        → 权重更新规则（对 L2 求偏导）
        → 学习率：步子多大
        → 学习率衰减：先大步后小步
    → 解释模型：权重 / 标准误 / t 检验
    → 分类描述特征：独热编码
    → 分类目标：逻辑回归（logistic 把 z 压成概率）
    → 非线性：基函数（升维，而不是改算法）
    → 多分类：一对多（r 个模型 + 归一化）
    → 支持向量机：最大间隔 + 核技巧
    → 总结
```

---

## 1. 大思想（The Big Idea）

课件开篇没有讲故事，而是贴了一句贝克特：

> Ever tried. Ever failed. No matter.
> Try Again. Fail again. Fail better.
> —— Samuel Beckett

**这句话就是误差学习的方法论。** 它不指望一次算对，而是：先随便给一组参数，让它失败，看看失败得有多惨，再朝着「失败得更少」的方向挪一步，然后重复。

**课件原文的定义：**

> 参数化的预测模型先用一组**随机参数**初始化，用一个**误差函数**判断这个初始模型在训练集上预测得有多好；根据误差函数的值，**迭代地调整参数**，构造出越来越准确的模型。

三个关键词：**参数化（parameterized）、误差函数（error function）、迭代（iteratively）**。

### 1.1 四条路线里的位置

| 路线 | 模型形态 | 学习方式 | 输出 | 代表 |
|---|---|---|---|---|
| 基于信息 | 树 | 递归划分 + 纯度增益 | 类别 / 数值 | ID3、随机森林 |
| 基于相似 | 记忆（惰性） | 检索最近的邻居 | 类别 / 数值 | kNN |
| 基于概率 | 概率分布 / 图 | 计数 + 贝叶斯 | 概率 | 朴素贝叶斯、贝叶斯网络 |
| **基于误差** | **参数化函数** | **搜索参数使误差最小** | **数值 / 概率** | **线性回归、逻辑回归、SVM** |

前三者是「从数据里直接读出结构」：树读分裂点，kNN 读邻居，贝叶斯读数格子。误差学习是唯一把学习写成**优化问题**的：**模型的形式由人定，模型的参数由数据定。**

### 1.2 归纳偏置

> **目标与描述特征之间的关系，可以用某个参数化函数近似；在所有候选参数中，"让训练误差最小"的那组就是最好的那组。**

第 1 章说过，学习算法靠「训练数据 + 归纳偏置」对抗不适定问题。误差学习的偏置就是这两条：**选定函数形式** + **选定"误差最小 = 最好"**。

推论：**函数形式选错，优化再好也救不回来。** 用直线去拟合 U 形关系，梯度下降会非常认真地把你带到一条"最不差的直线"上——它没有能力告诉你"你该换模型"。这也是后面要引入逻辑回归、基函数、SVM 的根本原因。

---

## 2. 从一条直线开始：简单线性回归

### 2.1 数据

**Table 7.1：都柏林市中心 10 间办公室的租金与特征。**

| ID | SIZE | FLOOR | BROADBAND RATE | ENERGY RATING | RENTAL PRICE |
|---:|---:|---:|---:|---|---:|
| 1 | 500 | 4 | 8 | C | 320 |
| 2 | 550 | 7 | 50 | A | 380 |
| 3 | 620 | 9 | 7 | A | 400 |
| 4 | 630 | 5 | 24 | B | 390 |
| 5 | 665 | 8 | 100 | C | 385 |
| 6 | 700 | 4 | 8 | B | 410 |
| 7 | 770 | 10 | 7 | B | 480 |
| 8 | 880 | 12 | 50 | A | 600 |
| 9 | 920 | 14 | 8 | C | 570 |
| 10 | 1,000 | 9 | 24 | B | 620 |

> ENERGY RATING：办公室的能效等级，A 到 C，A 最节能。

先只留两列（Table 7.1-1）：

| ID | SIZE | RENTAL PRICE |
|---:|---:|---:|
| 1 | 500 | 320 |
| 2 | 550 | 380 |
| 3 | 620 | 400 |
| 4 | 630 | 390 |
| 5 | 665 | 385 |
| 6 | 700 | 410 |
| 7 | 770 | 480 |
| 8 | 880 | 600 |
| 9 | 920 | 570 |
| 10 | 1,000 | 620 |

![alt text](./photos/Office%20rentals%20scatter%20plot.png)

**一眼能看出的两件事：**

- 面积越大，租金越高——正相关
- 这些点大致落在一条**直线**附近，而不是曲线

### 2.2 直线方程

直线的一般式：

$$
y = mx + b
\tag{7.1}
$$

套到这份数据上，课件给出：

$$
\text{RENTAL PRICE} = 6.47 + 0.62 \times \text{SIZE}
\tag{7.2}
$$

**用它做预测：730 平方英尺的办公室月租多少？**

$$
\text{RENTAL PRICE} = 6.47 + 0.62 \times 730 = 459.07
$$

### 2.3 换成机器学习的记号

$$
\mathbf M_{\mathbf w}(\mathbf d) = w[0] + w[1] \times d[1]
\tag{7.3}
$$

| 记号 | 含义 |
|---|---|
| $\mathbf w = \langle w[0], w[1]\rangle$ | **权重（weights）**，也叫模型参数 |
| $d$ | 由**单个**描述特征 $d[1]$ 定义的实例 |
| $\mathbf M_{\mathbf w}(\mathbf d)$ | 模型对实例 $d$ 输出的预测 |

对齐一下：$w[0] = 6.47$（截距），$w[1] = 0.62$（斜率）。

**这里有个必须先问的问题**：6.47 和 0.62 是谁给的？课件是"已经学好了"直接拿来用的。这一章剩下的部分，就是在回答——**这两个数是怎么算出来的？**

---

## 3. 度量误差：平方误差和

要判断一组权重好不好，得量化「预测值和真实值差多少」。

### 3.1 定义

$$
L_2(D,\mathbf w)=\frac{1}{2}\sum_{i=1}^{n}\left(t_i-\mathbf M_{\mathbf w}(\mathbf d_i)\right)^2
\tag{7.4}
$$

展开写：

$$
L_2(D,\mathbf w)=\frac{1}{2}\sum_{i=1}^{n}\left(t_i-(w[0]+w[1]\times d_i[1])\right)^2
\tag{7.5}
$$

这就是**平方误差和（sum of squared errors）**，记作 $L_2$。

### 3.2 四个设计决策，各有理由

| 决策 | 为什么这么定 |
|---|---|
| 用「预测 − 真实」 | 最直观的"错多少" |
| **平方** | ① 正负误差不互相抵消；② 大错惩罚更重（2 倍错 → 4 倍罚）；③ 处处可导 |
| **乘 $\frac12$** | 求导时 $2$ 正好被约掉，式子最干净（纯工程选择，不改变最优解） |
| 对 $n$ 个实例**求和** | 模型要在整体上表现好，不是某一个实例 |

**为什么不用绝对值？** $|x|$ 在 0 处不可导，梯度下降走到谷底会"卡住"——而这一章的全部方法都依赖导数。

**为什么乘 $\frac12$ 不影响结果？** 因为常数倍不改变极值点的位置。后面表 7.2 里那些几万、几千的误差值，都是**已经乘过 $\frac12$** 的版本。

### 3.3 算一算：哪个 $w[1]$ 最好？

固定 $w[0] = 6.47$，只改斜率，看误差怎么变：

| $w[1]$ | $L_2$（平方误差和） |
|---:|---:|
| 0.40 | 136,218 |
| 0.50 | 42,712 |
| **0.62** | **2,836** |
| 0.70 | 20,092 |
| 0.80 | 90,978 |

![alt text](./photos/Candidate%20model%20errors.png)

（图上五条线从下到上分别是 0.4、0.5、0.62、0.7、0.8；短竖线就是每条线的预测误差。）

**结论很清楚：** 0.62 是这五个里最好的，而且它明显处在"两边都变差"的中间。

**但真正的问题没解决：** 候选斜率有无限多个，靠手挑五个不是办法。我们可以把「试」变成「看」——把所有组合的误差画成一张地形图。

---

## 4. 误差曲面（Error Surface）

### 4.1 定义

对**每一组** $(w[0], w[1])$ 都算一次 $L_2$，把所有点连起来，就得到一张曲面：

- $x$-$y$ 平面 = **权重空间（weight space）**
- 曲面本身 = **误差曲面（error surface）**
- **拟合最好的模型 = 曲面上最低的那个点**

![alt text](./photos/Error%20surface%203D.png)

![alt text](./photos/Error%20surface%20contour.png)

左图是三维曲面，右图是等高线俯视图（同一张图的两个视角）。等高线的中心就是谷底。

课件给的范围：$w[0] \in [-10, 20]$，$w[1] \in [-2, 3]$。

### 4.2 最低点在哪：令偏导为零

$$
\frac{\partial}{\partial w[0]}\left[\frac{1}{2}\sum_{i=1}^{n}\left(t_i-(w[0]+w[1]\times d_i[1])\right)^2\right]=0
\tag{7.6}
$$

$$
\frac{\partial}{\partial w[1]}\left[\frac{1}{2}\sum_{i=1}^{n}\left(t_i-(w[0]+w[1]\times d_i[1])\right)^2\right]=0
\tag{7.7}
$$

对简单线性回归，这两个方程可以**直接解出来**（就是最小二乘的正规方程）。既然能直接解，为什么还要梯度下降？

**三个理由：**

1. 逻辑回归的误差函数里套了 logistic，方程解不出来
2. SVM 还带不等式约束，不是简单的极值问题
3. 特征上百个时，解析解要算矩阵逆，代价高

所以需要一个**通用的、只依赖斜率就能走**的方法。这个方法同时适用于上面三种情况。

### 4.3 关键性质：这是一只碗

线性回归的 $L_2$ 曲面是**凸的（convex）**：

- 形状像一只碗
- 只有**一个**全局最小值，没有局部坑
- 从任何起点下坡，终点都是同一个点

这条性质是梯度下降"敢随便初始化"的底气。**记住它**——到逻辑回归那一节，这个性质就不再成立了（见 9.5 的说明）。

---

## 5. 标准方法：多元线性回归 + 梯度下降

### 5.1 多元线性回归

$$
\mathbf M_{\mathbf w}(\mathbf d)=w[0]+w[1]\times d[1]+\cdots+w[m]\times d[m]
\tag{7.8}
$$

其中 $\mathbf d$ 是 $m$ 个描述特征组成的向量，$\mathbf w$ 是 $m+1$ 个权重。

**哑特征技巧：** 凭空造一个恒等于 1 的特征 $d[0]=1$，式子立刻变整齐：

$$
\mathbf M_{\mathbf w}(\mathbf d)=\sum_{j=0}^{m}w[j]\times d[j]=\mathbf w\cdot\mathbf d
\tag{7.9}
$$

其中 $\mathbf w\cdot\mathbf d$ 是两个向量的**点积**。

**为什么爱用这个技巧：** 截距 $w[0]$ 和斜率 $w[1..m]$ 从此走同一套代码、同一个更新公式，不用在循环里特判"第 0 个权重不加特征"。

误差函数跟着改一点点：

$$
L_2(D,\mathbf w)=\frac{1}{2}\sum_{i=1}^{n}\left(t_i-\mathbf w\cdot\mathbf d_i\right)^2
\tag{7.10}
$$

### 5.2 算例：四个特征的租金模型

$$
\text{RENTAL PRICE}=w[0]+w[1]\times\text{SIZE}+w[2]\times\text{FLOOR}+w[3]\times\text{BROADBAND RATE}
$$

（ENERGY RATING 是分类特征，暂时排除，第 8 节处理。）

课件先假定权重已经学好：

$$
w[0]=-0.1513,\quad w[1]=0.6270,\quad w[2]=-0.1781,\quad w[3]=0.0714
$$

**预测：690 平方英尺、11 楼、宽带 50 Mb/s**

$$
\begin{aligned}
\text{RENTAL PRICE}
&=-0.1513+0.6270\times 690-0.1781\times 11+0.0714\times 50\\
&=-0.1513+432.63-1.9591+3.57\\
&=434.0896
\end{aligned}
$$

**怎么读这三个权重：**

| 权重 | 读法 |
|---|---|
| $w[1]=0.6270$ | 面积每多 1 平方英尺，月租约涨 0.63 |
| $w[2]=-0.1781$ | 楼层每高一层，月租约降 0.18（**先别信**，见第 6 节） |
| $w[3]=0.0714$ | 宽带每快 1 Mb/s，月租约涨 0.07 |

### 5.3 梯度下降的直觉

四个动作，反复做：

1. 在权重空间里**随机**选一个点，算出 $L_2$ → 曲面上有了一个位置
2. **求斜率**：对误差函数求导，算出这个位置的梯度
3. 沿着**下坡**方向挪一小步
4. 重复，直到走到谷底

![alt text](./photos/Gradient%20descent%20paths.png)

图里几条线从不同起点出发，最后都汇到中心的白点。**这就是凸曲面的好处：路不同，终点相同。**

### 5.4 算法

```text
GradientDescent(D, α, errorDelta, convergence):
    Require: 训练集 D
    Require: 学习率 α，控制收敛速度
    Require: errorDelta(D, w[j])，决定往哪个方向调 w[j]
    Require: 收敛判据 convergence

    1. w ← 权重空间中的一个随机起点
    2. repeat
    3.     for each w[j] in w do
    4.         w[j] ← w[j] + α × errorDelta(D, w[j])
    5.     end for
    6. until convergence occurs
```

**第 4 行是整个算法的心脏**，其余都是脚手架。

### 5.5 更新规则是怎么推出来的

**先看框架，再看推导。** 梯度下降本身只有一句话，对损失函数没有任何假设：

$$
w[j]\leftarrow w[j]-\alpha\frac{\partial L}{\partial w[j]}
$$

真正展开时，偏导按链式法则分成三格，**每一格填什么由不同的东西决定**：

| 因子 | 取决于 | 本课填什么 |
|---|---|---|
| $\partial L/\partial M$ | 损失函数 | $L_2$ → $M-t$ |
| $\partial M/\partial z$ | 输出函数 | 恒等 → $1$；logistic → $M(1-M)$ |
| $\partial z/\partial w[j]$ | 模型结构 | 线性 → $d[j]$；基函数 → $\phi_j(d)$ |

课件对所有模型都固定 $L_2$，只让中间那格变。**所以下面推的式 (7.11)~(7.17) 是 $L_2$ 的一个特例，不是通用更新式**；通用的只有两句——**沿负梯度走一小步，梯度按链式法则逐层相乘**。

**先简化：假设训练集只有一个实例 $(d, t)$。**

对 $L_2=\frac12(t-\mathbf M_{\mathbf w}(\mathbf d))^2$ 求 $w[j]$ 的偏导，链式法则：

$$
\frac{\partial L_2}{\partial w[j]}=(t-\mathbf M_{\mathbf w}(\mathbf d))\times\frac{\partial}{\partial w[j]}(t-\mathbf M_{\mathbf w}(\mathbf d))
\tag{7.11}
$$

$$
=-(t-\mathbf M_{\mathbf w}(\mathbf d))\times\frac{\partial \mathbf M_{\mathbf w}(\mathbf d)}{\partial w[j]}
\tag{7.12}
$$

而 $\mathbf M_{\mathbf w}(\mathbf d)=\mathbf w\cdot\mathbf d$ 对 $w[j]$ 求导就是 $d[j]$：

$$
=-(t-\mathbf M_{\mathbf w}(\mathbf d))\times d[j]
\tag{7.13}
$$

$$
=(\mathbf M_{\mathbf w}(\mathbf d)-t)\times d[j]
\tag{7.14}
$$

**推广到 $n$ 个实例**：误差相加，导数也相加：

$$
\frac{\partial L_2(D,\mathbf w)}{\partial w[j]}=\sum_{i=1}^{n}\left(\mathbf M_{\mathbf w}(\mathbf d_i)-t_i\right)\times d_i[j]
\tag{7.15}
$$

**方向问题（最容易错的一步）：**

这个偏导指向**误差上升最快**的方向（坡顶）。我们要下坡，所以要**取反**：

$$
\text{errorDelta}(D,w[j])=-\frac{\partial L_2(D,\mathbf w)}{\partial w[j]}=\sum_{i=1}^{n}\left(t_i-\mathbf M_{\mathbf w}(\mathbf d_i)\right)\times d_i[j]
\tag{7.16}
$$

代进 Line 4：

$$
w[j]\leftarrow w[j]+\alpha\sum_{i=1}^{n}\left(t_i-\mathbf M_{\mathbf w}(\mathbf d_i)\right)\times d_i[j]
\tag{7.17}
$$

**三个因子各管一件事：**

| 因子 | 含义 |
|---|---|
| $\alpha$ | 步子多大 |
| $(t_i-\mathbf M_{\mathbf w}(\mathbf d_i))$ | 这个实例错得多离谱、往哪边错 |
| $d_i[j]$ | 这个特征在这个实例上有多大 |

三者相乘的意思是：**"这个特征，该为这个误差负多少责任。"**

$d_i[j]$ 大（特征值大）且误差大 → 这个权重被大幅调整；$d_i[j]=0$ → 这个权重这一轮不背责任，不动。

### 5.6 用直觉验一遍

| 情况 | 含义 | 结果 |
|---|---|---|
| 预测偏高（$t-\mathbf M<0$），$d[j]>0$ | 正向作用被高估 | $w[j]$ 减小 |
| 预测偏高，$d[j]<0$ | 负向作用被高估 | $w[j]$ 增大 |
| 预测偏低（$t-\mathbf M>0$），$d[j]>0$ | 正向作用被低估 | $w[j]$ 增大 |
| 预测偏低，$d[j]<0$ | 负向作用被低估 | $w[j]$ 减小 |

「预测偏高，就把权重往回收；往哪个方向收，看特征本身的正负」——规则不是设计出来的，是求导求出来的。

### 5.7 学习率：步子迈多大

$\alpha$ 决定每次调整的幅度。

| $\alpha$ | 现象 |
|---|---|
| 太小（0.002） | 能走到谷底，但要走非常非常多步 |
| 适中（0.08） | 十几步就到位 |
| 太大（0.18） | 在谷底两侧来回横跳，甚至越跳越高（误差发散） |

![alt text](./photos/Learning%20rate%20comparison.png)

**经验规则：**

- $\alpha$ 的常见范围：$[0.00001,\ 10]$
- 初始权重从 $[-0.2,\ 0.2]$ 的均匀分布里随机取，实践中效果通常不错

**课件原话：** "choosing learning rates is not a well defined science" —— 没有公式，多数人靠经验法则 + 试错。

### 5.8 完整算例

用全部三个连续特征，$\alpha = 0.00000002$（即 $2\times10^{-8}$），初始权重：

$$
w[0]=-0.146,\quad w[1]=0.185,\quad w[2]=-0.044,\quad w[3]=0.119
$$

**第 1 轮**（对 $w[1]$）：

$$
\text{errorDelta}=\sum_i (t_i-\mathbf M)\times d_i[1]=2{,}412{,}074
$$

$$
w[1]\leftarrow 0.185+0.00000002\times 2{,}412{,}074=0.23324148
$$

**第 2 轮**：

$$
\text{errorDelta}=2{,}195{,}616.08
$$

$$
w[1]\leftarrow 0.233+0.00000002\times 2{,}195{,}616.08=0.27691232
$$

**100 轮后收敛：**

$$
\mathbf w=(-0.1513,\ 0.6270,\ -0.1781,\ 0.0714),\qquad L_2=2913.5
$$

（和 5.2 节那组数完全一致——绕了一圈回来了。）

**课件专门追问：为什么学习率小得这么离谱（$2\times10^{-8}$）？**

因为 RENTAL PRICE 的量级是 $[320,\ 620]$，平方后误差动辄几十万，errorDelta 也跟着巨大。权重增量 = $\alpha\times$ 巨大的数，$\alpha$ 必须小到能把它压成"一小步"，否则一步就飞过谷底。

**解决方向：先归一化。** 把特征压到 $[-1,1]$ 后，误差量级下来了，$\alpha$ 就能用正常值（比如 0.02）。课件从这里开始，后面所有例子都先归一化。

---

## 6. 解释模型：权重、标准误、t 检验

### 6.1 权重携带两个信息

- **符号**：这个特征和目标同向还是反向
- **大小**：这个特征变化一个单位，预测变化多少

### 6.2 陷阱：不能直接比权重大小

看到 $w[1]=0.627$、$w[3]=0.071$，很自然会想「SIZE 比 BROADBAND 重要 9 倍」。

**这是错的。** 权重带着特征的**量纲**：SIZE 以平方英尺计，BROADBAND 以 Mb/s 计。单位不同，数值不可比——把 SIZE 换成平方米，权重立刻变成 6.7 左右，"重要性"翻十倍，但模型没变。

**正确做法：统计显著性检验。**

### 6.3 t 检验三步

1. 算检验统计量（t-statistic）
2. 算「出现这么大或更大统计量」的概率 → **p 值（p-value）**
3. p 值 ≤ 预设阈值（常用 5% 或 1%）→ **拒绝原假设**

**原假设 $H_0$：这个描述特征对模型没有显著影响。**

**三个公式：**

$$
se=\sqrt{\frac{\sum_{i=1}^{n}\left(t_i-\mathbf M_{\mathbf w}(\mathbf d_i)\right)^2}{n-2}}
\tag{7.18}
$$

$$
se(d[j])=\frac{se}{\sqrt{\sum_{i=1}^{n}\left(d_i[j]-\bar d[j]\right)^2}}
\tag{7.19}
$$

$$
t=\frac{w[j]}{se(d[j])}
\tag{7.20}
$$

这是**双侧 t 检验**，自由度 = 实例数 $-2$。

**三个量分别在说什么：**

| 量 | 直观含义 | 单位 |
|---|---|---|
| $se$（式 7.18） | 模型整体"平均错多少"——残差的标准差 | 与目标相同（元/月） |
| $se(d[j])$（式 7.19） | **这个权重本身有多不稳**：把模型的误差按这个特征的变动幅度摊到 $w[j]$ 头上 | 与权重相同 |
| $t$（式 7.20） | 信号 ÷ 噪声：权重相对它自身的不确定性有多大 | 无量纲 |

**式 7.19 为什么这么长：** 分母 $\sqrt{\sum(d_i[j]-\bar d[j])^2}$ 是这个特征"偏离均值的总幅度"。特征在样本里摆动得越大，权重就被估得越准，所以它放在**分母**——摆动大 → $se(d[j])$ 小 → $t$ 大。反过来，如果某个特征在训练集里几乎不变（分母接近 0），权重就会被估得极不稳定，$t$ 也就很难大起来。

**$t$ 怎么判断：** $|t|$ 大 = 权重相对**它自身的抖动**足够大（不是抖动绝对小）。同一个 0.627，如果 $se(d[j])=2.5$，$t$ 就只有 0.25，谁也不敢说它有用。粗略的经验界是 $|t|>2$（对应 5% 显著性、样本量不太小时；$df=8$ 时双侧 5% 的精确临界值是 2.306）。

### 6.3.1 $p$ 值是怎么算出来的

**先交代 $t$ 分布是什么**（前面一直在用，但没定义）：

> $t$ 分布是一族**钟形、但尾巴比正态更厚**的概率分布，形状由**自由度 $\nu$** 决定。若 $Z\sim N(0,1)$、$V\sim\chi^2(\nu)$ 且两者独立，则 $T=\dfrac{Z}{\sqrt{V/\nu}}$ 服从 $t(\nu)$。

**为什么不用正态：** 判断权重是否显著，理想做法是算 $z=\dfrac{w-0}{\sigma}$，但真实 $\sigma$ 永远未知，只能用样本估出来的 $se$ 代替。而 $se$ 本身也是估的，会引入额外的不确定性——$t$ 分布更厚的尾巴正好补偿这一层，**样本越少补偿越多**。

**自由度：** $\nu=n-\text{参数个数}$。本课取 $n-2=8$（10 条数据估了截距与斜率两个参数）。

**尾巴厚度决定临界值**（双侧 5%，即两侧各 2.5%）：

| 自由度 $\nu$ | 1 | 3 | **8** | 30 | $\infty$（正态） |
|---|---:|---:|---:|---:|---:|
| 临界值 $t_{0.975,\nu}$ | 12.706 | 3.182 | **2.306** | 2.042 | 1.960 |

所以常说的"经验界 $|t|>2$"，其实是 $\nu=\infty$ 时的 $1.96$ 四舍五入；**样本越小，这个界越不够用**——10 条数据该用 2.306。

![alt text](./photos/Student%20t%20distribution.png)

图上四条曲线：自由度越小，中间越矮、尾巴越厚；红色阴影是本课 $df=8$ 两侧各 2.5% 的区域，边界就落在 $\pm2.306$。**同样卡 5% 的概率，自由度小的分布必须切得更远。**

**三步求 $p$：**

1. **假设 $H_0$ 成立**（真实权重 = 0）
2. 此时 $t=w[j]/se(d[j])$ 服从**自由度为 $n-2$ 的 $t$ 分布**
3. $p$ = 这个分布里 $|T|\ge|t|$ 的**双侧尾部面积**

观测到的 $|t|$ 越大，落进尾巴的面积越小。

**用本课的 $df=8$ 实算：**

| 特征 | $t$ | $p$（实算） | 课件值 |
|---|---:|---:|---:|
| SIZE | 11.504 | $2.96\times10^{-6}$ | < 0.0001 |
| FLOOR | −0.066 | 0.949 | 0.949 |
| BROADBAND | 0.240 | 0.816 | 0.816 |

后两行与课件完全吻合，说明课件用的正是 $df=8$。

**$t$ 分布的尾部没有初等原函数**，所以 $p$ 从来不是手算出来的——查表或用软件。考试只需要会用「$p$ 小 → 拒绝 $H_0$」这个判断。

**一个必须避免的误读：** $p$ 不是"H₀ 为真的概率"。它的准确读法是——**假如 H₀ 为真，出现至少这么极端结果的概率**。所以 $p=0.949$ 不能说成"楼层没有影响的概率是 94.9%"。

> 注：课件把自由度写成 $n-2$，对应"只估两个参数"的简单线性回归；严格说自由度应是 $n-\text{参数个数}$。考试按课件口径即可。

### 6.4 结果（Table 7.4）

| 特征 | 权重 | 标准误 | $t$-statistic | $p$-value |
|---|---:|---:|---:|---:|
| SIZE | 0.6270 | 0.0545 | 11.504 | < 0.0001 |
| FLOOR | −0.1781 | 2.7042 | −0.066 | 0.949 |
| BROADBAND RATE | 0.0714 | 0.2969 | 0.240 | 0.816 |

**读表：**

- **SIZE**：$p<0.0001$，极小 → 拒绝 $H_0$，面积确实影响租金
- **FLOOR**：$p=0.949$，几乎等于"纯随机" → 完全不显著
- **BROADBAND**：$p=0.816$ → 不显著

**所以 5.2 节里"楼层越高越便宜"那句解读是错的。** 那个 $-0.1781$ 只是噪声，标准误（2.7042）比权重本身还大十几倍。

更准确的说法是：**这份数据"说不清"，而不是"楼层确实没影响"。** 权重的 ±1 标准误区间是 $[-2.88,\ 2.53]$，正负两个方向都在里面——样本量（10 条）不足以判断方向，更不足以判断大小。

这是本章最实用的一条纪律：**先看 p 值，再读符号。** 不显著的特征，权重怎么解释都是编故事。

---

## 7. 学习率衰减（Weight Decay）

### 7.1 固定学习率的两难

- 一开始离谷底远 → 想走大步
- 靠近谷底 → 想走小步，否则会跨过去

固定 $\alpha$ 只能二选一。于是让它**随时间变小**：

$$
\alpha=\alpha_0\times\frac{c}{c+\tau}
\tag{7.21}
$$

| 符号 | 含义 |
|---|---|
| $\alpha_0$ | 初始学习率 |
| $c$ | 衰减速度常数（越大衰减越慢） |
| $\tau$ | 当前迭代轮数 |

$\tau=0$ 时 $\alpha=\alpha_0$；$\tau$ 增大，$\alpha\to 0$。

### 7.2 效果对比

同一组参数 $\alpha_0=0.18$：

| 策略 | 结果 |
|---|---|
| 固定 $\alpha=0.18$（图 7.7c） | 在谷底两侧剧烈横跳，误差甚至上升 |
| 衰减 $\alpha_0=0.18,\ c=10$（图 7.8） | 先大步冲下去，再小步收敛，又快又稳 |

**结论：**

- 学习率衰减**几乎总是**比固定学习率表现更好，甚至能救"初始值明显过大"的情况
- 但它没有消除调参：$\alpha_0$ 和 $c$ 仍然是问题相关的，还是得试

---

## 8. 分类描述特征：独热编码

### 8.1 问题

线性回归的结构只接受**连续**特征，而 ENERGY RATING 的取值是 `A` / `B` / `C`。

### 8.2 做法：一个水平一个 0/1 特征

$k$ 个水平 → $k$ 个新品特征（**独热编码 one-hot encoding**）：

**Table 7.5：**

| ID | SIZE | FLOOR | BROADBAND RATE | ER_A | ER_B | ER_C | RENTAL PRICE |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 500 | 4 | 8 | 0 | 0 | 1 | 320 |
| 2 | 550 | 7 | 50 | 1 | 0 | 0 | 380 |
| 3 | 620 | 9 | 7 | 1 | 0 | 0 | 400 |
| 4 | 630 | 5 | 24 | 0 | 1 | 0 | 390 |
| 5 | 665 | 8 | 100 | 0 | 0 | 1 | 385 |
| 6 | 700 | 4 | 8 | 0 | 1 | 0 | 410 |
| 7 | 770 | 10 | 7 | 0 | 1 | 0 | 480 |
| 8 | 880 | 12 | 50 | 1 | 0 | 0 | 600 |
| 9 | 920 | 14 | 8 | 0 | 0 | 1 | 570 |
| 10 | 1,000 | 9 | 24 | 0 | 1 | 0 | 620 |

模型变成：

$$
\begin{aligned}
\text{RENTAL PRICE}={}&w[0]+w[1]\times\text{SIZE}+w[2]\times\text{FLOOR}\\
&+w[3]\times\text{BROADBAND RATE}\\
&+w[4]\times\text{ER\_A}+w[5]\times\text{ER\_B}+w[6]\times\text{ER\_C}
\end{aligned}
$$

**怎么读这些虚拟变量的权重：** $w[4]$ 表示「在面积、楼层、宽带都一样的情况下，A 级比基准级贵多少」。三个虚拟变量永远只有一个为 1，不可能同时为 1。

### 8.3 代价

| 问题 | 说明 |
|---|---|
| 权重变多 | $k$ 个水平带来 $k$ 个新权重 |
| 搜索空间变大 | 权重空间多 $k$ 维，梯度下降更慢 |
| 特征变稀疏 | 大部分实例在这一维上是 0 |

### 8.4 省一个：丢掉一个水平

既然「三个都是 0」这一种状态没被用到，就可以约定：**全 0 ⇒ C 级**，只保留 ER_A 和 ER_B。

| ER_A | ER_B | 实际等级 |
|---:|---:|---|
| 1 | 0 | A |
| 0 | 1 | B |
| 0 | 0 | C（基准水平） |

这样用 $k-1$ 个哑变量表示 $k$ 个水平。被丢掉的那个水平的效应被 $w[0]$ 吸收。

**这是必要的，不只是省事：** 如果保留全部 $k$ 个，三个虚拟变量之和恒为 1，与哑特征 $d[0]=1$ 完全共线，权重不可唯一确定（教科书里叫 dummy variable trap）。

---

## 9. 分类目标：逻辑回归

### 9.1 硬阈值的三个毛病

最直接的想法：先算线性输出 $z=\mathbf w\cdot\mathbf d$，再一刀切：

$$
\mathbf M_{\mathbf w}(\mathbf d)=
\begin{cases}
1 & \text{if } \mathbf w\cdot\mathbf d\ge 0\\
0 & \text{otherwise}
\end{cases}
\tag{7.24}
$$

课件列了三条罪状：

| 毛病 | 后果 |
|---|---|
| **不连续、不可微** | 梯度为 0 或不存在，梯度下降无法工作 |
| **完全自信** | 输出永远 0 或 1，贴近边界的实例也被判成"百分百确定" |
| **没有概率** | 无法表达"72% 可能是欺诈"，无法排序、无法算期望损失 |

### 9.2 logistic 函数

$$
\text{Logistic}(x)=\frac{1}{1+e^{-x}}
\tag{7.25}
$$

其中 $e\approx 2.7183$（欧拉数）。

**性质：**

| 输入 | 输出 |
|---|---|
| $x=0$ | $0.5$ |
| $x\to+\infty$ | $\to 1$ |
| $x\to-\infty$ | $\to 0$ |
| 任意 $x$ | 落在 $(0,1)$，可当概率 |
| 导数 | $\text{Logistic}(x)\,(1-\text{Logistic}(x))$ |

**模型：把线性输出塞进 logistic**

$$
\mathbf M_{\mathbf w}(\mathbf d)=\text{Logistic}(\mathbf w\cdot\mathbf d)=\frac{1}{1+e^{-\mathbf w\cdot\mathbf d}}
\tag{7.26}
$$

对照式 (7.9)：**唯一的差别就是在外面套了一层 logistic**。权重还是那些权重，梯度下降还是那个梯度下降。

### 9.3 决策边界

概率 0.5 对应 $\mathbf w\cdot\mathbf d=0$，也就是一条直线（高维时是超平面）。

**发电机数据集（Table 7.6，56 台）**：RPM（转速）、VIBRATION（振动），目标是第二天 good / faulty。

![alt text](./photos/Generators%20decision%20boundary.png)

课件给的边界：

$$
\text{VIBRATION}=830-0.667\times\text{RPM}
\tag{7.22}
$$

移项成标准形式：

$$
830-0.667\times\text{RPM}-\text{VIBRATION}=0
\tag{7.23}
$$

**代两个实例进去：**

| 实例 | 代入 | 结果 | 位置 | 判定 |
|---|---|---:|---|---|
| RPM=810, VIB=495 | $830-0.667\times810-495$ | −205.27 | 负 → 边界上方 | good |
| RPM=650, VIB=240 | $830-0.667\times650-240$ | +156.45 | 正 → 边界下方 | faulty |

规律：**边界上方的点代入为负，下方的点代入为正。** 这就把"几何位置"翻译成了"符号"。

> 课件第 30 页第二个式子把 650 误写成了 810，按文字描述和结果 156.45 反推，应为 650。

**归一化之后的版本：**

$$
z=0.4077+4.1697\times\text{RPM}+6.0460\times\text{VIBRATION}
$$

![alt text](./photos/Logistic%20decision%20surface.png)

### 9.4 输出就是概率

这是 logistic 最值钱的地方：

$$
P(t'=\text{faulty}\mid\mathbf d)=\mathbf M_{\mathbf w}(\mathbf d)
\tag{7.29}
$$

$$
P(t'=\text{good}\mid\mathbf d)=1-\mathbf M_{\mathbf w}(\mathbf d)
\tag{7.30}
$$

线性回归的输出只能当"数值"，逻辑回归的输出可以当"信念强度"。这一条区别，直接决定了模型能不能进业务流程（排序、定价、风控阈值）。

### 9.5 训练：只改一行

误差函数换成：

$$
L_2(D,\mathbf w)=\frac{1}{2}\sum_{i=1}^{n}\left(t_i-\text{Logistic}(\mathbf w\cdot\mathbf d_i)\right)^2
\tag{7.31}
$$

梯度下降的**框架完全不变**，只有 Line 4 的更新规则变：

$$
w[j]\leftarrow w[j]+\alpha\sum_{i=1}^{n}\left(t_i-\mathbf M_{\mathbf w}(\mathbf d_i)\right)\times\mathbf M_{\mathbf w}(\mathbf d_i)\times\left(1-\mathbf M_{\mathbf w}(\mathbf d_i)\right)\times d_i[j]
\tag{7.33}
$$

**多出来的两个因子 $\mathbf M(1-\mathbf M)$ 是什么？** 就是 logistic 的导数。它的含义非常直观：

| 当前预测 | $\mathbf M(1-\mathbf M)$ | 学习力度 |
|---|---|---|
| 接近 0 或 1 | 接近 0 | 几乎不动（已经很自信） |
| 接近 0.5 | 最大（0.25） | 学得最快（还在犹豫） |

**"已经确定的样本少学，还在摇摆的样本多学"**——这是 logistic 导数自带的行为，不需要额外设计。

**顺带回答 4.3 节留下的伏笔：** 套上 logistic 之后，误差曲面**不再保证是那只碗**（凸性丢了，可能出现局部低谷）。课件没有展开这一点，但它解释了为什么逻辑回归比线性回归更依赖三件事——**归一化、学习率、初始权重**。这三个都是在跟"曲面不规整"作斗争。

**和线性回归对照：**

| | 线性回归 | 逻辑回归 |
|---|---|---|
| 模型 | $\mathbf w\cdot\mathbf d$ | $\text{Logistic}(\mathbf w\cdot\mathbf d)$ |
| 更新式 | $(t-\mathbf M)\,d[j]$ | $(t-\mathbf M)\,\mathbf M(1-\mathbf M)\,d[j]$ |
| 多出的部分 | — | logistic 的导数 |
| 归一化 | 建议做 | **必须做** |

### 9.6 完整算例

**设置：**

- 两个描述特征都归一化到 $[-1,1]$
- $\alpha=0.02$
- 初始权重：$w[0]=-2.9465,\ w[1]=-1.0147,\ w[2]=-2.1610$

（用了 Table 7.7 的扩展数据集：good 和 faulty 在特征空间里**互相重叠**。）

**迭代过程：**

| 轮次 | $w[0]$ | $w[1]$ | $w[2]$ |
|---|---:|---:|---:|
| 初始 | −2.9465 | −1.0147 | −2.1610 |
| 1 | −2.8924 | −1.0287 | −2.1940 |
| 2 | −2.8380 | −1.0416 | −2.2271 |
| 收敛 | **0.4077** | **4.1697** | **6.0460** |

最终 $L_2=1.8804$。

**为什么误差不能降到 0？** 因为扩展数据集中，good 和 faulty 的实例在特征空间**重叠**——不管画哪条直线，都会切错一些点。

课件对此的评价是：模型在"把好机器误判成坏机器"和"把坏机器误判成好机器"之间**取得了不错的平衡**。这句话很重要：**分类模型的目标不是消灭误差，是在两类错误之间选一个代价可接受的折中。**

---

## 10. 非线性关系：基函数

### 10.1 直线不够用

草地生长 vs 降雨（Table 7.9，2012 年 7 月爱尔兰农场）：雨太少不长，雨太多也长不好——**倒 U 形**。

![alt text](./photos/Grass%20growth%20scatter%20plot.png)

能学到的最好直线是：

$$
\text{GROWTH}=-13.510+0.667\times\text{RAIN}
$$

看着就别扭：它说"雨越多长得越好"，永远单调上升，和图上"雨多了反而下降"完全相反。

**问题出在模型形式，不在优化。** 梯度下降再努力，也只能给你"最不差的直线"。

### 10.2 换思路：改数据，不改算法

$$
\mathbf M_{\mathbf w}(\mathbf d)=\sum_{k=0}^{b}w[k]\times\phi_k(\mathbf d)
\tag{7.34}
$$

$\phi_0$ 到 $\phi_b$ 是一组**基函数（basis functions）**，每个对输入向量做不同的变换。

**注意两点：**

1. $b$ 不必等于 $m$，通常 $b$ 比 $m$ 大不少
2. 模型对**权重仍然是线性的** → 梯度下降原封不动就能用

### 10.3 多项式基函数

二次多项式：

$$
\text{GROWTH}=w[0]\phi_0(\text{RAIN})+w[1]\phi_1(\text{RAIN})+w[2]\phi_2(\text{RAIN})
$$

其中：

$$
\phi_0(\text{RAIN})=1,\quad \phi_1(\text{RAIN})=\text{RAIN},\quad \phi_2(\text{RAIN})=\text{RAIN}^2
$$

学出来的结果：

$$
\text{GROWTH}=3.707\,\phi_0+8.475\,\phi_1+(-1.717)\,\phi_2
$$

即 $3.707+8.475\,\text{RAIN}-1.717\,\text{RAIN}^2$ —— 一条开口向下的抛物线。

![alt text](./photos/Non-linear%20regression%20fit.png)

**注意这里的思维跳跃：** 我们没换算法，没换损失函数，只是把输入 $x$ 变成了 $(1, x, x^2)$。**在三维空间里，这条抛物线是一个线性模型。**

### 10.4 逻辑回归也能加基函数

EEG 数据集（Table 7.10）：看正面/负面图片时 P20、P45 两个电位，判断图片是 positive 还是 negative。

$$
\mathbf M_{\mathbf w}(\mathbf d)=\frac{1}{1+e^{-\sum_{k=0}^{b}w[k]\phi_k(\mathbf d)}}
\tag{7.35}
$$

用的基函数：

$$
\begin{aligned}
\phi_0&=1 & \phi_1&=P_{20} & \phi_2&=P_{45} & \phi_3&=P_{20}^2\\
\phi_4&=P_{45}^2 & \phi_5&=P_{20}^3 & \phi_6&=P_{45}^3 & \phi_7&=P_{20}\times P_{45}
\end{aligned}
$$

于是决策边界从直线变成曲线（能绕开中间的混叠区域）。

![alt text](./photos/EEG%20decision%20surface.png)

### 10.5 本质与代价

**本质：把数据从 $m$ 维搬到 $b$ 维，希望升维之后线性可分。**

| 优点 | 代价 |
|---|---|
| 线性模型获得非线性能力 | 基函数要**人手动选**，没有通用答案 |
| 训练算法完全不变 | 权重数远多于特征数 → 搜索空间爆炸 |
| 不同特征可以用不同基函数 | 容易过拟合（$b$ 太大时） |

课件的原话：基函数的选择"can be a considerable challenge"——除了多项式这类常见套路，剩下的靠领域知识。

---

## 11. 多分类：多项逻辑回归

### 11.1 一对多（one-versus-all）

$r$ 个类别 → 训练 $r$ 个二分类逻辑回归。第 $k$ 个模型只回答一个问题：**「是 $k$ 吗？」**

$$
\begin{aligned}
\mathbf M^{1}_{\mathbf W}(\mathbf d)&=\text{logistic}(\mathbf w_1\cdot\mathbf d)\\
\mathbf M^{2}_{\mathbf W}(\mathbf d)&=\text{logistic}(\mathbf w_2\cdot\mathbf d)\\
&\vdots\\
\mathbf M^{r}_{\mathbf W}(\mathbf d)&=\text{logistic}(\mathbf w_r\cdot\mathbf d)
\end{aligned}
\tag{7.36}
$$

![alt text](./photos/One-versus-all%20models.png)

### 11.2 归一化

$r$ 个 logistic 输出各自在 $(0,1)$，加起来不等于 1。所以要做一次归一化：

$$
\mathbf M'^{k}_{\mathbf W}(\mathbf d)=\frac{\mathbf M^{k}_{\mathbf W}(\mathbf d)}{\sum_{l\in\text{levels}(\mathbf t)}\mathbf M^{l}_{\mathbf W}(\mathbf d)}
\tag{7.37}
$$

预测：

$$
\mathbf M_{\mathbf W}(\mathbf q)=\underset{l\in\text{levels}(\mathbf t)}{\arg\max}\ \mathbf M'^{l}_{\mathbf W}(\mathbf q)
\tag{7.39}
$$

**注意：** 归一化后它们才勉强能当"概率"用——严格说这不是校准过的概率，只是相对分数。

### 11.3 训练

$r$ 个模型**并行**训练，每个模型的误差用的是**归一化后**的输出：

$$
L_2(D,\mathbf W)=\frac{1}{2}\sum_{i=1}^{n}\left(t_i'-\mathbf M'^{k}_{\mathbf W}(\mathbf d_i)\right)^2
\tag{7.38}
$$

**这里有个容易忽略的后果：** 因为归一化的分母包含**所有**模型的输出，$r$ 个模型不再是独立的——它们**互相牵制**。

所以课件图 7.21 的最终边界，和"图 7.20 里三个单独训练的边界拼起来"长得不一样。

![alt text](./photos/Multinomial%20decision%20boundaries.png)

课件还专门解释了：图中 single 的那条边界看起来"没有把 single 和其他类分开"，但它必须和另外两条边界**联合使用**才生效——单独看它当然不对。

### 11.4 算例：客户类型

三个类别：single / business / family；两个特征：SPEND、FREQ。

```
查询：SPEND = 25.67, FREQ = 6.12
归一化后：SPEND = -0.7279, FREQ = 0.4789
```

| 模型 | 原始输出 $\mathbf M^k$ | 归一化 $\mathbf M'^k$ |
|---|---:|---:|
| single | 0.9999 | **0.9393** |
| family | 0.01278 | 0.0120 |
| business | 0.0518 | 0.0487 |
| 合计 | — | 1.0000 |

$$
\arg\max = \text{single}
$$

归一化计算：

$$
\mathbf M'^{\text{single}}=\frac{0.9999}{0.9999+0.01278+0.0518}=0.9393
$$

---

## 12. 支持向量机（Support Vector Machine）

### 12.1 换一个提问方式

逻辑回归问：「哪条边界能把两类分开？」——但能分开的直线有无数条，它停在哪条取决于初始化、学习率、误差曲面。

SVM 问的是另一个问题：**「哪条边界离两边的点都最远？」**

### 12.2 间隔（Margin）

| 概念 | 定义 |
|---|---|
| **margin（间隔）** | 决策边界到**最近的**训练实例的垂直距离 |
| **margin extents（间隔边界）** | 边界两侧等距的两条虚线，标出间隔的范围 |
| **support vectors（支持向量）** | 正好落在间隔边界上的实例——它们"撑起"了整个间隔 |

![alt text](./photos/SVM%20margin.png)

图中被圆圈标出的那个三角，就是离边界最近的实例，它到边界的距离定义了 margin。

**直觉：** 间隔越大，容错带越宽，新样本稍微飘一点也不会被误判。**最大间隔 = 最稳健的边界。**

### 12.3 模型

超平面：

$$
w_0+\mathbf w\cdot\mathbf d=0
\tag{7.40}
$$

约定：

| 位置 | 输出 |
|---|---|
| 上方 | $w_0+\mathbf w\cdot\mathbf d>0$ |
| 下方 | $w_0+\mathbf w\cdot\mathbf d<0$ |
| 负类实例 | 输出 $\le -1$ |
| 正类实例 | 输出 $\ge +1$ |

$-1$ 到 $+1$ 之间的那条"空带"就是留给 margin 的。

**预测函数：**

$$
\mathbf M(\mathbf q)=\sum_{i=1}^{s}\alpha[i]\times t_i\times(\mathbf d_i\cdot\mathbf q)+w_0
\tag{7.41}
$$

| 符号 | 含义 |
|---|---|
| $\mathbf q$ | 查询实例的描述特征 |
| $(\mathbf d_1,t_1),\dots,(\mathbf d_s,t_s)$ | $s$ 个**支持向量** |
| $w_0$ | 边界的第一个权重 |
| $\alpha[1]\dots\alpha[s]$ | 训练得到的参数，正式名称 **Lagrange multipliers（拉格朗日乘子）** |

**$t_i$ 是什么：** 第 $i$ 个训练实例的**目标值**，只是在 SVM 里被改写成 $+1/-1$ 的数值编码。

| 目标水平 | 前面章节的写法 | SVM 的写法 |
|---|---|---|
| high risk（正类 positive） | `high risk` / $1$ | $t_i=+1$ |
| low risk（负类 negative） | `low risk` / $0$ | $t_i=-1$ |

**为什么不用 0/1：** 约束要表达"正类在边界一侧、负类在另一侧"，用 $\pm1$ 可以把两条不等式**合并成一条** $t_i(w_0+\mathbf w\cdot\mathbf d_i)\ge1$；用 0/1 合并不了。

**它在模型里的作用：** 出现在 $\alpha[i]\,t_i\,(\mathbf d_i\cdot\mathbf q)$ 中，负责**给这个支持向量定符号**——正类的支持向量往正方向投票，负类的往反方向投票，票的重量由 $\alpha[i]$ 决定。

**这个形式不是凭空规定的，是解出来的。** 课件直接给出 (7.41)，中间跳过了一步，这里补上：

**① 原始问题（primal）：分得开 + 离得远**

$$
\min_{\mathbf w,w_0}\ \tfrac12\lVert\mathbf w\rVert^2\quad\text{s.t.}\quad t_i\left(w_0+\mathbf w\cdot\mathbf d_i\right)\ge1,\ \ \forall i
$$

**② 给每条约束配一个乘子 $\alpha[i]\ge0$，把约束并进目标**

$$
L(\mathbf w,w_0,\boldsymbol\alpha)=\tfrac12\lVert\mathbf w\rVert^2-\sum_i\alpha[i]\Big[t_i\left(w_0+\mathbf w\cdot\mathbf d_i\right)-1\Big]
$$

**③ 对 $\mathbf w$ 求偏导并置零——这一步决定了模型的形式**

$$
\frac{\partial L}{\partial\mathbf w}=\mathbf w-\sum_i\alpha[i]\,t_i\,\mathbf d_i=0
\quad\Longrightarrow\quad
\mathbf w=\sum_i\alpha[i]\,t_i\,\mathbf d_i
$$

也就是说：**最优权重向量必然是训练实例的带符号加权和**，系数为 $\alpha[i]t_i$。

**④ 代回预测式**

$$
\mathbf M(\mathbf q)=w_0+\mathbf w\cdot\mathbf q
=w_0+\sum_i\alpha[i]\,t_i\,(\mathbf d_i\cdot\mathbf q)
$$

这正是 (7.41)：模型里不再出现 $\mathbf w$，只剩**训练点与查询点的点积**。

**⑤ 为什么求和只跑支持向量**

KKT 互补松弛条件是

$$
\alpha[i]\Big[t_i\left(w_0+\mathbf w\cdot\mathbf d_i\right)-1\Big]=0
$$

两个因子相乘为 0：实例在间隔**之外**（约束严格取 $>1$）时，方括号不为 0，只能 $\alpha[i]=0$，于是从模型里消失；只有贴在**间隔边界上**（约束取等号）的实例，$\alpha[i]$ 才可能大于 0。

**一句话：** SVM 的模型形式是「最大间隔」这个优化问题的**解**，不是设计选择。换一组约束，解出来的形式会完全不同。

**这条式子的形状本身就说明了一切：** 求和只遍历**支持向量**，不是全部训练数据。整个模型只由那几个关键点定义——其余样本训练完就可以扔掉。

**判定规则：** 输出 $>+1$ → 正类；$<-1$ → 负类。

### 12.4 训练 = 约束二次优化

上一节的推导已经用到了这个约束，这里把它写全。两个要素：**约束** + **优化目标**。

**约束：**

$$
w_0+\mathbf w\cdot\mathbf d_i\le -1\quad\text{for } t_i=-1
\tag{7.42}
$$

$$
w_0+\mathbf w\cdot\mathbf d_i\ge +1\quad\text{for } t_i=+1
\tag{7.43}
$$

因为 $t_i$ 只能是 $-1$ 或 $+1$，两个式子可以合并成一个：

$$
t_i\times\left(w_0+\mathbf w\cdot\mathbf d_i\right)\ge 1
\tag{7.44}
$$

**优化目标：**

点到边界的垂直距离：

$$
\text{dist}=\frac{\left|w_0+\mathbf w\cdot\mathbf d\right|}{\|\mathbf w\|}
$$

对间隔边界上的点，$\left|w_0+\mathbf w\cdot\mathbf d\right|=1$，所以距离 $=\dfrac{1}{\|\mathbf w\|}$。间隔在边界两侧对称，于是：

$$
\text{margin}=\frac{2}{\|\mathbf w\|}
$$

最大化 $\dfrac{2}{\|\mathbf w\|}$ ⇔ **最小化 $\|\mathbf w\|$**（在约束之下）。

这就是"约束二次优化问题（constrained quadratic optimization）"。

![alt text](./photos/Maximum%20margin.png)

### 12.5 算例

发电机数据（归一化后），good 设为 $+1$，faulty 设为 $-1$。

**三个支持向量：**

$$
(-0.225,\ 0.217,\ +1),\quad (-0.066,\ -0.069,\ -1),\quad (-0.273,\ -0.080,\ -1)
$$

**参数：** $w_0=-0.1838$，$\alpha=(23.056,\ 6.998,\ 16.058)$

**两个查询：**

| 查询 | 模型输出 | 判定 |
|---|---:|---|
| $\mathbf q_1=(-0.314,\ -0.251)$ | **−2.145** | $<-1$ → faulty |
| $\mathbf q_2=(-0.117,\ 0.31)$ | **1.592** | $>+1$ → good |

**$\mathbf q_1$ 的完整代入（三个支持向量逐个算）：**

$$
\begin{aligned}
\mathbf M(\mathbf q_1)={}&23.056\times(+1)\times\left[(-0.225)(-0.314)+(0.217)(-0.251)\right]\\
&+6.998\times(-1)\times\left[(-0.066)(-0.314)+(-0.069)(-0.251)\right]\\
&+16.058\times(-1)\times\left[(-0.273)(-0.314)+(-0.080)(-0.251)\right]\\
&+(-0.1838)\\
={}&-2.145
\end{aligned}
$$

### 12.6 核技巧（Kernel Trick）

数据线性不可分怎么办？和 10.4 节一样：**升维**。

约束变成：

$$
t_i\times\left(w_0+\mathbf w\cdot\boldsymbol\phi(\mathbf d_i)\right)\ge 1
\tag{7.45}
$$

预测变成：

$$
\mathbf M(\mathbf q)=\sum_{i=1}^{s}\alpha[i]\times t_i\times\left(\boldsymbol\phi(\mathbf d_i)\cdot\boldsymbol\phi(\mathbf q)\right)+w_0
\tag{7.46}
$$

**问题：** 基函数可能把数据送到极高维，点积算不动，而且训练中要反复算很多次。

**核技巧：** 存在一个函数 $\text{kernel}(\mathbf d,\mathbf q)$，使得

$$
\text{kernel}(\mathbf d,\mathbf q)=\boldsymbol\phi(\mathbf d)\cdot\boldsymbol\phi(\mathbf q)
$$

但它**直接在原始特征上算**，完全不需要真的构造 $\boldsymbol\phi$。

$$
\mathbf M(\mathbf q)=\sum_{i=1}^{s}\alpha[i]\times t_i\times\text{kernel}(\mathbf d_i,\mathbf q)+w_0
\tag{7.47}
$$

**常用核函数：**

| 核 | 形式 | 说明 |
|---|---|---|
| 线性核 | $\text{kernel}(\mathbf d,\mathbf q)=c+\mathbf d\cdot\mathbf q$ | $c$ 为可选常数 |
| 多项式核 | $\text{kernel}(\mathbf d,\mathbf q)=(1+\mathbf d\cdot\mathbf q)^p$ | $p$ 为多项式次数 |
| 高斯径向基核（RBF） | $\text{kernel}(\mathbf d,\mathbf q)=\exp\left(-\gamma\|\mathbf d-\mathbf q\|^2\right)$ | $\gamma$ 是需人工调的参数 |

**为什么说这是"技巧"：** 它把"升到无穷维再点积"这种不可能的计算，换成了"在原空间算一个指数函数"。RBF 核事实上对应无穷维特征空间。

### 12.7 优缺点

| 优点 | 缺点 |
|---|---|
| 训练快 | **不可解释**（尤其用核之后，说不清为什么这么判） |
| 不易过拟合 | 与逻辑回归相比没有概率输出 |
| 高维数据表现好 | 多分类要额外扩展（一对多） |

课件原话：SVM 与逻辑回归最大的差别不在准确率，而在**可解释性**——逻辑回归能给出系数和概率，SVM 只能给一个分数。

---

## 13. 课件附带的练习

课件最后给了一份 8 特征（GL0~GL7）的数据表和四个小问：

1. 把描述特征归一化到 $[-1,+1]$
2. 补全表中的初始权重
3. 用学习率 0.01 计算一组新的权重
4. 计算第 2 轮的 SSE，并与第 1 轮比较

**做法提示：**

- 归一化用 $a'=2\cdot\dfrac{a-\min(a)}{\max(a)-\min(a)}-1$（第 3 章的公式，映射到 $[-1,1]$）
- 权重按惯例从 $[-0.2,0.2]$ 里取；若题目给了 $w\cdot d$ 和预测值 $L$，可用 $w[j]\leftarrow w[j]+\alpha(t-\mathbf M)d[j]$ 反推
- 第 3 问：先算每个实例的 $z=\mathbf w\cdot\mathbf d$，$t$ 取 0/1 时套 logistic 更新式，取 $-1/+1$ 时套 SVM 型更新式
- 第 4 问：SSE 应当单调下降；**如果上升，说明学习率偏大**——这正好是 5.7 节那张表的实验版

---

## 14. 全章小结（Summary）

课件总结要点：

- [ ] 多元线性回归用**加权和**对连续目标做预测
- [ ] 最优权重 = 让**预测误差最小**的那组
- [ ] 误差函数衡量一组权重的好坏，最常用**平方误差和**
- [ ] 每种权重组合都对应误差曲面上的一个点
- [ ] **梯度下降**在曲面上搜索最优权重，是"整个计算机科学中最重要的算法之一"
- [ ] **逻辑回归**在输出上加 logistic 阈值，从而处理分类目标
- [ ] **基函数**让线性模型表达非线性关系，而且仍能用梯度下降训练
- [ ] 多分类用**一对多**，代价是权重数量爆炸
- [ ] **SVM** 训练方式不同，但同属误差学习；优点是不易过拟合、高维表现好

**两条主线：**

```text
模型侧：线性 → 套 logistic → 加基函数 → 多模型组合 → 换成最大间隔（SVM）
训练侧：定义误差 → 求梯度 → 定学习率 → 迭代 → 收敛
```

**一句话：**
误差学习把"学习"翻译成"找参数"，把"找参数"翻译成"下坡"；于是线性回归、逻辑回归、多分类、乃至 SVM，全都共用同一套梯度下降骨架——每增加一种能力（分类、非线性、多类别），只需换一个函数或加一组特征，而不用重造算法。

---

## 15. 公式与方法速查卡

### 15.1 模型

| 模型 | 公式 | 编号 |
|---|---|---|
| 简单线性回归 | $\mathbf M_{\mathbf w}(\mathbf d)=w[0]+w[1]d[1]$ | 7.3 |
| 多元线性回归 | $\mathbf M_{\mathbf w}(\mathbf d)=\mathbf w\cdot\mathbf d$，$d[0]=1$ | 7.9 |
| 逻辑回归 | $\mathbf M_{\mathbf w}(\mathbf d)=\dfrac{1}{1+e^{-\mathbf w\cdot\mathbf d}}$ | 7.26 |
| 基函数版 | $\mathbf M_{\mathbf w}(\mathbf d)=\sum_{k=0}^{b}w[k]\phi_k(\mathbf d)$ | 7.34 |
| 多项逻辑回归 | $\mathbf M'^{k}=\dfrac{\mathbf M^{k}}{\sum_l \mathbf M^{l}}$ | 7.37 |
| SVM | $\mathbf M(\mathbf q)=\sum_{i=1}^{s}\alpha[i]t_i(\mathbf d_i\cdot\mathbf q)+w_0$ | 7.41 |
| SVM + 核 | $\mathbf M(\mathbf q)=\sum_{i=1}^{s}\alpha[i]t_i\,\text{kernel}(\mathbf d_i,\mathbf q)+w_0$ | 7.47 |

### 15.2 误差与梯度

**通式（与损失函数无关）**

| 层次 | 式子 |
|---|---|
| 参数更新 | $w[j]\leftarrow w[j]-\alpha\,\dfrac{\partial L}{\partial w[j]}$ |
| 链式分解 | $\dfrac{\partial L}{\partial w[j]}=\dfrac{\partial L}{\partial M}\cdot\dfrac{\partial M}{\partial z}\cdot\dfrac{\partial z}{\partial w[j]}$ |
| 三个因子的来源 | 损失函数 / 输出函数 / 模型结构 |
| 结构项 $\partial z/\partial w[j]$ | 线性：$d[j]$；基函数：$\phi_j(d)$；深层网络：一串雅可比连乘 |

**以下是课件口径的具体实例（全部固定 $L_2$）：**

| 指标 | 公式 | 编号 |
|---|---|---|
| 平方误差和 | $L_2=\frac12\sum_i(t_i-\mathbf M_{\mathbf w}(\mathbf d_i))^2$ | 7.4 |
| 线性梯度 | $\dfrac{\partial L_2}{\partial w[j]}=\sum_i(\mathbf M_{\mathbf w}(\mathbf d_i)-t_i)d_i[j]$ | 7.15 |
| 线性更新 | $w[j]\leftarrow w[j]+\alpha\sum_i(t_i-\mathbf M)d_i[j]$ | 7.17 |
| logistic 更新 | $w[j]\leftarrow w[j]+\alpha\sum_i(t_i-\mathbf M)\mathbf M(1-\mathbf M)d_i[j]$ | 7.33 |
| logistic 导数 | $\mathbf M(1-\mathbf M)$ | — |
| 学习率衰减 | $\alpha=\alpha_0\dfrac{c}{c+\tau}$ | 7.21 |

**换损失会怎样（超出本课范围，仅作对照）：** 若把 $L_2$ 换成交叉熵 $-\left[t\ln\mathbf M+(1-t)\ln(1-\mathbf M)\right]$，第一格变成 $\dfrac{\mathbf M-t}{\mathbf M(1-\mathbf M)}$，与 logistic 的 $\mathbf M(1-\mathbf M)$ 正好抵消，更新式又回到 $(t-\mathbf M)d[j]$。

**SVM 不在这条线上：** 它不是"最小化 $L$ + 梯度下降"，而是带约束的二次优化（$\min\lVert\mathbf w\rVert$ s.t. $t_i(w_0+\mathbf w\cdot\mathbf d_i)\ge1$），不要当成另一个更新公式去背。

### 15.3 统计检验

| 指标 | 公式 | 编号 |
|---|---|---|
| 模型标准误 | $se=\sqrt{\dfrac{\sum_i(t_i-\mathbf M_{\mathbf w}(\mathbf d_i))^2}{n-2}}$ | 7.18 |
| 特征标准误 | $se(d[j])=\dfrac{se}{\sqrt{\sum_i(d_i[j]-\bar d[j])^2}}$ | 7.19 |
| $t$ 统计量 | $t=\dfrac{w[j]}{se(d[j])}$ | 7.20 |
| 自由度 | $\nu=n-2$，双侧检验 | — |
| 临界值（5% 双侧） | $\nu=8$ → 2.306；$\nu\to\infty$ → 1.960 | — |
| 置信区间 | $w[j]\pm t_{0.975,\nu}\cdot se(d[j])$ | — |
| 判据 | $\lvert t\rvert>t_{0.975,\nu}$ ⇔ $p\le0.05$ → 拒绝 $H_0$ | — |

### 15.4 SVM

| 指标 | 公式 | 编号 |
|---|---|---|
| 超平面 | $w_0+\mathbf w\cdot\mathbf d=0$ | 7.40 |
| 约束 | $t_i(w_0+\mathbf w\cdot\mathbf d_i)\ge 1$ | 7.44 |
| 点面距离 | $\text{dist}=\dfrac{|w_0+\mathbf w\cdot\mathbf d|}{\|\mathbf w\|}$ | — |
| 间隔 | $\dfrac{2}{\|\mathbf w\|}$ | — |
| 训练目标 | $\min\|\mathbf w\|$ s.t. 约束 | — |
| 欧氏范数 | $\|\mathbf w\|=\sqrt{w[1]^2+\cdots+w[m]^2}$ | — |

### 15.5 方法速查

| 场景 | 方法 |
|---|---|
| 连续目标 | 多元线性回归 + 梯度下降 |
| 二分类目标 | 逻辑回归 |
| 分类描述特征 | 独热编码（$k-1$ 个哑变量） |
| 非线性关系 | 基函数 / 多项式 / 核函数 |
| 多分类 | 一对多 + 归一化 |
| 大间隔分类 | 支持向量机 |
| 判断特征是否重要 | $t$ 检验看 $p$ 值（**不是**比权重绝对值） |
| 训练不稳定 | 归一化 + 学习率衰减 |
| 学习率太大 | 误差震荡或上升 → 减小 $\alpha$ 或加衰减 |
| 权重太多 | 减少哑变量、减少基函数、用线性核 |

---

## 16. 术语中英对照

| 中文 | 英文 |
|---|---|
| 基于误差的学习 | Error-based Learning |
| 参数化模型 | Parameterized Model |
| 简单线性回归 | Simple Linear Regression |
| 多元线性回归 | Multivariable / Multivariate Linear Regression |
| 权重 | Weight |
| 模型参数 | Model Parameters |
| 误差函数 | Error Function |
| 损失函数 | Loss Function |
| 平方误差和 | Sum of Squared Errors (SSE) |
| 误差曲面 | Error Surface |
| 权重空间 | Weight Space |
| 凸的 | Convex |
| 全局最小值 | Global Minimum |
| 梯度下降 | Gradient Descent |
| 梯度 | Gradient |
| 偏导数 | Partial Derivative |
| 误差增量 | Error Delta |
| 学习率 | Learning Rate |
| 收敛 | Convergence |
| 迭代 | Iteration |
| 学习率衰减 | Learning Rate Decay |
| 初始权重 | Initial Weights |
| 归一化 | Normalization |
| 标准误 | Standard Error |
| 显著性检验 | Significance Test |
| 原假设 | Null Hypothesis |
| $t$ 统计量 | $t$-statistic |
| $p$ 值 | $p$-value |
| 自由度 | Degrees of Freedom |
| 双侧检验 | Two-tailed Test |
| 分类描述特征 | Categorical Descriptive Feature |
| 独热编码 | One-hot Encoding |
| 哑变量 | Dummy Variable |
| 基准水平 | Baseline Level |
| 逻辑回归 | Logistic Regression |
| 逻辑函数 | Logistic Function |
| 线性阈值化 | Linear Thresholding |
| 决策边界 | Decision Boundary |
| 决策曲面 | Decision Surface |
| 基函数 | Basis Function |
| 多项式关系 | Polynomial Relationship |
| 多项逻辑回归 | Multinomial Logistic Regression |
| 一对多 | One-versus-all |
| 支持向量机 | Support Vector Machine (SVM) |
| 间隔 | Margin |
| 间隔边界 | Margin Extent |
| 支持向量 | Support Vector |
| 分离超平面 | Separating Hyperplane |
| 拉格朗日乘子 | Lagrange Multiplier |
| 约束二次优化 | Constrained Quadratic Optimization |
| 欧氏范数 | Euclidean Norm |
| 核函数 | Kernel Function |
| 核技巧 | Kernel Trick |
| 线性核 | Linear Kernel |
| 多项式核 | Polynomial Kernel |
| 高斯径向基核 | Gaussian Radial Basis Kernel |
| 过拟合 | Overfitting |

---

## 17. 总结

```text
误差学习的定义（随机初始化 → 算误差 → 迭代调参）
→ 简单线性回归（散点图 → 直线 → 730 平方英尺预测 459.07）
→ L2 平方误差和（为什么平方、为什么乘 1/2）
→ 误差曲面（权重空间、碗形、谷底）
→ 多元线性回归（点积、哑特征 d[0]=1、租金 434.09）
→ 梯度下降（随机起点 → 求斜率 → 下坡 → 重复）
    → 偏导推导（单实例 → n 个实例）
    → 更新规则三个因子：α、(t−M)、d[j]
    → 学习率（0.002 太慢 / 0.08 合适 / 0.18 发散）
    → 算例（α=2e-8、100 轮、L2=2913.5）
→ 解释模型（权重不可直接比 → t 检验 → 只有 SIZE 显著）
→ 学习率衰减（α = α0·c/(c+τ)）
→ 分类描述特征（独热编码、k−1 个哑变量）
→ 逻辑回归（logistic 三性质 → 决策边界 → 输出即概率）
    → 更新式多出 M(1−M)
    → 算例（归一化、α=0.02、L2=1.8804）
→ 基函数（多项式、EEG、本质是升维）
→ 多项逻辑回归（r 个一对多、归一化、并行训练互相牵制）
→ 支持向量机（margin、支持向量、约束优化、核技巧）
→ 优缺点与适用场景
```

**一句话：**
从"随便设一组参数，然后让它失败得少一点"出发，线性回归给出连续预测，逻辑回归把输出压成概率，基函数换来非线性能力，一对多扩展到多分类，SVM 换成最大间隔——**五种模型，一套梯度下降**；而这一切的前提，是先把特征归一化、把学习率调对、把误差函数的导数推对。
