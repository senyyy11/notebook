---
type: learning
created: 2026-12-08
updated: '2026-12-09'
aliases:
- OpenVLA
- VLA 基础与 OpenVLA
tags:
- 具身智能
- VLA
- OpenVLA
- 模仿学习
---

# OpenVLA 详解

## 问题与学习主线

本文系统梳理 **VLA（Vision-Language-Action，视觉-语言-动作）** 的基本范式，并以开源代表模型 **OpenVLA（7B）** 为具体剖析对象，完整呈现第一代“纯自回归离散动作 Token”VLA 的前向数据流、训练目标、推理闭环与核心局限。

在 VLA 出现之前，机器人控制主要面临两类困境：经典模块化流水线（视觉检测、位姿估计、路径规划与逆运动学控制）强依赖刚体 3D 模型，遇到柔性物体或开放语义指令极易失效；而传统端到端模仿学习或强化学习虽然能够处理复杂接触，却只能在窄任务上从零训练，缺乏跨物体、跨场景的通用常识。VLA 的核心价值在于以互联网级预训练的视觉-语言大模型（VLM）为骨干，通过具身微调与适配（而非简单意义上的模型蒸馏），把大模型的开放世界视觉理解与语义常识直接接入物理动作策略。

学习 OpenVLA 的意义不仅在于掌握一个 7B 开源模型本身，更在于它以最透明的方式暴露了“把机器人动作伪装成自然语言词元”这一范式的四重结构性瓶颈——这也是后续 Action Chunking（如 ACT）、Diffusion Policy、Flow Matching（如 $\pi_0$ ）以及高层推理与底层执行解耦架构（如 Gemini Robotics 2）演进的共同起点。

本文按以下知识依赖展开：先给出 VLA 的统一数学定义与动作空间划分；再沿张量流完整拆解 OpenVLA 的双视觉编码融合、256 分桶离散化与自回归训练推理闭环；最后从该机制出发，剖析纯自回归离散 VLA 的四重瓶颈，并厘清经典自动控制纠偏机制与模仿学习协变量偏移之间的根本边界。

## 前置知识与整体机制

### VLA 的数学定义与三代范式演进

VLA 并非特指某一个具体算法，而是指代一类以多模态传感器信息为条件的策略模型，其统一数学形式可写为条件动作策略（与 [[强化学习基础：从MDP到Bellman方程|强化学习中的策略函数]] 记号一致）：

$$\pi_\theta(a_{t:t+H} \mid o_t, s_t, l)$$

其中各符号含义如下：

- 观测 $o_t$ ：机器人当前时刻 $t$ 获取的视觉输入，通常为单视角或多视角 RGB 图像（如机架全局相机与手腕手眼相机）。
- 本体状态 $s_t$ ：机器人自身传感器读取的物理状态（Proprioception），如关节角、角速度与夹爪开合度（在 OpenVLA 原版单步推理中主要以视觉与指令为主，后续多代 VLA 普遍显式引入 $s_t$ ）。
- 语言指令 $l$ ：开放词汇的自然语言任务描述，例如“拿起红色杯子”。
- 动作输出 $a_{t:t+H}$ ：机器人接下来要执行的控制指令；当 $H = 1$ 时为单步动作 $a_t$ （如 RT-2 与原版 OpenVLA），当 $H > 1$ 时为未来连续 $H$ 步的动作块（Action Chunk）。

将 VLA 放入机器人控制的发展脉络中，三代范式的差异如下：

| 范式 | 工作方式 | 核心优势 | 主要局限 |
| :--- | :--- | :--- | :--- |
| 经典模块化流水线 | 视觉检测、位姿估计、路径规划与逆运动学分段串联 | 数学可解释，刚体任务精度高 | 误差逐级放大；难以处理柔性物体与开放语义指令 |
| 传统端到端学习 | 小型神经网络直接由图像映射动作 | 可端到端处理复杂接触与柔性操作 | 单任务孤岛，缺少通用世界常识，泛化能力弱 |
| VLA 范式 | 以预训练 VLM 为骨干进行具身迁移与适配 | 继承开放世界语义与视觉常识，具备跨物体与跨指令泛化 | 算力开销大，连续高频物理控制与离散语言范式存在冲突 |

### 动作空间的两种主流表示

在拆解模型结构前，需先明确 VLA 输出的动作 $a_t$ 对应的物理空间：

1. **末端执行器空间（End-Effector / Cartesian Space）**：OpenVLA 采用的 7 维表示，包含末端三维位置增量、三维姿态旋转增量以及夹爪开合指令，记为 $(\Delta x, \Delta y, \Delta z, \Delta \text{roll}, \Delta \text{pitch}, \Delta \text{yaw}, \text{gripper})$ 。其几何语义直观，利于跨机械臂迁移，但执行时需经过逆运动学（IK）解算，在高自由度双臂、灵巧手或人形全身控制中容易遇到冗余歧义与奇异点。
2. **关节空间（Joint Space）**：直接输出各关节的目标角度或相对增量 $(\Delta q_1, \dots, \Delta q_n)$ 。该表示避免 IK 歧义、贴近硬件动力学边界，更适合双臂与全身控制，但与具体机器人构型强绑定。

现代 VLA 普遍倾向于预测相对增量（Delta Action）而非全局绝对坐标，以提升空间平移时的泛化性。

### OpenVLA 整体架构与数据流

**RT-2（Google DeepMind, 2023）** 首次提出将连续机器人动作离散化为特殊词元，使 VLM 能够不改主体结构、直接以自回归交叉熵预测动作。由于 RT-2 闭源且参数庞大（基于 55B PaLI-X / 12B PaLM-E），**OpenVLA（Stanford / UC Berkeley / MIT / Google, 2024）** 基于开源的 Prismatic-7B VLM 框架与 **Llama-2 7B** 骨干，在 Open X-Embodiment 的 **97 万条**真实机器人演示轨迹上预训练，构成了完全透明的 7B 开源标杆。

![OpenVLA 整体架构与训练推理数据流](assets/openvla/architecture.png)

> 图注（AI 生成示意图）：展示 OpenVLA 7B 从多模态输入（RGB 图像与自然语言指令）到 7 维末端增量动作输出的完整数据流。阅读重点包括三条路径：（1）上方绿色分支展示了 SigLIP 与 DINOv2 在通道维拼接并经两层 MLP 投影对齐至 4096 维的过程；（2）底部蓝紫虚线分支展示了离线训练时将真实连续动作按 256 桶离散化并仅在 7 个动作位计算交叉熵损失的监督路径；（3）右侧粉色与灰色分支展示了真机推理时的自回归解码、桶中心反归一化以及单步闭环执行回路。

## 关键细节与推导

### 双视觉编码器特征融合与维度投影

承接上一节的整体架构，VLM 骨干无法直接处理原始像素，因此需要先将图像转化为与文本词向量同构的视觉词元（Patch 切分与编码原理可前置参考 [[Vision Transformer|Vision Transformer（ViT）]]，图文语义对齐背景可参考 [[CLIP 详解|CLIP]]）。

OpenVLA 的关键设计在于并行融合两个互补的视觉编码器：

- **SigLIP（ViT-SO400M/14）**：擅长高层语义理解（识别物体类别、属性与场景语义）。
- **DINOv2（ViT-L/14）**：擅长细粒度空间几何表征（物体边界、局部纹理与空间相对位置）。

从张量维度变化看，一帧 $224 \times 224$ 的 RGB 图像（张量形状 `[3, 224, 224]` ）按 $14 \times 14$ 像素切块后，得到 $16 \times 16 = 256$ 个空间位置一一对应的图像块：

1. **并行编码**：SigLIP 输出形状为 `[256, 1152]` 的语义特征张量，DINOv2 输出形状为 `[256, 1024]` 的几何特征张量。
2. **通道维拼接（Concat）**：由于两路特征的 256 个空间块位置完全对齐，将同一位置的两根向量沿通道维首尾拼接：

$$[256,\ 1152] \oplus [256,\ 1024] \longrightarrow [256,\ 2176]$$

这一操作的工程价值在于：**视觉词元数量保持 256 个不变**（避免序列长度翻倍导致自注意力计算量平方级膨胀），同时让每个空间位置同时携带语义与几何两类信息。

3. **两层 MLP 投影层（Projector）**：Llama-2 7B 的隐藏层宽度固定为 4096 维，且视觉特征与语言词向量处于不同的表示坐标系中。OpenVLA 使用轻量的两层全连接网络（线性映射加非线性激活）完成维度对齐与语义空间翻译：

$$[256,\ 2176] \xrightarrow{\text{2-layer MLP}} [256,\ 4096]$$

投影后的 256 个视觉词元即可与长度为 $L$ 的指令文本词元 `[L, 4096]` 在序列维拼接为 `[256 + L, 4096]` ，直接送入 Llama-2 骨干网络。

### 连续动作的 256 分桶离散化与反归一化推导

完成多模态特征融合后，OpenVLA 面临的核心转换是：Llama-2 输出头是一个词表大小为 32,000 的离散分类器，而真实机器人动作是 7 个连续浮点数。OpenVLA 沿用 RT-1 / RT-2 的均匀分桶思路，并在区间统计上采用分位数截断。

#### 1. 分位数定界与均匀分桶

对动作的每一个维度 $d \in \{1, \dots, 7\}$ ，统计整个训练集该维度的分布，取 **1% 到 99% 分位数**作为有效区间 $[v_{\min}, v_{\max}]$ 。采用分位数而非原始极值（min / max）的原因在于：真实遥操作数据中常存在极少数剧烈抖动异常点；若按原始极值切分，绝大部分桶会浪费在极少出现的空白区间，导致正常操作区间的有效分辨率大幅缩水。

将有效区间 $[v_{\min}, v_{\max}]$ 均匀划分为 $K = 256$ 个离散桶（编号 $b \in \{0, 1, \dots, 255\}$ ），单桶宽度为：

$$\delta = \frac{v_{\max} - v_{\min}}{256}$$

#### 2. 编码与解码公式

在**离线训练编码**（连续值 $x$ 映射为离散桶号 $b$ ）时，先将坐标平移归零，再除以桶宽并向下取整，最后通过截断函数防止边界与异常值越界：

$$b = \mathrm{clip}\left(\left\lfloor \frac{x - v_{\min}}{\delta} \right\rfloor,\ 0,\ 255\right)$$

在**真机推理解码**（模型预测出桶号 $b$ 后还原为连续动作 $\hat{x}$ ）时，由于离散化丢失了桶内精确位置，取该桶的正中心值可使最坏重构误差最小（上界为半个桶宽 $0.5\delta$ ）：

$$\hat{x} = v_{\min} + (b + 0.5)\cdot \delta$$

#### 3. 词表征用与训练目标

OpenVLA 将 Llama-2 词表中最不常用的最后 256 个词元（Token ID `31744` 至 `31999` ）直接重定义为 `bin_0` 至 `bin_255` 。7 个动作维度各自维护独立的区间统计 $[v_{\min}, v_{\max}]$ ，但共用这 256 个词元 ID，依靠固定输出位置区分维度（第 1 位为 $\Delta x$ ，第 2 位为 $\Delta y$ ，以此类推）。

训练时将 `[视觉词元] + [指令文本词元] + [7个目标动作词元]` 拼为单条序列，仅在最后 7 个动作词元位置计算标准自回归交叉熵损失（Next-Token Prediction Cross-Entropy Loss）。

#### 4. 为什么选择 256 个桶

256 是经验超参数而非物理定律，理论上可替换为 64、128、512 等其他值，但 256 处于分辨率与分类学习难度的折中甜点区（且契合 8-bit 量化习惯）：

- **桶数过少（如 16 或 32）**：单桶过宽，精细插拔或抓取会出现明显阶梯量化误差。
- **桶数过多（如 2048）**：由于交叉熵把不同桶视为相互独立的分类标签，过细划分会导致边缘桶样本极度稀疏、遥操作微小手抖跨越多桶造成标签噪声，同时占用过多原有语言词表。
- **256 的平衡点**：对厘米级单步增量而言，切分 256 桶即可达到亚毫米级分辨率（约 0.2 至 0.5 毫米），已细于常见视觉估计误差，且 256 类分类对 7B 模型易于收敛。

## 示例或验证

以下给出两组**教学数值示例**（非论文实验数据，用于直观验证上节的编码与解码公式）。

### 教学示例一：4 桶数轴直觉验证

假设某动作维度的有效区间为 $[0,\ 10]$ ，简化为 $K = 4$ 个桶（编号 `0, 1, 2, 3` ），则桶宽 $\delta = (10 - 0) / 4 = 2.5$ ，各桶区间分别为 $[0, 2.5)$ 、 $[2.5, 5.0)$ 、 $[5.0, 7.5)$ 、 $[7.5, 10.0]$ 。

- **编码**：输入真实值 $x = 6.0$ ，距起点距离为 $6.0 - 0 = 6.0$ ，除以桶宽得 $6.0 / 2.5 = 2.4$ ，向下取整得 $2$ ，经 $\mathrm{clip}(\cdot,\ 0,\ 3)$ 限幅后落入 **2 号桶**。若遇到右边界 $x = 10.0$ ，商为 $4.0$ ，经 $\mathrm{clip}$ 安全压回 **3 号桶**。
- **解码**：已知模型输出 2 号桶，取桶中心值 $\hat{x} = 0 + (2 + 0.5) \times 2.5 = 6.25$ ，重构误差为 $0.25$ ，小于最大误差上界 $0.5\delta = 1.25$ 。

### 教学示例二：256 桶真实尺度算例

假设 $\Delta x$ 经 1% 至 99% 分位数统计后的有效区间为 $[-0.05\text{ m},\ +0.05\text{ m}]$ ，切分 256 桶，则桶宽 $\delta = 0.10 / 256 = 0.000390625\text{ m}$ （约 0.39 毫米）。对真实动作 $x = +0.02\text{ m}$ ：

- **编码**：计算 $(0.02 - (-0.05)) / 0.000390625 = 179.2$ ，向下取整并限幅后得到 **179 号桶**。
- **解码**：还原为 $\hat{x} = -0.05 + (179 + 0.5) \times 0.000390625 \approx +0.0201\text{ m}$ ，重构误差仅约 0.1 毫米。

### 论文核心事实摘要（原文证据）

根据 OpenVLA 原论文（arXiv:2406.09246），该模型以 7B 参数量在通用机器人操作基准上超越了 55B 参数的闭源 RT-2-X 模型，且支持通过 LoRA 在消费级 GPU 上进行参数高效微调；在桌面级单卡上单步推理控制频率约为 6 Hz 左右。

### PyTorch 风格教学伪代码

以下为用于梳理双视觉编码器拼接投影、256 分桶离散化/反归一化、自回归交叉熵训练及单步闭环推理流程的**教学简化伪代码**（非官方完整源码）：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class ActionTokenizer:
    """将 7 维连续末端增量动作与 LLM 词表末 256 个 Token 互相映射"""
    def __init__(self, q01, q99, vocab_size=32000, n_bins=256):
        # q01, q99: 形状 [7]，训练集各维度的 1% 与 99% 分位数
        self.v_min = q01
        self.v_max = q99
        self.n_bins = n_bins
        self.delta = (q99 - q01) / n_bins
        # 征用词表最后 256 个低频 Token (如 Llama-2 的 31744 ~ 31999)
        self.token_offset = vocab_size - n_bins

    def encode(self, action):  # action: [B, 7] 连续浮点数
        bin_ids = torch.floor((action - self.v_min) / self.delta).long()
        bin_ids = torch.clamp(bin_ids, 0, self.n_bins - 1)
        return bin_ids + self.token_offset  # [B, 7] Token ID

    def decode(self, token_ids):  # token_ids: [B, 7] 模型输出的动作 Token ID
        bin_ids = torch.clamp(token_ids - self.token_offset, 0, self.n_bins - 1)
        # 取每个桶的正中心值，使最坏量化误差不超过 0.5 * delta
        return self.v_min + (bin_ids.float() + 0.5) * self.delta

class SimpleOpenVLA(nn.Module):
    def __init__(self, siglip, dinov2, llm, action_tokenizer):
        super().__init__()
        self.siglip = siglip      # 输出 [B, 256, 1152]
        self.dinov2 = dinov2      # 输出 [B, 256, 1024]
        self.llm = llm            # 如 Llama-2 7B (hidden_size=4096)
        self.action_tokenizer = action_tokenizer
        # 两层 MLP 投影层：将拼接后的 2176 维视觉特征对齐到 4096 维语言空间
        self.projector = nn.Sequential(
            nn.Linear(1152 + 1024, 4096),
            nn.GELU(),
            nn.Linear(4096, 4096),
        )

    def encode_image(self, img):  # img: [B, 3, 224, 224]
        f_sem = self.siglip(img)                  # [B, 256, 1152]
        f_geo = self.dinov2(img)                  # [B, 256, 1024]
        f_cat = torch.cat([f_sem, f_geo], dim=-1) # [B, 256, 2176] 通道维拼接
        return self.projector(f_cat)              # [B, 256, 4096]

    def training_loss(self, img, prompt_ids, gt_action):
        """离线行为克隆训练：仅在最后 7 个动作 Token 位置计算交叉熵损失"""
        vis_emb = self.encode_image(img)                 # [B, 256, 4096]
        txt_emb = self.llm.embed_tokens(prompt_ids)      # [B, L, 4096]
        act_ids = self.action_tokenizer.encode(gt_action)# [B, 7]
        act_emb = self.llm.embed_tokens(act_ids)         # [B, 7, 4096]

        # 拼接序列 [视觉词元, 指令文本词元, 目标动作词元] 送入自回归骨干
        inputs_embeds = torch.cat([vis_emb, txt_emb, act_emb], dim=1)
        logits = self.llm(inputs_embeds=inputs_embeds)   # [B, 256+L+7, vocab_size]

        # Next-Token Prediction 对齐：用前一位预测后一位，仅取最后 7 个动作位算 Loss
        action_logits = logits[:, -8:-1, :]              # [B, 7, vocab_size]
        return F.cross_entropy(
            action_logits.reshape(-1, action_logits.size(-1)),
            act_ids.reshape(-1),
        )

    @torch.no_grad()
    def predict_action(self, img, prompt_ids):
        """真机单步闭环推理：自回归生成 7 个动作 Token 并反归一化"""
        vis_emb = self.encode_image(img)
        txt_emb = self.llm.embed_tokens(prompt_ids)
        prefix_embeds = torch.cat([vis_emb, txt_emb], dim=1)
        # 连续自回归解码 7 个动作 Token（实际实现中会限制候选为最后 256 个动作词元）
        pred_act_ids = self.llm.generate(inputs_embeds=prefix_embeds, max_new_tokens=7)
        return self.action_tokenizer.decode(pred_act_ids)  # [B, 7] 连续动作
```

## 局限与待确认问题

通过上述完整机制可以看到，OpenVLA 验证了“VLM 底座 + 动作词元预测”路线的可行性，但“直接像训练 LLM 一样训练 VLA”在走向高频灵巧操作与全身控制时会撞上**四重结构性瓶颈**：

### 1. 离散化与自回归的速度-精度死锁

- **频率瓶颈**：每走一步需串行自回归解码 7 个词元，7B 模型在单卡上约 6 Hz。一旦扩展到 20 至 40 自由度的双臂灵巧手或人形机器人，或一次预测未来 10 步动作（需解码数百个词元），推理延迟将彻底无法满足 20 至 50 Hz 的高频控制需求。
- **几何信息丢失**：交叉熵损失将 256 个桶视为等价的独立分类标签，预测偏 1 格（亚毫米误差）与偏 100 格（撞翻物体）在分类损失结构上缺乏自然的连续距离度量。

### 2. 单步预测的协变量偏移与经典控制论的边界

OpenVLA 每次仅预测 $H = 1$ 步动作，执行后重新拍照进入下一轮循环。这种纯离线行为克隆（Behavior Cloning）容易触发**协变量偏移（Covariate Shift）导致的雪球效应**：训练集几乎全是人类成功轨迹，测试时若第 1 步出现微小预测误差，机器人会进入训练集未覆盖的偏离视角（分布外 OOD），导致下一步预测误差进一步放大。根据模仿学习理论（DAgger, Ross et al., 2011），若单步策略误差为 $\epsilon$ ，在长度为 $T$ 的序列化决策中，累计误差最坏可达 $O(\epsilon T^2)$ 级别；同时人类演示中的短暂停顿也会诱导单步策略陷入零增量卡死。

**为什么经典自动控制中的 PID、MPC 或卡尔曼滤波无法消除这一雪球效应？**

需要严格区分机器人的两层误差：

- **底层跟踪误差与状态估计误差**：PID / 伺服控制负责保证“给定目标增量 $\Delta x$ 后电机精确走到位”；卡尔曼滤波负责在已知解析动力学方程 $x_{k+1} = Ax_k + Bu_k + w_k$ 与观测方程 $z_k = Hx_k + v_k$ 的前提下滤除传感器噪声。这些经典算法在 VLA 机器人底层依然持续工作。
- **高层像素策略的分布外偏差**：经典控制纠偏依赖两个前提——存在明确的期望参考轨迹 $x_{\text{ref}}(t)$ 以计算反馈误差 $e(t) = x_{\text{ref}}(t) - x(t)$ ，以及存在可解析建模的物理状态方程。但在开放世界像素操作任务（如叠皱衣服、杂乱桌面抓取）中，系统状态是十余万维的原始 RGB 像素，既无事先写死的参考轨迹，也无法写出像素随动作演化的解析微分方程。底层 PID 忠实执行了策略层的微小错误指令，反而把相机推入了分布外画面。

因此，具身智能必须在学习与系统层面构建新的纠偏机制：压缩有效决策步数（Action Chunking）、主动采集纠偏恢复数据（DAgger / Recovery Data）、在语义层构建闭环视觉监控（如 Gemini Robotics ER 2）以及引入强化学习在线试错。

### 3. 连续回归的多模态平均化陷阱

若直接将离散分类头替换为 MLP 连续回归头并以均方误差（MSE）训练，虽能消除量化误差与自回归慢解码，但会遭遇**多模态动作分布平均化陷阱**：面对绕障（左绕与右绕均正确）或对称抓取等存在多解的任务，MSE 回归的数学最优解是所有可行动作的条件期望（均值），从而输出一条物理上无效甚至直接撞向障碍物的折中轨迹。这直接催生了后续采用条件生成模型（Diffusion Policy、Flow Matching）作为动作头的技术路线。

### 4. 窄分布全量微调的语义遗忘

使用几十万条相对窄分布的机器人轨迹全量微调 7B 语言骨干，极易覆盖 VLM 原本的开放世界对话与多步推理能力。解决该问题的主要演进方向包括图文与动作联合训练（Co-training）、冻结或轻调 VLM 并外挂独立小参数动作专家（如 $\pi_0$ ），以及将高层推理大脑与底层动作策略解耦为异步双系统（如 Gemini Robotics 2）。

### 待进一步学习与确认的问题

- Action Chunking（如 ACT）如何通过一次预测连续 $H$ 步轨迹与时间集成压低 $O(\epsilon T^2)$ 误差累积。
- Diffusion Policy 与 Flow Matching 如何在连续空间高效采样高维多峰动作分布。
- 跨本体迁移（Motion Transfer）与全身控制（Whole-Body Control）如何突破 7 维末端空间与单一构型的限制。

## 复习主线

1. **定锚概念**：VLA 是一类以预训练 VLM 为骨干的多模态条件策略 $\pi_\theta(a_{t:t+H} \mid o_t, s_t, l)$ ，通过具身迁移适配而非简单蒸馏引入世界常识。
2. **还原数据流**：RGB 图像经 SigLIP 与 DINOv2 并行编码后在通道维拼接为 `[256, 2176]` ，经两层 MLP 投影为 `[256, 4096]` ，与文本词元拼入 Llama-2 7B。
3. **重算离散化**：按 1% 至 99% 分位数定界并切分 256 桶，通过向下取整加截断编码为词表末 256 个低频词元，推理时取桶中心值 $(b + 0.5)\cdot \delta + v_{\min}$ 反归一化。
4. **串联四重瓶颈**：由自回归分桶推出“速度-精度死锁”，由单步离线行为克隆推出“协变量偏移与经典控制论边界”，由直接回归替代推出“多模态平均化陷阱”，由窄数据微调推出“语义遗忘”，从而自然过渡到后续 ACT、Flow Matching 与双系统 VLA 算法。

## 正式来源

- Kim, M. J., Pertsch, K., Karamcheti, S., et al. (2024). *OpenVLA: An Open-Source Vision-Language-Action Model*. arXiv:2406.09246. https://arxiv.org/abs/2406.09246
- OpenVLA 官方代码仓库与项目主页：https://github.com/openvla/openvla 与 https://openvla.github.io/
- Brohan, A., Brown, N., Carbajal, J., et al. (2023). *RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control*. arXiv:2307.15818. https://arxiv.org/abs/2307.15818
- Ross, S., Gordon, G. J., & Bagnell, D. (2011). *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning (DAgger)*. AISTATS 2011.
