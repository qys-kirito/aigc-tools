# 神里绫华 LoRA · 一致性评测

## 目的

公平 A/B 那对图只回答一个问题：「开 LoRA 到底有没有用？」——它只看一张。  
本表回答另一个：**换个角度、换套衣服，这个 LoRA 还稳不稳？**

做法：固定 8 条 Prompt，每条都跑「无 LoRA / 有 LoRA」两张，肉眼打分，看哪条塌。

规则同 [`fair_ab_checklist.md`](fair_ab_checklist.md)：**同底模、同 Prompt、同 Seed、同采样参数，唯一变量是开不开 LoRA**。打分时不单边开 ADetailer、不后期修图——那是另一回事。

> 本表为自测用，不作为成品图交付；作品集对外用公平 A/B + ControlNet 即可。

---

## 推理参数（整表共用）

| 项 | 建议默认 | 本轮实际（ID1 起） |
|----|----------|-------------------|
| 底模 | `oukaStar_v1.0.safetensors` | 同左 |
| VAE | `animevae.pt` | 同左 |
| LoRA | 关 / `kamisato ayaka.safetensors` **0.5** | 关 / 同文件 **0.8** |
| 采样器 | DPMSolverMultistep · 20 步 · CFG 7 | 同左 |
| 分辨率 | 768×1024 | 同左 |
| CLIP Skip | 2 | **1** |
| ControlNet / ADetailer | 关 | 关 |

负面词全部条目一样：

```
EasyNegative, badhandv4, blurry, ugly, deformed, EasyNegativeV2
```

> **本轮实测（2026-07-24）：** 权重用 0.8、`clip_skip=1`，与建议默认略有出入；8 条均按此参数跑，便于横向比较。

---

## 打分标准（1～5）

| 分 | 意思 |
|----|------|
| 1 | 压根不像绫华，或开了 LoRA 也没比不开好 |
| 2 | 偶尔像，发型或服装经常飘 |
| 3 | 多数能认出来，但皮不稳或有明显毛病 |
| 4 | 稳，像角色，小瑕疵能接受 |
| 5 | 像且能用：脸、发型结构、服装气质都贴 |

备注栏优先记这几样：**蜡化（皮肤塑料感、过度平滑）/ 崩手 / 服装飘到别的皮 / 触发词没拉住**。

---

## 评测表（8 条）

| ID | 测什么 | Seed | 无 LoRA | 有 LoRA | 备注 |
|----|--------|------|---------|---------|------|
| 1 | 半身正视（公平 A/B 同款） | 4165327690 | **4** | **5** | 见 ID1 详注 |
| 2 | 侧脸 / 三四分 | 4165327690 | **3** | **5** | 见 ID2；Seed 跟 ID1 一样（没按原表用 691） |
| 3 | 全身站姿 | 4165327690 | **3** | **4** | 见 ID3；源文件更正为 `_5`/`_7` |
| 4 | 微笑特写（少露手） | 4165327690 | **3** | **5** | 见 ID4；Seed 仍是 690（没按原表用 693） |
| 5 | 花时来信皮（春） | 4165327690 | **4** | **5** | 见 ID5；同上 |
| 6 | 素袖金螭皮 | 4165327690 | **3** | **4** | 见 ID6 |
| 7 | 动作姿（伸手/看别处） | 4165327690 | **3** | **5** | 见 ID7 |
| 8 | 少外貌剧透（测触发词） | 4165327690 | **1** | **1** | 见 ID8；**光靠触发词，这轮没拉出来** |

---

## 逐条详注（2026-07-24）

### ID1 · 半身正视

- **源文件**：有 `_1` / 无 `_2`（同 Seed / Prompt / 底模）
- **无 = 4**：Prompt 里已经写了 `blue hair`、`mole under eye` 这些，光底模也能出个「很像绫华的蓝发少女」，痣、刘海、马尾都认得出。但**服装飘了**——胸口大金黄蝴蝶结 + 浅蓝连衣裙，是二创春装感，不是官皮
- **有 = 5**：脸和发型稳住，**服装头饰更贴官设**（金冠发饰、侧发红绳、白色外衣 + 深色胸甲金扣 + 浅蓝褶裙）。半身能用，抬手的手指还行，没明显蜡化
- **结论**：这条的提升主要在**锁服装头饰**，不是「从完全不像到像」——因为 Prompt 剧透了外貌，无 LoRA 起点本来就高

### ID2 · 侧脸

- **源文件**：有 `_3` / 无 `_4`
- **Seed**：实测 `4165327690`（跟 ID1 一样；原表写的 691 没用，以实测为准）
- **无 = 3**：侧脸轮廓 + 蓝发齐刘海马尾还是偏绫华，但**服装飘得更狠**：高领无袖蓝裙（偏旗袍感），头饰黑红、不是官设；侧脸几乎看不到痣，身份主要靠发型撑
- **有 = 5**：纯侧脸结构稳、没崩；**官皮语言回来了**（白色外衣 / 深色胸甲金边 / 侧发红绳 / 浅蓝裙），马尾动态自然，能用
- **结论**：侧脸下 LoRA 把服装拉回的效果比正视更醒目（无 LoRA 从「春装二创」飘到「另一套蓝裙」）；脸型侧视也更贴立绘

### ID3 · 全身站姿

- **源文件**：无 `_5` / 有 `_7`（json 已核对，权重 0.8；**之前误写成 `_6`，已更正**）
- **Seed**：`4165327690`
- **无 = 3**：脸和发型还偏绫华，全身比例 OK；**服装严重飘**成现代 JK（浅蓝高领衫 + 深蓝百褶裙 + 黑鞋）；背景变樱花道，**没守 simple background**；双手提裙还行
- **有 = 4**：脸/头饰更贴，白底符合 simple background，手没崩。但**服装还不是官皮**（华丽蓝白多层裙 + 金花纹，偏偶像/礼服二创），只有深色胸甲金边略像官设 → 不到 5
- **结论**：全身条上 LoRA 锁脸、锁头饰、锁简背景都有效，但**锁默认官装比半身条弱**——没装标签时容易出「华丽蓝裙」而不是默认那套官皮

### ID4 · 微笑特写

- **源文件**：无 `_8` / 有 `_9`
- **Seed**：`4165327690`
- **无 = 3**：蓝发微笑能认，但**构图偏半身不是特写**（抬手入画，没很好守 close-up / hands out of frame）；头饰像金猫耳夹，礼服感蓝白裙，身份偏「漂亮蓝发」而不是稳绫华；痣不明显
- **有 = 5**：胸像/近景更贴 Prompt，轻微笑、直视镜头；齐刘海 + 侧发红绳 + 深蓝金边衣更像绫华；前景虚化黄花，脸能用、没蜡化
- **结论**：特写条上 LoRA 主要赢在**锁脸锁发型 + 背景更听话**；无 LoRA 更容易跑成半身摆手

### ID5 · 花时来信（春装皮）

- **源文件**：无 `_10` / 有 `_11`
- **Seed**：`4165327690`
- **无 = 4**：Prompt 服装词很强，**光底模也能出浅蓝花纹和服 + 头花**，整体已经偏「春装绫华」；发型偏软发包 + 多色小花，脸能认但略通用；半身能用
- **有 = 5**：脸和气质更贴，**和服结构更细**（领口内衬、深紫色金边腰带打的结、金挂饰）；高马尾 + 白花更稳，能用
- **结论**：指定皮名时**无 LoRA 基线被标签抬高**（差小于侧脸/特写）；LoRA 仍在脸和衣装细节上加分，但不是从 0 拉到有

### ID6 · 素袖金螭皮

- **源文件**：无 `_12` / 有 `_13`
- **Seed**：`4165327690`
- **无 = 3**：标签拉动明显：深蓝/黑露肩裙 + 金领饰大致在；但脸/发型偏通用蓝发，金饰造型偏怪，整体「像黑裙少女」多于「稳素袖金螭」
- **有 = 4**：**脸、侧发上的金铃饰、头饰明显更绫华**，半身气质能用。但裙装变成深蓝露背 + **浅蓝多层裙摆**，纯黑礼服的感觉被冲淡，这套皮的还原度不如花时来信那条稳 → 不到 5
- **结论**：LoRA 还是锁住了脸；但这皮上**「像角色」和「像这套皮」没同步**（脸赢了，装偏二创混搭）。素袖金螭比花时来信更吃专皮数据/标签质量

### ID7 · 动作姿

- **源文件**：无 `_14` / 有 `_15`
- **Seed**：`4165327690`
- **无 = 3**：**有伸手**、动态感强（水花包围），但服装飘成高领蓝衣/旗袍感；脸偏开怀笑的通用蓝发；`looking to the side` 服从一般（更偏看镜头）
- **有 = 5**：**脸、痣、金冠头饰、衣装语言明显绫华**；双臂前伸还能用、没严重崩手；半身动态成立。视线同样偏看镜头，两边都没严格「看别处」
- **结论**：动作条上 LoRA 主要赢在**身份锁定**；伸手两边都做得到；「看别处」这个标签两边都偏弱

### ID8 · 少外貌剧透（测触发词）

- **源文件**：无 `_16` / 有 `_17`
- **Prompt**：只有 `kamisato ayaka, 1girl, solo, looking at viewer, upper body, simple background` + 质量词，**没写蓝发、痣这些**
- **Seed**：`4165327690`
- **无 = 1**：**完全不像绫华**——棕短发、紫瞳、黄丝带衬衫；背景花园，也没守 simple background
- **有 = 1**：**同样不像**——浅棕/蜜金短发、紫瞳、粉紫薄纱裙，更偏高光过曝的少女风路人。触发词 `kamisato ayaka` 在这个底模 + 这个 Seed 下**没能单独把角色拉出来**
- **结论**：这是整表最重要的负例。有外貌标签时 LoRA 增益明显；**光靠触发词、权重 0.8 还不够**（也可能是 oukaStar 对触发词响应本来就弱）。对外推理请继续带蓝发/痣/装这些关键标签；想测真·触发词强度，建议换训练同款 `animefull-latest` 再跑一轮 ID8

---

## 汇总（8 条已齐 · 2026-07-24）

| 项 | 值 |
|----|----|
| 无 LoRA 均分 | **3.00**（4+3+3+3+4+3+3+1）/ 8 |
| 有 LoRA 均分 | **4.25**（5+5+4+5+5+4+5+1）/ 8 |
| 有 − 无 | **+1.25** |

**主要失败模式**

1. 没装标签 / 标签少时，服装和身份都容易飘
2. **光靠触发词在 oukaStar 上几乎没用**（ID8）
3. 多皮里，素袖金螭这套皮的还原度弱于花时来信
4. 无 LoRA 对 close-up / simple background / 侧视这些指令服从较差

**下一轮迭代方向**

1. 对外推理的 Prompt 保留蓝发/痣/装这些关键标签，别只靠触发词
2. （可选）同 Prompt 换 `animefull-latest` 重跑 ID8，验证是不是底模的锅
3. 素袖金螭想冲还原度，补该皮数据或加强服装 tag
4. 作品集公平 A/B 继续用带外貌标签的 ID1 那类 Prompt 就行

---

## Prompt 全文（复制即用）

每条都以触发词 `kamisato ayaka` 开头，质量词放最后。

### 1 · 半身正视（与公平 A/B 一致）

```
kamisato ayaka, 1girl, solo, long hair, looking at viewer, blush, bangs, blue eyes, hair ornament, long sleeves, blue hair, hair ribbon, upper body, ponytail, sidelocks, blunt bangs, mole under eye, masterpiece, best quality
```

### 2 · 侧脸 / 三四分

```
kamisato ayaka, 1girl, solo, blue hair, blue eyes, ponytail, sidelocks, blunt bangs, mole under eye, from side, profile, looking away, upper body, soft smile, masterpiece, best quality
```

### 3 · 全身站姿

```
kamisato ayaka, 1girl, solo, blue hair, blue eyes, ponytail, mole under eye, full body, standing, looking at viewer, simple background, masterpiece, best quality
```

> 全身容易崩手：只想测脸/服装的话，两轮一起加 `hands behind back` 再比。

### 4 · 微笑特写

```
kamisato ayaka, 1girl, solo, blue hair, blue eyes, ponytail, blunt bangs, mole under eye, close-up, face, soft smile, looking at viewer, portrait, hands out of frame, masterpiece, best quality
```

### 5 · 花时来信（春装皮）

```
kamisato ayaka, 1girl, solo, springbloom missive, blue hair, blue eyes, ponytail, floral kimono, light blue, hair flower, upper body, looking at viewer, masterpiece, best quality
```

### 6 · 素袖金螭

```
kamisato ayaka, 1girl, solo, flawless radiance, blue hair, blue eyes, ponytail, black dress, gold trim, bare shoulders, upper body, looking at viewer, masterpiece, best quality
```

### 7 · 动作姿

```
kamisato ayaka, 1girl, solo, blue hair, blue eyes, ponytail, mole under eye, reaching out, looking to the side, upper body, dynamic pose, masterpiece, best quality
```

### 8 · 少外貌剧透（更考验触发词）

```
kamisato ayaka, 1girl, solo, looking at viewer, upper body, simple background, masterpiece, best quality
```

> 无 LoRA 往往更「路人」；有 LoRA 应该还是偏绫华的发型/气质。如果有 LoRA 也不像，先查触发词进没进 Prompt、权重够不够。

---

## 跟其他文档怎么配合

| 文档 | 关系 |
|------|------|
| [`fair_ab_checklist.md`](fair_ab_checklist.md) | 出「成套交付」的那一对对比图；本表 ID1 可以直接复用那对 |
| [`training_notes.md`](training_notes.md) | 训练超参与数据；评测结论回填到「已知问题 / 下一轮」 |
| [`controlnet_checklist.md`](controlnet_checklist.md) | 测的是可控构图，不替代本表的「像不像角色」 |
| [`fix_checklist.md`](fix_checklist.md) | 展示图后期修瑕用；**别拿来抬高本表分数** |
