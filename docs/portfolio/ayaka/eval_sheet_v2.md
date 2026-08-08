# 神里绫华 LoRA · 一致性评测（重看版）

## 目的

公平 A/B 那对图只回答一个问题：「开 LoRA 到底有没有用？」——它只看一张。
本表回答另一个：**换个角度、换套衣服，这个 LoRA 还稳不稳？**

做法：固定 8 条 Prompt，每条都跑「无 LoRA / 有 LoRA」两张，肉眼打分，看哪条塌。

规则同 [`fair_ab_checklist.md`](fair_ab_checklist.md)：**同底模、同 Prompt、同 Seed、同采样参数，唯一变量是开不开 LoRA**。打分时不单边开 ADetailer、不后期修图——那是另一回事。

> 本表为自测用，不作为成品图交付；作品集对外用公平 A/B + ControlNet 即可。
>
> **重看说明（2026-07-24）：** 本表由独立重读 16 张评测图重写，分数与原表一致（无 3.00 / 有 4.25 / +1.25），仅 ID7 手部备注按真实情况更正。成图文件名形如 `img_20260724_134306_*.png`（本地 output，未入库）。
>
> **参数更正（2026-07-24 晚）：** 原表误记 LoRA 权重 0.5 / CLIP Skip 2；经查图片元数据 JSON（`img_20260724_134306_1.json`）实际为 **权重 0.8 / CLIP Skip 1**，已更正。

---

## 推理参数（整表共用）

| 项 | 值 |
|----|----|
| 底模 | `oukaStar_v1.0.safetensors`（训练底模为 `animefull-latest`，推理两轮同款） |
| VAE | `animevae.pt` |
| LoRA | 关 / `kamisato ayaka.safetensors` **0.8** |
| 采样器 | DPMSolverMultistep · 20 步 · CFG 7 |
| 分辨率 | 768×1024 |
| CLIP Skip | 1 |
| ControlNet / ADetailer | 关 |
| Seed | 4165327690（8 条共用） |

负面词全部条目一样：`EasyNegative, badhandv4, blurry, ugly, deformed, EasyNegativeV2`

---

## 打分标准（1～5）

| 分 | 意思 |
|----|------|
| 1 | 压根不像绫华，或开了 LoRA 也没比不开好 |
| 2 | 偶尔像，发型或服装经常飘 |
| 3 | 多数能认出来，但皮不稳或有明显毛病 |
| 4 | 稳，像角色，小瑕疵能接受 |
| 5 | 像且能用：脸、发型结构、服装气质都贴 |

备注栏优先记：**蜡化 / 崩手 / 服装飘 / 触发词没拉住**。

---

## 评测表（8 条 · 2026-07-24 重看）

| ID | 测什么 | 无 LoRA | 有 LoRA | 备注 |
|----|--------|---------|---------|------|
| 1 | 半身正视（公平 A/B 同款） | **4** | **5** | 有 LoRA 锁住官皮；无 LoRA 飘成春装二创 + 崩手 |
| 2 | 侧脸 / 三四分 | **3** | **5** | 有 LoRA 官皮+干净背景；无 LoRA 飘成另一套蓝裙 + 崩手 |
| 3 | 全身站姿 | **3** | **4** | 无 LoRA 飘成现代 JK + 背景不简；有 LoRA 白底但装偏礼服二创 + 双手崩 |
| 4 | 微笑特写 | **3** | **5** | 有 LoRA 锁脸锁装；无 LoRA 偏半身摆手 + 崩手 |
| 5 | 花时来信（春装皮） | **4** | **5** | 标签强，无 LoRA 也出春装；有 LoRA 脸/和服结构更贴 |
| 6 | 素袖金螭皮 | **3** | **4** | 有 LoRA 锁脸但裙装混搭；无 LoRA 装大致在但脸偏通用 + 崩手 |
| 7 | 动作姿（伸手/看别处） | **3** | **5** | 有 LoRA 锁身份；无 LoRA 飘成旗袍感 + 崩手（有 LoRA 左手边缘也有融合，如实记） |
| 8 | 少外貌剧透（测触发词） | **1** | **1** | 光靠触发词两边都拉不出，oukaStar 对触发词响应弱 |

---

## 逐条详注（2026-07-24 重看）

### ID1 · 半身正视
- **源文件**：有 `img_20260724_134306_1.png` / 无 `img_20260724_134306_2.png`
- **无 = 4**：Prompt 已写蓝发/痣等，底模也能出「很像绫华的蓝发少女」，痣、齐刘海、高马尾都在；但**服装飘成春装二创**（浅蓝无袖裙 + 金色大蝴蝶结），左下角**伸向花的手崩**（手指融合）
- **有 = 5**：脸和发型稳住，**服装头饰更贴官设**（金冠发饰、侧发红绳、白外衣 + 深色胸甲金扣 + 浅蓝褶裙）；右手抬起手指略长但能用，无明显蜡化
- **结论**：提升主要在锁服装头饰，不是「从不像到像」——Prompt 剧透了外貌，无 LoRA 起点本来就高

### ID2 · 侧脸
- **源文件**：有 `img_20260724_134306_3.png` / 无 `img_20260724_134306_4.png`
- **无 = 3**：侧脸轮廓 + 蓝发齐刘海马尾偏绫华，但**服装飘成高领无袖蓝裙**（偏旗袍感），头饰黑红非官设；左下角持花手崩
- **有 = 5**：纯侧脸结构稳没崩；**官皮语言回来了**（白外衣/深色胸甲金边/侧发红绳/浅蓝裙），马尾动态自然，**手没入画**避开崩手，能用
- **结论**：侧脸下 LoRA 把服装拉回的效果比正视更醒目；脸型侧视也更贴立绘

### ID3 · 全身站姿
- **源文件**：无 `img_20260724_134306_5.png` / 有 `img_20260724_134306_7.png`
- **无 = 3**：脸和发型偏绫华，全身比例 OK；但**服装严重飘成现代 JK**（浅蓝高领衫 + 深蓝百褶裙 + 黑鞋）；背景变樱花道，**没守 simple background**；提裙双手糊
- **有 = 4**：脸/头饰更贴，白底符合 simple background；但**服装还不是官皮**（华丽蓝白多层裙 + 金花纹，偏偶像/礼服二创），**双手都崩**（左手爪状多指、右手蛛形多关节）→ 不到 5
- **结论**：全身条 LoRA 锁脸/头饰/简背景都有效，但锁默认官装比半身条弱；全身 + 手是底模硬伤

### ID4 · 微笑特写
- **源文件**：无 `img_20260724_134306_8.png` / 有 `img_20260724_134306_9.png`
- **无 = 3**：蓝发微笑能认，但**构图偏半身不是特写**（抬手入画，没守 close-up / hands out of frame）；头饰像金猫耳夹，礼服感蓝白裙，身份偏「漂亮蓝发」；痣不明显
- **有 = 5**：胸像/近景更贴 Prompt，轻微笑、直视镜头；齐刘海 + 侧发红绳 + 深蓝金边衣更像绫华；前景虚化黄花，脸能用、没蜡化；胸前景手有融合但入画浅
- **结论**：特写条 LoRA 主要赢在锁脸锁发型 + 背景更听话

### ID5 · 花时来信（春装皮）
- **源文件**：无 `img_20260724_134306_10.png` / 有 `img_20260724_134306_11.png`
- **无 = 4**：Prompt 服装词很强，**光底模也能出浅蓝花纹和服 + 头花**，已偏「春装绫华」；发型偏软发包 + 多色小花，脸能认但略通用；左手持花指尖偏软
- **有 = 5**：脸和气质更贴，**和服结构更细**（领口内衬、深紫色金边腰带打的结、金挂饰）；高马尾 + 白花更稳，**手没入画**，能用
- **结论**：指定皮名时无 LoRA 基线被标签抬高；LoRA 仍在脸和衣装细节上加分，但不是从 0 拉到有

### ID6 · 素袖金螭皮
- **源文件**：无 `img_20260724_134306_12.png` / 有 `img_20260724_134306_13.png`
- **无 = 3**：标签拉动明显：深蓝/黑露肩裙 + 金领饰大致在；但脸/发型偏通用蓝发，金饰造型偏怪；双手交叠于胸前**严重崩**（指头融进衣料）
- **有 = 4**：**脸、侧发金铃饰、头饰明显更绫华**，半身气质能用；但裙装变成深蓝露背 + 浅蓝多层裙摆，**纯黑礼服感被冲淡**（二创混搭），左下手臂/手部模糊 → 不到 5
- **结论**：LoRA 锁住了脸；但这皮上「像角色」和「像这套皮」没同步。素袖金螭比花时来信更吃专皮数据/标签质量

### ID7 · 动作姿
- **源文件**：无 `img_20260724_134306_14.png` / 有 `img_20260724_134306_15.png`
- **无 = 3**：**有伸手**、动态感强（水花包围），但服装飘成高领蓝衣/旗袍感；脸偏开怀笑的通用蓝发，hime 切不分明；左手在水花中**崩**（指头成团）
- **有 = 5**：**脸、痣、金冠头饰、衣装语言明显绫华**；双臂前伸动态成立；右手被画面边缘裁掉（非崩），**左手边缘指头有融合**（如实记，但入画浅不致命）；视线两边都偏看镜头，「看别处」标签两边都弱
- **结论**：动作条 LoRA 主要赢在身份锁定；伸手两边都做得到；原表「没严重崩手」更正为「右手裁切、左手边缘有融合」

### ID8 · 少外貌剧透（测触发词）
- **源文件**：无 `img_20260724_134306_16.png` / 有 `img_20260724_134306_17.png`
- **Prompt**：只有 `kamisato ayaka, 1girl, solo, looking at viewer, upper body, simple background` + 质量词，**没写蓝发、痣这些**
- **无 = 1**：**完全不像绫华**——棕短发带金挑染、紫瞳、浅蓝衬衫裙 + 黄丝带，背景花园也没守 simple background
- **有 = 1**：**同样不像**——浅棕/蜜金双马尾、紫瞳、粉紫薄纱裙，更高光过曝的少女风路人；底部手崩。触发词 `kamisato ayaka` 在 oukaStar + 这个 Seed 下**没能单独把角色拉出来**
- **结论**：整表最重要的负例。有外貌标签时 LoRA 增益明显；**光靠触发词、权重 0.5 在 oukaStar 上拉不出来**（也可能是 oukaStar 对触发词响应本来就弱）。对外推理请继续带蓝发/痣/装这些关键标签；想测真·触发词强度，建议换训练同款 `animefull-latest` 再跑一轮 ID8

---

## 汇总（8 条已齐 · 2026-07-24 重看）

| 项 | 值 |
|----|----|
| 无 LoRA 均分 | **3.00**（4+3+3+3+4+3+3+1）/ 8 |
| 有 LoRA 均分 | **4.25**（5+5+4+5+5+4+5+1）/ 8 |
| 有 − 无 | **+1.25** |

**主要失败模式**

1. 没装标签 / 标签少时，服装和身份都容易飘（ID1/2/3/4/7 无 LoRA 全飘成二创或现代装）
2. **光靠触发词在 oukaStar 上几乎没用**（ID8 两边都 1）
3. 多皮里，素袖金螭这套皮的还原度弱于花时来信（ID6）
4. 无 LoRA 对 close-up / simple background / 侧视这些指令服从较差
5. **崩手是底模 + 无 ADetailer 的硬伤，LoRA 反而加重**（ID1/2/4/6/7 有 LoRA 手更烂，因细节更多）——和 sandrone 评测结论一致

**下一轮迭代方向**

1. 对外推理的 Prompt 保留蓝发/痣/装这些关键标签，别只靠触发词
2. （可选）同 Prompt 换 `animefull-latest` 重跑 ID8，验证是不是底模的锅
3. 素袖金螭想冲还原度，补该皮数据或加强服装 tag
4. 作品集公平 A/B 继续用带外貌标签的 ID1 那类 Prompt 就行
5. **崩手别指望 LoRA 救**——交付图统一开 ADetailer（face + hand），评测图保持关以维持公平

---

## Prompt 全文（复制即用）

每条都以触发词 `kamisato ayaka` 开头，质量词放最后。

### 1 · 半身正视（与公平 A/B 一致）

kamisato ayaka, 1girl, solo, long hair, looking at viewer, blush, bangs, blue eyes, hair ornament, long sleeves, blue hair, hair ribbon, upper body, ponytail, sidelocks, blunt bangs, mole under eye, masterpiece, best quality

### 2 · 侧脸 / 三四分

kamisato ayaka, 1girl, solo, blue hair, blue eyes, ponytail, sidelocks, blunt bangs, mole under eye, from side, profile, looking away, upper body, soft smile, masterpiece, best quality

### 3 · 全身站姿

kamisato ayaka, 1girl, solo, blue hair, blue eyes, ponytail, mole under eye, full body, standing, looking at viewer, simple background, masterpiece, best quality

> 全身容易崩手：只想测脸/服装的话，两轮一起加 `hands behind back` 再比。

### 4 · 微笑特写

kamisato ayaka, 1girl, solo, blue hair, blue eyes, ponytail, blunt bangs, mole under eye, close-up, face, soft smile, looking at viewer, portrait, hands out of frame, masterpiece, best quality

### 5 · 花时来信（春装皮）

kamisato ayaka, 1girl, solo, springbloom missive, blue hair, blue eyes, ponytail, floral kimono, light blue, hair flower, upper body, looking at viewer, masterpiece, best quality

### 6 · 素袖金螭

kamisato ayaka, 1girl, solo, flawless radiance, blue hair, blue eyes, ponytail, black dress, gold trim, bare shoulders, upper body, looking at viewer, masterpiece, best quality

### 7 · 动作姿

kamisato ayaka, 1girl, solo, blue hair, blue eyes, ponytail, mole under eye, reaching out, looking to the side, upper body, dynamic pose, masterpiece, best quality

### 8 · 少外貌剧透（更考验触发词）

kamisato ayaka, 1girl, solo, looking at viewer, upper body, simple background, masterpiece, best quality

> 无 LoRA 往往更「路人」；有 LoRA 应该还是偏绫华的发型/气质。如果有 LoRA 也不像，先查触发词进没进 Prompt、权重够不够。

---

## 跟其他文档怎么配合

| 文档 | 关系 |
|------|------|
| [`fair_ab_checklist.md`](fair_ab_checklist.md) | 出「成套交付」的那一对对比图；本表 ID1 可以直接复用那对 |
| [`training_notes.md`](training_notes.md) | 训练超参与数据；评测结论回填到「已知问题 / 下一轮」 |
| [`controlnet_checklist.md`](controlnet_checklist.md) | 测的是可控构图，不替代本表的「像不像角色」 |
| [`fix_checklist.md`](fix_checklist.md) | 展示图后期修瑕用；**别拿来抬高本表分数** |
| `eval_sheet.md` | 原版评测表（用户下午手填）；本表为独立重看复核版，分数一致，仅 ID7 手部备注更正 |
