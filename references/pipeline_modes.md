# 五条出题管线详解

> 本文档是 SKILL.md 的补充参考，详细说明每条管线的内部流程和适用场景。

## 管线总览

| 管线 | mode | 架构 | 输入 | 输出 | 并发 |
|------|------|------|------|------|------|
| Graph A | textbook | LangGraph | PDF/DOCX 教材 | 结构化题目 | 8并发生成/10并发审核 |
| Graph B | rewrite | Python 直连 | 竞赛题库(xlsx/docx) | 改写新题 | 20并发 |
| Graph C | knowledge | LangGraph | MD知识点/主题描述 | 结构化题目 | 8并发生成/10并发审核 |
| Graph D | reject | Python 直连 | 审核不通过的题目 | 改造新题 | 逐题处理 |
| Graph E | philosophy | Python 直连 | 哲学话题树MD | 思辨问答 | 3并发生成 |

---

## Graph A — 教材出题（textbook）

### 内部流程

```
PDF/DOCX 教材
  → [material_processor]  解析文档，提取知识点
  → [knowledge_splitter]  拆分为可出题的考点
  → [question_leader]     制定出题计划（每考点×45题）
  → [sub_leader]          指挥 generate ↔ review 循环
      ⇄ [generator]       出题（20题/批，8并发）
      ⇄ [reviewer]        评审（10题/批，10并发）
      ⇄ [image]           配图（已全局暂停）
  → [judge]               难度评判 + 标签审查
  → [storage]             入库
  → [dedup]               入库后增量去重
```

### 适用场景

- 用户上传了教材 PDF/DOCX 文件
- 需要根据教材的章节内容出题
- 系统会自动提取知识点 → 拆分 → 出题

### 特点

- 全自动：从文档解析到出题入库一气呵成
- 评审不通过自动重生成（最多 1 次，附带 regenerate_hint）
- 入库前自动标注 difficulty_tier / knowledge_tag / quality_score

---

## Graph B — 题库改写（rewrite）

### 内部流程

```
竞赛题库（Excel/Word）
  → [material_processor]  解析题目
  → [改写]                逐题 LLM 改写题干和选项（保留考点和答案）
  → [storage]             批量入库
```

### 适用场景

- 用户有现成的竞赛题库（含"答案:"标记）
- 需要将旧题改造为新题（保留考点和难度等级）
- 题库格式：Excel（xlsx）或 Word（docx）

### 特点

- Python 直连管线，不经过 LangGraph（更轻量）
- 20 并发 LLM 改写，速度快
- 保留原题的难度和答案

---

## Graph C — 知识点出题（knowledge）

### 内部流程

```
MD 知识点文件 / 主题描述
  → [knowledge_splitter]  拆分/生成知识点树
  → [question_leader]     制定出题计划（每知识点×45题）
  → [sub_leader]          指挥 generate ↔ review 循环
      ⇄ [generator]       出题（20题/批，8并发）
      ⇄ [reviewer]        评审（10题/批，10并发）
  → [judge]               难度评判
  → [storage]             入库
  → [dedup]               入库后增量去重
```

### 适用场景

- 用户有 Markdown 格式的知识点列表
- 用户口述主题（如"机器学习基础"），无输入文件
- 需要按照知识点出题，每知识点覆盖 7 种题型

### 特点

- 与 Graph A 共享同样的 generate ↔ review 循环
- 跳过 material_processor（因为输入已是知识点）
- question_leader 强制按 kp_count × 45 计算总题数

---

## Graph D — 驳回改造（reject）

### 内部流程

```
审核不通过的题目
  → [reject_analyzer]   分析驳回原因
  → [reject_rewriter]   根据评委反馈逐题改造
  → [storage]           新题入库（不删旧题）
```

### 适用场景

- 已有题库经过人工审核后，有题目不通过
- 需要根据评委的反馈意见改造题目
- 改造后生成新题，旧题保留不删除

### 特点

- Python 直连管线
- 逐题处理（分析 → 改造 → 入库）
- 新题入库 quality_pass=1，旧题不做修改

---

## Graph E — 哲学思辨（philosophy）

### 内部流程

```
哲学话题树 MD
  → [解析]              解析 45 个三级话题
  → [generator]         出题（3并发，6题/话题：小/初/高各2题）
  → [reviewer]          哲学审核（三必查项）
  → [regenerate]        不通过→重生成（最多1次）
  → [storage]           入库
  → [dedup]             整体去重
```

### 适用场景

- 需要哲学思辨类开放性问题
- 输入为标准的话题树 MD 文件
- 输出覆盖小学/初中/高中三个学段

### 哲学审核三必查项

1. **辩证空间**：题目是否提供了多角度思考的空间
2. **多角度分析**：题目是否允许/引导多种合理答案
3. **AI场景落地**：题目是否与AI情境有实际关联

### 特点

- Python 直连管线
- 四角度轮换（观点类/分析类/方案类/预判类），同话题同角度不超过1题
- 输出：小学90 + 初中90 + 高中90 = 270 题
