# 文档删除功能设计

## 概述

为文献分类系统增加文档删除功能，支持在待审核和文件夹浏览两种视图中对文档进行单个和批量删除。采用硬删除方案，删除时同时清除记录和磁盘 PDF 文件，通过确认对话框防止误删。

## 方案选择

**硬删除**（非软删除）：
- 删除时直接从 DocumentStore 移除记录，并删除磁盘上的 PDF 文件
- 理由：系统已有确认对话框防误删；JSON 文件存储无数据库事务，软删除会导致文件膨胀；文件夹是虚拟结构（由 folder_path 推导），删除记录后文件夹自然消失

## 后端设计

### DocumentStore 新增方法（`app/store/document_store.py`）

1. **`delete(doc_id: str) -> bool`**
   - 从 `_records` 中移除记录
   - 调用 `_save()` 持久化到 JSON
   - 返回 `True`（成功）或 `False`（doc_id 不存在）

2. **`batch_delete(doc_ids: list[str]) -> dict`**
   - 批量调用 `delete()`
   - 返回 `{"deleted": int, "not_found": int}`

### API 端点（`app/api/routes.py`）

| 方法 | 路径 | 说明 |
|------|------|------|
| `DELETE` | `/documents/{doc_id}` | 删除单个文档 |
| `POST` | `/documents/batch-delete` | 批量删除，body: `{"doc_ids": [...]}` |

### 删除逻辑

每个端点内部：
1. 从 DocumentStore 获取 doc_id 对应的记录（用于返回信息和删除文件）
2. 删除磁盘 PDF 文件 `data/documents/files/{doc_id}.pdf`（如果文件不存在则跳过，文件删除失败仅记录日志不阻塞）
3. 从 DocumentStore 删除记录
4. 返回删除结果

### 单个删除响应

```json
{
  "success": true,
  "doc_id": "abc123...",
  "filename": "xxx.pdf"
}
```

### 批量删除响应

```json
{
  "deleted": 3,
  "not_found": 0,
  "details": [
    {"doc_id": "...", "filename": "...", "success": true},
    ...
  ]
}
```

### 新增请求模型（`app/models/schemas.py`）

```python
class BatchDeleteRequest(BaseModel):
    doc_ids: list[str]
```

## 前端设计

### 待审核视图（view-review）

- 每张文档卡片新增 **"删除"** 按钮（红色图标），放在"确认"、"修改"按钮旁
- 批量操作栏新增 **"批量删除"** 按钮（红色），与"批量确认"并列
- 点击删除 → 弹出确认对话框：
  - 标题："确认删除"
  - 内容："确定要删除 {filename} 吗？此操作不可恢复。"（单个）或 "确定要删除选中的 {N} 个文档吗？此操作不可恢复。"（批量）
  - 按钮：取消 / 确认删除（红色）

### 文件夹浏览视图（view-folder）

- 每张文档卡片新增 **"删除"** 按钮
- 同样弹出确认对话框
- 删除后侧边栏文件夹树刷新（文档计数变化）

### 删除后动画

复用现有 confirm 后的卡片移除动画逻辑。

### API 调用

- 单个：`DELETE /documents/{doc_id}`
- 批量：`POST /documents/batch-delete`，body: `{"doc_ids": [...]}`

## 错误处理

- doc_id 不存在 → 404（单个）或计入 `not_found`（批量）
- PDF 文件不存在 → 跳过文件删除，仍然删除记录
- PDF 文件删除失败 → 记录日志，仍然删除记录
- 网络错误 → 前端显示 toast 错误提示

## 测试

- 单个删除：正常删除、删除不存在 doc_id、PDF 文件不存在时仍删除记录
- 扟量删除：全部成功、部分不存在、空列表
- 前端：确认对话框取消不触发删除、删除后卡片消失、侧边栏计数更新