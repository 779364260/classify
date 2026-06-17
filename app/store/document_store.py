import json
import os
from collections import defaultdict
from datetime import datetime, timezone

from app.models.schemas import DocumentRecord, FolderNode, LabelItem


class DocumentStore:
    """文献记录持久化存储——JSON 文件后端。"""

    def __init__(self, data_dir: str = "data/documents"):
        self.data_dir = data_dir
        self._records: dict[str, DocumentRecord] = {}
        os.makedirs(data_dir, exist_ok=True)
        self.load()

    def load(self) -> None:
        filepath = os.path.join(self.data_dir, "documents.json")
        if not os.path.exists(filepath):
            return
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        self._records = {k: DocumentRecord(**v) for k, v in data.items()}

    def _save(self) -> None:
        filepath = os.path.join(self.data_dir, "documents.json")
        data = {k: v.model_dump() for k, v in self._records.items()}
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def add(self, record: DocumentRecord) -> None:
        self._records[record.doc_id] = record
        self._save()

    def delete(self, doc_id: str) -> bool:
        """删除文献记录，返回是否成功。"""
        if doc_id not in self._records:
            return False
        del self._records[doc_id]
        self._save()
        return True

    def batch_delete(self, doc_ids: list[str]) -> dict[str, int]:
        """批量删除文献记录，返回 {deleted: int, not_found: int}。"""
        deleted = 0
        not_found = 0
        for doc_id in doc_ids:
            if self.delete(doc_id):
                deleted += 1
            else:
                not_found += 1
        return {"deleted": deleted, "not_found": not_found}

    def get(self, doc_id: str) -> DocumentRecord | None:
        return self._records.get(doc_id)

    def confirm(self, doc_id: str) -> None:
        rec = self._records.get(doc_id)
        if rec is None:
            raise ValueError(f"文献 {doc_id} 不存在")
        rec.status = "archived"
        # 多标签归档：主分类路径设为 folder_path，
        # 其他标签路径存于 rec.labels
        rec.folder_path = rec.category_code
        rec.archived_at = datetime.now(timezone.utc).isoformat()
        self._save()

    def reclassify(self, doc_id: str, new_category_code: str,
                   new_category_name: str) -> None:
        rec = self._records.get(doc_id)
        if rec is None:
            raise ValueError(f"文献 {doc_id} 不存在")
        rec.category_code = new_category_code
        rec.category_name = new_category_name
        rec.status = "archived"
        rec.folder_path = new_category_code
        # 更新 labels 的主标签
        if rec.labels:
            rec.labels[0].category_code = new_category_code
            rec.labels[0].category_name = new_category_name
        rec.archived_at = datetime.now(timezone.utc).isoformat()
        self._save()

    def batch_confirm(self, doc_ids: list[str]) -> None:
        for doc_id in doc_ids:
            self.confirm(doc_id)

    def list_pending(self) -> list[DocumentRecord]:
        return [r for r in self._records.values() if r.status == "pending"]

    def list_archived(self) -> list[DocumentRecord]:
        return [r for r in self._records.values() if r.status == "archived"]

    def list_all(self) -> list[DocumentRecord]:
        return list(self._records.values())

    def remove_label(self, doc_id: str, label_index: int) -> None:
        """移除指定标签。不允许移除唯一的主标签（label_index==0 且仅一个标签）。"""
        rec = self._records.get(doc_id)
        if rec is None:
            raise ValueError(f"文献 {doc_id} 不存在")
        if label_index < 0 or label_index >= len(rec.labels):
            raise ValueError(f"标签索引 {label_index} 超出范围（共 {len(rec.labels)} 个标签）")
        if label_index == 0 and len(rec.labels) <= 1:
            raise ValueError("不能移除唯一的主分类标签")

        removed = rec.labels.pop(label_index)

        # 如果移除的标签路径等于 folder_path，回退到 labels[0] 的路径
        if rec.folder_path == removed.category_code:
            rec.folder_path = rec.labels[0].category_code

        # 同步兼容字段到当前 labels[0]
        rec.category_code = rec.labels[0].category_code
        rec.category_name = rec.labels[0].category_name
        rec.confidence = rec.labels[0].confidence
        rec.reasoning = rec.labels[0].reasoning
        rec.rule_references = rec.labels[0].rule_references
        rec.low_confidence = rec.labels[0].low_confidence

        self._save()

    def reclassify_label(
        self, doc_id: str, label_index: int,
        new_category_code: str, new_category_name: str,
    ) -> None:
        """修改指定标签的分类路径和名称。"""
        rec = self._records.get(doc_id)
        if rec is None:
            raise ValueError(f"文献 {doc_id} 不存在")
        if label_index < 0 or label_index >= len(rec.labels):
            raise ValueError(f"标签索引 {label_index} 超出范围（共 {len(rec.labels)} 个标签）")

        rec.labels[label_index].category_code = new_category_code
        rec.labels[label_index].category_name = new_category_name

        # 如果修改的是主标签 (index 0)，同步兼容字段和 folder_path
        if label_index == 0:
            rec.category_code = new_category_code
            rec.category_name = new_category_name
            rec.folder_path = new_category_code
            rec.status = "archived"
            rec.archived_at = datetime.now(timezone.utc).isoformat()

        self._save()

    def move(self, doc_id: str, new_folder_path: str) -> None:
        rec = self._records.get(doc_id)
        if rec is None:
            raise ValueError(f"文献 {doc_id} 不存在")
        if rec.status != "archived":
            raise ValueError("仅已归档文献可移动")
        rec.folder_path = new_folder_path
        self._save()

    def list_by_folder(self, folder_path: str) -> list[DocumentRecord]:
        return [
            r for r in self._records.values()
            if r.status == "archived" and (
                r.folder_path == folder_path or
                any(lb.category_code == folder_path for lb in r.labels)
            )
        ]

    def get_folder_tree(self) -> list[FolderNode]:
        path_counts: dict[str, int] = defaultdict(int)
        for rec in self._records.values():
            if rec.status == "archived":
                # 多标签：每个标签路径都计入文件夹树
                if rec.folder_path:
                    path_counts[rec.folder_path] += 1
                for label in rec.labels:
                    label_path = label.category_code
                    if label_path and label_path != rec.folder_path:
                        path_counts[label_path] += 1

        root: list[FolderNode] = []
        node_map: dict[str, FolderNode] = {}

        for path, count in sorted(path_counts.items()):
            parts = path.split("/")
            current_path = ""
            for i, part in enumerate(parts):
                current_path = "/".join(parts[: i + 1])
                if current_path not in node_map:
                    node = FolderNode(name=part, path=current_path, count=0, children=[])
                    node_map[current_path] = node
                    if i == 0:
                        root.append(node)
                    else:
                        parent_path = "/".join(parts[:i])
                        parent = node_map.get(parent_path)
                        if parent:
                            parent.children.append(node)
            node_map[path].count = count

        def _propagate_count(node: FolderNode) -> int:
            total = node.count
            for child in node.children:
                total += _propagate_count(child)
            node.count = total
            return total

        for node in root:
            _propagate_count(node)

        return root
