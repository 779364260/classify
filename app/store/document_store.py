import json
import os
from collections import defaultdict
from datetime import datetime, timezone

from app.models.schemas import DocumentRecord, FolderNode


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
            if r.status == "archived" and r.folder_path == folder_path
        ]

    def get_folder_tree(self) -> list[FolderNode]:
        path_counts: dict[str, int] = defaultdict(int)
        for rec in self._records.values():
            if rec.status == "archived" and rec.folder_path:
                path_counts[rec.folder_path] += 1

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
