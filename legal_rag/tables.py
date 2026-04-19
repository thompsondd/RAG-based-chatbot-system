"""
Table rendering: convert JSON tables to searchable plain text.
"""

import json
from pathlib import Path
from typing import List, Dict, Any
from .schema import Chunk


class TableRenderer:
    """
    Render tables from JSON to deterministic plain text for embedding/BM25.
    Implements table handling strategy from the plan.
    """
    
    def render_table_to_text(self, table_data: Dict[str, Any]) -> str:
        """
        Convert table JSON to structured plain text.
        
        Format:
            Line 1: Bảng (vertical) từ {source_file} — Cột: field1 | field2 | field3
            Line 2+: Hàng N: field1=value1 | field2=value2 | field3=value3
        """
        table_type = table_data.get('table_type', 'vertical')
        source_file = table_data.get('source_file', 'unknown')
        fields = table_data.get('fields', [])
        records = table_data.get('records', [])
        
        # Header line
        fields_str = ' | '.join(fields)
        lines = [f"Bảng ({table_type}) từ {source_file} — Cột: {fields_str}"]
        
        # Row lines
        for row_idx, record in enumerate(records, start=1):
            row_parts = [f"{field}={record.get(field, '')}" for field in fields]
            row_str = ' | '.join(row_parts)
            lines.append(f"Hàng {row_idx}: {row_str}")
        
        return '\n'.join(lines)
    
    def extract_parent_doc_stem(self, source_file: str) -> str:
        """
        Extract parent document stem from source_file name.
        e.g. "07_2017_TT-BNV_addons_1.json" → "07_2017_TT-BNV"
        """
        # Remove .json
        name = source_file.replace('.json', '')
        # Remove _addons_N suffix
        parts = name.split('_addons_')
        if len(parts) > 1:
            return parts[0]
        # Fallback: remove _N pattern
        return '_'.join(name.split('_')[:-1]) if '_' in name else name
    
    def chunk_table(
        self,
        table_path: Path,
        corpus_root: Path,
        context_prefix_fn=None
    ) -> List[Chunk]:
        """
        Create chunk(s) from a table JSON file.
        
        Args:
            table_path: Path to table JSON
            corpus_root: Path to Dataset/export_final/
            context_prefix_fn: Optional function to build context prefix
            
        Returns:
            List with one Chunk (baseline: whole-table indexing)
        """
        with open(table_path, 'r', encoding='utf-8') as f:
            table_data = json.load(f)
        
        # Extract metadata
        source_file = table_data.get('source_file', table_path.stem)
        table_id = table_data.get('table_id', 1)
        table_type = table_data.get('table_type', 'vertical')
        line_range = table_data.get('line_range')
        parent_doc_stem = self.extract_parent_doc_stem(source_file)
        
        # Render to text
        rendered_text = self.render_table_to_text(table_data)
        
        # Build context prefix
        if context_prefix_fn:
            context_prefix = context_prefix_fn(parent_doc_stem, 'table')
        else:
            context_prefix = f"Văn bản: {parent_doc_stem} | Phần: table — "
        
        relative_path = str(table_path.relative_to(corpus_root))
        chunk_id = f"{parent_doc_stem}_table_{table_id}"
        
        chunk = Chunk(
            chunk_id=chunk_id,
            doc_stem=parent_doc_stem,
            section='table',
            source_path=relative_path,
            raw_text=rendered_text,
            context_prefix=context_prefix,
            text_for_embedding="",  # Built in __post_init__
            sub_chunk_idx=0,
            table_id=table_id,
            table_type=table_type,
            parent_doc_stem=parent_doc_stem,
            line_range=line_range,
            json_path=relative_path,
        )
        
        return [chunk]
    
    def chunk_table_per_row(
        self,
        table_path: Path,
        corpus_root: Path,
        context_prefix_fn=None
    ) -> List[Chunk]:
        """
        Create one chunk per table row (upgrade strategy for row-heavy queries).
        Note: Remember to dedupe by table_uid at query time.
        """
        with open(table_path, 'r', encoding='utf-8') as f:
            table_data = json.load(f)
        
        source_file = table_data.get('source_file', table_path.stem)
        table_id = table_data.get('table_id', 1)
        table_type = table_data.get('table_type', 'vertical')
        fields = table_data.get('fields', [])
        records = table_data.get('records', [])
        parent_doc_stem = self.extract_parent_doc_stem(source_file)
        
        if context_prefix_fn:
            context_prefix = context_prefix_fn(parent_doc_stem, 'table')
        else:
            context_prefix = f"Văn bản: {parent_doc_stem} | Phần: table — "
        
        relative_path = str(table_path.relative_to(corpus_root))
        chunks = []
        
        for row_idx, record in enumerate(records, start=1):
            # Build row-specific text
            row_parts = [f"{field}={record.get(field, '')}" for field in fields]
            row_text = f"Bảng ({table_type}) từ {source_file}, Hàng {row_idx}: " + ' | '.join(row_parts)
            
            chunk_id = f"{parent_doc_stem}_table_{table_id}_row_{row_idx}"
            
            chunk = Chunk(
                chunk_id=chunk_id,
                doc_stem=parent_doc_stem,
                section='table',
                source_path=relative_path,
                raw_text=row_text,
                context_prefix=context_prefix,
                text_for_embedding="",
                sub_chunk_idx=row_idx,
                table_id=table_id,
                table_type=table_type,
                parent_doc_stem=parent_doc_stem,
                json_path=relative_path,
            )
            chunks.append(chunk)
        
        return chunks
