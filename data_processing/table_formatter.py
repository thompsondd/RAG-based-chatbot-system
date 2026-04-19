"""
Table Detection and Formatting Library (V2)
Automatically detects and reformats table structures in Vietnamese legal documents.
Supports both horizontal (cell-based) and vertical (record-based) table patterns.
Exports all tables to JSON files with reference markers.
"""

import re
import json
from typing import List, Tuple, Dict, Optional, Union
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TableRegion:
    """Represents a detected horizontal table region"""
    start_line: int
    end_line: int
    num_columns: int
    header_rows: int
    confidence: float  # 0.0 to 1.0
    table_type: str = 'horizontal'


@dataclass
class VerticalTableRegion:
    """Represents a detected vertical/record-based table region"""
    start_line: int
    end_line: int
    field_names: List[str]
    records: List[List[str]]
    confidence: float
    table_type: str = 'vertical'
    
    @property
    def num_fields(self) -> int:
        return len(self.field_names)
    
    @property
    def num_records(self) -> int:
        return len(self.records)


class TableDetector:
    """Detects table structures in text"""
    
    def __init__(self, min_rows: int = 4, max_cell_length: int = 50):
        self.min_rows = min_rows
        self.max_cell_length = max_cell_length
    
    def detect_tables(self, lines: List[str]) -> List[TableRegion]:
        """
        Detect all table regions in the document.
        
        Args:
            lines: List of document lines
            
        Returns:
            List of detected table regions
        """
        tables = []
        i = 0
        
        while i < len(lines):
            table = self._detect_table_at(lines, i)
            if table:
                tables.append(table)
                i = table.end_line + 1
            else:
                i += 1
        
        return tables
    
    def _is_list_pattern(self, short_lines: List[Tuple[int, str]]) -> bool:
        """
        Check if the lines are actually a list (bullet points, numbered items)
        rather than a table.
        """
        list_markers = re.compile(r'^[\*\-\+\•\◦\▪\▫\–\—]\s')
        numbered_markers = re.compile(r'^\d+[\.\)]\s')
        
        marker_count = 0
        for _, line in short_lines:
            if list_markers.match(line) or numbered_markers.match(line):
                marker_count += 1
        
        # If more than 40% of lines have list markers, it's probably a list
        return marker_count / len(short_lines) > 0.4
    
    def _is_document_header(self, short_lines: List[Tuple[int, str]]) -> bool:
        """Detect Vietnamese government document headers"""
        header_patterns = [
            r'BỘ .+',
            r'TỈNH .+',
            r'THÀNH PHỐ .+',
            r'UỶ BAN NHÂN DÂN',
            r'CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM',
            r'Độc lập - Tự do - Hạnh phúc',
            r'Số:\s*\d+',
            r'.+, ngày \d+ tháng \d+ năm \d+',
            r'QUYẾT ĐỊNH|THÔNG TƯ|NGHỊ ĐỊNH',
            r'\*{5,}',  # Decorative stars
            r'-{5,}',   # Decorative dashes
        ]
        combined = '|'.join(header_patterns)
        pattern = re.compile(combined, re.IGNORECASE)
        
        matches = sum(1 for _, line in short_lines if pattern.search(line))
        return matches / len(short_lines) > 0.3  # 30% match = header
    
    def _is_signature_block(self, short_lines: List[Tuple[int, str]]) -> bool:
        """Detect signature/authorization blocks"""
        sig_terms = ['TM/', 'KT/', 'CHỦ TỊCH', 'PHÓ CHỦ TỊCH', 'BỘ TRƯỞNG', 
                     'GIÁM ĐỐC', 'THAY MẶT', 'KIÊM TRÁCH']
        matches = sum(1 for _, line in short_lines 
                     if any(term in line.upper() for term in sig_terms))
        return matches >= 2  # At least 2 signature terms
    
    def _is_form_template(self, short_lines: List[Tuple[int, str]]) -> bool:
        """Detect form templates with blanks"""
        blank_pattern = re.compile(r'\.{2,}|_{3,}|…+')
        blank_count = sum(1 for _, line in short_lines if blank_pattern.search(line))
        return blank_count / len(short_lines) > 0.3  # 30% has blanks
    
    def _is_formula(self, short_lines: List[Tuple[int, str]]) -> bool:
        """Detect mathematical formulas/equations"""
        formula_symbols = ['=', '+', '-', '×', '÷', 'x', ':', '/']
        has_equals = any('=' in line for _, line in short_lines)
        has_symbols = sum(1 for _, line in short_lines 
                         if any(sym in line for sym in formula_symbols))
        return has_equals and len(short_lines) <= 3  # Short formula
    
    def _has_data_pattern(self, short_lines: List[Tuple[int, str]], num_columns: int) -> bool:
        """Check if lines contain actual tabular data (not just labels)"""
        num_rows = len(short_lines) // num_columns
        
        # Must have at least 4 rows (1 header + 3 data rows minimum)
        if num_rows < 4:
            return False
        
        # Analyze rows for data patterns
        rows = [short_lines[i:i+num_columns] for i in range(0, len(short_lines), num_columns)]
        
        # Check for numeric data in at least 25% of cells (excluding header)
        data_rows = rows[1:]  # Skip header
        numeric_count = 0
        total_cells = 0
        
        for row in data_rows:
            for _, cell in row:
                total_cells += 1
                # Check if cell contains numbers or typical data values
                if re.search(r'\d', cell):  # Contains digits
                    numeric_count += 1
        
        numeric_ratio = numeric_count / total_cells if total_cells > 0 else 0
        
        # Either high numeric content OR clear repeated structure
        if numeric_ratio < 0.25:  # Less than 25% numeric = probably not data
            # Check for repeated structure (same patterns in columns)
            return self._has_repeated_structure(rows)
        
        return True
    
    def _has_repeated_structure(self, rows: List[List[Tuple[int, str]]]) -> bool:
        """Check if table has repeated structural patterns (real data table indicator)"""
        if len(rows) < 4:
            return False
        
        # Check each column for consistent patterns
        num_cols = len(rows[0]) if rows else 0
        if num_cols == 0:
            return False
        
        for col_idx in range(num_cols):
            col_values = []
            # Safely extract column values with bounds checking
            for row_idx in range(1, len(rows)):
                if col_idx < len(rows[row_idx]):
                    col_values.append(rows[row_idx][col_idx][1])
            
            if len(col_values) < 3:  # Need at least 3 values to check consistency
                continue
            
            # Check for pattern consistency (similar length, similar format)
            lengths = [len(v) for v in col_values]
            avg_length = sum(lengths) / len(lengths)
            consistent_length = sum(1 for l in lengths if abs(l - avg_length) < avg_length * 0.5)
            
            if consistent_length / len(col_values) > 0.7:  # 70% consistency
                return True
        
        return False
    
    def _detect_table_at(self, lines: List[str], start_idx: int) -> Optional[TableRegion]:
        """
        Try to detect a table starting at the given index.
        
        Strategy:
        1. Look for a sequence of short lines (potential table cells)
        2. Identify repeating patterns (same number of cells per row)
        3. Calculate confidence based on consistency
        4. Filter out bullet point lists and structured text
        """
        # Skip empty lines
        while start_idx < len(lines) and not lines[start_idx].strip():
            start_idx += 1
        
        if start_idx >= len(lines):
            return None
        
        # Collect consecutive short lines
        short_lines = []
        idx = start_idx
        
        while idx < len(lines):
            line = lines[idx].strip()
            
            # Stop at empty line or long line
            if not line:
                if len(short_lines) > 0:
                    break
                idx += 1
                continue
            
            if len(line) > 100:  # Long line indicates end of table
                break
            
            # Check if line is a short cell (< max_cell_length chars)
            if len(line) < self.max_cell_length:
                short_lines.append((idx, line))
                idx += 1
            else:
                # Could be a long header, check next few lines
                if len(short_lines) == 0:
                    # Might be table title/header
                    short_lines.append((idx, line))
                    idx += 1
                else:
                    break
        
        if len(short_lines) < self.min_rows:
            return None
        
        # STRICT FILTERING - Apply all layers (Layer 1: Exclude known non-table patterns)
        if self._is_list_pattern(short_lines):
            return None
        if self._is_document_header(short_lines):
            return None
        if self._is_signature_block(short_lines):
            return None
        if self._is_form_template(short_lines):
            return None
        if self._is_formula(short_lines):
            return None
        
        # Try to determine number of columns by analyzing patterns
        num_columns = self._infer_column_count(short_lines)
        
        if num_columns < 2:
            return None
        
        # Calculate how many complete rows we have
        num_cells = len(short_lines)
        num_rows = num_cells // num_columns
        
        # Layer 2: Must have real data pattern
        if not self._has_data_pattern(short_lines, num_columns):
            return None
        
        # Require at least 4 rows for data tables (1 header + 3 data rows)
        if num_rows < 4:
            return None
        
        # Calculate confidence with stricter threshold
        remainder = num_cells % num_columns
        confidence = 1.0 - (remainder / num_columns)
        
        # STRICT: Minimum 0.8 confidence
        if confidence < 0.8:
            return None
        
        # Adjust end_line to include only complete rows
        actual_cells = num_rows * num_columns
        end_idx = short_lines[actual_cells - 1][0]
        
        return TableRegion(
            start_line=start_idx,
            end_line=end_idx,
            num_columns=num_columns,
            header_rows=1,
            confidence=confidence
        )
    
    def _infer_column_count(self, short_lines: List[Tuple[int, str]]) -> int:
        """
        Infer the number of columns by analyzing cell patterns.
        
        Strategy:
        1. Look for numeric patterns (often indicates data columns)
        2. Look for repeating patterns (e.g., every Nth line is a number)
        3. Check for column header indicators
        """
        if len(short_lines) < 4:
            return 0
        
        # Try different column counts (2-6 is common)
        best_cols = 0
        best_score = 0.0
        
        for num_cols in range(2, 7):
            score = self._score_column_hypothesis(short_lines, num_cols)
            if score > best_score:
                best_score = score
                best_cols = num_cols
        
        return best_cols if best_score > 0.5 else 0
    
    def _score_column_hypothesis(self, short_lines: List[Tuple[int, str]], num_cols: int) -> float:
        """
        Score how well the data fits a given column count.
        
        Returns a score between 0.0 and 1.0
        """
        if len(short_lines) % num_cols != 0:
            # Penalty for uneven division
            penalty = 1.0 - (len(short_lines) % num_cols) / num_cols
        else:
            penalty = 1.0
        
        # Check for consistent patterns in each column
        num_rows = len(short_lines) // num_cols
        column_scores = []
        
        for col in range(num_cols):
            col_cells = [short_lines[row * num_cols + col][1] 
                        for row in range(num_rows)]
            
            # Score based on column consistency
            # Numbers in same column? Text patterns?
            numeric_count = sum(1 for cell in col_cells if self._is_numeric(cell))
            
            if numeric_count > num_rows * 0.6:  # Mostly numbers
                column_scores.append(0.9)
            elif numeric_count == 0:  # No numbers (text column)
                column_scores.append(0.7)
            else:  # Mixed
                column_scores.append(0.5)
        
        avg_col_score = sum(column_scores) / len(column_scores)
        
        return penalty * avg_col_score
    
    def _is_numeric(self, text: str) -> bool:
        """Check if text is numeric (including formatted numbers)"""
        # Remove common number formatting
        cleaned = text.replace('.', '').replace(',', '.').replace(' ', '')
        try:
            float(cleaned)
            return True
        except ValueError:
            return False


class TableDetectorV2:
    """
    Enhanced table detector with vertical (STT-based) table pattern detection.
    Horizontal detection disabled due to excessive false positives.
    """
    
    def __init__(self, min_rows: int = 2, max_cell_length: int = 50):
        self.min_rows = min_rows
        self.max_cell_length = max_cell_length
        # Horizontal detector disabled - too many false positives
        # self.horizontal_detector = TableDetector(min_rows, max_cell_length)
    
    def detect_tables(self, lines: List[str]) -> List[Union[TableRegion, VerticalTableRegion]]:
        """
        Detect all table regions - ONLY vertical tables (STT-based).
        
        Args:
            lines: List of document lines
            
        Returns:
            List of detected vertical table regions
        """
        all_tables = []
        
        # ONLY detect vertical tables (STT-based pattern)
        vertical_tables = self._detect_vertical_tables(lines)
        all_tables.extend(vertical_tables)
        
        # DISABLED: Horizontal table detection produces too many false positives
        # (signature blocks, document headers, forms, structured paragraphs)
        # horizontal_tables = self._detect_horizontal_tables_avoiding_vertical(lines, vertical_tables)
        # all_tables.extend(horizontal_tables)
        
        # Sort by start line
        return sorted(all_tables, key=lambda t: t.start_line)
    
    def _detect_vertical_tables(self, lines: List[str]) -> List[VerticalTableRegion]:
        """
        Detect vertical/record-style tables marked by STT.
        """
        vertical_tables = []
        i = 0
        
        while i < len(lines):
            table = self._detect_vertical_table_at(lines, i)
            if table:
                vertical_tables.append(table)
                i = table.end_line + 1
            else:
                i += 1
        
        return vertical_tables
    
    def _detect_vertical_table_at(self, lines: List[str], start_idx: int) -> Optional[VerticalTableRegion]:
        """
        Try to detect a vertical table starting at the given index.
        
        Pattern:
        STT            <- Field name 1
        Field 2        <- Field name 2
        ...
        1              <- Record 1, value 1
        Value 2        <- Record 1, value 2
        ...
        2              <- Record 2, value 1
        """
        # Find STT marker
        stt_idx = self._find_stt_marker(lines, start_idx)
        if stt_idx == -1:
            return None
        
        # Extract field names
        field_names, first_record_idx = self._extract_field_names(lines, stt_idx)
        if len(field_names) < 3:  # Need at least 3 fields
            return None
        
        # Extract records
        records = self._extract_records(lines, first_record_idx, len(field_names))
        if len(records) < 3:  # Need at least 3 records (increased from 2)
            return None
        
        # STRICT VALIDATION: Check STT values
        stt_values = []
        for record in records:
            if record and record[0].isdigit():
                stt_values.append(int(record[0]))
            else:
                return None  # All records must have numeric STT
        
        # Must start from 1
        if stt_values[0] != 1:
            return None
        
        # Must be sequential (allow max 2 gaps)
        expected = list(range(1, len(stt_values) + 1))
        gaps = sum(1 for i, (exp, act) in enumerate(zip(expected, stt_values)) if exp != act)
        if gaps > 2:  # Too many gaps, not a proper table
            return None
        
        # Check for template markers
        template_markers = ['xxx', 'XXX', '...', '___', 'Mẫu số', 'Biểu mẫu']
        for record in records:
            for value in record:
                if any(marker in value for marker in template_markers):
                    return None  # Contains template content, not real data
        
        # Calculate confidence
        confidence = self._score_vertical_table(field_names, records)
        if confidence < 0.7:  # Higher confidence threshold (increased from 0.5)
            return None
        
        # Find actual end line
        last_record_start = None
        for i in range(len(lines) - 1, first_record_idx - 1, -1):
            if lines[i].strip() and re.match(r'^\d+$', lines[i].strip()):
                last_record_start = i
                break
        
        if last_record_start:
            end_line = min(last_record_start + len(field_names), len(lines) - 1)
        else:
            end_line = first_record_idx + len(records) * len(field_names)
        
        return VerticalTableRegion(
            start_line=stt_idx,
            end_line=end_line,
            field_names=field_names,
            records=records,
            confidence=confidence
        )
    
    def _find_stt_marker(self, lines: List[str], start_idx: int) -> int:
        """Find STT marker line"""
        for i in range(start_idx, len(lines)):
            line = lines[i].strip()
            if line.upper() == 'STT':
                # Verify it's followed by field names (not immediately by numbers)
                if i + 1 < len(lines):
                    next_line = lines[i + 1].strip()
                    # If next line is not just a number, likely a field name
                    if next_line and not re.match(r'^\d+$', next_line):
                        return i
        return -1
    
    def _extract_field_names(self, lines: List[str], stt_idx: int) -> Tuple[List[str], int]:
        """Extract field names starting from STT marker"""
        field_names = ['STT']
        idx = stt_idx + 1
        
        while idx < len(lines):
            line = lines[idx].strip()
            
            # Stop at first numeric marker (start of data)
            if re.match(r'^\d+$', line):
                return field_names, idx
            
            # Add non-empty lines as field names
            if line:
                field_names.append(line)
            
            idx += 1
        
        return field_names, idx
    
    def _extract_records(self, lines: List[str], first_record_idx: int, num_fields: int) -> List[List[str]]:
        """Extract all records from vertical table"""
        records = []
        record_markers = []
        
        # Find all numeric record markers
        search_limit = min(first_record_idx + num_fields * 100, len(lines))  # Reasonable limit
        for i in range(first_record_idx, search_limit):
            line = lines[i].strip()
            if re.match(r'^\d+$', line):
                record_markers.append(i)
        
        if not record_markers:
            return []
        
        # Extract fields for each record
        for i in range(len(record_markers)):
            start = record_markers[i]
            end = record_markers[i + 1] if i + 1 < len(record_markers) else len(lines)
            
            # Get num_fields lines starting from marker
            record_lines = []
            for j in range(start, min(start + num_fields, end)):
                if j < len(lines):
                    record_lines.append(lines[j].strip())
            
            # Only accept complete records
            if len(record_lines) == num_fields:
                records.append(record_lines)
            elif len(record_lines) > num_fields * 0.8:  # Allow slightly incomplete last record
                # Pad with empty strings
                while len(record_lines) < num_fields:
                    record_lines.append('')
                records.append(record_lines)
        
        return records
    
    def _score_vertical_table(self, field_names: List[str], records: List[List[str]]) -> float:
        """Calculate confidence score for vertical table detection"""
        score = 0.0
        
        # Consistent record length (40% weight)
        lengths = [len(r) for r in records]
        if len(set(lengths)) == 1:  # All same length
            score += 0.4
        elif len(set(lengths)) <= 2:  # At most 2 different lengths
            score += 0.2
        
        # Numeric progression (30% weight)
        try:
            expected = list(range(1, len(records) + 1))
            actual = [int(r[0]) for r in records if r[0].isdigit()]
            if actual == expected:
                score += 0.3
            elif len(actual) >= len(expected) * 0.8:  # Most records have sequential numbers
                score += 0.15
        except:
            pass
        
        # Field name quality (30% weight)
        admin_terms = ['STT', 'Tên', 'Số', 'Ngày', 'Địa điểm', 'Thời hạn', 'Cơ quan', 'Mức']
        matches = sum(1 for fn in field_names if any(term in fn for term in admin_terms))
        score += 0.3 * (matches / max(len(field_names), 1))
        
        return min(score, 1.0)
    
    def _detect_horizontal_tables_avoiding_vertical(self, lines: List[str], 
                                                    vertical_tables: List[VerticalTableRegion]) -> List[TableRegion]:
        """Detect horizontal tables in regions not occupied by vertical tables"""
        horizontal_tables = []
        
        # Create mask of lines occupied by vertical tables
        occupied = set()
        for vtable in vertical_tables:
            for i in range(vtable.start_line, vtable.end_line + 1):
                occupied.add(i)
        
        # Detect horizontal tables in unoccupied regions
        i = 0
        while i < len(lines):
            if i in occupied:
                i += 1
                continue
            
            table = self.horizontal_detector._detect_table_at(lines, i)
            if table:
                # Check if it overlaps with vertical tables
                overlaps = any(i in occupied for i in range(table.start_line, table.end_line + 1))
                if not overlaps:
                    horizontal_tables.append(table)
                    i = table.end_line + 1
                else:
                    i += 1
            else:
                i += 1
        
        return horizontal_tables


class TableFormatterV2:
    """
    Enhanced table formatter with JSON export support.
    Exports all tables to separate JSON files with reference markers.
    """
    
    def __init__(self, tables_dir: Path):
        """
        Initialize formatter with tables directory.
        
        Args:
            tables_dir: Directory to store JSON table files
        """
        self.tables_dir = Path(tables_dir)
        self.tables_dir.mkdir(exist_ok=True, parents=True)
    
    def export_table_to_json(self, lines: List[str], table_region: Union[TableRegion, VerticalTableRegion],
                            source_file: str, table_id: int) -> Tuple[str, Path]:
        """
        Export table to JSON file and return reference marker.
        
        Args:
            lines: Document lines
            table_region: Detected table region
            source_file: Source filename
            table_id: Table number in document
            
        Returns:
            Tuple of (reference_marker, json_path)
        """
        # Generate JSON filename
        base_name = Path(source_file).stem
        json_filename = f"{base_name}_table_{table_id}.json"
        json_path = self.tables_dir / json_filename
        
        # Convert table to JSON
        table_data = self._to_json(lines, table_region, source_file, table_id)
        
        # Save JSON file
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(table_data, f, ensure_ascii=False, indent=2)
        
        # Return reference marker
        ref_marker = f"[TABLE_REF: tables/{json_filename}]"
        return ref_marker, json_path
    
    def _to_json(self, lines: List[str], table_region: Union[TableRegion, VerticalTableRegion],
                 source_file: str, table_id: int) -> dict:
        """Convert table region to JSON structure"""
        
        if isinstance(table_region, VerticalTableRegion):
            # Vertical table JSON
            return {
                "source_file": source_file,
                "table_id": table_id,
                "table_type": "vertical",
                "line_range": [table_region.start_line, table_region.end_line],
                "num_fields": table_region.num_fields,
                "num_records": table_region.num_records,
                "confidence": round(table_region.confidence, 3),
                "fields": table_region.field_names,
                "records": [
                    dict(zip(table_region.field_names, record))
                    for record in table_region.records
                ]
            }
        else:
            # Horizontal table JSON
            columns, rows = self._extract_horizontal_data(lines, table_region)
            return {
                "source_file": source_file,
                "table_id": table_id,
                "table_type": "horizontal",
                "line_range": [table_region.start_line, table_region.end_line],
                "num_columns": table_region.num_columns,
                "num_rows": len(rows),
                "confidence": round(table_region.confidence, 3),
                "columns": columns,
                "data": rows
            }
    
    def _extract_horizontal_data(self, lines: List[str], table: TableRegion) -> Tuple[List[str], List[Dict]]:
        """Extract columns and rows from horizontal table"""
        # Extract table cells
        cells = []
        for i in range(table.start_line, table.end_line + 1):
            line = lines[i].strip()
            if line:
                cells.append(line)
        
        # Organize into rows
        rows = []
        num_cols = table.num_columns
        for i in range(0, len(cells), num_cols):
            row = cells[i:i + num_cols]
            if len(row) == num_cols:
                rows.append(row)
        
        if not rows:
            return [], []
        
        # First row is header
        columns = rows[0]
        data_rows = rows[1:]
        
        # Convert to list of dicts
        data = [dict(zip(columns, row)) for row in data_rows]
        
        return columns, data


class TableFormatter:
    """Formats detected tables into readable structures"""
    
    def format_table(self, lines: List[str], table: TableRegion, 
                     format: str = 'markdown') -> str:
        """
        Format a table region.
        
        Args:
            lines: Document lines
            table: Detected table region
            format: Output format ('markdown', 'csv', 'text')
            
        Returns:
            Formatted table string
        """
        # Extract table cells
        cells = []
        for i in range(table.start_line, table.end_line + 1):
            line = lines[i].strip()
            if line:
                cells.append(line)
        
        # Organize into rows
        rows = []
        num_cols = table.num_columns
        for i in range(0, len(cells), num_cols):
            row = cells[i:i + num_cols]
            if len(row) == num_cols:  # Only include complete rows
                rows.append(row)
        
        if format == 'markdown':
            return self._format_markdown(rows, table.header_rows)
        elif format == 'csv':
            return self._format_csv(rows)
        elif format == 'text':
            return self._format_text(rows)
        else:
            return self._format_markdown(rows, table.header_rows)
    
    def _format_markdown(self, rows: List[List[str]], header_rows: int = 1) -> str:
        """Format as markdown table"""
        if not rows:
            return ""
        
        lines = []
        
        # Calculate column widths
        num_cols = len(rows[0])
        col_widths = [0] * num_cols
        for row in rows:
            for i, cell in enumerate(row):
                col_widths[i] = max(col_widths[i], len(cell))
        
        # Format rows
        for idx, row in enumerate(rows):
            # Pad cells
            padded = [cell.ljust(col_widths[i]) for i, cell in enumerate(row)]
            lines.append("| " + " | ".join(padded) + " |")
            
            # Add separator after header
            if idx == header_rows - 1:
                sep = ["-" * col_widths[i] for i in range(num_cols)]
                lines.append("| " + " | ".join(sep) + " |")
        
        return "\n".join(lines)
    
    def _format_csv(self, rows: List[List[str]]) -> str:
        """Format as CSV"""
        lines = []
        for row in rows:
            # Escape cells with commas or quotes
            escaped = []
            for cell in row:
                if ',' in cell or '"' in cell:
                    cell_escaped = cell.replace('"', '""')
                    escaped.append(f'"{cell_escaped}"')
                else:
                    escaped.append(cell)
            lines.append(",".join(escaped))
        return "\n".join(lines)
    
    def _format_text(self, rows: List[List[str]]) -> str:
        """Format as aligned text"""
        if not rows:
            return ""
        
        # Calculate column widths
        num_cols = len(rows[0])
        col_widths = [0] * num_cols
        for row in rows:
            for i, cell in enumerate(row):
                col_widths[i] = max(col_widths[i], len(cell))
        
        lines = []
        for row in rows:
            padded = [cell.ljust(col_widths[i]) for i, cell in enumerate(row)]
            lines.append("  ".join(padded))
        
        return "\n".join(lines)


def process_document_v2(lines: List[str], source_file: str, tables_dir: Path) -> Tuple[str, List[Dict]]:
    """
    Process a document to detect tables and export to JSON.
    
    Args:
        lines: Document lines
        source_file: Source filename
        tables_dir: Directory to store JSON files
        
    Returns:
        Tuple of (text with references, table metadata)
    """
    detector = TableDetectorV2()
    formatter = TableFormatterV2(tables_dir)
    
    tables = detector.detect_tables(lines)
    
    if not tables:
        return "\n".join(lines), []
    
    # Build output with table references
    output_lines = []
    last_idx = 0
    table_metadata = []
    
    for table_id, table in enumerate(tables, 1):
        # Add lines before table
        output_lines.extend(lines[last_idx:table.start_line])
        
        # Export table to JSON and get reference
        ref_marker, json_path = formatter.export_table_to_json(lines, table, source_file, table_id)
        output_lines.append(f"\n{ref_marker}\n")
        
        # Store metadata
        table_metadata.append({
            'table_id': table_id,
            'table_type': table.table_type,
            'start_line': table.start_line,
            'end_line': table.end_line,
            'json_file': str(json_path.name),
            'confidence': table.confidence
        })
        
        last_idx = table.end_line + 1
    
    # Add remaining lines
    output_lines.extend(lines[last_idx:])
    
    return "\n".join(output_lines), table_metadata


# Keep original function for backward compatibility
def process_document(lines: List[str], format: str = 'markdown') -> Tuple[str, List[Dict]]:
    """
    Process a document to detect and format tables.
    
    Args:
        lines: Document lines
        format: Output format for tables
        
    Returns:
        Tuple of (formatted text, table metadata)
    """
    detector = TableDetector()
    formatter = TableFormatter()
    
    tables = detector.detect_tables(lines)
    
    if not tables:
        return "\n".join(lines), []
    
    # Build output with formatted tables
    output_lines = []
    last_idx = 0
    table_metadata = []
    
    for table in tables:
        # Add lines before table
        output_lines.extend(lines[last_idx:table.start_line])
        
        # Add formatted table
        formatted_table = formatter.format_table(lines, table, format)
        output_lines.append(f"\n{formatted_table}\n")
        
        # Store metadata
        table_metadata.append({
            'start_line': table.start_line,
            'end_line': table.end_line,
            'num_columns': table.num_columns,
            'confidence': table.confidence
        })
        
        last_idx = table.end_line + 1
    
    # Add remaining lines
    output_lines.extend(lines[last_idx:])
    
    return "\n".join(output_lines), table_metadata


if __name__ == "__main__":
    # Test with sample data
    sample_lines = [
        "Ví dụ 1: Các mức phụ cấp:",
        "Mức",
        "Hệ số",
        "Mức phụ cấp",
        "1",
        "0,1",
        "21.000 đồng",
        "2",
        "0,2",
        "42.000 đồng",
        "3",
        "0,3",
        "63.000 đồng",
        "Kết thúc bảng."
    ]
    
    formatted, metadata = process_document(sample_lines, format='markdown')
    print("Formatted output:")
    print(formatted)
    print("\nMetadata:")
    for m in metadata:
        print(f"  Table at lines {m['start_line']}-{m['end_line']}: "
              f"{m['num_columns']} columns, confidence={m['confidence']:.2f}")
