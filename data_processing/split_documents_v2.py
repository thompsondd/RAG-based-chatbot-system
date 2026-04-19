#!/usr/bin/env python3
"""
Document Splitting Pipeline with Table Detection (V2)
Split Vietnamese legal documents into header, body, addons, and tables (JSON).
Includes comprehensive text normalization and multi-pattern table detection.
Supports multi-process parallel processing for faster batch processing.
"""

import re
import unicodedata
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging
from datetime import datetime
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
from table_formatter import TableDetectorV2, TableFormatterV2


def normalize_text(text: str) -> str:
    """
    Apply comprehensive text normalization pipeline for RAG/LLM readiness.
    
    Based on 2026 best practices:
    - Unicode NFKC normalization
    - Whitespace standardization
    - Remove zero-width and non-breaking spaces
    - Normalize spaced-out uppercase text (e.g., "T H Ô N G  T Ư" → "THÔNG TƯ")
    
    Args:
        text: Raw text content
        
    Returns:
        Normalized text ready for splitting and chunking
    """
    # Step 1: Unicode normalization (NFKC form)
    text = unicodedata.normalize('NFKC', text)
    
    # Step 2: Replace special whitespace characters
    text = re.sub(r'[\xa0\u200b\u200c\u200d\ufeff]', ' ', text)
    
    # Step 3: Collapse horizontal whitespace
    text = re.sub(r'[ \t]+', ' ', text)
    
    # Step 4: Normalize excessive vertical spacing
    text = re.sub(r'\n{3,}', '\n\n', text)
    
    # Step 5: Fix spaced-out Vietnamese uppercase text
    # Pattern: Single uppercase Vietnamese letters separated by spaces
    # Example: "T H Ô N G  T Ư" → "THÔNG TƯ"
    def unspace_vietnamese_uppercase(match):
        # Remove spaces between uppercase Vietnamese letters
        return match.group(0).replace(' ', '')
    
    # Match lines with spaced uppercase Vietnamese letters
    # Only apply to complete lines that are mostly spaced uppercase
    lines = text.split('\n')
    for i, line in enumerate(lines):
        stripped = line.strip()
        # Check if line has pattern of single letters separated by spaces
        if re.match(r'^([A-ZÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚÝĂĐĨŨƠƯẠẢẤẦẨẬẮẰẲẴẶÈÉÊËẸẺẼỀẾỄỆỈỊỌỎỐỒỔỖỘỚỜỞỠỢỤỦỨỪỬỮỰỲỴỶỸ]\s){3,}[A-ZÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚÝĂĐĨŨƠƯẠẢẤẦẨẬẮẰẲẴẶÈÉÊËẸẺẼỀẾỄỆỈỊỌỎỐỒỔỖỘỚỜỞỠỢỤỦỨỪỬỮỰỲỴỶỸ]', stripped):
            # Remove spaces between letters
            unspaced = re.sub(r'\s+', '', stripped)
            lines[i] = line.replace(stripped, unspaced)
    
    text = '\n'.join(lines)
    
    # Step 6: Strip per-line whitespace
    lines = text.split('\n')
    lines = [line.strip() for line in lines]
    text = '\n'.join(lines)
    
    # Step 7: Split concatenated metadata markers
    # Fix: "Name--- THÔNG TIN THÊM ---" → "Name\n--- THÔNG TIN THÊM ---"
    metadata_patterns = [
        (r'([^\n\s])(\-{3,}\s*THÔNG TIN THÊM\s*\-{3,})', r'\1\n\2'),
        (r'([^\n\s])(\-{3,}\s*MỤC LỤC\s*\-{3,})', r'\1\n\2'),
        (r'([^\n\s])(\-{3,}\s*VĂN BẢN LIÊN QUAN\s*\-{3,})', r'\1\n\2'),
    ]
    
    for pattern, replacement in metadata_patterns:
        text = re.sub(pattern, replacement, text)
    
    return text


def read_document(filepath: Path) -> Optional[str]:
    """Read document with UTF-8 encoding, handling BOM."""
    try:
        with open(filepath, 'r', encoding='utf-8-sig') as f:
            return f.read()
    except UnicodeDecodeError:
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                return f.read()
        except Exception as e:
            logging.error(f"Failed to read {filepath.name}: {e}")
            return None
    except Exception as e:
        logging.error(f"Failed to read {filepath.name}: {e}")
        return None


def is_table_start(lines: List[str], idx: int, window: int = 10) -> bool:
    """
    Detect if we're at the start of a table.
    Only detects STT-based vertical tables (already validated strictly).
    Horizontal table detection removed to prevent false positives on numbered lists.
    """
    if idx >= len(lines):
        return False
    
    # Check for STT marker (vertical table only)
    line = lines[idx].strip()
    if line.upper() == 'STT':
        if idx + 1 < len(lines):
            next_line = lines[idx + 1].strip()
            # STT followed by non-numeric line = field names
            if next_line and not re.match(r'^\d+$', next_line):
                return True
    
    return False


def find_section_boundaries(lines: List[str]) -> Dict[str, int]:
    """
    Identify boundaries between header, body, and addons sections.
    
    Args:
        lines: Document lines
        
    Returns:
        Dictionary with boundary indices
    """
    boundaries = {
        'header_end': 0,
        'body_end': -1,
        'has_addons': False
    }
    
    # Expanded decision/document type pattern
    # Match document type at start of line, optionally followed by delimiter or at end of line
    # NOTE: Longer patterns must come before shorter ones (e.g., "CHƯƠNG TRÌNH PHỐI HỢP" before "CHƯƠNG TRÌNH")
    decision_pattern = re.compile(
        r'^(QUYẾT ĐỊNH|THÔNG TƯ LIÊN BỘ|THÔNG TƯ LIÊN TỊCH|THÔNG TƯ|NGHỊ ĐỊNH LIÊN BỘ|NGHỊ ĐỊNH|PHÁP LỆNH|THÔNG BÁO|THÔNG TIN|HƯỚNG DẪN|BÁO CÁO|BỘ LUẬT|LUẬT|NGHỊ QUYẾT|KẾ HOẠCH|CHỈ THỊ|CÔNG VĂN|VĂN BẢN|CÔNG ĐIỆN|KẾT LUẬN|CHƯƠNG TRÌNH PHỐI HỢP|CHƯƠNG TRÌNH HÀNH ĐỘNG|CHƯƠNG TRÌNH|QUY CHẾ PHỐI HỢP|QUY CHẾ|TỜ TRÌNH|LỆNH|SẮC LỆNH|QUY ĐỊNH|ĐỀ ÁN|CÔNG ƯỚC|BẢN GHI NHỚ|HIỆP ĐỊNH|CÔNG BỐ)(\s|:|$)',
        re.IGNORECASE
    )
    
    # Metadata pattern
    metadata_pattern = re.compile(r'^---\s*.+---\s*$')
    metadata_concat_pattern = re.compile(r'---\s*.+---\s*$')
    
    # Form pattern
    form_pattern = re.compile(r'^(Mẫu số|MẪU SỐ)\s+\d+', re.IGNORECASE)
    
    # Find header end
    for i in range(len(lines)):
        line = lines[i].strip()
        if decision_pattern.match(line):
            boundaries['header_end'] = i
            logging.info(f"Found header end at line {i}: {line[:50]}")
            break
    
    # Find body end (where addons start)
    start_idx = boundaries['header_end'] + 1
    for i in range(start_idx, len(lines)):
        line = lines[i].strip()
        
        # Check for metadata markers
        if metadata_pattern.match(line):
            boundaries['body_end'] = i
            boundaries['has_addons'] = True
            logging.info(f"Detected metadata section at line {i}: {line[:50]}")
            break
        elif '---' in line and metadata_concat_pattern.search(line):
            boundaries['body_end'] = i
            boundaries['has_addons'] = True
            logging.info(f"Detected concatenated metadata at line {i}: {line[:50]}")
            break
        
        # Check for form templates
        if form_pattern.match(line):
            boundaries['body_end'] = i
            boundaries['has_addons'] = True
            logging.info(f"Detected form template section at line {i}: {line[:50]}")
            break
        
        # Check for table structures
        if is_table_start(lines, i):
            boundaries['body_end'] = i
            boundaries['has_addons'] = True
            logging.info(f"Detected table section at line {i}: {line[:50]}")
            break
    
    # If no addon markers found, body extends to end
    if boundaries['body_end'] == -1:
        boundaries['body_end'] = len(lines)
    
    return boundaries


def process_tables_in_section(lines: List[str], source_file: str, section_name: str, 
                              tables_dir: Path) -> Tuple[str, int, int]:
    """
    Detect and export tables to JSON, replacing with reference markers.
    
    Args:
        lines: Section lines
        source_file: Source filename
        section_name: Section name (header/body/addons)
        tables_dir: Directory for JSON table files
        
    Returns:
        Tuple of (processed_text, horizontal_count, vertical_count)
    """
    if not lines:
        return '', 0, 0
    
    # Detect tables
    detector = TableDetectorV2()
    formatter = TableFormatterV2(tables_dir)
    
    tables = detector.detect_tables(lines)
    
    if not tables:
        return '\n'.join(lines), 0, 0
    
    # Build output with table references
    output_lines = []
    last_idx = 0
    horizontal_count = 0
    vertical_count = 0
    
    for table_id, table in enumerate(tables, 1):
        # Add lines before table
        output_lines.extend(lines[last_idx:table.start_line])
        
        # Export table to JSON and get reference
        json_filename = f"{Path(source_file).stem}_{section_name}_table_{table_id}.json"
        ref_marker, json_path = formatter.export_table_to_json(
            lines, table, json_filename.replace('_table_', '_'), table_id
        )
        output_lines.append(f"\n{ref_marker}\n")
        
        # Count table types
        if table.table_type == 'horizontal':
            horizontal_count += 1
        else:
            vertical_count += 1
        
        last_idx = table.end_line + 1
    
    # Add remaining lines
    output_lines.extend(lines[last_idx:])
    
    return '\n'.join(output_lines), horizontal_count, vertical_count


def split_document(lines: List[str], boundaries: Dict[str, int]) -> Dict[str, List[str]]:
    """
    Split document into header, body, and addons sections.
    
    Args:
        lines: Document lines
        boundaries: Section boundary indices
        
    Returns:
        Dictionary with section lines (not joined text)
    """
    sections = {
        'header': [],
        'body': [],
        'addons': []
    }
    
    # Extract header
    sections['header'] = lines[:boundaries['header_end']]
    
    # Extract body
    sections['body'] = lines[boundaries['header_end']:boundaries['body_end']]
    
    # Extract addons
    if boundaries['has_addons']:
        sections['addons'] = lines[boundaries['body_end']:]
    
    return sections


def save_sections(filename: str, processed_sections: Dict[str, str], output_dir: Path):
    """
    Save document sections to organized folder structure.
    
    Args:
        filename: Original filename (without extension)
        processed_sections: Dictionary with processed section content (text)
        output_dir: Base output directory
    """
    # Create subdirectories (tables dir created by TableFormatterV2)
    for section_name in ['header', 'body', 'addons']:
        section_dir = output_dir / section_name
        section_dir.mkdir(parents=True, exist_ok=True)
        
        # Save section if it has content
        content = processed_sections.get(section_name, '')
        if content:
            output_file = section_dir / f"{filename}_{section_name}.txt"
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(content)


def process_single_document(filepath: Path, output_dir: Path, tables_dir: Path) -> Dict[str, any]:
    """
    Process a single document: normalize, split, detect tables, save.
    
    Args:
        filepath: Path to input document
        output_dir: Output directory for split sections
        tables_dir: Directory for JSON table files
        
    Returns:
        Processing statistics
    """
    stats = {
        'filename': filepath.name,
        'success': False,
        'has_addons': False,
        'header_lines': 0,
        'body_lines': 0,
        'addons_lines': 0,
        'total_tables': 0,
        'horizontal_tables': 0,
        'vertical_tables': 0,
        'warning': None
    }
    
    # Read document
    content = read_document(filepath)
    if content is None:
        stats['warning'] = 'Failed to read file'
        return stats
    
    # Normalize text
    normalized_content = normalize_text(content)
    
    # Split into lines
    lines = [line for line in normalized_content.split('\n') if line.strip()]
    
    if len(lines) < 5:
        stats['warning'] = f'Document too short ({len(lines)} lines)'
        return stats
    
    # Find section boundaries
    boundaries = find_section_boundaries(lines)
    
    # Split document into sections (lines)
    sections = split_document(lines, boundaries)
    
    # Process tables in each section
    processed_sections = {}
    total_h = 0
    total_v = 0
    
    for section_name, section_lines in sections.items():
        if section_lines:
            processed_text, h_count, v_count = process_tables_in_section(
                section_lines, filepath.stem, section_name, tables_dir
            )
            processed_sections[section_name] = processed_text
            total_h += h_count
            total_v += v_count
    
    # Save sections
    filename = filepath.stem
    save_sections(filename, processed_sections, output_dir)
    
    # Update stats
    stats['success'] = True
    stats['has_addons'] = boundaries['has_addons']
    stats['header_lines'] = len(processed_sections.get('header', '').split('\n')) if processed_sections.get('header') else 0
    stats['body_lines'] = len(processed_sections.get('body', '').split('\n')) if processed_sections.get('body') else 0
    stats['addons_lines'] = len(processed_sections.get('addons', '').split('\n')) if processed_sections.get('addons') else 0
    stats['horizontal_tables'] = total_h
    stats['vertical_tables'] = total_v
    stats['total_tables'] = total_h + total_v
    
    # Check for unusual sections
    if stats['header_lines'] > 100:
        stats['warning'] = f'Unusually long header ({stats["header_lines"]} lines)'
    elif stats['body_lines'] < 5:
        stats['warning'] = f'Very short body ({stats["body_lines"]} lines)'
    
    return stats


def process_batch(input_dir: Path, output_dir: Path, num_workers: int = None) -> Dict[str, any]:
    """
    Process all .txt files in input directory with multi-process parallelization.
    
    Args:
        input_dir: Directory containing input documents
        output_dir: Directory for output sections (header, body, addons, tables)
        num_workers: Number of parallel workers (default: CPU count - 1)
        
    Returns:
        Overall processing statistics
    """
    # Determine number of workers
    if num_workers is None:
        num_workers = max(1, mp.cpu_count() - 1)
    
    # Create tables directory
    tables_dir = output_dir / 'tables'
    tables_dir.mkdir(parents=True, exist_ok=True)
    
    # Get all .txt files
    txt_files = sorted(input_dir.glob('*.txt'))
    total_files = len(txt_files)
    
    if total_files == 0:
        logging.error(f"No .txt files found in {input_dir}")
        return {}
    
    print(f"\nProcessing {total_files} documents from {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Tables directory: {tables_dir}")
    print(f"Using {num_workers} parallel workers\n")
    
    # Initialize statistics
    stats = {
        'total_files': total_files,
        'successful': 0,
        'failed': 0,
        'with_addons': 0,
        'with_tables': 0,
        'total_tables': 0,
        'horizontal_tables': 0,
        'vertical_tables': 0,
        'warnings': []
    }
    
    results = []
    start_time = datetime.now()
    
    # Process files in parallel with progress bar
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        # Submit all tasks
        future_to_file = {
            executor.submit(process_single_document, filepath, output_dir, tables_dir): filepath 
            for filepath in txt_files
        }
        
        # Process completed tasks with progress bar
        with tqdm(total=total_files, desc="Processing documents", unit="file", ncols=100, colour='green') as pbar:
            for future in as_completed(future_to_file):
                filepath = future_to_file[future]
                try:
                    result = future.result()
                    results.append(result)
                    
                    # Aggregate statistics
                    if result['success']:
                        stats['successful'] += 1
                        if result['has_addons']:
                            stats['with_addons'] += 1
                        if result['total_tables'] > 0:
                            stats['with_tables'] += 1
                            stats['total_tables'] += result['total_tables']
                            stats['horizontal_tables'] += result['horizontal_tables']
                            stats['vertical_tables'] += result['vertical_tables']
                    else:
                        stats['failed'] += 1
                    
                    if result.get('warning'):
                        stats['warnings'].append(f"{result['filename']}: {result['warning']}")
                    
                    pbar.update(1)
                except Exception as e:
                    logging.error(f"Failed to process {filepath.name}: {e}")
                    stats['failed'] += 1
                    pbar.update(1)
    
    elapsed = (datetime.now() - start_time).total_seconds()
    print(f"\nProcessing complete in {elapsed:.1f}s ({stats['successful']/elapsed:.1f} docs/sec)")
    
    return stats, results


def generate_report(stats: Dict, results: List[Dict], output_file: Path):
    """Generate comprehensive processing report."""
    
    report_lines = [
        "="*80,
        "DOCUMENT SPLITTING & TABLE DETECTION REPORT",
        "="*80,
        "",
        "OVERALL STATISTICS:",
        f"  Total files processed: {stats['total_files']:,}",
        f"  Successful: {stats['successful']:,}",
        f"  Failed: {stats['failed']:,}",
        "",
        "SECTION STATISTICS:",
        f"  Files with addons: {stats['with_addons']:,} ({stats['with_addons']/stats['total_files']*100:.1f}%)",
        f"  Files without addons: {stats['total_files'] - stats['with_addons']:,}",
        "",
        "TABLE STATISTICS:",
        f"  Files with tables: {stats['with_tables']:,} ({stats['with_tables']/stats['total_files']*100:.1f}%)",
        f"  Total tables detected: {stats['total_tables']:,}",
        f"  Horizontal tables: {stats['horizontal_tables']:,}",
        f"  Vertical tables: {stats['vertical_tables']:,}",
        "",
        "TOP FILES BY TABLE COUNT:",
        ""
    ]
    
    # Find files with most tables
    files_with_tables = [r for r in results if r.get('total_tables', 0) > 0]
    top_files = sorted(files_with_tables, key=lambda x: x['total_tables'], reverse=True)[:20]
    
    for i, file_result in enumerate(top_files, 1):
        h = file_result.get('horizontal_tables', 0)
        v = file_result.get('vertical_tables', 0)
        report_lines.append(f"  {i:2d}. {file_result['filename']:50s} "
                          f"{file_result['total_tables']:3d} tables (H:{h}, V:{v})")
    
    # Add warnings section
    if stats['warnings']:
        report_lines.extend([
            "",
            "WARNINGS:",
            ""
        ])
        for warning in stats['warnings'][:50]:  # First 50 warnings
            report_lines.append(f"  - {warning}")
        
        if len(stats['warnings']) > 50:
            report_lines.append(f"  ... and {len(stats['warnings']) - 50} more warnings")
    
    report_lines.append("")
    report_lines.append("="*80)
    
    report_text = "\n".join(report_lines)
    
    # Write report
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    # Also print to console
    print(report_text)


def main():
    """Main execution."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Split documents with table detection and JSON export (with parallel processing)'
    )
    parser.add_argument('input_dir', help='Directory containing input .txt files')
    parser.add_argument('output_dir', help='Output directory (will create header/body/addons/tables subdirs)')
    parser.add_argument('--workers', type=int, default=None, 
                       help='Number of parallel workers (default: CPU count - 1)')
    
    args = parser.parse_args()
    
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    
    if not input_dir.exists():
        print(f"Error: Input directory not found: {input_dir}")
        return 1
    
    # Create output subdirectories
    for subdir in ['header', 'body', 'addons', 'tables']:
        (output_dir / subdir).mkdir(parents=True, exist_ok=True)
    
    # Configure logging
    log_file = output_dir / 'processing.log'
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    
    # Process documents with parallel processing
    stats, results = process_batch(input_dir, output_dir, num_workers=args.workers)
    
    # Generate report
    report_file = output_dir / 'processing_report.txt'
    generate_report(stats, results, report_file)
    
    print(f"\n✅ Processing complete!")
    print(f"   Log file: {log_file}")
    print(f"   Report: {report_file}")
    
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
