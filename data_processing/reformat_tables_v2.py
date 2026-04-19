"""
Reformat Tables in Addon Files (V2)
Automatically detects and exports tables to JSON with reference markers.
"""

import logging
from pathlib import Path
from typing import List, Dict, Tuple
from table_formatter import process_document_v2

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)


def reformat_addon_file_v2(filepath: Path, output_dir: Path, tables_dir: Path) -> dict:
    """
    Reformat tables in a single addon file using V2 system with JSON export.
    
    Args:
        filepath: Path to addon file
        output_dir: Output directory for reformatted text files
        tables_dir: Directory for JSON table files
        
    Returns:
        Processing result dictionary
    """
    try:
        # Read file
        with open(filepath, 'r', encoding='utf-8') as f:
            lines = [line.rstrip('\n') for line in f.readlines()]
        
        # Process tables with V2 system
        formatted_text, table_metadata = process_document_v2(lines, filepath.name, tables_dir)
        
        if not table_metadata:
            # No tables detected, copy original
            output_file = output_dir / filepath.name
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write('\n'.join(lines))
            
            return {
                'success': True,
                'filename': filepath.name,
                'tables_found': 0,
                'horizontal_tables': 0,
                'vertical_tables': 0,
                'action': 'no_tables'
            }
        
        # Save formatted version with references
        output_file = output_dir / filepath.name
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(formatted_text)
        
        # Count table types
        horizontal_count = sum(1 for t in table_metadata if t['table_type'] == 'horizontal')
        vertical_count = sum(1 for t in table_metadata if t['table_type'] == 'vertical')
        
        return {
            'success': True,
            'filename': filepath.name,
            'tables_found': len(table_metadata),
            'horizontal_tables': horizontal_count,
            'vertical_tables': vertical_count,
            'action': 'reformatted',
            'tables': table_metadata
        }
        
    except Exception as e:
        logging.error(f"Failed to process {filepath.name}: {e}")
        return {
            'success': False,
            'filename': filepath.name,
            'error': str(e)
        }


def process_addons_batch_v2(addons_dir: Path, output_dir: Path, tables_dir: Path) -> Tuple[Dict, List[dict]]:
    """
    Process all addon files in a directory with V2 system.
    
    Args:
        addons_dir: Directory containing addon files
        output_dir: Output directory for reformatted text files
        tables_dir: Directory for JSON table files
        
    Returns:
        Tuple of (statistics, results)
    """
    # Create output directories
    output_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    
    # Get all addon files
    addon_files = sorted(addons_dir.glob('*_addons.txt'))
    
    logging.info(f"Found {len(addon_files)} addon files to process")
    logging.info(f"Output directory: {output_dir}")
    logging.info(f"Tables directory: {tables_dir}")
    
    stats = {
        'total_files': len(addon_files),
        'files_with_tables': 0,
        'total_tables': 0,
        'horizontal_tables': 0,
        'vertical_tables': 0,
        'json_files_created': 0,
        'successful': 0,
        'failed': 0,
        'no_tables': 0
    }
    
    results = []
    
    for idx, filepath in enumerate(addon_files, 1):
        if idx % 1000 == 0:
            logging.info(f"Progress: {idx}/{len(addon_files)} ({idx/len(addon_files)*100:.1f}%)")
        
        result = reformat_addon_file_v2(filepath, output_dir, tables_dir)
        results.append(result)
        
        if result['success']:
            stats['successful'] += 1
            if result['action'] == 'reformatted':
                stats['files_with_tables'] += 1
                stats['total_tables'] += result['tables_found']
                stats['horizontal_tables'] += result['horizontal_tables']
                stats['vertical_tables'] += result['vertical_tables']
                stats['json_files_created'] += result['tables_found']
            elif result['action'] == 'no_tables':
                stats['no_tables'] += 1
        else:
            stats['failed'] += 1
    
    return stats, results


def generate_report_v2(stats: Dict, results: List[dict], output_file: Path):
    """Generate processing report with V2 statistics"""
    
    report_lines = [
        "="*80,
        "TABLE DETECTION & JSON EXPORT REPORT (V2)",
        "="*80,
        "",
        "STATISTICS:",
        f"  Total files processed: {stats['total_files']:,}",
        f"  Files with tables: {stats['files_with_tables']:,} ({stats['files_with_tables']/stats['total_files']*100:.1f}%)",
        f"  Files without tables: {stats['no_tables']:,} ({stats['no_tables']/stats['total_files']*100:.1f}%)",
        "",
        "TABLE TYPES:",
        f"  Horizontal tables: {stats['horizontal_tables']:,}",
        f"  Vertical tables: {stats['vertical_tables']:,}",
        f"  Total tables: {stats['total_tables']:,}",
        f"  JSON files created: {stats['json_files_created']:,}",
        "",
        "PROCESSING:",
        f"  Successful: {stats['successful']:,}",
        f"  Failed: {stats['failed']:,}",
        "",
        "TOP FILES WITH MOST TABLES:",
        ""
    ]
    
    # Find files with most tables
    files_with_tables = [r for r in results if r.get('tables_found', 0) > 0]
    top_files = sorted(files_with_tables, key=lambda x: x['tables_found'], reverse=True)[:20]
    
    for i, file_result in enumerate(top_files, 1):
        h_count = file_result.get('horizontal_tables', 0)
        v_count = file_result.get('vertical_tables', 0)
        report_lines.append(f"  {i:2d}. {file_result['filename']:50s} "
                          f"{file_result['tables_found']:3d} tables "
                          f"(H:{h_count}, V:{v_count})")
    
    # Add vertical table examples
    report_lines.extend(["", "SAMPLE VERTICAL TABLES:", ""])
    vertical_examples = [r for r in results 
                        if r.get('vertical_tables', 0) > 0][:10]
    for i, example in enumerate(vertical_examples, 1):
        report_lines.append(f"  {i:2d}. {example['filename']:50s} "
                          f"{example['vertical_tables']} vertical table(s)")
    
    report_lines.append("")
    report_lines.append("="*80)
    
    report_text = "\n".join(report_lines)
    
    # Write report
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    # Also print to console
    print(report_text)


def main():
    """Main execution"""
    import sys
    import argparse
    
    parser = argparse.ArgumentParser(description='Reformat tables in addon files (V2 with JSON export)')
    parser.add_argument('addons_dir', help='Directory containing addon files')
    parser.add_argument('output_dir', help='Output directory for reformatted files')
    parser.add_argument('--tables-dir', help='Directory for JSON table files (default: output_dir/../tables)')
    
    args = parser.parse_args()
    
    addons_dir = Path(args.addons_dir)
    output_dir = Path(args.output_dir)
    
    if args.tables_dir:
        tables_dir = Path(args.tables_dir)
    else:
        tables_dir = output_dir.parent / 'tables'
    
    if not addons_dir.exists():
        print(f"Error: Addons directory not found: {addons_dir}")
        sys.exit(1)
    
    logging.info(f"Processing addons from: {addons_dir}")
    logging.info(f"Output directory: {output_dir}")
    logging.info(f"Tables directory: {tables_dir}")
    
    # Process files
    stats, results = process_addons_batch_v2(addons_dir, output_dir, tables_dir)
    
    # Generate report
    report_file = output_dir.parent / 'table_v2_report.txt'
    generate_report_v2(stats, results, report_file)
    
    logging.info(f"Processing complete! Report saved to: {report_file}")


if __name__ == "__main__":
    main()
