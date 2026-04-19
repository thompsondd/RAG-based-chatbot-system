#!/usr/bin/env python3
"""
Vietnamese Legal Document Cleaner
==================================
Cleans and formats Vietnamese legal documents by:
- Fixing broken line breaks
- Normalizing whitespace
- Structuring sections properly
- Separating metadata from main content
"""

import os
import re
import logging
from pathlib import Path
from typing import List, Tuple, Optional
from dataclasses import dataclass

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False


@dataclass
class CleaningConfig:
    """Configuration for document cleaning."""
    input_dir: str = "Dataset/export_1"
    output_dir: str = "Dataset/export_1_cleaned"
    max_blank_lines: int = 2
    verbose: bool = False
    encoding: str = "utf-8"


class DocumentCleaner:
    """Main class for cleaning Vietnamese legal documents."""
    
    # Metadata section markers
    METADATA_MARKERS = [
        "--- THÔNG TIN THÊM ---",
        "--- MỤC LỤC ---",
        "--- VĂN BẢN LIÊN QUAN ---"
    ]
    
    # Punctuation that indicates end of sentence/paragraph
    END_PUNCTUATION = ['.', ';', ':', '?', '!', ')', ']', '"', "'"]
    
    # Punctuation that suggests continuation
    CONTINUE_PUNCTUATION = [',', '-']
    
    def __init__(self, config: CleaningConfig):
        """Initialize the document cleaner."""
        self.config = config
        self.logger = self._setup_logger()
        
    def _setup_logger(self) -> logging.Logger:
        """Set up logging."""
        logger = logging.getLogger('DocumentCleaner')
        logger.setLevel(logging.DEBUG if self.config.verbose else logging.INFO)
        
        # Console handler
        ch = logging.StreamHandler()
        ch.setLevel(logging.DEBUG if self.config.verbose else logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        ch.setFormatter(formatter)
        logger.addHandler(ch)
        
        # File handler for errors
        fh = logging.FileHandler('cleaning_errors.log', encoding='utf-8')
        fh.setLevel(logging.ERROR)
        fh.setFormatter(formatter)
        logger.addHandler(fh)
        
        return logger
    
    def load_file(self, filepath: str) -> Optional[str]:
        """
        Load a file with proper encoding.
        
        Args:
            filepath: Path to the file to load
            
        Returns:
            File contents as string, or None if loading fails
        """
        try:
            with open(filepath, 'r', encoding=self.config.encoding) as f:
                return f.read()
        except UnicodeDecodeError:
            # Try with different encodings
            for encoding in ['utf-8-sig', 'latin-1', 'cp1252']:
                try:
                    with open(filepath, 'r', encoding=encoding) as f:
                        self.logger.warning(f"Used encoding {encoding} for {filepath}")
                        return f.read()
                except UnicodeDecodeError:
                    continue
            self.logger.error(f"Failed to decode {filepath} with any encoding")
            return None
        except Exception as e:
            self.logger.error(f"Error loading {filepath}: {e}")
            return None
    
    def is_header(self, line: str) -> bool:
        """
        Detect if a line is a header.
        
        Checks for:
        - ALL CAPS lines
        - Roman numerals (I., II., III., etc.)
        - Numbered sections (1., 2., 3., etc.)
        - Lettered subsections (a., b., c., etc.)
        - Special header patterns
        """
        line = line.strip()
        
        if not line:
            return False
        
        # Check if it's a metadata marker
        if any(marker in line for marker in self.METADATA_MARKERS):
            return True
        
        # Check if all caps (but has at least some letters)
        has_letters = bool(re.search(r'[A-ZÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÈÉẺẼẸÊẾỀỂỄỆÌÍỈĨỊÒÓỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÙÚỦŨỤƯỨỪỬỮỰỲÝỶỸỴĐ]', line))
        if has_letters and line.isupper():
            return True
        
        # Roman numeral pattern at start (I., II., III., IV., etc.)
        if re.match(r'^[IVX]+\.\s+[A-ZÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÈÉẺẼẸÊẾỀỂỄỆÌÍỈĨỊÒÓỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÙÚỦŨỤƯỨỪỬỮỰỲÝỶỸỴĐ]', line):
            return True
        
        # Numbered section at start (1., 2., 3., etc. followed by text)
        if re.match(r'^\d+\.\s+[A-ZÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÈÉẺẼẸÊẾỀỂỄỆÌÍỈĨỊÒÓỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÙÚỦŨỤƯỨỪỬỮỰỲÝỶỸỴĐ]', line):
            return True
        
        # Article/Clause pattern (Điều, Khoản, Chương, etc.)
        if re.match(r'^(Điều|Khoản|Chương|Mục|Phần)\s+\d+', line, re.IGNORECASE):
            return True
        
        return False
    
    def is_list_item(self, line: str) -> bool:
        """
        Detect if a line is a list item.
        
        Checks for:
        - Lettered items (a., b., c., a), b), c))
        - Dashed items (-, +)
        - Numbered items (1., 2., 3.)
        """
        line = line.strip()
        
        if not line:
            return False
        
        # Lettered list items (a., b., c. or a), b), c))
        if re.match(r'^[a-z]\.|^[a-z]\)', line):
            return True
        
        # Dashed items
        if re.match(r'^[-+]\s+', line):
            return True
        
        # Numbered items (but not at document level)
        if re.match(r'^\d+\.\s+[a-zàáảãạăắằẳẵặâấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ]', line, re.IGNORECASE):
            return True
        
        return False
    
    def should_join_lines(self, line1: str, line2: str, next_line: str = "") -> bool:
        """
        Determine if two consecutive lines should be joined.
        
        Args:
            line1: First line
            line2: Second line
            next_line: Next line (for context)
            
        Returns:
            True if lines should be joined
        """
        line1 = line1.strip()
        line2 = line2.strip()
        
        # Don't join empty lines
        if not line1 or not line2:
            return False
        
        # Don't join metadata markers
        if any(marker in line1 or marker in line2 for marker in self.METADATA_MARKERS):
            return False
        
        # Special case: Join short ALL CAPS lines (header fragments)
        # e.g., "BỘ" followed by "KHOA HỌC, CÔNG NGHỆ..."
        if (len(line1) < 50 and line1.isupper() and 
            len(line2) < 200 and line2.isupper()):
            # Check if they look like related header parts
            # Don't join if line1 is a complete section marker
            if re.match(r'^(Điều|Khoản|Chương|Mục|Phần)\s+\d+', line1, re.IGNORECASE):
                return False
            return True
        
        # Don't join if second line is a list item
        if self.is_list_item(line2):
            return False
        
        # Don't join if first line looks like a complete header/section
        # (ALL CAPS but longer and possibly complete)
        if (len(line1) > 50 and line1.isupper() and 
            line1[-1] in ['.', ':']):
            return False
        
        # Don't join if second line is a complete section header
        if (self.is_header(line2) and 
            not (len(line2) < 50 and line2.isupper())):
            return False
        
        # Join if line1 doesn't end with ending punctuation
        if line1 and line1[-1] not in self.END_PUNCTUATION:
            # But not if both lines are very short (likely separate items)
            if len(line1) < 10 and len(line2) < 10:
                return False
            return True
        
        # Join if line1 ends with comma or dash (continuation)
        if line1 and line1[-1] in self.CONTINUE_PUNCTUATION:
            return True
        
        # Check if line2 starts with lowercase (likely continuation)
        if line2 and line2[0].islower():
            return True
        
        # Join if line1 ends with colon and line2 doesn't start a new section
        if line1.endswith(':') and not self.is_list_item(line2):
            # Check if line2 looks like a continuation
            if line2 and line2[0].isupper() and not self.is_header(line2):
                return True
        
        return False
    
    def fix_line_breaks(self, lines: List[str]) -> List[str]:
        """
        Fix broken line breaks by joining lines that belong together.
        
        Args:
            lines: List of lines from the document
            
        Returns:
            List of lines with fixed line breaks
        """
        if not lines:
            return lines
        
        result = []
        i = 0
        
        while i < len(lines):
            current_line = lines[i].strip()
            
            # Skip empty lines
            if not current_line:
                result.append('')
                i += 1
                continue
            
            # Keep accumulating lines that should be joined
            while i + 1 < len(lines):
                next_line = lines[i + 1].strip()
                lookahead = lines[i + 2].strip() if i + 2 < len(lines) else ""
                
                if self.should_join_lines(current_line, next_line, lookahead):
                    # Join with a space
                    current_line = current_line + ' ' + next_line
                    i += 1
                else:
                    break
            
            result.append(current_line)
            i += 1
        
        return result
    
    def normalize_whitespace(self, lines: List[str]) -> List[str]:
        """
        Normalize whitespace in lines.
        
        - Replace multiple spaces with single space
        - Remove trailing/leading whitespace
        - Normalize tabs to spaces
        - Remove excessive blank lines
        """
        result = []
        consecutive_blanks = 0
        
        for line in lines:
            # Normalize tabs to spaces
            line = line.replace('\t', ' ')
            
            # Replace multiple spaces with single space
            line = re.sub(r' +', ' ', line)
            
            # Strip leading/trailing whitespace
            line = line.strip()
            
            # Handle blank lines
            if not line:
                consecutive_blanks += 1
                if consecutive_blanks <= self.config.max_blank_lines:
                    result.append(line)
            else:
                consecutive_blanks = 0
                result.append(line)
        
        return result
    
    def structure_sections(self, lines: List[str]) -> List[str]:
        """
        Add consistent spacing between sections.
        
        - Add blank lines before headers
        - Add blank lines before metadata sections
        - Ensure proper spacing around important sections
        """
        result = []
        prev_was_header = False
        
        for i, line in enumerate(lines):
            # Check if this is a header
            is_current_header = self.is_header(line)
            
            # Check if this is a metadata marker
            is_metadata = any(marker in line for marker in self.METADATA_MARKERS)
            
            # Add spacing before headers (if not at start and previous wasn't blank)
            if is_current_header and i > 0:
                # Check if we need to add blank lines before this header
                lines_back = min(2, i)
                recent_lines = result[-lines_back:] if result else []
                
                # Count existing blank lines before this
                blank_count = 0
                for rl in reversed(recent_lines):
                    if not rl:
                        blank_count += 1
                    else:
                        break
                
                # Add blank lines if needed (especially before metadata sections)
                if is_metadata:
                    needed_blanks = 2 - blank_count
                elif not prev_was_header:
                    needed_blanks = 1 - blank_count
                else:
                    needed_blanks = 0
                
                for _ in range(max(0, needed_blanks)):
                    result.append('')
            
            result.append(line)
            prev_was_header = is_current_header
        
        return result
    
    def separate_metadata(self, lines: List[str]) -> Tuple[List[str], List[str]]:
        """
        Separate main content from metadata sections.
        
        Returns:
            Tuple of (main_content_lines, metadata_lines)
        """
        main_content = []
        metadata = []
        in_metadata = False
        
        for line in lines:
            # Check if we're entering a metadata section
            if any(marker in line for marker in self.METADATA_MARKERS):
                in_metadata = True
            
            if in_metadata:
                metadata.append(line)
            else:
                main_content.append(line)
        
        return main_content, metadata
    
    def clean_document(self, content: str) -> str:
        """
        Clean a document by applying all cleaning operations.
        
        Args:
            content: Raw document content
            
        Returns:
            Cleaned document content
        """
        # Split into lines
        lines = content.split('\n')
        
        # Remove line numbers if present (from the format: "   123|content")
        lines = [re.sub(r'^\s*\d+\|', '', line) for line in lines]
        
        # Apply cleaning operations
        lines = self.fix_line_breaks(lines)
        lines = self.normalize_whitespace(lines)
        lines = self.structure_sections(lines)
        
        # Separate main content and metadata
        main_content, metadata = self.separate_metadata(lines)
        
        # Combine: main content, then metadata with proper spacing
        result_lines = main_content
        
        if metadata:
            # Ensure there's spacing before metadata
            while result_lines and not result_lines[-1]:
                result_lines.pop()
            result_lines.extend(['', ''])  # Add 2 blank lines
            result_lines.extend(metadata)
        
        # Join back into string
        return '\n'.join(result_lines)
    
    def save_cleaned(self, content: str, output_path: str) -> bool:
        """
        Save cleaned content to output file.
        
        Args:
            content: Cleaned document content
            output_path: Path to save the cleaned file
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Create output directory if it doesn't exist
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            with open(output_path, 'w', encoding=self.config.encoding) as f:
                f.write(content)
            
            return True
        except Exception as e:
            self.logger.error(f"Error saving {output_path}: {e}")
            return False
    
    def process_file(self, input_path: str, output_path: str) -> bool:
        """
        Process a single file.
        
        Args:
            input_path: Path to input file
            output_path: Path to output file
            
        Returns:
            True if successful, False otherwise
        """
        self.logger.info(f"Processing: {input_path}")
        
        # Load file
        content = self.load_file(input_path)
        if content is None:
            return False
        
        # Clean document
        cleaned_content = self.clean_document(content)
        
        # Save cleaned file
        success = self.save_cleaned(cleaned_content, output_path)
        
        if success:
            self.logger.info(f"Successfully cleaned: {os.path.basename(input_path)}")
        
        return success
    
    def process_directory(self) -> dict:
        """
        Process all .txt files in the input directory.
        
        Returns:
            Dictionary with processing statistics
        """
        input_path = Path(self.config.input_dir)
        output_path = Path(self.config.output_dir)
        
        # Get all .txt files
        txt_files = list(input_path.glob('*.txt'))
        
        stats = {
            'total': len(txt_files),
            'success': 0,
            'failed': 0,
            'errors': []
        }
        
        self.logger.info(f"Found {stats['total']} .txt files to process")
        
        # Create output directory
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Setup progress bar
        if TQDM_AVAILABLE and not self.config.verbose:
            # Use tqdm progress bar if available and not in verbose mode
            iterator = tqdm(txt_files, desc="Cleaning documents", unit="file")
        else:
            # Fallback to regular iteration
            iterator = txt_files
        
        # Process each file
        for i, file_path in enumerate(iterator, 1):
            try:
                output_file = output_path / file_path.name
                
                if self.process_file(str(file_path), str(output_file)):
                    stats['success'] += 1
                else:
                    stats['failed'] += 1
                    stats['errors'].append(file_path.name)
                
                # Update progress bar description
                if TQDM_AVAILABLE and not self.config.verbose:
                    iterator.set_postfix({
                        'success': stats['success'],
                        'failed': stats['failed']
                    })
                # Log progress every 100 files (when no progress bar)
                elif i % 100 == 0:
                    self.logger.info(f"Progress: {i}/{stats['total']} files processed")
                    
            except Exception as e:
                self.logger.error(f"Unexpected error processing {file_path.name}: {e}")
                stats['failed'] += 1
                stats['errors'].append(file_path.name)
        
        return stats


def main():
    """Main entry point for the script."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Clean and format Vietnamese legal documents'
    )
    parser.add_argument(
        '-i', '--input',
        default='Dataset/export_1',
        help='Input directory containing .txt files (default: Dataset/export_1)'
    )
    parser.add_argument(
        '-o', '--output',
        default='Dataset/export_1_cleaned',
        help='Output directory for cleaned files (default: Dataset/export_1_cleaned)'
    )
    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Enable verbose output'
    )
    parser.add_argument(
        '--max-blank-lines',
        type=int,
        default=2,
        help='Maximum consecutive blank lines (default: 2)'
    )
    
    args = parser.parse_args()
    
    # Create config
    config = CleaningConfig(
        input_dir=args.input,
        output_dir=args.output,
        max_blank_lines=args.max_blank_lines,
        verbose=args.verbose
    )
    
    # Create cleaner
    cleaner = DocumentCleaner(config)
    
    print("=" * 60)
    print("Vietnamese Legal Document Cleaner")
    print("=" * 60)
    print(f"Input directory:  {config.input_dir}")
    print(f"Output directory: {config.output_dir}")
    print("=" * 60)
    
    # Process all files
    stats = cleaner.process_directory()
    
    # Print summary
    print("\n" + "=" * 60)
    print("Processing Complete")
    print("=" * 60)
    print(f"Total files:      {stats['total']}")
    print(f"Successfully cleaned: {stats['success']}")
    print(f"Failed:           {stats['failed']}")
    
    if stats['failed'] > 0:
        print(f"\nFailed files logged to: cleaning_errors.log")
        if args.verbose and stats['errors']:
            print("\nFailed files:")
            for error_file in stats['errors'][:10]:  # Show first 10
                print(f"  - {error_file}")
            if len(stats['errors']) > 10:
                print(f"  ... and {len(stats['errors']) - 10} more")
    
    print("=" * 60)


if __name__ == '__main__':
    main()
