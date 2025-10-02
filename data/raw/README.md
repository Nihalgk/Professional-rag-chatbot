# Raw Documents

This directory contains the raw documents that will be processed by the RAG chatbot.

## Supported File Types

- **PDF** (.pdf) - Adobe PDF documents
- **Word** (.docx) - Microsoft Word documents  
- **Text** (.txt) - Plain text files
- **Markdown** (.md) - Markdown formatted text
- **HTML** (.html) - HTML web pages
- **CSV** (.csv) - Comma-separated values
- **Excel** (.xlsx, .xls) - Microsoft Excel spreadsheets
- **JSON** (.json) - JSON data files

## Usage

1. Place your documents in this directory
2. The system will automatically detect and process them
3. Subdirectories are supported - organize your documents as needed
4. File names should be descriptive for better source attribution

## File Size Limits

- Maximum file size: 50 MB (configurable in settings)
- Large files will be automatically chunked for processing

## Processing Notes

- Documents are processed automatically when the index is built
- Text is extracted and cleaned during processing
- Metadata (filename, file type, modification date) is preserved
- Duplicate content is handled intelligently

## Example Structure

```
raw/
├── company_policies/
│   ├── employee_handbook.pdf
│   └── safety_guidelines.docx
├── technical_docs/
│   ├── api_documentation.md
│   └── system_architecture.html
└── reports/
    ├── quarterly_report.xlsx
    └── market_analysis.csv
```