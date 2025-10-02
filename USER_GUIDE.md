# Complete RAG Chatbot User Guide 📚🤖

## What This Project Does

This is a **Retrieval-Augmented Generation (RAG) chatbot** that allows you to:
1. Upload your documents (PDFs, Word docs, text files, etc.)
2. Ask questions about those documents
3. Get intelligent answers powered by AI that references your specific content

Think of it as a smart assistant that has read all your documents and can answer questions about them!

## 🚀 How to Run the Project

### Step 1: Check Your Setup
Your API keys are already configured! I can see you have:
- ✅ Perplexity API key (for AI responses)
- ✅ OpenAI API key (for understanding documents)

### Step 2: Install Dependencies
```bash
cd C:\Users\dell\Desktop\java-rag-chatbot
pip install -r requirements.txt
```

### Step 3: Run the Application
```bash
python app.py
```

This will:
- Start the web interface
- Open automatically in your browser at `http://localhost:8501`
- Show you a user-friendly chat interface

### Step 4: Alternative - Run Streamlit Directly
```bash
streamlit run src/ui/streamlit_app.py
```

## 📁 Where to Put Your Files

### Upload Your Documents Here:
```
java-rag-chatbot/
├── data/
    ├── raw/          👈 PUT YOUR DOCUMENTS HERE!
    │   ├── document1.pdf
    │   ├── report.docx
    │   ├── notes.txt
    │   └── data.xlsx
    ├── processed/    (Auto-generated - don't touch)
    └── embeddings/   (Auto-generated - don't touch)
```

### Supported File Types:
- 📄 **PDF files** (.pdf)
- 📝 **Word documents** (.docx)
- 📄 **Text files** (.txt)
- 📋 **Markdown files** (.md)
- 🌐 **HTML files** (.html)
- 📊 **Excel files** (.xlsx)
- 📊 **CSV files** (.csv)
- 🔧 **JSON files** (.json)

## 🔄 How the System Works

### Step-by-Step Process:

1. **Document Upload**: Put files in `data/raw/` folder
2. **Processing**: System reads and chunks your documents
3. **Vectorization**: Creates searchable embeddings using OpenAI
4. **Storage**: Saves to FAISS vector database in `data/embeddings/`
5. **Query**: You ask questions through the web interface
6. **Retrieval**: Finds relevant document sections
7. **Generation**: Perplexity AI generates answers using found context

### Visual Flow:
```
Your Documents → Processing → Vector Database → Your Question → AI Search → Smart Answer
```

## 🧪 Test if Everything Works

### Quick Test:
```bash
python test_perplexity_integration.py
```

This should show:
```
=== Perplexity Integration Test ===
✓ LLM Client initialized successfully
✓ Available models retrieved
✓ All basic integration tests passed!
```

## 📖 Example Usage Workflow

### 1. Add Sample Documents
Create some test files in `data/raw/`:

**sample_doc.txt:**
```
Our company policy states that employees can work remotely on Mondays and Fridays. 
The office hours are 9 AM to 6 PM. Lunch break is from 12 PM to 1 PM.
All meetings should be scheduled through the company calendar system.
```

**product_info.md:**
```
# Product X Features
- Battery life: 48 hours
- Waterproof rating: IP68
- Weight: 150 grams
- Warranty: 2 years
```

### 2. Run the Application
```bash
python app.py
```

### 3. Ask Questions
In the web interface, try asking:
- "What are the remote work policies?"
- "How long is the battery life of Product X?"
- "What are the office hours?"

## 🖥️ Web Interface Features

When you run the app, you'll see:

### Main Chat Interface:
- **Chat Input**: Type your questions
- **Document Status**: Shows how many documents are loaded
- **Response Display**: AI answers with sources

### Sidebar Options:
- **Document Management**: Upload new files
- **Settings**: Adjust AI parameters
- **System Status**: Check if everything is working

## 🔧 Configuration Options

Your `.env` file controls the system behavior:

```properties
# AI Models
PERPLEXITY_MODEL=llama-3.1-sonar-small-128k-online  # Change for different AI
TEMPERATURE=0.1                                       # Lower = more focused answers
MAX_TOKENS=500                                        # Response length limit

# Document Processing
CHUNK_SIZE=500                                        # How to split documents
TOP_K_RESULTS=3                                       # How many sources to use
```

## 🐛 Troubleshooting

### Common Issues:

**1. "ModuleNotFoundError"**
```bash
pip install -r requirements.txt
```

**2. "API key validation failed"**
- Check your `.env` file has valid API keys
- Make sure no extra spaces in the keys

**3. "No documents found"**
- Put documents in `data/raw/` folder
- Check file formats are supported
- Restart the application

**4. Web interface won't load**
```bash
# Try a different port
streamlit run src/ui/streamlit_app.py --server.port 8502
```

### Check System Status:
```bash
python -c "from src.generation.llm_client import LLMClient; print('✓ System Ready')"
```

## 📊 Project Structure Explained

```
java-rag-chatbot/
├── app.py                    # 🚀 Main launcher
├── requirements.txt          # 📦 Dependencies
├── .env                     # 🔑 Your API keys
├── data/                    # 📁 Document storage
│   ├── raw/                 # 👈 Your files go here
│   ├── processed/           # 🔄 Processed chunks
│   └── embeddings/          # 🧠 AI search index
├── src/                     # 💻 Source code
│   ├── config/              # ⚙️ Settings
│   ├── data_processing/     # 📝 Document handling
│   ├── retrieval/           # 🔍 Search engine
│   ├── generation/          # 🤖 AI responses
│   ├── ui/                  # 🖥️ Web interface
│   └── utils/               # 🛠️ Helper tools
├── tests/                   # 🧪 Test files
└── docs/                    # 📚 Documentation
```

## 🎯 Best Practices

### For Best Results:
1. **Quality Documents**: Use clear, well-formatted files
2. **Relevant Content**: Upload documents related to your questions
3. **File Organization**: Keep similar documents together
4. **Regular Updates**: Re-upload when documents change
5. **Clear Questions**: Ask specific, focused questions

### Performance Tips:
- Smaller chunks (CHUNK_SIZE=300) for detailed answers
- Larger chunks (CHUNK_SIZE=1000) for overview answers
- More results (TOP_K_RESULTS=5) for comprehensive context
- Lower temperature (0.1) for factual accuracy

## 🔄 Updating Documents

### To Add New Documents:
1. Copy files to `data/raw/` folder
2. Restart the application: `python app.py`
3. System automatically processes new files

### To Replace Documents:
1. Delete old files from `data/raw/`
2. Add new files to `data/raw/`
3. Delete `data/embeddings/` folder
4. Restart application (rebuilds index)

## 🆘 Getting Help

### Check Logs:
The system creates detailed logs. If something goes wrong, check the terminal output for error messages.

### Test Components:
```bash
# Test document loading
python -c "from src.data_loader import RAGDataLoader; loader = RAGDataLoader(); print('✓ Document loader works')"

# Test AI connection
python test_perplexity_integration.py

# Test web interface
streamlit run src/ui/streamlit_app.py
```

## 🎉 You're Ready to Go!

1. Put your documents in `data/raw/`
2. Run `python app.py`
3. Open the web interface
4. Start asking questions about your documents!

The system will intelligently search through your documents and provide accurate, contextual answers powered by AI.