<!-- Use this file to provide workspace-specific custom instructions to Copilot. For more details, visit https://code.visualstudio.com/docs/copilot/copilot-customization#_use-a-githubcopilotinstructionsmd-file -->
- [x] Verify that the copilot-instructions.md file in the .github directory is created.

- [x] Clarify Project Requirements
	Professional RAG chatbot with Python, LlamaIndex, FAISS, and LangChain. Modular structure with src/ folder, data/ folders, requirements.txt, README.md, and app.py entry point.

- [x] Scaffold the Project
	Complete project structure created manually with modular components:
	- src/ folder with config, data_processing, retrieval, generation, ui, and utils modules
	- data/ folder with raw, processed, and embeddings subdirectories
	- Comprehensive documentation and configuration files
	- Test suite with unit tests for all major components

- [x] Customize the Project
	Full RAG chatbot implementation with:
	- Document loading and processing (PDF, DOCX, TXT, MD, HTML, CSV, XLSX, JSON)
	- FAISS vector database for similarity search
	- OpenAI integration for embeddings and generation
	- Streamlit web interface with chat, document management, and monitoring
	- Comprehensive error handling and logging
	- Configuration management with environment variables

- [x] Install Required Extensions
	No specific extensions required for this Python project.

- [x] Compile the Project
	Python project with requirements.txt containing all necessary dependencies.
	Ready for installation with pip install -r requirements.txt

- [x] Create and Run Task
	Main entry point is app.py which launches the Streamlit web interface.
	No additional tasks needed.

- [x] Launch the Project
	Project can be launched with: python app.py
	This will start the Streamlit web interface on localhost:8501

- [x] Ensure Documentation is Complete
	Complete documentation provided:
	- README.md with comprehensive project overview and setup instructions
	- API.md in docs/ folder with detailed API documentation
	- Individual README files in data subdirectories
	- Inline code documentation and comments throughout
	- .env.example with all configuration options